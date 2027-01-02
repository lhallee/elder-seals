"""Fast CPU-browser V2 Student policies (`CPUStudentV2` and optional `LoopedCPUStudentV2`).

Architecture (`CPUStudentV2` / CPU-Student-M, ~2.37M params, < 5 MB FP16, ~4 ms JS):
- Shared compact card & entity token embeddings.
- Gated Hand Attention Pool (d=48) pooled per ego-relative investigator (0..3).
- 2-Layer 1D Convolution + 4-Query Temporal Pool over Ordered Player Discard (d=48).
- 2-Layer Maine Graph Convolution (d=64) over exact normalized 24x24 board adjacency.
- 4-block Pre-Norm Residual MLP backbone (d_model=320, d_ff=640, SiLU).
- Entity-Gathering Action Pointer Head (d_pointer=128) with strict float32 -1e9 mask.
- Calibrated Win-Probability + PPO Value heads.

Also provides ``LoopedCPUStudentV2`` (standard weight-tied recurrent Pre-Norm ResMLP
blocks with optional standard halting head — strictly standard open-literature
weight-tied architecture, used purely as an A/B candidate in distillation).
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence
from torch import Tensor

from rl.model.flagship_v2 import PolicyV2Output, _load_maine_graph_arrays
from rl.model.policy import (
    ActionSuggestion,
    CoachSuggestionOutput,
    MASKED_LOGIT_FILL,
    ResMLPBlock,
    masked_categorical_stats,
)


def _normalized_adjacency(adj: np.ndarray) -> np.ndarray:
    """Compute D^{-1/2} (A + I) D^{-1/2} for 24-node Maine board graph conv."""
    a_hat = adj.astype(np.float32) + np.eye(adj.shape[0], dtype=np.float32)  # (24, 24)
    deg = a_hat.sum(axis=1)  # (24,)
    inv_sqrt = np.power(np.maximum(deg, 1e-6), -0.5).astype(np.float32)  # (24,)
    return (inv_sqrt[:, None] * a_hat * inv_sqrt[None, :]).astype(np.float32)  # (24, 24)


@dataclass(frozen=True)
class CPUStudentV2Config:
    """Hyperparameters and locked V2 public tensor dimensions for CPU-Student-M."""

    # Locked V2 public categorical vocabs
    num_card_types: int = 18
    num_locations: int = 25
    num_towns: int = 5
    num_roles: int = 8
    num_old_ones: int = 13
    num_relics: int = 13
    num_wave_depths: int = 6
    num_summon_ranks: int = 25
    num_relic_statuses: int = 8
    num_difficulties: int = 3
    num_player_counts: int = 3
    num_phases: int = 16
    num_action_types: int = 28
    num_rel_players: int = 5
    num_dread_segs: int = 5
    max_pdisc_len: int = 60

    # Dense feature dims
    loc_dense_dim: int = 16
    inv_dense_dim: int = 20
    oo_dense_dim: int = 3
    relic_dense_dim: int = 3
    hand_dense_dim: int = 4
    global_dense_dim: int = 44
    act_dense_dim: int = 20

    # Compact embedding & sub-module widths
    d_ent: int = 24
    d_attr: int = 12
    d_hand: int = 48
    d_disc: int = 48
    num_disc_queries: int = 4
    d_graph: int = 64
    d_inv_tok: int = 48
    d_oo_tok: int = 24
    d_relic_tok: int = 24
    d_folio_tok: int = 24

    # ResMLP backbone & heads (~2.37M params -> < 5 MB FP16)
    d_model: int = 320
    d_ff: int = 640
    num_res_blocks: int = 4
    d_action_hidden: int = 256
    d_pointer: int = 128
    d_value_hidden: int = 160
    layer_norm_eps: float = 1e-5

    # Only used by LoopedCPUStudentV2 (standard weight-tied recurrent A/B candidate)
    num_loops: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CPUStudentV2Config:
        valid = cls.__dataclass_fields__
        return cls(**{k: raw[k] for k in valid if k in raw})


class MaineGraphConvLayer(nn.Module):
    """Single residual graph convolution layer over the fixed 24x24 Maine adjacency matrix."""

    def __init__(self, d_graph: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.self_proj = nn.Linear(d_graph, d_graph)
        self.neigh_proj = nn.Linear(d_graph, d_graph, bias=False)
        self.norm = nn.LayerNorm(d_graph, eps=eps)

    def forward(self, H: Tensor, a_norm: Tensor) -> Tensor:
        # H: (b, 24, d_g); a_norm: (24, 24)
        neigh = torch.matmul(a_norm.to(H.dtype), H)  # (b, 24, d_g)
        msg = self.self_proj(H) + self.neigh_proj(neigh)  # (b, 24, d_g)
        return H + F.silu(self.norm(msg))  # (b, 24, d_g)


class _CPUStudentV2Base(nn.Module):
    """Shared public encoder, 2L Maine Graph Conv, and entity-gathering pointer head."""

    def __init__(self, config: CPUStudentV2Config) -> None:
        super().__init__()
        self.config = config
        cfg = config
        de = cfg.d_ent  # 24
        da = cfg.d_attr  # 12

        # Shared embeddings
        self.card_emb = nn.Embedding(cfg.num_card_types, de, padding_idx=cfg.num_card_types - 1)
        self.loc_emb = nn.Embedding(cfg.num_locations, de, padding_idx=cfg.num_locations - 1)
        self.town_emb = nn.Embedding(cfg.num_towns, da, padding_idx=cfg.num_towns - 1)
        self.role_emb = nn.Embedding(cfg.num_roles, de, padding_idx=cfg.num_roles - 1)
        self.oo_emb = nn.Embedding(cfg.num_old_ones, de, padding_idx=cfg.num_old_ones - 1)
        self.relic_emb = nn.Embedding(cfg.num_relics, de, padding_idx=cfg.num_relics - 1)
        self.wave_emb = nn.Embedding(cfg.num_wave_depths, da)
        self.sdisc_rank_emb = nn.Embedding(cfg.num_summon_ranks, da, padding_idx=0)
        self.rev_step_emb = nn.Embedding(2, da)
        self.relic_status_emb = nn.Embedding(cfg.num_relic_statuses, da)
        self.oo_slot_emb = nn.Embedding(7, da)
        self.folio_slot_emb = nn.Embedding(4, da)
        self.rel_player_emb = nn.Embedding(cfg.num_rel_players, da, padding_idx=cfg.num_rel_players - 1)
        self.diff_emb = nn.Embedding(cfg.num_difficulties, da)
        self.pcount_emb = nn.Embedding(cfg.num_player_counts, da)
        self.phase_emb = nn.Embedding(cfg.num_phases, da)
        self.action_type_emb = nn.Embedding(cfg.num_action_types, de, padding_idx=cfg.num_action_types - 1)
        self.pdisc_pos_emb = nn.Embedding(cfg.max_pdisc_len, da)
        self.dread_seg_emb = nn.Embedding(cfg.num_dread_segs, da)

        # Static graph buffers
        _, adj_np, town_np = _load_maine_graph_arrays()
        a_norm_np = _normalized_adjacency(adj_np)  # (24, 24)
        town_pool_np = np.zeros((4, 24), dtype=np.float32)  # (4, 24)
        for loc_i, t_i in enumerate(town_np):
            town_pool_np[t_i, loc_i] = 1.0 / 6.0
        self.register_buffer("a_norm", torch.from_numpy(a_norm_np), persistent=False)  # (24, 24)
        self.register_buffer("town_pool", torch.from_numpy(town_pool_np), persistent=False)  # (4, 24)

        # 1. Gated Hand Attention Pool (d=48)
        self.hand_fc = nn.Linear(de + da + cfg.hand_dense_dim, cfg.d_hand)
        self.hand_norm = nn.LayerNorm(cfg.d_hand, eps=cfg.layer_norm_eps)
        self.hand_gate = nn.Linear(cfg.d_hand, 1)

        # 2. 2-Layer 1D-Conv + 4-Query Temporal Pool over Ordered Player Discard (d=48)
        self.disc_in = nn.Linear(de + 2 * da, cfg.d_disc)
        self.disc_conv1 = nn.Conv1d(cfg.d_disc, cfg.d_disc, kernel_size=3, padding=1)
        self.disc_conv2 = nn.Conv1d(cfg.d_disc, cfg.d_disc, kernel_size=3, padding=1)
        self.disc_norm1 = nn.LayerNorm(cfg.d_disc, eps=cfg.layer_norm_eps)
        self.disc_norm2 = nn.LayerNorm(cfg.d_disc, eps=cfg.layer_norm_eps)
        self.disc_queries = nn.Parameter(torch.randn(cfg.num_disc_queries, cfg.d_disc) * 0.05)  # (4, 48)
        self.disc_scale = 1.0 / math.sqrt(cfg.d_disc)

        # 3. 2-Layer Maine Graph Conv (d=64)
        self.loc_in = nn.Linear(de + 4 * da + cfg.loc_dense_dim, cfg.d_graph)
        self.loc_in_norm = nn.LayerNorm(cfg.d_graph, eps=cfg.layer_norm_eps)
        self.gcn1 = MaineGraphConvLayer(cfg.d_graph, eps=cfg.layer_norm_eps)
        self.gcn2 = MaineGraphConvLayer(cfg.d_graph, eps=cfg.layer_norm_eps)

        # Compact entity token projections (also gathered by the action pointer!)
        self.inv_proj = nn.Linear(3 * de + 2 * da + cfg.inv_dense_dim + cfg.d_hand, cfg.d_inv_tok)
        self.oo_proj = nn.Linear(da + de + cfg.oo_dense_dim, cfg.d_oo_tok)
        self.relic_proj = nn.Linear(de + da + cfg.relic_dense_dim, cfg.d_relic_tok)
        self.folio_proj = nn.Linear(de + da + 1, cfg.d_folio_tok)

        # State ResMLP input width:
        #   global: 4*da + 44
        #   graph summary: mean(64) + max(64) + 4*town(256) = 384
        #   inv: 4*48 = 192; oo: 7*24 = 168; relic: 12*24 = 288; folio: 4*24 = 96; pdisc: 4*48 = 192
        self.state_flat_dim = (
            (4 * da + cfg.global_dense_dim)
            + 6 * cfg.d_graph
            + 4 * cfg.d_inv_tok
            + 7 * cfg.d_oo_tok
            + 12 * cfg.d_relic_tok
            + 4 * cfg.d_folio_tok
            + cfg.num_disc_queries * cfg.d_disc
        )
        self.state_in_proj = nn.Linear(self.state_flat_dim, cfg.d_model)
        self.state_in_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.state_out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Value + calibrated win-probability heads
        self.val_fc1 = nn.Linear(cfg.d_model, cfg.d_value_hidden)
        self.val_out = nn.Linear(cfg.d_value_hidden, 1)
        self.win_prob_out = nn.Linear(cfg.d_value_hidden, 1)

        # Entity-Gathering Action Pointer Head (d_pointer=128)
        # Gathers: H_loc[to](64) + H_loc[from](64) + H_inv[rel_p](48) + H_relic[rel](24) + H_oo[oo](24)
        # + static action embeddings: 6*de + 2*da + act_dense(20)
        act_in_dim = (
            2 * cfg.d_graph
            + cfg.d_inv_tok
            + cfg.d_relic_tok
            + cfg.d_oo_tok
            + 6 * de
            + 2 * da
            + cfg.act_dense_dim
        )
        self.act_fc1 = nn.Linear(act_in_dim, cfg.d_action_hidden)
        self.act_norm = nn.LayerNorm(cfg.d_action_hidden, eps=cfg.layer_norm_eps)
        self.act_fc2 = nn.Linear(cfg.d_action_hidden, cfg.d_pointer)
        self.pointer_query = nn.Linear(cfg.d_model, cfg.d_pointer)
        self.pointer_scale = 1.0 / math.sqrt(cfg.d_pointer)

    def _init_shared_weights(self, effective_depth: int) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.08)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()
        sqrt2 = math.sqrt(2.0)
        res_gain = 1.0 / math.sqrt(2.0 * max(1, effective_depth))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith("fc2") and ("res_blocks" in name or "loop_block" in name):
                    nn.init.orthogonal_(mod.weight, gain=res_gain)
                elif name == "pointer_query":
                    nn.init.orthogonal_(mod.weight, gain=0.05)
                elif name == "val_out":
                    nn.init.orthogonal_(mod.weight, gain=1.0)
                elif name == "win_prob_out":
                    nn.init.orthogonal_(mod.weight, gain=0.1)
                else:
                    nn.init.orthogonal_(mod.weight, gain=sqrt2)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_entities(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute flat state vector plus contextualized (H_loc, H_inv, H_oo, H_relic) for pointer gather."""
        cfg = self.config
        dtype = obs["global_dense"].dtype
        b = obs["global_dense"].shape[0]

        # 1. Gated Hand Attention Pool -> (b, 4, d_hand)
        h_cat = obs["hand_cat"].long()  # (b, 32, 2)
        h_card = h_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)
        h_owner = h_cat[:, :, 1].clamp(0, cfg.num_rel_players - 1)
        h_mask = obs["hand_mask"]  # (b, 32) bool
        h_in = torch.cat(
            (
                self.card_emb(h_card).to(dtype),
                self.rel_player_emb(h_owner).to(dtype),
                obs["hand_dense"].to(dtype),
            ),
            dim=-1,
        )  # (b, 32, de+da+4)
        H_hand = F.silu(self.hand_norm(self.hand_fc(h_in))) * h_mask.to(dtype).unsqueeze(-1)  # (b, 32, d_hand)
        gate_scores = self.hand_gate(H_hand).squeeze(-1).float()  # (b, 32)
        owner_slots = torch.arange(4, device=H_hand.device, dtype=torch.long)[None, :, None]  # (1, 4, 1)
        slot_mask = (h_owner[:, None, :] == owner_slots) & h_mask[:, None, :]  # (b, 4, 32)
        slot_any = slot_mask.any(dim=-1)  # (b, 4)
        w_hand = F.softmax(gate_scores[:, None, :].masked_fill(~slot_mask, -1e9), dim=-1)  # (b, 4, 32)
        w_hand = w_hand.masked_fill(~slot_mask, 0.0) * slot_any.float().unsqueeze(-1)  # (b, 4, 32)
        hand_pool = torch.matmul(w_hand.to(dtype), H_hand)  # (b, 4, d_hand)

        # 2. 2L 1D-Conv + 4-Query Temporal Pool over Ordered Player Discard -> (b, 4, d_disc)
        pd_cat = obs["pdisc_cat"].long()  # (b, 60, 3)
        pd_mask = obs["pdisc_mask"]  # (b, 60) bool
        pd_mask_f = pd_mask.to(dtype).unsqueeze(-1)  # (b, 60, 1)
        pd_in = torch.cat(
            (
                self.card_emb(pd_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)).to(dtype),
                self.pdisc_pos_emb(pd_cat[:, :, 1].clamp(0, cfg.max_pdisc_len - 1)).to(dtype),
                self.dread_seg_emb(pd_cat[:, :, 2].clamp(0, cfg.num_dread_segs - 1)).to(dtype),
            ),
            dim=-1,
        )  # (b, 60, de+2*da)
        H_pd = F.silu(self.disc_in(pd_in)) * pd_mask_f  # (b, 60, d_disc)
        c1 = self.disc_conv1(H_pd.transpose(1, 2)).transpose(1, 2)  # (b, 60, d_disc)
        H_pd = (H_pd + F.silu(self.disc_norm1(c1))) * pd_mask_f  # (b, 60, d_disc)
        c2 = self.disc_conv2(H_pd.transpose(1, 2)).transpose(1, 2)  # (b, 60, d_disc)
        H_pd = (H_pd + F.silu(self.disc_norm2(c2))) * pd_mask_f  # (b, 60, d_disc)

        pd_any = pd_mask.any(dim=-1)  # (b,)
        # Dot-product 4-query attention pool: (b, 4, 60)
        q_scores = torch.matmul(self.disc_queries.to(dtype)[None, :, :], H_pd.transpose(1, 2)).float() * self.disc_scale
        q_scores = q_scores.masked_fill(~pd_mask[:, None, :], -1e9)  # (b, 4, 60)
        q_weights = F.softmax(q_scores, dim=-1).masked_fill(~pd_mask[:, None, :], 0.0)  # (b, 4, 60)
        q_weights = q_weights * pd_any.float()[:, None, None]  # (b, 4, 60)
        disc_pool = torch.matmul(q_weights.to(dtype), H_pd)  # (b, 4, d_disc)

        # 3. 2-Layer Maine Graph Conv -> (b, 24, d_graph)
        l_cat = obs["loc_cat"].long()  # (b, 24, 5)
        l_in = torch.cat(
            (
                self.loc_emb(l_cat[:, :, 0].clamp(0, cfg.num_locations - 1)).to(dtype),
                self.town_emb(l_cat[:, :, 1].clamp(0, cfg.num_towns - 1)).to(dtype),
                self.wave_emb(l_cat[:, :, 2].clamp(0, cfg.num_wave_depths - 1)).to(dtype),
                self.sdisc_rank_emb(l_cat[:, :, 3].clamp(0, cfg.num_summon_ranks - 1)).to(dtype),
                self.rev_step_emb(l_cat[:, :, 4].clamp(0, 1)).to(dtype),
                obs["loc_dense"].to(dtype),
            ),
            dim=-1,
        )  # (b, 24, de+4*da+16)
        H_loc = F.silu(self.loc_in_norm(self.loc_in(l_in)))  # (b, 24, d_graph)
        H_loc = self.gcn1(H_loc, self.a_norm)  # (b, 24, d_graph)
        H_loc = self.gcn2(H_loc, self.a_norm)  # (b, 24, d_graph)

        loc_mean = H_loc.mean(dim=1)  # (b, d_graph)
        loc_max = H_loc.amax(dim=1)  # (b, d_graph)
        town_mean = torch.matmul(self.town_pool.to(dtype), H_loc).reshape(b, 4 * cfg.d_graph)  # (b, 4*d_graph)

        # 4. Compact entity summaries for inv (4), oo (7), relic (12), folio (4), global
        i_cat = obs["inv_cat"].long()  # (b, 4, 5)
        H_inv = F.silu(
            self.inv_proj(
                torch.cat(
                    (
                        self.role_emb(i_cat[:, :, 0].clamp(0, cfg.num_roles - 1)).to(dtype),
                        self.loc_emb(i_cat[:, :, 1].clamp(0, cfg.num_locations - 1)).to(dtype),
                        self.town_emb(i_cat[:, :, 2].clamp(0, cfg.num_towns - 1)).to(dtype),
                        self.rel_player_emb(i_cat[:, :, 3].clamp(0, cfg.num_rel_players - 1)).to(dtype),
                        self.loc_emb(i_cat[:, :, 4].clamp(0, cfg.num_locations - 1)).to(dtype),
                        obs["inv_dense"].to(dtype),
                        hand_pool,
                    ),
                    dim=-1,
                )
            )
        )  # (b, 4, d_inv_tok)

        oo_cat = obs["oo_cat"].long()  # (b, 7, 2)
        H_oo = F.silu(
            self.oo_proj(
                torch.cat(
                    (
                        self.oo_slot_emb(oo_cat[:, :, 0].clamp(0, 6)).to(dtype),
                        self.oo_emb(oo_cat[:, :, 1].clamp(0, cfg.num_old_ones - 1)).to(dtype),
                        obs["oo_dense"].to(dtype),
                    ),
                    dim=-1,
                )
            )
        )  # (b, 7, d_oo_tok)

        r_cat = obs["relic_cat"].long()  # (b, 12, 2)
        H_relic = F.silu(
            self.relic_proj(
                torch.cat(
                    (
                        self.relic_emb(r_cat[:, :, 0].clamp(0, cfg.num_relics - 1)).to(dtype),
                        self.relic_status_emb(r_cat[:, :, 1].clamp(0, cfg.num_relic_statuses - 1)).to(dtype),
                        obs["relic_dense"].to(dtype),
                    ),
                    dim=-1,
                )
            )
        )  # (b, 12, d_relic_tok)

        f_cat = obs["folio_cat"].long()  # (b, 4, 2)
        H_folio = F.silu(
            self.folio_proj(
                torch.cat(
                    (
                        self.card_emb(f_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)).to(dtype),
                        self.folio_slot_emb(f_cat[:, :, 1].clamp(0, 3)).to(dtype),
                        obs["folio_mask"].to(dtype).unsqueeze(-1),
                    ),
                    dim=-1,
                )
            )
        )  # (b, 4, d_folio_tok)

        g_cat = obs["global_cat"].long()  # (b, 4)
        g_vec = torch.cat(
            (
                self.diff_emb(g_cat[:, 0].clamp(0, cfg.num_difficulties - 1)).to(dtype),
                self.pcount_emb(g_cat[:, 1].clamp(0, cfg.num_player_counts - 1)).to(dtype),
                self.phase_emb(g_cat[:, 2].clamp(0, cfg.num_phases - 1)).to(dtype),
                self.rel_player_emb(g_cat[:, 3].clamp(0, cfg.num_rel_players - 1)).to(dtype),
                obs["global_dense"].to(dtype),
            ),
            dim=-1,
        )  # (b, 4*da+44)

        state_flat = torch.cat(
            (
                g_vec,
                loc_mean,
                loc_max,
                town_mean,
                H_inv.reshape(b, -1),
                H_oo.reshape(b, -1),
                H_relic.reshape(b, -1),
                H_folio.reshape(b, -1),
                disc_pool.reshape(b, -1),
            ),
            dim=-1,
        )  # (b, state_flat_dim)
        return state_flat, H_loc, H_inv, H_oo, H_relic

    def score_actions_from_state(
        self,
        h_state: Tensor,
        H_loc: Tensor,
        H_inv: Tensor,
        H_oo: Tensor,
        H_relic: Tensor,
        obs: Mapping[str, Tensor],
    ) -> Tensor:
        """Entity-gathering sparse action pointer head -> float32 logits masked with -1e9."""
        cfg = self.config
        dtype = h_state.dtype
        b = h_state.shape[0]
        legal_mask = obs["legal_mask"]  # (b, k) bool
        k = legal_mask.shape[1]

        # Padded zero banks for O(1) entity lookup
        loc_dtype = H_loc.dtype
        inv_dtype = H_inv.dtype
        rel_dtype = H_relic.dtype
        oo_dtype = H_oo.dtype
        z_loc = torch.zeros((b, 1, cfg.d_graph), dtype=loc_dtype, device=h_state.device)
        z_inv = torch.zeros((b, 1, cfg.d_inv_tok), dtype=inv_dtype, device=h_state.device)
        z_rel = torch.zeros((b, 1, cfg.d_relic_tok), dtype=rel_dtype, device=h_state.device)

        loc_bank = torch.cat((H_loc, z_loc), dim=1)  # (b, 25, d_graph)
        inv_bank = torch.cat((H_inv, z_inv), dim=1)  # (b, 5, d_inv_tok)
        rel_bank = torch.cat((H_relic, z_rel), dim=1)  # (b, 13, d_relic_tok)

        oo_bank = torch.zeros((b, cfg.num_old_ones, cfg.d_oo_tok), dtype=oo_dtype, device=h_state.device)
        oo_ids = obs["oo_cat"][:, :, 1].long().clamp(0, cfg.num_old_ones - 1)  # (b, 7)
        valid_oo = (oo_ids < (cfg.num_old_ones - 1)).unsqueeze(-1).to(oo_dtype)  # (b, 7, 1)
        oo_bank = oo_bank.scatter(1, oo_ids.unsqueeze(-1).expand(-1, -1, cfg.d_oo_tok), H_oo * valid_oo)

        # Sparse valid-action computation skips padded slots
        batch_idx, slot_idx = legal_mask.nonzero(as_tuple=True)  # (m,), (m,)
        vc = obs["act_cat"][batch_idx, slot_idx].long()  # (m, 8)
        vd = obs["act_dense"][batch_idx, slot_idx].to(dtype)  # (m, 20)
        c0 = vc[:, 0].clamp(0, cfg.num_action_types - 1)
        c1 = vc[:, 1].clamp(0, cfg.num_locations - 1)
        c2 = vc[:, 2].clamp(0, cfg.num_towns - 1)
        c3 = vc[:, 3].clamp(0, cfg.num_rel_players - 1)
        c4 = vc[:, 4].clamp(0, cfg.num_roles - 1)
        c5 = vc[:, 5].clamp(0, cfg.num_relics - 1)
        c6 = vc[:, 6].clamp(0, cfg.num_old_ones - 1)
        c7 = vc[:, 7].clamp(0, cfg.num_locations - 1)

        act_in = torch.cat(
            (
                loc_bank[batch_idx, c1],  # (m, d_graph)
                loc_bank[batch_idx, c7],  # (m, d_graph)
                inv_bank[batch_idx, c3],  # (m, d_inv_tok)
                rel_bank[batch_idx, c5],  # (m, d_relic_tok)
                oo_bank[batch_idx, c6],  # (m, d_oo_tok)
                self.action_type_emb(c0).to(dtype),
                self.loc_emb(c1).to(dtype),
                self.town_emb(c2).to(dtype),
                self.rel_player_emb(c3).to(dtype),
                self.role_emb(c4).to(dtype),
                self.relic_emb(c5).to(dtype),
                self.oo_emb(c6).to(dtype),
                self.loc_emb(c7).to(dtype),
                vd,
            ),
            dim=-1,
        )  # (m, act_in_dim)

        ah = F.silu(self.act_norm(self.act_fc1(act_in)))  # (m, d_action_hidden)
        action_embs = self.act_fc2(ah).float()  # (m, d_pointer)
        state_query = self.pointer_query(h_state).float()  # (b, d_pointer)
        valid_logits = (state_query[batch_idx] * action_embs).sum(dim=-1) * self.pointer_scale  # (m,)

        logits = torch.full((b, k), MASKED_LOGIT_FILL, dtype=torch.float32, device=h_state.device)  # (b, k)
        logits[batch_idx, slot_idx] = valid_logits
        return logits  # (b, k)

    @torch.no_grad()
    def act(
        self,
        obs: Mapping[str, Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        out = self.forward(obs)
        legal_mask = obs["legal_mask"]
        scaled = out.logits if temperature == 1.0 else out.logits / temperature
        log_probs, probs, entropy = masked_categorical_stats(scaled, legal_mask)
        if deterministic:
            actions = scaled.masked_fill(~legal_mask, MASKED_LOGIT_FILL).argmax(dim=-1)
        else:
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        b_idx = torch.arange(actions.shape[0], device=actions.device)
        return actions, log_probs[b_idx, actions], entropy, out.value, torch.sigmoid(out.win_logit)

    def evaluate_actions(
        self,
        obs: Mapping[str, Tensor],
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out = self.forward(obs)
        log_probs, _, entropy = masked_categorical_stats(out.logits, obs["legal_mask"])
        b_idx = torch.arange(actions.shape[0], device=actions.device)
        return log_probs[b_idx, actions.long()], entropy, out.value, out.win_logit

    @torch.no_grad()
    def suggest_actions(
        self,
        obs: Mapping[str, np.ndarray | Tensor],
        legal_actions: Sequence[Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Single-state deterministic top-k AI Coach suggestion API."""
        device = next(self.parameters()).device
        batched: dict[str, Tensor] = {}
        for key, val in obs.items():
            if key == "legal_counts":
                continue
            t = torch.as_tensor(val, device=device)
            # Detect unbatched shapes by comparing against standard unbatched ranks
            expected_batched_rank = 2 if key in ("global_cat", "global_dense", "folio_mask", "hand_mask", "pdisc_mask", "legal_mask") else 3
            if t.ndim == expected_batched_rank - 1:
                t = t.unsqueeze(0)
            batched[key] = t

        was_training = self.training
        self.eval()
        try:
            out = self.forward(batched)
            _, probs, _ = masked_categorical_stats(out.logits, batched["legal_mask"])
        finally:
            if was_training:
                self.train()

        logits_1d = out.logits[0]  # (k,)
        probs_1d = probs[0]  # (k,)
        legal_idx = batched["legal_mask"][0].nonzero(as_tuple=True)[0]  # (n_legal,)
        expected_logit = float((probs_1d[legal_idx] * logits_1d[legal_idx]).sum().item())
        k_take = min(max(1, top_k), int(legal_idx.numel()))
        top_probs, top_pos = torch.topk(probs_1d[legal_idx], k=k_take, largest=True, sorted=True)

        suggestions: list[ActionSuggestion] = []
        for idx_t, prob_t in zip(legal_idx[top_pos], top_probs):
            a_idx = int(idx_t.item())
            lbl = None
            if legal_actions is not None and a_idx < len(legal_actions):
                item = legal_actions[a_idx]
                lbl = item if isinstance(item, str) else str(item)
            suggestions.append(
                ActionSuggestion(
                    action_idx=a_idx,
                    prob=float(prob_t.item()),
                    advantage_delta=float(logits_1d[a_idx].item()) - expected_logit,
                    label=lbl,
                )
            )
        return CoachSuggestionOutput(
            win_prob=float(torch.sigmoid(out.win_logit[0]).item()),
            value=float(out.value[0].item()),
            suggestions=suggestions,
        ).to_dict()


class CPUStudentV2(_CPUStudentV2Base):
    """CPU-Student-M (~2.37M params): 4 untied Pre-Norm ResMLP blocks + GraphConv + Pointer."""

    def __init__(self, config: CPUStudentV2Config | None = None) -> None:
        cfg = config if config is not None else CPUStudentV2Config()
        super().__init__(cfg)
        self.res_blocks = nn.ModuleList(
            [ResMLPBlock(cfg.d_model, cfg.d_ff, eps=cfg.layer_norm_eps) for _ in range(cfg.num_res_blocks)]
        )
        self._init_shared_weights(effective_depth=cfg.num_res_blocks)

    def forward(self, obs: Mapping[str, Tensor]) -> PolicyV2Output:
        state_flat, H_loc, H_inv, H_oo, H_relic = self.encode_entities(obs)
        H = self.state_in_norm(self.state_in_proj(state_flat))  # (b, d_model)
        for blk in self.res_blocks:
            H = blk(H)  # (b, d_model)
        h_state = self.state_out_norm(H)  # (b, d_model)

        logits = self.score_actions_from_state(h_state, H_loc, H_inv, H_oo, H_relic, obs)  # (b, k)
        vh = F.silu(self.val_fc1(h_state))  # (b, d_val)
        value = self.val_out(vh).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(vh).squeeze(-1).float()  # (b,)
        return PolicyV2Output(logits=logits, value=value, win_logit=win_logit)


class LoopedCPUStudentV2(_CPUStudentV2Base):
    """Optional standard weight-tied recurrent Pre-Norm ResMLP A/B candidate for distillation.

    Applies one shared Pre-Norm ResMLP block for ``num_loops`` iterations with a standard
    learned step embedding and optional standard PonderNet-style scalar halting head.
    Only shipped if it empirically beats ``CPUStudentV2`` on held-out win rate at matched JS latency.
    """

    def __init__(self, config: CPUStudentV2Config | None = None) -> None:
        cfg = config if config is not None else CPUStudentV2Config()
        super().__init__(cfg)
        self.loop_block = ResMLPBlock(cfg.d_model, cfg.d_ff, eps=cfg.layer_norm_eps)
        self.step_emb = nn.Embedding(cfg.num_loops, cfg.d_model)
        self.q_halt_head = nn.Linear(cfg.d_model, 1)
        nn.init.normal_(self.step_emb.weight, mean=0.0, std=0.02)
        self._init_shared_weights(effective_depth=cfg.num_loops)

    def forward(
        self,
        obs: Mapping[str, Tensor],
        return_halt_logits: bool = False,
    ) -> PolicyV2Output | tuple[PolicyV2Output, Tensor]:
        state_flat, H_loc, H_inv, H_oo, H_relic = self.encode_entities(obs)
        H = self.state_in_norm(self.state_in_proj(state_flat))  # (b, d_model)
        halt_list: list[Tensor] = []
        for step_idx in range(self.config.num_loops):
            step_vec = self.step_emb.weight[step_idx].to(H.dtype)  # (d_model,)
            H = self.loop_block(H + step_vec.unsqueeze(0))  # (b, d_model)
            if return_halt_logits:
                halt_list.append(self.q_halt_head(self.state_out_norm(H)).squeeze(-1).float())  # (b,)
        h_state = self.state_out_norm(H)  # (b, d_model)

        logits = self.score_actions_from_state(h_state, H_loc, H_inv, H_oo, H_relic, obs)  # (b, k)
        vh = F.silu(self.val_fc1(h_state))  # (b, d_val)
        value = self.val_out(vh).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(vh).squeeze(-1).float()  # (b,)
        out = PolicyV2Output(logits=logits, value=value, win_logit=win_logit)
        if return_halt_logits:
            return out, torch.stack(halt_list, dim=-1)  # (b, num_loops)
        return out
