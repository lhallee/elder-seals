"""V2 Flagship Entity Transformer, Asymmetric Full-State Critic, and Omniscient Oracle.

Implements the three V2 transformer models against the locked V2 featurization contract:
- ``FlagshipPublicTransformer`` (Flagship-L, ~16.2M params): strictly public-info
  entity transformer (8L d=384, 6 heads, d_ff=1536, SiLU, Graphormer shortest-path
  bias on the 24-node Maine graph) with 1L Hand Set-Attention, 2L Ordered Player
  Discard Encoder, and 1L Action-to-Entity Cross-Attention Pointer Head.
- ``FullStateCriticV2`` (4L d=384, ~8.5M params): asymmetric PPO critic adding 2L
  Ordered Hidden Player-Deck & Summoning-Deck Encoders plus unmasked Old Ones, Relic
  deck metadata, and hidden global outlook (L_full = 64 tokens).
- ``OmniscientOracleV2`` (8L d=384, ~16.5M params): full-state actor-critic + Turn-0
  winnability predictor designed to warm-start directly from ``FlagshipPublicTransformer``
  and ``FullStateCriticV2``.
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

from rl.model.policy import MASKED_LOGIT_FILL, masked_categorical_stats


def _load_maine_graph_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact 24-node Maine graph (ALL_PAIRS_DIST, ADJ_MATRIX, LOC_TOWN) from catalog."""
    try:
        from rl.sim.catalog import ALL_PAIRS_DIST, LOC_TOWN

        dist = np.asarray(ALL_PAIRS_DIST, dtype=np.int64)  # (24, 24)
        adj = (dist == 1).astype(np.float32)  # (24, 24)
        town = np.asarray(LOC_TOWN, dtype=np.int64)  # (24,)
        return dist, adj, town
    except ImportError:
        dist = np.full((24, 24), 4, dtype=np.int64)
        np.fill_diagonal(dist, 0)
        adj = np.zeros((24, 24), dtype=np.float32)
        town = np.array([i // 6 for i in range(24)], dtype=np.int64)
        return dist, adj, town


@dataclass(frozen=True)
class FlagshipV2Config:
    """Hyperparameters and locked V2 tensor contract dimensions."""

    # Locked V2 categorical vocab sizes
    num_card_types: int = 18  # 0..3 town clues, 4..15 relics, 16 dread rising, 17 pad
    num_locations: int = 25  # 0..23 locations, 24=pad/none
    num_towns: int = 5  # 0..3 towns, 4=pad/none
    num_roles: int = 8  # 0..6 roles, 7=pad
    num_old_ones: int = 13  # 0..11 old ones, 12=unrevealed/none
    num_relics: int = 13  # 0..11 relics, 12=none
    num_wave_depths: int = 6  # 0..5
    num_summon_ranks: int = 25  # 0..24
    num_relic_statuses: int = 8  # 0..7
    num_difficulties: int = 3
    num_player_counts: int = 3
    num_phases: int = 16
    num_action_types: int = 28  # 0..26 real, 27=pad
    num_rel_players: int = 5  # 0..3 ego-rotated, 4=none
    num_dread_segs: int = 5  # 0..4
    max_pdisc_len: int = 60
    max_hidden_pdeck_len: int = 56
    max_hidden_sdeck_len: int = 24

    # Dense feature widths
    loc_dense_dim: int = 16
    inv_dense_dim: int = 20
    oo_dense_dim: int = 3
    relic_dense_dim: int = 3
    hand_dense_dim: int = 4
    global_dense_dim: int = 44
    act_dense_dim: int = 20
    hidden_relic_meta_dim: int = 3
    hidden_global_dim: int = 16

    # Shared embedding widths
    d_entity_emb: int = 32
    d_attr_emb: int = 16

    # Sub-encoders (hand, discard, hidden decks)
    d_sub: int = 128
    sub_heads: int = 4
    sub_ff: int = 256
    num_discard_queries: int = 4
    num_hidden_deck_queries: int = 4

    # Core Entity Transformer (L_core = 56, L_full = 64)
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    num_layers: int = 8
    critic_num_layers: int = 4
    d_pointer: int = 256
    pointer_heads: int = 4
    pointer_ff: int = 512
    d_entity_gather: int = 64
    layer_norm_eps: float = 1e-5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FlagshipV2Config:
        valid = cls.__dataclass_fields__
        return cls(**{k: raw[k] for k in valid if k in raw})


@dataclass(frozen=True)
class PolicyV2Output:
    """Forward output for V2 actor-critic policies."""

    logits: Tensor  # (b, k) float32 masked with -1e9
    value: Tensor  # (b,) float32
    win_logit: Tensor  # (b,) float32


class PreNormTransformerBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + SiLU FFN block using PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float = 1e-5) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model {d_model} must be divisible by n_heads {n_heads}"
        self.d_model = d_model  # d
        self.n_heads = n_heads  # h
        self.d_head = d_model // n_heads  # d_h

        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        # X: (b, l, d); attn_mask: broadcastable to (b, h, l, l) float additive or bool mask
        b, l, d = X.shape
        H = self.norm1(X)  # (b, l, d)
        QKV = self.qkv(H).reshape(b, l, 3, self.n_heads, self.d_head)  # (b, l, 3, h, d_h)
        Q, K, V = QKV.unbind(dim=2)  # each (b, l, h, d_h)
        Q = Q.transpose(1, 2)  # (b, h, l, d_h)
        K = K.transpose(1, 2)  # (b, h, l, d_h)
        V = V.transpose(1, 2)  # (b, h, l, d_h)

        if attn_mask is not None and attn_mask.is_floating_point() and attn_mask.dtype != Q.dtype:
            attn_mask = attn_mask.to(Q.dtype)
        attn_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)  # (b, h, l, d_h)
        attn_out = attn_out.transpose(1, 2).reshape(b, l, d)  # (b, l, d)
        X = X + self.out_proj(attn_out)  # (b, l, d)

        H2 = self.norm2(X)  # (b, l, d)
        X = X + self.fc2(F.silu(self.fc1(H2)))  # (b, l, d)
        return X  # (b, l, d)


class QueryAttentionPool(nn.Module):
    """Multi-head cross-attention pool from a variable-length masked sequence to Q learned queries."""

    def __init__(self, d_model: int, n_heads: int, num_queries: int, eps: float = 1e-5) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model  # d
        self.n_heads = n_heads  # h
        self.d_head = d_model // n_heads  # d_h
        self.num_queries = num_queries  # q_len

        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)  # (1, q_len, d)
        self.norm_kv = nn.LayerNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, X: Tensor, mask: Tensor) -> Tensor:
        # X: (b, l, d); mask: (b, l) bool (True = valid token; may be all False when deck/discard empty)
        b, l, d = X.shape
        has_any = mask.any(dim=-1)  # (b,)

        # Ensure at least slot 0 is unmasked during softmax so empty sequences never yield NaNs,
        # then multiply pooled result by has_any to emit exact zeros for empty sequences.
        safe_mask = mask.clone()  # (b, l)
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)  # (b, l)
        Q = self.q_proj(self.queries.expand(b, -1, -1))  # (b, q_len, d)
        Q = Q.reshape(b, self.num_queries, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, q_len, d_h)

        H = self.norm_kv(X)  # (b, l, d)
        KV = self.kv_proj(H).reshape(b, l, 2, self.n_heads, self.d_head)  # (b, l, 2, h, d_h)
        K, V = KV.unbind(dim=2)  # each (b, l, h, d_h)
        K = K.transpose(1, 2)  # (b, h, l, d_h)
        V = V.transpose(1, 2)  # (b, h, l, d_h)

        attn_bias = torch.zeros((b, 1, 1, l), dtype=Q.dtype, device=X.device)  # (b, 1, 1, l)
        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e4)  # (b, 1, 1, l)

        pooled = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_bias)  # (b, h, q_len, d_h)
        pooled = pooled.transpose(1, 2).reshape(b, self.num_queries, d)  # (b, q_len, d)
        out = self.out_proj(pooled) * has_any.to(X.dtype)[:, None, None]  # (b, q_len, d)
        return out  # (b, q_len, d)


class OrderedSequenceSubEncoder(nn.Module):
    """2-layer Transformer + Q-query attention pool for ordered card sequences (discard or hidden decks)."""

    def __init__(
        self,
        in_dim: int,
        d_sub: int,
        n_heads: int,
        d_ff: int,
        num_layers: int,
        num_queries: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_sub)
        self.in_norm = nn.LayerNorm(d_sub, eps=eps)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(d_sub, n_heads, d_ff, eps=eps) for _ in range(num_layers)]
        )
        self.pool = QueryAttentionPool(d_sub, n_heads, num_queries, eps=eps)

    def forward(self, X_in: Tensor, mask: Tensor) -> Tensor:
        # X_in: (b, l, in_dim); mask: (b, l) bool
        b, l, _ = X_in.shape
        has_any = mask.any(dim=-1)  # (b,)
        safe_mask = mask.clone()  # (b, l)
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)  # (b, l)
        attn_bias = torch.zeros((b, 1, 1, l), dtype=X_in.dtype, device=X_in.device)  # (b, 1, 1, l)
        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e4)  # (b, 1, 1, l)

        H = self.in_norm(self.in_proj(X_in))  # (b, l, d_sub)
        H = H * mask.to(H.dtype).unsqueeze(-1)  # (b, l, d_sub)
        for blk in self.blocks:
            H = blk(H, attn_mask=attn_bias)  # (b, l, d_sub)
        pooled = self.pool(H, mask)  # (b, q_len, d_sub)
        return pooled  # (b, q_len, d_sub)


class HandSetSubEncoder(nn.Module):
    """1-layer Set-Attention over up to 32 hand cards pooled per ego-relative investigator (0..3)."""

    def __init__(self, in_dim: int, d_sub: int, n_heads: int, d_ff: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_sub)
        self.in_norm = nn.LayerNorm(d_sub, eps=eps)
        self.block = PreNormTransformerBlock(d_sub, n_heads, d_ff, eps=eps)
        self.gate = nn.Linear(d_sub, 1)

    def forward(self, X_in: Tensor, owner_rel: Tensor, mask: Tensor) -> Tensor:
        # X_in: (b, 32, in_dim); owner_rel: (b, 32) long in 0..4; mask: (b, 32) bool
        b, l, _ = X_in.shape
        has_any = mask.any(dim=-1)  # (b,)
        safe_mask = mask.clone()  # (b, l)
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)  # (b, l)
        attn_bias = torch.zeros((b, 1, 1, l), dtype=X_in.dtype, device=X_in.device)  # (b, 1, 1, l)
        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e4)  # (b, 1, 1, l)

        H = self.in_norm(self.in_proj(X_in))  # (b, 32, d_sub)
        H = H * mask.to(H.dtype).unsqueeze(-1)  # (b, 32, d_sub)
        H = self.block(H, attn_mask=attn_bias)  # (b, 32, d_sub)

        # Attention-weighted pooling separately for each investigator slot p in 0..3
        raw_scores = self.gate(H).squeeze(-1).float()  # (b, 32)
        owner_slots = torch.arange(4, device=X_in.device, dtype=torch.long)[None, :, None]  # (1, 4, 1)
        slot_mask = (owner_rel[:, None, :] == owner_slots) & mask[:, None, :]  # (b, 4, 32)
        slot_has_any = slot_mask.any(dim=-1)  # (b, 4)

        masked_scores = raw_scores[:, None, :].masked_fill(~slot_mask, -1e9)  # (b, 4, 32)
        weights = F.softmax(masked_scores, dim=-1).masked_fill(~slot_mask, 0.0)  # (b, 4, 32)
        weights = weights * slot_has_any.float().unsqueeze(-1)  # (b, 4, 32)
        pooled = torch.matmul(weights.to(H.dtype), H)  # (b, 4, d_sub)
        return pooled  # (b, 4, d_sub)


class GraphormerBias(nn.Module):
    """Learnable per-head shortest-path, same-town, and direct-edge attention bias on the 24-node graph."""

    def __init__(self, n_heads: int, loc_offset: int = 1) -> None:
        super().__init__()
        self.n_heads = n_heads  # h
        self.loc_offset = loc_offset
        dist_np, adj_np, town_np = _load_maine_graph_arrays()
        same_town_np = (town_np[:, None] == town_np[None, :]).astype(np.float32)  # (24, 24)

        self.register_buffer("dist_mat", torch.from_numpy(dist_np.clip(0, 10)), persistent=False)  # (24, 24)
        self.register_buffer("adj_mat", torch.from_numpy(adj_np), persistent=False)  # (24, 24)
        self.register_buffer("same_town_mat", torch.from_numpy(same_town_np), persistent=False)  # (24, 24)

        self.dist_emb = nn.Embedding(11, n_heads)
        self.edge_bias = nn.Parameter(torch.zeros(n_heads))  # (h,)
        self.town_bias = nn.Parameter(torch.zeros(n_heads))  # (h,)
        nn.init.normal_(self.dist_emb.weight, mean=0.0, std=0.05)

    def build_bias(self, seq_len: int, dtype: torch.dtype) -> Tensor:
        """Build (1, h, seq_len, seq_len) additive attention bias embedding the 24x24 graph block."""
        device = self.dist_mat.device
        bias = torch.zeros((1, self.n_heads, seq_len, seq_len), dtype=dtype, device=device)  # (1, h, l, l)
        # (24, 24, h) -> (h, 24, 24)
        loc_bias = self.dist_emb(self.dist_mat).permute(2, 0, 1)  # (h, 24, 24)
        loc_bias = loc_bias + self.edge_bias[:, None, None] * self.adj_mat[None, :, :]  # (h, 24, 24)
        loc_bias = loc_bias + self.town_bias[:, None, None] * self.same_town_mat[None, :, :]  # (h, 24, 24)
        s = self.loc_offset
        bias[0, :, s : s + 24, s : s + 24] = loc_bias.to(dtype)  # (1, h, l, l)
        return bias  # (1, h, l, l)


class SharedV2Embeddings(nn.Module):
    """Canonical shared token embedding tables reused across public, hidden, and action encoders."""

    def __init__(self, cfg: FlagshipV2Config) -> None:
        super().__init__()
        de = cfg.d_entity_emb  # 32
        da = cfg.d_attr_emb  # 16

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
        self.action_type_emb = nn.Embedding(
            cfg.num_action_types,
            de,
            padding_idx=cfg.num_action_types - 1,
        )
        self.pdisc_pos_emb = nn.Embedding(cfg.max_pdisc_len, de)
        self.dread_seg_emb = nn.Embedding(cfg.num_dread_segs, da)

        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.08)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()


class PublicCoreTokenizer(nn.Module):
    """Encodes public V2 observations into L_core = 56 contextual tokens of width d_model.

    Token order:
      [0]      Global token (1)
      [1..24]  Location/Wave tokens (24)
      [25..28] Investigator tokens with pooled Hand Set-Attention (4)
      [29..35] Old One track tokens (7)
      [36..47] Relic status tokens (12)
      [48..51] Bowdoin Folio known top-deck tokens (4)
      [52..55] Pooled ordered Player Discard tokens (4)
    """

    def __init__(self, cfg: FlagshipV2Config, emb: SharedV2Embeddings) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = emb
        de = cfg.d_entity_emb
        da = cfg.d_attr_emb
        d = cfg.d_model

        # Sub-encoders
        self.hand_encoder = HandSetSubEncoder(
            in_dim=de + da + cfg.hand_dense_dim,
            d_sub=cfg.d_sub,
            n_heads=cfg.sub_heads,
            d_ff=cfg.sub_ff,
            eps=cfg.layer_norm_eps,
        )
        self.pdisc_encoder = OrderedSequenceSubEncoder(
            in_dim=de + de + da,
            d_sub=cfg.d_sub,
            n_heads=cfg.sub_heads,
            d_ff=cfg.sub_ff,
            num_layers=2,
            num_queries=cfg.num_discard_queries,
            eps=cfg.layer_norm_eps,
        )

        # Token projections -> d_model
        self.global_proj = nn.Linear(4 * da + cfg.global_dense_dim, d)
        self.loc_proj = nn.Linear(de + 4 * da + cfg.loc_dense_dim, d)
        self.inv_proj = nn.Linear(3 * de + 2 * da + cfg.inv_dense_dim + cfg.d_sub, d)
        self.oo_proj = nn.Linear(da + de + cfg.oo_dense_dim, d)
        self.relic_proj = nn.Linear(de + da + cfg.relic_dense_dim, d)
        self.folio_proj = nn.Linear(de + da + 1, d)
        self.pdisc_proj = nn.Linear(cfg.d_sub, d)

        self.core_pos_emb = nn.Parameter(torch.randn(1, 56, d) * 0.02)  # (1, 56, d)
        self.token_norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)

    def forward(self, obs: Mapping[str, Tensor]) -> Tensor:
        # Returns (b, 56, d_model) public entity tokens
        emb = self.emb
        dtype = obs["global_dense"].dtype

        # 1. Hand Set-Attention pooled per investigator (b, 4, d_sub)
        cfg = self.cfg
        hand_cat = obs["hand_cat"].long()  # (b, 32, 2)
        h_card = hand_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)
        h_owner = hand_cat[:, :, 1].clamp(0, cfg.num_rel_players - 1)
        hand_in = torch.cat(
            (
                emb.card_emb(h_card).to(dtype),
                emb.rel_player_emb(h_owner).to(dtype),
                obs["hand_dense"],
            ),
            dim=-1,
        )  # (b, 32, de + da + 4)
        hand_pool = self.hand_encoder(hand_in, h_owner, obs["hand_mask"])  # (b, 4, d_sub)

        # 2. Ordered Player Discard Encoder -> 4 pooled tokens (b, 4, d_sub)
        pdisc_cat = obs["pdisc_cat"].long()  # (b, 60, 3)
        pdisc_in = torch.cat(
            (
                emb.card_emb(pdisc_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)).to(dtype),
                emb.pdisc_pos_emb(pdisc_cat[:, :, 1].clamp(0, cfg.max_pdisc_len - 1)).to(dtype),
                emb.dread_seg_emb(pdisc_cat[:, :, 2].clamp(0, cfg.num_dread_segs - 1)).to(dtype),
            ),
            dim=-1,
        )  # (b, 60, 2*de + da)
        pdisc_pool = self.pdisc_encoder(pdisc_in, obs["pdisc_mask"])  # (b, 4, d_sub)
        t_pdisc = self.pdisc_proj(pdisc_pool)  # (b, 4, d)

        # 3. Global token (b, 1, d)
        g_cat = obs["global_cat"].long()  # (b, 4)
        g_in = torch.cat(
            (
                emb.diff_emb(g_cat[:, 0].clamp(0, cfg.num_difficulties - 1)).to(dtype),
                emb.pcount_emb(g_cat[:, 1].clamp(0, cfg.num_player_counts - 1)).to(dtype),
                emb.phase_emb(g_cat[:, 2].clamp(0, cfg.num_phases - 1)).to(dtype),
                emb.rel_player_emb(g_cat[:, 3].clamp(0, cfg.num_rel_players - 1)).to(dtype),
                obs["global_dense"],
            ),
            dim=-1,
        )  # (b, 4*da + 44)
        t_global = self.global_proj(g_in).unsqueeze(1)  # (b, 1, d)

        # 4. 24 Location/Wave tokens (b, 24, d)
        l_cat = obs["loc_cat"].long()  # (b, 24, 5)
        l_in = torch.cat(
            (
                emb.loc_emb(l_cat[:, :, 0].clamp(0, cfg.num_locations - 1)).to(dtype),
                emb.town_emb(l_cat[:, :, 1].clamp(0, cfg.num_towns - 1)).to(dtype),
                emb.wave_emb(l_cat[:, :, 2].clamp(0, cfg.num_wave_depths - 1)).to(dtype),
                emb.sdisc_rank_emb(l_cat[:, :, 3].clamp(0, cfg.num_summon_ranks - 1)).to(dtype),
                emb.rev_step_emb(l_cat[:, :, 4].clamp(0, 1)).to(dtype),
                obs["loc_dense"],
            ),
            dim=-1,
        )  # (b, 24, de + 4*da + 16)
        t_loc = self.loc_proj(l_in)  # (b, 24, d)

        # 5. 4 Investigator tokens (b, 4, d)
        i_cat = obs["inv_cat"].long()  # (b, 4, 5)
        i_in = torch.cat(
            (
                emb.role_emb(i_cat[:, :, 0].clamp(0, cfg.num_roles - 1)).to(dtype),
                emb.loc_emb(i_cat[:, :, 1].clamp(0, cfg.num_locations - 1)).to(dtype),
                emb.town_emb(i_cat[:, :, 2].clamp(0, cfg.num_towns - 1)).to(dtype),
                emb.rel_player_emb(i_cat[:, :, 3].clamp(0, cfg.num_rel_players - 1)).to(dtype),
                emb.loc_emb(i_cat[:, :, 4].clamp(0, cfg.num_locations - 1)).to(dtype),
                obs["inv_dense"],
                hand_pool,
            ),
            dim=-1,
        )  # (b, 4, 3*de + 2*da + 20 + d_sub)
        t_inv = self.inv_proj(i_in)  # (b, 4, d)

        # 6. 7 Old One track tokens (b, 7, d)
        oo_cat = obs["oo_cat"].long()  # (b, 7, 2)
        oo_in = torch.cat(
            (
                emb.oo_slot_emb(oo_cat[:, :, 0].clamp(0, 6)).to(dtype),
                emb.oo_emb(oo_cat[:, :, 1].clamp(0, cfg.num_old_ones - 1)).to(dtype),
                obs["oo_dense"],
            ),
            dim=-1,
        )  # (b, 7, da + de + 3)
        t_oo = self.oo_proj(oo_in)  # (b, 7, d)

        # 7. 12 Relic status tokens (b, 12, d)
        r_cat = obs["relic_cat"].long()  # (b, 12, 2)
        r_in = torch.cat(
            (
                emb.relic_emb(r_cat[:, :, 0].clamp(0, cfg.num_relics - 1)).to(dtype),
                emb.relic_status_emb(r_cat[:, :, 1].clamp(0, cfg.num_relic_statuses - 1)).to(dtype),
                obs["relic_dense"],
            ),
            dim=-1,
        )  # (b, 12, de + da + 3)
        t_relic = self.relic_proj(r_in)  # (b, 12, d)

        # 8. 4 Bowdoin Folio known top-deck tokens (b, 4, d)
        f_cat = obs["folio_cat"].long()  # (b, 4, 2)
        f_mask_f = obs["folio_mask"].to(dtype).unsqueeze(-1)  # (b, 4, 1)
        f_in = torch.cat(
            (
                emb.card_emb(f_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)).to(dtype),
                emb.folio_slot_emb(f_cat[:, :, 1].clamp(0, 3)).to(dtype),
                f_mask_f,
            ),
            dim=-1,
        )  # (b, 4, de + da + 1)
        t_folio = self.folio_proj(f_in)  # (b, 4, d)

        tokens = torch.cat((t_global, t_loc, t_inv, t_oo, t_relic, t_folio, t_pdisc), dim=1)  # (b, 56, d)
        tokens = self.token_norm(tokens + self.core_pos_emb.to(dtype))  # (b, 56, d)
        return tokens  # (b, 56, d)


class HiddenStateAugmenter(nn.Module):
    """Augments L_core=56 public tokens into L_full=64 full-state tokens using hidden deck & Old One info."""

    def __init__(self, cfg: FlagshipV2Config, emb: SharedV2Embeddings) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = emb
        de = cfg.d_entity_emb
        d = cfg.d_model

        self.hpdeck_pos_emb = nn.Embedding(cfg.max_hidden_pdeck_len, de)
        self.hsdeck_pos_emb = nn.Embedding(cfg.max_hidden_sdeck_len, de)
        nn.init.normal_(self.hpdeck_pos_emb.weight, mean=0.0, std=0.08)
        nn.init.normal_(self.hsdeck_pos_emb.weight, mean=0.0, std=0.08)

        self.hpdeck_encoder = OrderedSequenceSubEncoder(
            in_dim=2 * de,
            d_sub=cfg.d_sub,
            n_heads=cfg.sub_heads,
            d_ff=cfg.sub_ff,
            num_layers=2,
            num_queries=cfg.num_hidden_deck_queries,
            eps=cfg.layer_norm_eps,
        )
        self.hsdeck_encoder = OrderedSequenceSubEncoder(
            in_dim=2 * de,
            d_sub=cfg.d_sub,
            n_heads=cfg.sub_heads,
            d_ff=cfg.sub_ff,
            num_layers=2,
            num_queries=cfg.num_hidden_deck_queries,
            eps=cfg.layer_norm_eps,
        )

        self.hpdeck_proj = nn.Linear(cfg.d_sub, d)
        self.hsdeck_proj = nn.Linear(cfg.d_sub, d)
        self.hidden_global_proj = nn.Linear(cfg.hidden_global_dim, d)
        self.hidden_oo_proj = nn.Linear(de, d)
        self.hidden_relic_proj = nn.Linear(cfg.hidden_relic_meta_dim, d)
        self.hidden_pos_emb = nn.Parameter(torch.randn(1, 8, d) * 0.02)  # (1, 8, d)
        self.hidden_norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)

    def forward(self, core_tokens: Tensor, full_obs: Mapping[str, Tensor]) -> Tensor:
        # core_tokens: (b, 56, d); returns (b, 64, d) full-state tokens
        dtype = core_tokens.dtype
        emb = self.emb

        # Residual injections of hidden info onto Global [0], Old One [29..35], and Relic [36..47] tokens
        cfg = self.cfg
        tokens = core_tokens.clone()  # (b, 56, d)
        tokens[:, 0, :] = tokens[:, 0, :] + self.hidden_global_proj(full_obs["hidden_global"].to(dtype))  # (b, d)
        true_oo_emb = emb.oo_emb(full_obs["hidden_oo_id"].long().clamp(0, cfg.num_old_ones - 1)).to(dtype)  # (b, 7, de)
        tokens[:, 29:36, :] = tokens[:, 29:36, :] + self.hidden_oo_proj(true_oo_emb)  # (b, 7, d)
        tokens[:, 36:48, :] = tokens[:, 36:48, :] + self.hidden_relic_proj(
            full_obs["hidden_relic_meta"].to(dtype)
        )  # (b, 12, d)

        # Hidden ordered Player Deck -> 4 tokens (b, 4, d)
        hp_cat = full_obs["hidden_pdeck_cat"].long()  # (b, 56, 2)
        hp_in = torch.cat(
            (
                emb.card_emb(hp_cat[:, :, 0].clamp(0, cfg.num_card_types - 1)).to(dtype),
                self.hpdeck_pos_emb(hp_cat[:, :, 1].clamp(0, cfg.max_hidden_pdeck_len - 1)).to(dtype),
            ),
            dim=-1,
        )  # (b, 56, 2*de)
        t_hp = self.hpdeck_proj(self.hpdeck_encoder(hp_in, full_obs["hidden_pdeck_mask"]))  # (b, 4, d)

        # Hidden ordered Summoning Deck -> 4 tokens (b, 4, d)
        hs_cat = full_obs["hidden_sdeck_cat"].long()  # (b, 24, 2)
        hs_in = torch.cat(
            (
                emb.loc_emb(hs_cat[:, :, 0].clamp(0, cfg.num_locations - 1)).to(dtype),
                self.hsdeck_pos_emb(hs_cat[:, :, 1].clamp(0, cfg.max_hidden_sdeck_len - 1)).to(dtype),
            ),
            dim=-1,
        )  # (b, 24, 2*de)
        t_hs = self.hsdeck_proj(self.hsdeck_encoder(hs_in, full_obs["hidden_sdeck_mask"]))  # (b, 4, d)

        t_hidden = self.hidden_norm(torch.cat((t_hp, t_hs), dim=1) + self.hidden_pos_emb.to(dtype))  # (b, 8, d)
        full_tokens = torch.cat((tokens, t_hidden), dim=1)  # (b, 64, d)
        return full_tokens  # (b, 64, d)


class ActionCrossAttentionPointer(nn.Module):
    """Action-to-Entity Cross-Attention Pointer Head (d=256).

    Gathers contextualized entity embeddings (to_loc, from_loc, rel_player, relic,
    old_one) from transformer core tokens, fuses them with static action embeddings
    and dense action deltas, applies 1L multi-head cross-attention over all core
    tokens, and emits float32 logits masked with -1e9 on illegal slots.
    """

    def __init__(self, cfg: FlagshipV2Config, emb: SharedV2Embeddings) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = emb
        d = cfg.d_model
        dp = cfg.d_pointer  # 256
        dg = cfg.d_entity_gather  # 64
        de = cfg.d_entity_emb  # 32
        da = cfg.d_attr_emb  # 16

        assert dp % cfg.pointer_heads == 0
        self.n_heads = cfg.pointer_heads  # 4
        self.d_head = dp // cfg.pointer_heads  # 64

        # Compress contextualized entity representations before action fusion
        self.loc_to_proj = nn.Linear(d, dg)
        self.loc_from_proj = nn.Linear(d, dg)
        self.inv_proj = nn.Linear(d, dg)
        self.relic_proj = nn.Linear(d, dg)
        self.oo_proj = nn.Linear(d, dg)

        # Static action features: act_type(de), to_loc(de), town(da), rel_p(da), role(de), relic(de), oo(de), from_loc(de), act_dense(20)
        act_in_dim = 5 * dg + 6 * de + 2 * da + cfg.act_dense_dim
        self.act_in_proj = nn.Linear(act_in_dim, dp)
        self.act_in_norm = nn.LayerNorm(dp, eps=cfg.layer_norm_eps)

        # 1L Multi-Head Cross-Attention: Actions (queries) -> Core Tokens (keys & values)
        self.q_proj = nn.Linear(dp, dp)
        self.k_proj = nn.Linear(d, dp)
        self.v_proj = nn.Linear(d, dp)
        self.xattn_out = nn.Linear(dp, dp)

        self.ff_norm = nn.LayerNorm(dp, eps=cfg.layer_norm_eps)
        self.ff1 = nn.Linear(dp, cfg.pointer_ff)
        self.ff2 = nn.Linear(cfg.pointer_ff, dp)
        self.out_norm = nn.LayerNorm(dp, eps=cfg.layer_norm_eps)
        self.logit_head = nn.Linear(dp, 1)

        nn.init.orthogonal_(self.logit_head.weight, gain=0.05)
        nn.init.zeros_(self.logit_head.bias)

    def forward(
        self,
        H_core: Tensor,
        obs: Mapping[str, Tensor],
        oo_ids_for_gather: Tensor,
    ) -> Tensor:
        # H_core: (b, l_ctx, d); oo_ids_for_gather: (b, 7) long (revealed or true oo_ids)
        b, l_ctx, _ = H_core.shape
        dtype = H_core.dtype
        emb = self.emb

        act_cat = obs["act_cat"].long()  # (b, k, 8)
        act_dense = obs["act_dense"].to(dtype)  # (b, k, 20)
        legal_mask = obs["legal_mask"]  # (b, k) bool
        k = act_cat.shape[1]

        # Build zero-padded contextualized entity banks for fast vectorized gather
        dg = self.cfg.d_entity_gather
        loc_to_ctx = self.loc_to_proj(H_core[:, 1:25, :])  # (b, 24, dg)
        ctx_dtype = loc_to_ctx.dtype
        z_pad = torch.zeros((b, 1, dg), dtype=ctx_dtype, device=H_core.device)  # (b, 1, dg)

        loc_to_bank = torch.cat((loc_to_ctx, z_pad), dim=1)  # (b, 25, dg)
        loc_from_bank = torch.cat((self.loc_from_proj(H_core[:, 1:25, :]), z_pad), dim=1)  # (b, 25, dg)
        inv_bank = torch.cat((self.inv_proj(H_core[:, 25:29, :]), z_pad), dim=1)  # (b, 5, dg)
        relic_bank = torch.cat((self.relic_proj(H_core[:, 36:48, :]), z_pad), dim=1)  # (b, 13, dg)

        # Scatter 7 Old One track slots into a 13-slot table keyed by old_one_id (12 = none -> zero)
        oo_proj_slots = self.oo_proj(H_core[:, 29:36, :]).to(ctx_dtype)  # (b, 7, dg)
        valid_oo = (oo_ids_for_gather < (self.cfg.num_old_ones - 1)).unsqueeze(-1).to(ctx_dtype)  # (b, 7, 1)
        oo_bank = torch.zeros((b, self.cfg.num_old_ones, dg), dtype=ctx_dtype, device=H_core.device)  # (b, 13, dg)
        oo_idx_exp = oo_ids_for_gather.clamp(0, self.cfg.num_old_ones - 1).unsqueeze(-1).expand(-1, -1, dg)  # (b, 7, dg)
        oo_bank = oo_bank.scatter(1, oo_idx_exp, oo_proj_slots * valid_oo)  # (b, 13, dg)

        use_sparse = (not torch.jit.is_tracing()) and (not torch.onnx.is_in_onnx_export()) and (k > 8)
        K = self.k_proj(H_core).reshape(b, l_ctx, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, l_ctx, d_h)
        V = self.v_proj(H_core).reshape(b, l_ctx, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, l_ctx, d_h)

        if use_sparse:
            # Hybrid sparse pointer: compute all heavy action projections & FFN strictly on valid legal slots (m << b*k)
            cfg = self.cfg
            b_idx, s_idx = legal_mask.nonzero(as_tuple=True)  # (m,), (m,)
            vc = act_cat[b_idx, s_idx]  # (m, 8)
            vd = act_dense[b_idx, s_idx].to(ctx_dtype)  # (m, 20)
            c0 = vc[:, 0].clamp(0, cfg.num_action_types - 1)
            c1 = vc[:, 1].clamp(0, cfg.num_locations - 1)
            c2 = vc[:, 2].clamp(0, cfg.num_towns - 1)
            c3 = vc[:, 3].clamp(0, cfg.num_rel_players - 1)
            c4 = vc[:, 4].clamp(0, cfg.num_roles - 1)
            c5 = vc[:, 5].clamp(0, cfg.num_relics - 1)
            c6 = vc[:, 6].clamp(0, cfg.num_old_ones - 1)
            c7 = vc[:, 7].clamp(0, cfg.num_locations - 1)
            act_in_m = torch.cat(
                (
                    loc_to_bank[b_idx, c1],
                    loc_from_bank[b_idx, c7],
                    inv_bank[b_idx, c3],
                    relic_bank[b_idx, c5],
                    oo_bank[b_idx, c6],
                    emb.action_type_emb(c0).to(ctx_dtype),
                    emb.loc_emb(c1).to(ctx_dtype),
                    emb.town_emb(c2).to(ctx_dtype),
                    emb.rel_player_emb(c3).to(ctx_dtype),
                    emb.role_emb(c4).to(ctx_dtype),
                    emb.relic_emb(c5).to(ctx_dtype),
                    emb.oo_emb(c6).to(ctx_dtype),
                    emb.loc_emb(c7).to(ctx_dtype),
                    vd,
                ),
                dim=-1,
            )  # (m, act_in_dim)
            H_act_m = F.silu(self.act_in_norm(self.act_in_proj(act_in_m)))  # (m, dp)
            Q_m = self.q_proj(H_act_m)  # (m, dp)
            Q_grid = torch.zeros((b, k, self.cfg.d_pointer), dtype=Q_m.dtype, device=H_core.device)  # (b, k, dp)
            Q_grid[b_idx, s_idx] = Q_m
            Q = Q_grid.reshape(b, k, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, k, d_h)

            xattn = F.scaled_dot_product_attention(Q, K, V)  # (b, h, k, d_h)
            xattn_m = xattn.transpose(1, 2).reshape(b, k, self.cfg.d_pointer)[b_idx, s_idx]  # (m, dp)
            H_act_m = H_act_m + self.xattn_out(xattn_m)  # (m, dp)
            H_act_m = H_act_m + self.ff2(F.silu(self.ff1(self.ff_norm(H_act_m))))  # (m, dp)
            valid_logits = self.logit_head(self.out_norm(H_act_m)).squeeze(-1).float()  # (m,)

            logits = torch.full((b, k), MASKED_LOGIT_FILL, dtype=torch.float32, device=H_core.device)  # (b, k)
            logits[b_idx, s_idx] = valid_logits
            return logits  # (b, k)

        def _gather(bank: Tensor, idx: Tensor) -> Tensor:
            # bank: (b, v, dg); idx: (b, k) -> (b, k, dg)
            return torch.gather(bank, 1, idx.unsqueeze(-1).expand(-1, -1, dg))

        cfg = self.cfg
        a0 = act_cat[:, :, 0].clamp(0, cfg.num_action_types - 1)
        a1 = act_cat[:, :, 1].clamp(0, cfg.num_locations - 1)
        a2 = act_cat[:, :, 2].clamp(0, cfg.num_towns - 1)
        a3 = act_cat[:, :, 3].clamp(0, cfg.num_rel_players - 1)
        a4 = act_cat[:, :, 4].clamp(0, cfg.num_roles - 1)
        a5 = act_cat[:, :, 5].clamp(0, cfg.num_relics - 1)
        a6 = act_cat[:, :, 6].clamp(0, cfg.num_old_ones - 1)
        a7 = act_cat[:, :, 7].clamp(0, cfg.num_locations - 1)

        g_to_loc = _gather(loc_to_bank, a1)  # (b, k, dg)
        g_inv = _gather(inv_bank, a3)  # (b, k, dg)
        g_relic = _gather(relic_bank, a5)  # (b, k, dg)
        g_oo = _gather(oo_bank, a6)  # (b, k, dg)
        g_from_loc = _gather(loc_from_bank, a7)  # (b, k, dg)

        act_in = torch.cat(
            (
                g_to_loc,
                g_from_loc,
                g_inv,
                g_relic,
                g_oo,
                emb.action_type_emb(a0).to(ctx_dtype),
                emb.loc_emb(a1).to(ctx_dtype),
                emb.town_emb(a2).to(ctx_dtype),
                emb.rel_player_emb(a3).to(ctx_dtype),
                emb.role_emb(a4).to(ctx_dtype),
                emb.relic_emb(a5).to(ctx_dtype),
                emb.oo_emb(a6).to(ctx_dtype),
                emb.loc_emb(a7).to(ctx_dtype),
                act_dense.to(ctx_dtype),
            ),
            dim=-1,
        )  # (b, k, act_in_dim)

        H_act = F.silu(self.act_in_norm(self.act_in_proj(act_in)))  # (b, k, dp)

        # 1L Cross-Attention: actions attend to all l_ctx entity tokens
        Q = self.q_proj(H_act).reshape(b, k, self.n_heads, self.d_head).transpose(1, 2)  # (b, h, k, d_h)

        xattn = F.scaled_dot_product_attention(Q, K, V)  # (b, h, k, d_h)
        xattn = xattn.transpose(1, 2).reshape(b, k, self.cfg.d_pointer)  # (b, k, dp)
        H_act = H_act + self.xattn_out(xattn)  # (b, k, dp)
        H_act = H_act + self.ff2(F.silu(self.ff1(self.ff_norm(H_act))))  # (b, k, dp)

        logits = self.logit_head(self.out_norm(H_act)).squeeze(-1).float()  # (b, k)
        logits = logits.masked_fill(~legal_mask, MASKED_LOGIT_FILL)  # (b, k)
        return logits  # (b, k)


def _init_transformer_weights(module: nn.Module, num_layers: int) -> None:
    """Apply clean orthogonal/scaled residual initialization across linear layers."""
    res_scale = 1.0 / math.sqrt(2.0 * max(1, num_layers))
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith(("out_proj", "fc2", "ff2", "xattn_out")):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02 * res_scale)
            elif name.endswith("logit_head"):
                nn.init.orthogonal_(mod.weight, gain=0.05)
            else:
                nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


class FlagshipPublicTransformer(nn.Module):
    """Flagship-L (~16.2M params): strictly public-info 8L Entity Transformer + Pointer Head."""

    def __init__(self, config: FlagshipV2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else FlagshipV2Config()
        cfg = self.config

        self.emb = SharedV2Embeddings(cfg)
        self.tokenizer = PublicCoreTokenizer(cfg, self.emb)
        self.graph_bias = GraphormerBias(cfg.n_heads, loc_offset=1)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eps=cfg.layer_norm_eps) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.pointer = ActionCrossAttentionPointer(cfg, self.emb)

        # Public value + calibrated win-probability head (from global + mean-pooled entity context)
        self.val_fc1 = nn.Linear(2 * cfg.d_model, cfg.d_pointer)
        self.val_out = nn.Linear(cfg.d_pointer, 1)
        self.win_prob_out = nn.Linear(cfg.d_pointer, 1)

        _init_transformer_weights(self, cfg.num_layers)
        nn.init.orthogonal_(self.val_out.weight, gain=1.0)
        nn.init.orthogonal_(self.win_prob_out.weight, gain=0.1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_core(self, obs: Mapping[str, Tensor]) -> Tensor:
        """Encode strictly public V2 observation dict -> (b, 56, d_model)."""
        H = self.tokenizer(obs)  # (b, 56, d)
        if torch.is_autocast_enabled("cuda") and H.is_cuda:
            H = H.to(torch.get_autocast_dtype("cuda"))
        attn_bias = self.graph_bias.build_bias(H.shape[1], H.dtype)  # (1, h, 56, 56)
        for blk in self.blocks:
            H = blk(H, attn_mask=attn_bias)  # (b, 56, d)
        H = self.out_norm(H)  # (b, 56, d)
        return H  # (b, 56, d)

    def forward(self, obs: Mapping[str, Tensor]) -> PolicyV2Output:
        """Forward pass using ONLY public V2 observation tensors (zero hidden-info inputs)."""
        H_core = self.encode_core(obs)  # (b, 56, d)
        logits = self.pointer(H_core, obs, obs["oo_cat"][:, :, 1].long())  # (b, k)

        pooled = torch.cat((H_core[:, 0, :], H_core.mean(dim=1)), dim=-1)  # (b, 2*d)
        vh = F.silu(self.val_fc1(pooled))  # (b, dp)
        value = self.val_out(vh).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(vh).squeeze(-1).float()  # (b,)
        return PolicyV2Output(logits=logits, value=value, win_logit=win_logit)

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


class FullStateCriticV2(nn.Module):
    """Asymmetric PPO Critic (4L d=384, ~8.5M params) operating on L_full = 64 public + hidden tokens."""

    def __init__(self, config: FlagshipV2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else FlagshipV2Config()
        cfg = self.config

        self.emb = SharedV2Embeddings(cfg)
        self.tokenizer = PublicCoreTokenizer(cfg, self.emb)
        self.hidden_aug = HiddenStateAugmenter(cfg, self.emb)
        self.graph_bias = GraphormerBias(cfg.n_heads, loc_offset=1)
        self.blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eps=cfg.layer_norm_eps)
                for _ in range(cfg.critic_num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.val_fc1 = nn.Linear(2 * cfg.d_model, cfg.d_pointer)
        self.val_out = nn.Linear(cfg.d_pointer, 1)
        self.win_prob_out = nn.Linear(cfg.d_pointer, 1)

        _init_transformer_weights(self, cfg.critic_num_layers)
        nn.init.orthogonal_(self.val_out.weight, gain=1.0)
        nn.init.orthogonal_(self.win_prob_out.weight, gain=0.1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        public_obs: Mapping[str, Tensor],
        full_obs: Mapping[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Return (value, full_win_logit) predicting V(s_full) and P(win | s_full)."""
        H_pub = self.tokenizer(public_obs)  # (b, 56, d)
        H = self.hidden_aug(H_pub, full_obs)  # (b, 64, d)
        if torch.is_autocast_enabled("cuda") and H.is_cuda:
            H = H.to(torch.get_autocast_dtype("cuda"))
        attn_bias = self.graph_bias.build_bias(H.shape[1], H.dtype)  # (1, h, 64, 64)
        for blk in self.blocks:
            H = blk(H, attn_mask=attn_bias)  # (b, 64, d)
        H = self.out_norm(H)  # (b, 64, d)

        pooled = torch.cat((H[:, 0, :], H.mean(dim=1)), dim=-1)  # (b, 2*d)
        vh = F.silu(self.val_fc1(pooled))  # (b, dp)
        value = self.val_out(vh).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(vh).squeeze(-1).float()  # (b,)
        return value, win_logit  # (b,), (b,)


class OmniscientOracleV2(nn.Module):
    """Omniscient Oracle (8L d=384, ~16.5M params): full-state actor, critic, and Turn-0 win oracle.

    Designed to warm-start directly from a trained ``FlagshipPublicTransformer`` (actor +
    8L backbone + pointer head) and ``FullStateCriticV2`` (hidden-deck encoders + value head).
    """

    def __init__(self, config: FlagshipV2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else FlagshipV2Config()
        cfg = self.config

        self.emb = SharedV2Embeddings(cfg)
        self.tokenizer = PublicCoreTokenizer(cfg, self.emb)
        self.hidden_aug = HiddenStateAugmenter(cfg, self.emb)
        self.graph_bias = GraphormerBias(cfg.n_heads, loc_offset=1)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, eps=cfg.layer_norm_eps) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.pointer = ActionCrossAttentionPointer(cfg, self.emb)

        self.val_fc1 = nn.Linear(2 * cfg.d_model, cfg.d_pointer)
        self.val_out = nn.Linear(cfg.d_pointer, 1)
        self.win_prob_out = nn.Linear(cfg.d_pointer, 1)
        self.turn0_win_out = nn.Linear(cfg.d_pointer, 1)

        _init_transformer_weights(self, cfg.num_layers)
        nn.init.orthogonal_(self.val_out.weight, gain=1.0)
        nn.init.orthogonal_(self.win_prob_out.weight, gain=0.1)
        nn.init.orthogonal_(self.turn0_win_out.weight, gain=0.1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_warm_start(
        self,
        flagship_state_dict: Mapping[str, Tensor],
        critic_state_dict: Mapping[str, Tensor] | None = None,
    ) -> dict[str, int]:
        """Warm-start 8L backbone, pointer, and heads from Flagship-L with zero-perturbation hidden gateways.

        Loads pretrained hidden-deck sub-encoders from ``FullStateCriticV2`` when provided, while
        zero-initializing the residual injection projections into Flagship-L's 8L latent space
        (and scaling ``hidden_norm`` down to 0.05) so step 0 preserves Flagship-L's exact policy
        and calibrated win-probability head instead of injecting mismatched 4L critic coordinates.
        """
        own = self.state_dict()
        loaded_from_flagship = 0
        loaded_from_critic = 0

        # 1. Load public embeddings, tokenizer, graph bias, 8L backbone, pointer, AND calibrated heads from Flagship-L
        for k, v in flagship_state_dict.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded_from_flagship += 1

        # 2. Optionally load pretrained hidden-deck sub-encoders (NOT critic's 4L value/projection heads!)
        if critic_state_dict is not None:
            sub_prefixes = (
                "hidden_aug.hpdeck_pos_emb.",
                "hidden_aug.hsdeck_pos_emb.",
                "hidden_aug.hpdeck_encoder.",
                "hidden_aug.hsdeck_encoder.",
            )
            for k, v in critic_state_dict.items():
                if k.startswith(sub_prefixes) and k in own and own[k].shape == v.shape:
                    own[k].copy_(v)
                    loaded_from_critic += 1

        # 3. ControlNet-style near-zero gateways so step 0 preserves Flagship-L's policy & Brier score
        with torch.no_grad():
            for proj in (
                self.hidden_aug.hidden_global_proj,
                self.hidden_aug.hidden_oo_proj,
                self.hidden_aug.hidden_relic_proj,
                self.hidden_aug.hpdeck_proj,
                self.hidden_aug.hsdeck_proj,
            ):
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
            self.hidden_aug.hidden_norm.weight.fill_(0.05)
            self.hidden_aug.hidden_norm.bias.zero_()
            self.turn0_win_out.weight.copy_(self.win_prob_out.weight)
            self.turn0_win_out.bias.copy_(self.win_prob_out.bias)

        return {"flagship_tensors": loaded_from_flagship, "critic_tensors": loaded_from_critic}

    def forward(
        self,
        public_obs: Mapping[str, Tensor],
        full_obs: Mapping[str, Tensor],
    ) -> tuple[PolicyV2Output, Tensor]:
        """Forward pass returning (PolicyV2Output, turn0_win_logit)."""
        H_pub = self.tokenizer(public_obs)  # (b, 56, d)
        H = self.hidden_aug(H_pub, full_obs)  # (b, 64, d)
        if torch.is_autocast_enabled("cuda") and H.is_cuda:
            H = H.to(torch.get_autocast_dtype("cuda"))
        attn_bias = self.graph_bias.build_bias(H.shape[1], H.dtype)  # (1, h, 64, 64)
        for blk in self.blocks:
            H = blk(H, attn_mask=attn_bias)  # (b, 64, d)
        H = self.out_norm(H)  # (b, 64, d)

        logits = self.pointer(H, public_obs, full_obs["hidden_oo_id"].long())  # (b, k)
        pooled = torch.cat((H[:, 0, :], H.mean(dim=1)), dim=-1)  # (b, 2*d)
        vh = F.silu(self.val_fc1(pooled))  # (b, dp)
        value = self.val_out(vh).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(vh).squeeze(-1).float()  # (b,)
        turn0_logit = self.turn0_win_out(vh).squeeze(-1).float()  # (b,)
        return PolicyV2Output(logits=logits, value=value, win_logit=win_logit), turn0_logit

    @torch.no_grad()
    def act(
        self,
        public_obs: Mapping[str, Tensor],
        full_obs: Mapping[str, Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        out, _ = self.forward(public_obs, full_obs)
        legal_mask = public_obs["legal_mask"]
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
        public_obs: Mapping[str, Tensor],
        full_obs: Mapping[str, Tensor],
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        out, turn0_logit = self.forward(public_obs, full_obs)
        log_probs, _, entropy = masked_categorical_stats(out.logits, public_obs["legal_mask"])
        b_idx = torch.arange(actions.shape[0], device=actions.device)
        return log_probs[b_idx, actions.long()], entropy, out.value, out.win_logit, turn0_logit
