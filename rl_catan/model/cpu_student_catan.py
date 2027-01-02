"""Fast CPU-Browser Student Policy (`CatanCPUStudent`, ~2.0M params, < 4.3 MB FP16, < 3.5 ms JS)
for Isles of Casco (100% Base 3-4P 5e Catan).

Strictly public ego-centric actor architecture designed for 1:1 zero-dependency
browser TypeScript inference (`src/catan/ai/cpuStudent.ts`):
- Compact entity & attribute embeddings (`d_ent=24, d_attr=12`).
- 2-Layer Hex Graph Conv (`d_hex=48`) over normalized 19x19 Hex adjacency.
- 2-Layer Vertex Graph Conv (`d_vtx=48`) over normalized 54x54 Vertex adjacency
  (incorporating pooled incident Edge embeddings!).
- 2-Layer 1D-Conv (k=3, padding=1) + 4-Query Temporal Attention Pool (`d_hist=48`)
  over the 32 Ordered Public History tokens.
- 4-block Pre-Norm Residual MLP backbone (`d_model=320, d_ff=640, SiLU`).
- Entity-Gathering Pointer Head (`d_pointer=128`) directly gathering target Hex,
  Vertex, Edge, and Player representations + action features -> exact `-1e9` masked
  logits + calibrated `win_logit` + built-in `value` head (enabling ultra-fast
  untethered self-play PPO polish!).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_catan.sim.catalog import (
    EDGE_VERTICES,
    HEX_ADJ_MATRIX,
    NUM_EDGES,
    NUM_HEXES,
    NUM_VERTICES,
    VERTEX_ADJ_MATRIX,
    VERTEX_INC_E,
    VERTEX_INC_E_DEG,
)
from rl_catan.sim.featurizer import (
    ACT_CAT_VOCABS,
    ACT_DENSE_DIM,
    EDGE_CAT_VOCABS,
    EDGE_DENSE_DIM,
    GLOBAL_CAT_VOCABS,
    GLOBAL_DENSE_DIM,
    HEX_CAT_VOCABS,
    HEX_DENSE_DIM,
    HIST_CAT_VOCABS,
    HIST_DENSE_DIM,
    HIST_MAX_LEN,
    PLAYER_CAT_VOCABS,
    PLAYER_DENSE_DIM,
    VTX_CAT_VOCABS,
    VTX_DENSE_DIM,
)
from .flagship_catan import CatanPolicyOutput, MASKED_LOGIT_FILL, masked_categorical_stats


def _normalized_adjacency(adj: np.ndarray) -> np.ndarray:
    a_hat = adj.astype(np.float32) + np.eye(adj.shape[0], dtype=np.float32)
    deg = a_hat.sum(axis=1)
    inv_sqrt = np.power(np.maximum(deg, 1e-6), -0.5).astype(np.float32)
    return (inv_sqrt[:, None] * a_hat * inv_sqrt[None, :]).astype(np.float32)


def build_student_graph_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(hex_a_norm[19,19], vtx_a_norm[54,54], vtx_edge_pool[54,72])`."""
    hex_a = _normalized_adjacency(HEX_ADJ_MATRIX)
    vtx_a = _normalized_adjacency(VERTEX_ADJ_MATRIX)
    vtx_edge = np.zeros((NUM_VERTICES, NUM_EDGES), dtype=np.float32)
    for v in range(NUM_VERTICES):
        deg = int(VERTEX_INC_E_DEG[v])
        w = 1.0 / float(max(deg, 1))
        for i in range(deg):
            vtx_edge[v, int(VERTEX_INC_E[v, i])] = w
    return hex_a, vtx_a, vtx_edge


@dataclass(frozen=True)
class CatanCPUStudentConfig:
    """Hyperparameters for `CatanCPUStudent` (~2.0M params -> ~4.1 MB FP16)."""

    d_ent: int = 24
    d_attr: int = 12
    d_hex: int = 48
    d_vtx: int = 48
    d_edge: int = 32
    d_player: int = 48
    d_hist: int = 48
    num_hist_queries: int = 4

    d_model: int = 320
    d_ff: int = 608
    num_res_blocks: int = 4
    d_action_hidden: int = 224
    d_pointer: int = 128
    d_value_hidden: int = 160
    layer_norm_eps: float = 1e-5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CatanCPUStudentConfig":
        valid = cls.__dataclass_fields__
        return cls(**{k: raw[k] for k in valid if k in raw})


class GraphConvLayer(nn.Module):
    """Residual graph convolution over fixed normalized adjacency `A_norm`."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.self_proj = nn.Linear(dim, dim)
        self.neigh_proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, h: Tensor, a_norm: Tensor) -> Tensor:
        neigh = torch.matmul(a_norm.to(h.dtype), h)
        return h + F.silu(self.norm(self.self_proj(h) + self.neigh_proj(neigh)))


class ResMLPBlock(nn.Module):
    """Pre-Norm Residual SiLU MLP block."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class CatanCPUStudent(nn.Module):
    """Fast browser-ready public Catan student (~2.0M params, < 4.3 MB FP16, < 3.5 ms JS)."""

    def __init__(self, config: CatanCPUStudentConfig | None = None) -> None:
        super().__init__()
        self.config = config or CatanCPUStudentConfig()
        cfg = self.config
        de = cfg.d_ent
        da = cfg.d_attr

        hex_a, vtx_a, vtx_edge = build_student_graph_matrices()
        self.register_buffer("hex_a_norm", torch.from_numpy(hex_a), persistent=False)
        self.register_buffer("vtx_a_norm", torch.from_numpy(vtx_a), persistent=False)
        self.register_buffer("vtx_edge_pool", torch.from_numpy(vtx_edge), persistent=False)
        self.register_buffer("edge_verts", torch.from_numpy(np.asarray(EDGE_VERTICES, dtype=np.int64)), persistent=False)

        # Compact categorical embeddings
        self.hex_id_emb = nn.Embedding(HEX_CAT_VOCABS[0], de)
        self.terrain_emb = nn.Embedding(HEX_CAT_VOCABS[1], da)
        self.token_emb = nn.Embedding(HEX_CAT_VOCABS[2], da)

        self.vtx_id_emb = nn.Embedding(VTX_CAT_VOCABS[0], de)
        self.rel_owner_emb = nn.Embedding(VTX_CAT_VOCABS[1], da)
        self.bldg_emb = nn.Embedding(VTX_CAT_VOCABS[2], da)
        self.harbor_emb = nn.Embedding(VTX_CAT_VOCABS[3], da)

        self.edge_id_emb = nn.Embedding(EDGE_CAT_VOCABS[0], da)

        # 72 Edge compact encoder
        self.edge_in = nn.Linear(da + da + 2 + EDGE_DENSE_DIM, cfg.d_edge)

        # 19 Hex 2L Graph Conv
        self.hex_in = nn.Linear(de + da + da + 1 + HEX_DENSE_DIM, cfg.d_hex)
        self.hex_gc1 = GraphConvLayer(cfg.d_hex, cfg.layer_norm_eps)
        self.hex_gc2 = GraphConvLayer(cfg.d_hex, cfg.layer_norm_eps)

        # 54 Vertex 2L Graph Conv (with pooled incident edge features!)
        self.vtx_in = nn.Linear(de + da + da + da + 1 + VTX_DENSE_DIM + cfg.d_edge, cfg.d_vtx)
        self.vtx_gc1 = GraphConvLayer(cfg.d_vtx, cfg.layer_norm_eps)
        self.vtx_gc2 = GraphConvLayer(cfg.d_vtx, cfg.layer_norm_eps)

        # 4 Player encoder
        self.player_in = nn.Linear(da + 3 + PLAYER_DENSE_DIM, cfg.d_player)

        # 32 Ordered Public History 2L 1D-Conv + 4-Query Temporal Attention Pool
        self.hist_kind_emb = nn.Embedding(HIST_CAT_VOCABS[0], da)
        self.hist_c2_emb = nn.Embedding(HIST_CAT_VOCABS[2], da)
        self.hist_c3_emb = nn.Embedding(HIST_CAT_VOCABS[3], da)
        self.hist_in = nn.Linear(da * 4 + HIST_DENSE_DIM, cfg.d_hist)
        self.hist_conv1 = nn.Conv1d(cfg.d_hist, cfg.d_hist, kernel_size=3, padding=1)
        self.hist_conv2 = nn.Conv1d(cfg.d_hist, cfg.d_hist, kernel_size=3, padding=1)
        self.hist_norm = nn.LayerNorm(cfg.d_hist, eps=cfg.layer_norm_eps)
        self.hist_queries = nn.Parameter(
            torch.randn(cfg.num_hist_queries, cfg.d_hist) * (1.0 / math.sqrt(cfg.d_hist))
        )

        # Global categorical embeddings
        self.phase_emb = nn.Embedding(GLOBAL_CAT_VOCABS[2], da)
        self.prompt_emb = nn.Embedding(GLOBAL_CAT_VOCABS[3], da)

        # Trunk input:
        # hex mean+max (2*d_hex) + vtx mean+max (2*d_vtx) + edge mean+max (2*d_edge)
        # + 4 players flattened (4*d_player) + 4 hist queries (4*d_hist)
        # + global (2 + 3*da + GLOBAL_DENSE_DIM)
        trunk_in = (
            cfg.d_hex * 2
            + cfg.d_vtx * 2
            + cfg.d_edge * 2
            + cfg.d_player * 4
            + cfg.d_hist * cfg.num_hist_queries
            + (2 + da * 3 + GLOBAL_DENSE_DIM)
        )
        self.trunk_in = nn.Linear(trunk_in, cfg.d_model)
        self.res_blocks = nn.ModuleList(
            [ResMLPBlock(cfg.d_model, cfg.d_ff, cfg.layer_norm_eps) for _ in range(cfg.num_res_blocks)]
        )
        self.trunk_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Entity-Gathering Action Pointer Head
        self.act_type_emb = nn.Embedding(ACT_CAT_VOCABS[0], de)
        self.act_res1_emb = nn.Embedding(ACT_CAT_VOCABS[4], da)
        self.act_res2_emb = nn.Embedding(ACT_CAT_VOCABS[5], da)
        self.act_rel_emb = nn.Embedding(ACT_CAT_VOCABS[6], da)

        act_in = de + da * 3 + ACT_DENSE_DIM + cfg.d_hex + cfg.d_vtx + (cfg.d_edge + cfg.d_vtx) + cfg.d_player
        self.act_fc1 = nn.Linear(act_in, cfg.d_action_hidden)
        self.state_to_act = nn.Linear(cfg.d_model, cfg.d_action_hidden, bias=False)
        self.act_fc2 = nn.Linear(cfg.d_action_hidden, cfg.d_pointer)
        self.act_norm = nn.LayerNorm(cfg.d_pointer, eps=cfg.layer_norm_eps)
        self.pointer_query = nn.Linear(cfg.d_model, cfg.d_pointer)
        self.act_bias = nn.Linear(cfg.d_pointer, 1)

        # Value & Calibrated Win-Prob Heads
        self.val_fc1 = nn.Linear(cfg.d_model, cfg.d_value_hidden)
        self.val_out = nn.Linear(cfg.d_value_hidden, 1)
        self.win_fc1 = nn.Linear(cfg.d_model, cfg.d_value_hidden)
        self.win_out = nn.Linear(cfg.d_value_hidden, 1)

    def forward(self, obs: Mapping[str, Tensor]) -> CatanPolicyOutput:
        hex_cat = obs["hex_cat"].long()
        hex_dense = obs["hex_dense"].float()
        vtx_cat = obs["vtx_cat"].long()
        vtx_dense = obs["vtx_dense"].float()
        edge_cat = obs["edge_cat"].long()
        edge_dense = obs["edge_dense"].float()
        player_cat = obs["player_cat"].long()
        player_dense = obs["player_dense"].float()
        hist_cat = obs["hist_cat"].long()
        hist_dense = obs["hist_dense"].float()
        hist_mask = obs["hist_mask"].bool()
        global_cat = obs["global_cat"].long()
        global_dense = obs["global_dense"].float()

        b = hex_cat.shape[0]
        cfg = self.config

        # 1. Edges (72, d_edge)
        e_in = torch.cat(
            [
                self.edge_id_emb(edge_cat[..., 0]),
                self.rel_owner_emb(edge_cat[..., 1]),
                edge_cat[..., 2:4].float(),
                edge_dense,
            ],
            dim=-1,
        )
        e_h = F.silu(self.edge_in(e_in))  # (b, 72, d_edge)
        v_e_ctx = torch.matmul(self.vtx_edge_pool.to(e_h.dtype), e_h)  # (b, 54, d_edge)

        # 2. Hex 2L Graph Conv (19, d_hex)
        h_in = torch.cat(
            [
                self.hex_id_emb(hex_cat[..., 0]),
                self.terrain_emb(hex_cat[..., 1]),
                self.token_emb(hex_cat[..., 2]),
                hex_cat[..., 3:4].float(),
                hex_dense,
            ],
            dim=-1,
        )
        h_g = F.silu(self.hex_in(h_in))
        h_g = self.hex_gc1(h_g, self.hex_a_norm)
        h_g = self.hex_gc2(h_g, self.hex_a_norm)

        # 3. Vertex 2L Graph Conv (54, d_vtx)
        v_in = torch.cat(
            [
                self.vtx_id_emb(vtx_cat[..., 0]),
                self.rel_owner_emb(vtx_cat[..., 1]),
                self.bldg_emb(vtx_cat[..., 2]),
                self.harbor_emb(vtx_cat[..., 3]),
                vtx_cat[..., 4:5].float(),
                vtx_dense,
                v_e_ctx,
            ],
            dim=-1,
        )
        v_g = F.silu(self.vtx_in(v_in))
        v_g = self.vtx_gc1(v_g, self.vtx_a_norm)
        v_g = self.vtx_gc2(v_g, self.vtx_a_norm)

        # 4. Players (4, d_player)
        p_in = torch.cat(
            [
                self.rel_owner_emb(player_cat[..., 0]),
                player_cat[..., 1:4].float(),
                player_dense,
            ],
            dim=-1,
        )
        p_h = F.silu(self.player_in(p_in))  # (b, 4, d_player)

        # 5. History 2L 1D-Conv + 4-Query Temporal Attention Pool
        hi_in = torch.cat(
            [
                self.hist_kind_emb(hist_cat[..., 0]),
                self.rel_owner_emb(hist_cat[..., 1]),
                self.hist_c2_emb(hist_cat[..., 2]),
                self.hist_c3_emb(hist_cat[..., 3]),
                hist_dense,
            ],
            dim=-1,
        )
        hm_f = hist_mask.unsqueeze(-1).to(hi_in.dtype)  # (b, 32, 1)
        hs = F.silu(self.hist_in(hi_in)) * hm_f  # (b, 32, d_hist)
        hs_t = hs.transpose(1, 2)  # (b, d_hist, 32)
        hs_t = hs_t + F.silu(self.hist_conv1(hs_t))
        hs_t = hs_t * hm_f.transpose(1, 2)
        hs_t = hs_t + F.silu(self.hist_conv2(hs_t))
        hs = self.hist_norm(hs_t.transpose(1, 2)) * hm_f  # (b, 32, d_hist)

        # 4-Query dot-product attention over masked history
        q_scores = torch.matmul(hs, self.hist_queries.to(hs.dtype).T) / math.sqrt(float(cfg.d_hist))  # (b, 32, Q)
        has_h = hist_mask.any(dim=1)
        safe_hm = hist_mask.clone()
        if not bool(has_h.all()):
            safe_hm[~has_h, 0] = True
        q_scores = q_scores.float().masked_fill(~safe_hm.unsqueeze(-1), MASKED_LOGIT_FILL)
        q_attn = F.softmax(q_scores, dim=1).to(hs.dtype)  # (b, 32, Q)
        hist_pooled = torch.matmul(q_attn.transpose(1, 2), hs)  # (b, Q, d_hist)
        hist_pooled = hist_pooled * has_h[:, None, None].to(hs.dtype)

        # 6. Global + Trunk ResMLP
        g_in = torch.cat(
            [
                global_cat[:, 0:2].float(),
                self.phase_emb(global_cat[:, 2]),
                self.prompt_emb(global_cat[:, 3]),
                self.rel_owner_emb(global_cat[:, 4]),
                global_dense,
            ],
            dim=-1,
        )
        trunk_vec = torch.cat(
            [
                h_g.mean(dim=1),
                h_g.max(dim=1).values,
                v_g.mean(dim=1),
                v_g.max(dim=1).values,
                e_h.mean(dim=1),
                e_h.max(dim=1).values,
                p_h.reshape(b, -1),
                hist_pooled.reshape(b, -1),
                g_in.to(h_g.dtype),
            ],
            dim=-1,
        )
        s = F.silu(self.trunk_in(trunk_vec))
        for blk in self.res_blocks:
            s = blk(s)
        s = self.trunk_norm(s)  # (b, d_model)

        # 7. Entity-Gathering Pointer Head
        z_h = torch.zeros((b, 1, cfg.d_hex), device=s.device, dtype=s.dtype)
        z_v = torch.zeros((b, 1, cfg.d_vtx), device=s.device, dtype=s.dtype)
        z_e = torch.zeros((b, 1, cfg.d_edge + cfg.d_vtx), device=s.device, dtype=s.dtype)
        z_p = torch.zeros((b, 1, cfg.d_player), device=s.device, dtype=s.dtype)

        hex_tbl = torch.cat([h_g, z_h], dim=1)  # (b, 20, d_hex)
        vtx_tbl = torch.cat([v_g, z_v], dim=1)  # (b, 55, d_vtx)
        eu = self.edge_verts[:, 0]
        ew = self.edge_verts[:, 1]
        e_full = torch.cat([e_h, 0.5 * (v_g[:, eu, :] + v_g[:, ew, :])], dim=-1)  # (b, 72, d_edge+d_vtx)
        edge_tbl = torch.cat([e_full, z_e], dim=1)  # (b, 73, d_edge+d_vtx)
        pl_tbl = torch.cat([p_h, z_p], dim=1)       # (b, 5, d_player)

        act_cat = obs["act_cat"].long()
        act_dense = obs["act_dense"].float().to(s.dtype)
        legal_mask = obs["legal_mask"].bool()

        def _gather(tbl: Tensor, idx: Tensor) -> Tensor:
            return tbl.gather(1, idx.unsqueeze(-1).expand(-1, -1, tbl.shape[-1]))

        a_in = torch.cat(
            [
                self.act_type_emb(act_cat[..., 0]).to(s.dtype),
                self.act_res1_emb(act_cat[..., 4]).to(s.dtype),
                self.act_res2_emb(act_cat[..., 5]).to(s.dtype),
                self.act_rel_emb(act_cat[..., 6]).to(s.dtype),
                act_dense,
                _gather(hex_tbl, act_cat[..., 1]),
                _gather(vtx_tbl, act_cat[..., 2]),
                _gather(edge_tbl, act_cat[..., 3]),
                _gather(pl_tbl, act_cat[..., 6]),
            ],
            dim=-1,
        )
        state_act_ctx = self.state_to_act(s).unsqueeze(1)  # (b, 1, d_action_hidden)
        a_h = self.act_norm(self.act_fc2(F.silu(self.act_fc1(a_in) + state_act_ctx)))
        pq = self.pointer_query(s)  # (b, d_pointer)
        raw_logits = (a_h * pq.unsqueeze(1)).sum(dim=-1) / math.sqrt(float(cfg.d_pointer)) + self.act_bias(a_h).squeeze(-1)
        logits = raw_logits.float().masked_fill(~legal_mask, MASKED_LOGIT_FILL)

        value = self.val_out(F.silu(self.val_fc1(s))).squeeze(-1).float()
        win_logit = self.win_out(F.silu(self.win_fc1(s))).squeeze(-1).float()
        return CatanPolicyOutput(logits=logits, value=value, win_logit=win_logit)

    def act(self, obs: Mapping[str, Tensor], deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        out = self.forward(obs)
        legal_mask = obs["legal_mask"].bool()
        if deterministic:
            actions = out.logits.argmax(dim=-1)
            actions, logp, ent = masked_categorical_stats(out.logits, legal_mask, actions)
        else:
            actions, logp, ent = masked_categorical_stats(out.logits, legal_mask)
        return actions, logp, ent, out.value, torch.sigmoid(out.win_logit)
