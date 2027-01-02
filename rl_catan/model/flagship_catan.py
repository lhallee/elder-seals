"""Flagship Hierarchical Graphormer Entity Transformer & Privileged Full-State
Asymmetric Self-Play Critic for Isles of Casco (100% Base 3-4P 5e Catan).

Models:
1. `CatanFlagshipTransformer` (~13.8M params, STRICTLY PUBLIC ego-centric actor):
   - Hierarchical 82-token core board & table representation:
     * 19 Hex tokens (resource terrain, number token, robber, adjacent player production power)
     * 54 Vertex tokens (owner, building, harbor, buildability, pip yields + pooled incident Edge features!)
     * 4 Ego-rotated Player tokens (public VP, counts, played knights/devs, harbors, card-counting beliefs)
     * 4 Ordered Public History summary tokens (2L Sequence Transformer over 32 history tokens)
     * 1 Global token (Bank supplies, remaining Dev deck, turn, phase/prompt, ego's own hand/devs)
   - Plus 72 dedicated Edge token embeddings gathered directly by Road actions!
   - 7-layer Pre-Norm Entity Transformer (`d=384, 6h, d_ff=1536, SiLU`, SDPA) with
     learned Graphormer spatial attention biases on exact `HEX_DIST` (19x19),
     `VERTEX_ALL_PAIRS_DIST` (54x54), and Hex-Vertex incidence (19x54)!
   - Hybrid Sparse Action-to-Entity Cross-Attention Pointer Head (`d_pointer=256, 4h`)
     gathering target Hex, Vertex, Edge (endpoints + edge emb), and Player embeddings
     with strict `-1e9` masking (`0.0` illegal probability) + calibrated `win_logit` head!
2. `CatanFullStateCritic` (~6.8M params, STRICTLY SEPARATE privileged training critic):
   - Evaluates $V(s_{\\text{full}})$ using the 82 public tokens PLUS 9 privileged hidden
     tokens (`4` exact opponent hand/dev/VP tokens + `4` ordered remaining Dev deck
     summary tokens + `1` hidden global token = 91 tokens -> 4L Pre-Norm Transformer).
   - Cuts imperfect-information variance in 3P/4P self-play while leaking 0.0 bits into
     the public actor!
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
    HEX_DIST,
    HEX_VERTICES,
    NUM_EDGES,
    NUM_HEXES,
    NUM_VERTICES,
    VERTEX_ALL_PAIRS_DIST,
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
    HIDDEN_DEV_DECK_CAT_VOCABS,
    HIDDEN_DEV_DECK_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PLAYER_SCALAR_DIM,
    HIST_CAT_VOCABS,
    HIST_DENSE_DIM,
    HIST_MAX_LEN,
    MAX_PLAYERS,
    PLAYER_CAT_VOCABS,
    PLAYER_DENSE_DIM,
    VTX_CAT_VOCABS,
    VTX_DENSE_DIM,
)

MASKED_LOGIT_FILL: float = -1e9


def masked_categorical_stats(
    logits: Tensor, legal_mask: Tensor, actions: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample (or evaluate `actions`) from strictly masked categorical logits.

    Returns `(actions, log_probs, entropy)`. Guarantees exact 0.0 probability on
    illegal slots even when all weights are extreme.
    """
    # Force FP32 for exact softmax & entropy stability under BF16 AMP
    masked = logits.float().masked_fill(~legal_mask, MASKED_LOGIT_FILL)
    log_probs_all = F.log_softmax(masked, dim=-1)
    probs = torch.exp(log_probs_all) * legal_mask.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if actions is None:
        # Guard degenerate all-False rows cleanly (e.g. terminal placeholder)
        has_legal = legal_mask.any(dim=-1)
        safe_probs = probs.clone()
        if not bool(has_legal.all()):
            safe_probs[~has_legal, 0] = 1.0
        actions = torch.multinomial(safe_probs, num_samples=1).squeeze(-1)

    log_prob = log_probs_all.gather(1, actions.long().unsqueeze(1)).squeeze(1)
    ent_terms = torch.where(legal_mask, probs * log_probs_all, torch.zeros_like(probs))
    entropy = -ent_terms.sum(dim=-1)
    return actions, log_prob, entropy


def _build_static_incidence_buffers() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact static topology tensors for Graphormer bias and Edge-to-Vertex pooling."""
    hex_dist = np.asarray(HEX_DIST, dtype=np.int64)                 # (19, 19) in 0..4
    vtx_dist = np.asarray(VERTEX_ALL_PAIRS_DIST, dtype=np.int64)    # (54, 54) in 0..11
    hex_vtx_inc = np.zeros((NUM_HEXES, NUM_VERTICES), dtype=np.int64)
    for h in range(NUM_HEXES):
        for c in range(6):
            hex_vtx_inc[h, int(HEX_VERTICES[h, c])] = 1
    # Row-normalized Vertex <- Edge incidence matrix (54, 72)
    vtx_edge_pool = np.zeros((NUM_VERTICES, NUM_EDGES), dtype=np.float32)
    for v in range(NUM_VERTICES):
        deg = int(VERTEX_INC_E_DEG[v])
        w = 1.0 / float(max(deg, 1))
        for i in range(deg):
            vtx_edge_pool[v, int(VERTEX_INC_E[v, i])] = w
    edge_verts = np.asarray(EDGE_VERTICES, dtype=np.int64)          # (72, 2)
    return hex_dist, vtx_dist, hex_vtx_inc, vtx_edge_pool, edge_verts


@dataclass(frozen=True)
class CatanFlagshipConfig:
    """Hyperparameters for `CatanFlagshipTransformer` (~13.8M) and `CatanFullStateCritic` (~6.8M)."""

    # Embedding widths
    d_ent: int = 32
    d_attr: int = 16
    d_edge: int = 64

    # Ordered Public History & Hidden Dev Deck sub-encoders
    d_sub: int = 128
    sub_heads: int = 4
    sub_ff: int = 256
    num_hist_queries: int = 4
    num_deck_queries: int = 4

    # Core Entity Transformer (L_core = 19 + 54 + 4 + 4 + 1 = 82)
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    num_layers: int = 7
    critic_num_layers: int = 4

    # Action-to-Entity Cross-Attention Pointer Head
    d_pointer: int = 256
    pointer_heads: int = 4
    pointer_ff: int = 512
    d_gather: int = 64
    layer_norm_eps: float = 1e-5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CatanFlagshipConfig":
        valid = cls.__dataclass_fields__
        return cls(**{k: raw[k] for k in valid if k in raw})


@dataclass(frozen=True)
class CatanPolicyOutput:
    """Forward output for Isles of Casco actor-critic policies."""

    logits: Tensor      # (b, k) float32 masked with -1e9
    value: Tensor       # (b,) float32
    win_logit: Tensor   # (b,) float32


class PreNormTransformerBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + SiLU FFN block using PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float = 1e-5) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if attn_mask is not None and attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, l, d)
        x = x + self.out_proj(out)
        x = x + self.fc2(F.silu(self.fc1(self.norm2(x))))
        return x


class LearnedQueryPooler(nn.Module):
    """Cross-attention pooling from a masked sequence `(b, L, d_in)` -> `(b, Q, d_out)`."""

    def __init__(self, d_in: int, d_out: int, num_queries: int, n_heads: int = 4, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.n_heads = n_heads
        self.d_in = d_in
        self.d_head = d_in // n_heads
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_in) * (1.0 / math.sqrt(d_in)))
        self.norm_q = nn.LayerNorm(d_in, eps=eps)
        self.norm_kv = nn.LayerNorm(d_in, eps=eps)
        self.q_proj = nn.Linear(d_in, d_in)
        self.kv_proj = nn.Linear(d_in, 2 * d_in)
        self.out_proj = nn.Linear(d_in, d_out)

    def forward(self, seq: Tensor, mask: Tensor) -> Tensor:
        # seq: (b, L, d_in); mask: (b, L) bool (True=valid)
        b, l, _ = seq.shape
        has_any = mask.any(dim=1)  # (b,)
        safe_mask = mask.clone()
        if not bool(has_any.all()):
            safe_mask[~has_any, 0] = True
        q = self.q_proj(self.norm_q(self.queries.expand(b, -1, -1)))
        q = q.reshape(b, self.num_queries, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(seq)).reshape(b, l, 2, self.n_heads, self.d_head)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = safe_mask[:, None, None, :]  # (b, 1, 1, L) bool
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = pooled.transpose(1, 2).reshape(b, self.num_queries, self.d_in)
        pooled = pooled * has_any[:, None, None].to(pooled.dtype)
        return self.out_proj(pooled)


class _CatanPublicBoardEncoder(nn.Module):
    """Shared strictly-public entity encoder producing 82 core tokens + 72 edge embeddings."""

    def __init__(self, cfg: CatanFlagshipConfig) -> None:
        super().__init__()
        self.cfg = cfg
        de = cfg.d_ent
        da = cfg.d_attr

        hex_dist, vtx_dist, hex_vtx_inc, vtx_edge_pool, edge_verts = _build_static_incidence_buffers()
        self.register_buffer("hex_dist", torch.from_numpy(hex_dist), persistent=False)
        self.register_buffer("vtx_dist", torch.from_numpy(vtx_dist), persistent=False)
        self.register_buffer("hex_vtx_inc", torch.from_numpy(hex_vtx_inc), persistent=False)
        self.register_buffer("vtx_edge_pool", torch.from_numpy(vtx_edge_pool), persistent=False)
        self.register_buffer("edge_verts", torch.from_numpy(edge_verts), persistent=False)

        # Categorical embeddings
        self.hex_id_emb = nn.Embedding(HEX_CAT_VOCABS[0], de)
        self.terrain_emb = nn.Embedding(HEX_CAT_VOCABS[1], da)
        self.token_emb = nn.Embedding(HEX_CAT_VOCABS[2], da)

        self.vtx_id_emb = nn.Embedding(VTX_CAT_VOCABS[0], de)
        self.rel_owner_emb = nn.Embedding(VTX_CAT_VOCABS[1], da)
        self.bldg_emb = nn.Embedding(VTX_CAT_VOCABS[2], da)
        self.harbor_emb = nn.Embedding(VTX_CAT_VOCABS[3], da)

        self.edge_id_emb = nn.Embedding(EDGE_CAT_VOCABS[0], de)

        # 72 Edge encoder -> d_edge (pooled into incident vertices AND kept for road pointer!)
        edge_in = de + da + 2 + EDGE_DENSE_DIM
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, cfg.d_edge),
            nn.SiLU(),
            nn.LayerNorm(cfg.d_edge, eps=cfg.layer_norm_eps),
        )

        # 19 Hex projection -> d_model
        hex_in = de + da + da + 1 + HEX_DENSE_DIM
        self.hex_proj = nn.Linear(hex_in, cfg.d_model)

        # 54 Vertex projection (includes pooled incident edge features!) -> d_model
        vtx_in = de + da + da + da + 1 + VTX_DENSE_DIM + cfg.d_edge
        self.vtx_proj = nn.Linear(vtx_in, cfg.d_model)

        # 4 Player projection -> d_model
        player_in = da + 3 + PLAYER_DENSE_DIM
        self.player_proj = nn.Linear(player_in, cfg.d_model)

        # 32 Ordered Public History 2L Sequence Transformer -> 4 summary tokens (d_model)
        self.hist_kind_emb = nn.Embedding(HIST_CAT_VOCABS[0], da)
        self.hist_c2_emb = nn.Embedding(HIST_CAT_VOCABS[2], da)
        self.hist_c3_emb = nn.Embedding(HIST_CAT_VOCABS[3], da)
        self.hist_pos_emb = nn.Embedding(HIST_MAX_LEN, da)
        hist_in = da * 5 + HIST_DENSE_DIM
        self.hist_in_proj = nn.Linear(hist_in, cfg.d_sub)
        self.hist_blocks = nn.ModuleList(
            [PreNormTransformerBlock(cfg.d_sub, cfg.sub_heads, cfg.sub_ff, cfg.layer_norm_eps) for _ in range(2)]
        )
        self.hist_pool = LearnedQueryPooler(cfg.d_sub, cfg.d_model, cfg.num_hist_queries, cfg.sub_heads, cfg.layer_norm_eps)

        # 1 Global token projection -> d_model
        self.phase_emb = nn.Embedding(GLOBAL_CAT_VOCABS[2], da)
        self.prompt_emb = nn.Embedding(GLOBAL_CAT_VOCABS[3], da)
        glob_in = 2 + da + da + da + GLOBAL_DENSE_DIM
        self.glob_proj = nn.Linear(glob_in, cfg.d_model)

        # Token type embeddings (0=hex, 1=vtx, 2=player, 3=hist, 4=global)
        self.tok_type_emb = nn.Embedding(5, cfg.d_model)
        self.in_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Learned Graphormer spatial biases per attention head
        self.hex_dist_bias = nn.Embedding(5, cfg.n_heads)       # 0..4
        self.vtx_dist_bias = nn.Embedding(12, cfg.n_heads)      # 0..11
        self.hex_vtx_bias = nn.Embedding(2, cfg.n_heads)        # 0=non-adj, 1=incident

    def build_graphormer_bias(self, total_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Build `(1, n_heads, total_len, total_len)` Graphormer attention bias matrix."""
        h = self.cfg.n_heads
        bias = torch.zeros((total_len, total_len, h), device=device, dtype=dtype)
        # Hex-Hex [0:19, 0:19]
        bias[0:19, 0:19] = self.hex_dist_bias(self.hex_dist).to(dtype)
        # Vtx-Vtx [19:73, 19:73]
        bias[19:73, 19:73] = self.vtx_dist_bias(self.vtx_dist).to(dtype)
        # Hex-Vtx & Vtx-Hex incidence
        hv = self.hex_vtx_bias(self.hex_vtx_inc).to(dtype)  # (19, 54, h)
        bias[0:19, 19:73] = hv
        bias[19:73, 0:19] = hv.transpose(0, 1)
        return bias.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, h, L, L)

    def encode_public(self, obs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return `(core_tokens[b, 82, d_model], edge_embs[b, 72, d_edge])`."""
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
        device = hex_cat.device

        # 1. 72 Edge embeddings -> pool into 54 incident vertices
        edge_x = torch.cat(
            [
                self.edge_id_emb(edge_cat[..., 0]),
                self.rel_owner_emb(edge_cat[..., 1]),
                edge_cat[..., 2:4].float(),
                edge_dense,
            ],
            dim=-1,
        )
        edge_embs = self.edge_mlp(edge_x)  # (b, 72, d_edge)
        vtx_edge_ctx = torch.matmul(self.vtx_edge_pool.to(edge_embs.dtype), edge_embs)  # (b, 54, d_edge)

        # 2. 19 Hex tokens
        hex_x = torch.cat(
            [
                self.hex_id_emb(hex_cat[..., 0]),
                self.terrain_emb(hex_cat[..., 1]),
                self.token_emb(hex_cat[..., 2]),
                hex_cat[..., 3:4].float(),
                hex_dense,
            ],
            dim=-1,
        )
        hex_tok = self.hex_proj(hex_x) + self.tok_type_emb.weight[0]

        # 3. 54 Vertex tokens
        vtx_x = torch.cat(
            [
                self.vtx_id_emb(vtx_cat[..., 0]),
                self.rel_owner_emb(vtx_cat[..., 1]),
                self.bldg_emb(vtx_cat[..., 2]),
                self.harbor_emb(vtx_cat[..., 3]),
                vtx_cat[..., 4:5].float(),
                vtx_dense,
                vtx_edge_ctx,
            ],
            dim=-1,
        )
        vtx_tok = self.vtx_proj(vtx_x) + self.tok_type_emb.weight[1]

        # 4. 4 Ego-rotated Player tokens
        pl_x = torch.cat(
            [
                self.rel_owner_emb(player_cat[..., 0]),
                player_cat[..., 1:4].float(),
                player_dense,
            ],
            dim=-1,
        )
        pl_tok = self.player_proj(pl_x) + self.tok_type_emb.weight[2]

        # 5. 32 Ordered Public History -> 4 summary tokens
        pos_ids = torch.arange(HIST_MAX_LEN, device=device).unsqueeze(0).expand(b, -1)
        hist_x = torch.cat(
            [
                self.hist_kind_emb(hist_cat[..., 0]),
                self.rel_owner_emb(hist_cat[..., 1]),
                self.hist_c2_emb(hist_cat[..., 2]),
                self.hist_c3_emb(hist_cat[..., 3]),
                self.hist_pos_emb(pos_ids),
                hist_dense,
            ],
            dim=-1,
        )
        h_seq = self.hist_in_proj(hist_x)
        has_h = hist_mask.any(dim=1)
        safe_hm = hist_mask.clone()
        if not bool(has_h.all()):
            safe_hm[~has_h, 0] = True
        h_attn_mask = safe_hm[:, None, None, :]  # (b, 1, 1, 32)
        for blk in self.hist_blocks:
            h_seq = blk(h_seq, attn_mask=h_attn_mask)
        hist_tok = self.hist_pool(h_seq, hist_mask) + self.tok_type_emb.weight[3]  # (b, 4, d_model)

        # 6. 1 Global token
        g_x = torch.cat(
            [
                global_cat[:, 0:2].float(),
                self.phase_emb(global_cat[:, 2]),
                self.prompt_emb(global_cat[:, 3]),
                self.rel_owner_emb(global_cat[:, 4]),
                global_dense,
            ],
            dim=-1,
        )
        glob_tok = self.glob_proj(g_x).unsqueeze(1) + self.tok_type_emb.weight[4]  # (b, 1, d_model)

        core = torch.cat([hex_tok, vtx_tok, pl_tok, hist_tok, glob_tok], dim=1)  # (b, 82, d_model)
        return self.in_norm(core), edge_embs


class CatanFlagshipTransformer(nn.Module):
    """Strictly-public Hierarchical Graphormer Entity Transformer (~13.8M params)."""

    def __init__(self, config: CatanFlagshipConfig | None = None) -> None:
        super().__init__()
        self.config = config or CatanFlagshipConfig()
        cfg = self.config

        self.board_enc = _CatanPublicBoardEncoder(cfg)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.layer_norm_eps) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Entity gather projections for the Hybrid Action Pointer Head
        dg = cfg.d_gather
        self.hex_gather_proj = nn.Linear(cfg.d_model, dg)
        self.vtx_gather_proj = nn.Linear(cfg.d_model, dg)
        self.player_gather_proj = nn.Linear(cfg.d_model, dg)
        self.edge_gather_proj = nn.Linear(cfg.d_edge + dg, dg)

        # Action categorical embeddings
        da = cfg.d_attr
        self.act_type_emb = nn.Embedding(ACT_CAT_VOCABS[0], da * 2)
        self.act_res1_emb = nn.Embedding(ACT_CAT_VOCABS[4], da)
        self.act_res2_emb = nn.Embedding(ACT_CAT_VOCABS[5], da)
        self.act_rel_emb = nn.Embedding(ACT_CAT_VOCABS[6], da)

        act_in = da * 5 + ACT_DENSE_DIM + dg * 4
        self.act_proj = nn.Linear(act_in, cfg.d_pointer)
        self.act_norm1 = nn.LayerNorm(cfg.d_pointer, eps=cfg.layer_norm_eps)

        # 1L Action-to-Entity Cross-Attention over the 82 board tokens
        self.kv_board_proj = nn.Linear(cfg.d_model, 2 * cfg.d_pointer)
        self.q_act_proj = nn.Linear(cfg.d_pointer, cfg.d_pointer)
        self.xattn_out = nn.Linear(cfg.d_pointer, cfg.d_pointer)
        self.act_norm2 = nn.LayerNorm(cfg.d_pointer, eps=cfg.layer_norm_eps)
        self.act_ff1 = nn.Linear(cfg.d_pointer, cfg.pointer_ff)
        self.act_ff2 = nn.Linear(cfg.pointer_ff, cfg.d_pointer)
        self.act_final_norm = nn.LayerNorm(cfg.d_pointer, eps=cfg.layer_norm_eps)

        # Bilinear + residual logit scorer
        self.state_query = nn.Linear(cfg.d_model * 2, cfg.d_pointer)
        self.logit_bias = nn.Linear(cfg.d_pointer, 1)

        # Standalone value & calibrated win_prob heads
        self.val_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_pointer),
            nn.SiLU(),
            nn.Linear(cfg.d_pointer, 1),
        )
        self.win_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_pointer),
            nn.SiLU(),
            nn.Linear(cfg.d_pointer, 1),
        )

    def forward(self, obs: Mapping[str, Tensor]) -> CatanPolicyOutput:
        core, edge_embs = self.board_enc.encode_public(obs)  # (b, 82, d), (b, 72, d_edge)
        b, l, d = core.shape
        bias = self.board_enc.build_graphormer_bias(l, core.device, core.dtype)

        x = core
        for blk in self.blocks:
            x = blk(x, attn_mask=bias)
        x = self.out_norm(x)  # (b, 82, d)

        hex_out = x[:, 0:19, :]    # (b, 19, d)
        vtx_out = x[:, 19:73, :]   # (b, 54, d)
        pl_out = x[:, 73:77, :]    # (b, 4, d)
        glob_out = x[:, 81, :]     # (b, d)
        state_vec = torch.cat([glob_out, pl_out[:, 0, :]], dim=-1)  # (b, 2d)

        # Prepare padded entity gather tables
        dg = self.config.d_gather
        z_pad = torch.zeros((b, 1, dg), device=x.device, dtype=x.dtype)
        hex_tbl = torch.cat([self.hex_gather_proj(hex_out), z_pad], dim=1)  # (b, 20, dg)
        vtx_tbl = torch.cat([self.vtx_gather_proj(vtx_out), z_pad], dim=1)  # (b, 55, dg)
        pl_tbl = torch.cat([self.player_gather_proj(pl_out), z_pad], dim=1)  # (b, 5, dg)

        # Contextualized edge table combines edge_embs with average of incident contextualized vertices!
        eu = self.board_enc.edge_verts[:, 0]
        ew = self.board_enc.edge_verts[:, 1]
        vtx_g = vtx_tbl[:, :54, :]
        edge_v_mean = 0.5 * (vtx_g[:, eu, :] + vtx_g[:, ew, :])  # (b, 72, dg)
        edge_tbl = torch.cat(
            [self.edge_gather_proj(torch.cat([edge_embs.to(x.dtype), edge_v_mean], dim=-1)), z_pad],
            dim=1,
        )  # (b, 73, dg)

        act_cat = obs["act_cat"].long()     # (b, k, 7)
        act_dense = obs["act_dense"].float().to(x.dtype)
        legal_mask = obs["legal_mask"].bool()
        k = act_cat.shape[1]

        # Gather target entities per legal action
        def _gather(tbl: Tensor, idx: Tensor) -> Tensor:
            return tbl.gather(1, idx.unsqueeze(-1).expand(-1, -1, dg))

        g_hex = _gather(hex_tbl, act_cat[..., 1])
        g_vtx = _gather(vtx_tbl, act_cat[..., 2])
        g_edge = _gather(edge_tbl, act_cat[..., 3])
        g_pl = _gather(pl_tbl, act_cat[..., 6])

        a_in = torch.cat(
            [
                self.act_type_emb(act_cat[..., 0]).to(x.dtype),
                self.act_res1_emb(act_cat[..., 4]).to(x.dtype),
                self.act_res2_emb(act_cat[..., 5]).to(x.dtype),
                self.act_rel_emb(act_cat[..., 6]).to(x.dtype),
                act_dense,
                g_hex,
                g_vtx,
                g_edge,
                g_pl,
            ],
            dim=-1,
        )
        a_h = self.act_proj(a_in)  # (b, k, dp)

        # 1L Cross-Attention from K legal actions -> 82 contextualized board entities
        dp = self.config.d_pointer
        nh = self.config.pointer_heads
        dh = dp // nh
        q = self.q_act_proj(self.act_norm1(a_h)).reshape(b, k, nh, dh).transpose(1, 2)
        kv = self.kv_board_proj(x).reshape(b, l, 2, nh, dh)
        kb, vb = kv.unbind(dim=2)
        kb = kb.transpose(1, 2)
        vb = vb.transpose(1, 2)
        xa = F.scaled_dot_product_attention(q, kb, vb).transpose(1, 2).reshape(b, k, dp)
        a_h = a_h + self.xattn_out(xa)
        a_h = a_h + self.act_ff2(F.silu(self.act_ff1(self.act_norm2(a_h))))
        a_h = self.act_final_norm(a_h)

        # Pointer score: dot product with global+ego state query + residual linear bias
        sq = self.state_query(state_vec)  # (b, dp)
        raw_logits = (a_h * sq.unsqueeze(1)).sum(dim=-1) / math.sqrt(float(dp)) + self.logit_bias(a_h).squeeze(-1)
        logits = raw_logits.float().masked_fill(~legal_mask, MASKED_LOGIT_FILL)

        value = self.val_head(state_vec).squeeze(-1).float()
        win_logit = self.win_head(state_vec).squeeze(-1).float()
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


class CatanFullStateCritic(nn.Module):
    """Strictly-separate Privileged Full-State Critic $V(s_{full})$ (~6.8M params).

    Receives all 82 public tokens PLUS 9 privileged hidden-state tokens:
    - 4 exact opponent/ego hidden hand + hidden old/new Dev + exact VP tokens
    - 4 ordered remaining Dev Deck summary tokens (2L Sequence Transformer over 25 slots)
    - 1 hidden global token (exact top deck cards, remaining counts, exact VP lead)
    """

    def __init__(self, config: CatanFlagshipConfig | None = None) -> None:
        super().__init__()
        self.config = config or CatanFlagshipConfig()
        cfg = self.config
        da = cfg.d_attr

        self.board_enc = _CatanPublicBoardEncoder(cfg)

        # 4 Privileged Player Hidden-Hand/Dev Tokens
        hid_pl_in = 5 + 5 + 5 + HIDDEN_PLAYER_SCALAR_DIM  # 19
        self.hid_pl_proj = nn.Linear(hid_pl_in, cfg.d_model)

        # 25 Ordered Hidden Dev Deck -> 2L Sequence Transformer -> 4 summary tokens
        self.deck_type_emb = nn.Embedding(HIDDEN_DEV_DECK_CAT_VOCABS[0], da)
        self.deck_pos_emb = nn.Embedding(HIDDEN_DEV_DECK_MAX_LEN, da)
        self.deck_in_proj = nn.Linear(da * 2, cfg.d_sub)
        self.deck_blocks = nn.ModuleList(
            [PreNormTransformerBlock(cfg.d_sub, cfg.sub_heads, cfg.sub_ff, cfg.layer_norm_eps) for _ in range(2)]
        )
        self.deck_pool = LearnedQueryPooler(cfg.d_sub, cfg.d_model, cfg.num_deck_queries, cfg.sub_heads, cfg.layer_norm_eps)

        # 1 Hidden Global Token
        self.hid_glob_proj = nn.Linear(HIDDEN_GLOBAL_DIM, cfg.d_model)

        # Privileged token type embeddings (0=hid_player, 1=hid_deck, 2=hid_global)
        self.hid_type_emb = nn.Embedding(3, cfg.d_model)
        self.full_in_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # 4L Full-State Transformer over 91 tokens
        self.blocks = nn.ModuleList(
            [
                PreNormTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.layer_norm_eps)
                for _ in range(cfg.critic_num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.val_head = nn.Sequential(
            nn.Linear(cfg.d_model * 3, cfg.d_pointer),
            nn.SiLU(),
            nn.Linear(cfg.d_pointer, 1),
        )

    def forward(self, pub_obs: Mapping[str, Tensor], full_obs: Mapping[str, Tensor]) -> Tensor:
        core, _ = self.board_enc.encode_public(pub_obs)  # (b, 82, d)
        b = core.shape[0]

        # 4 hidden player tokens
        hp_in = torch.cat(
            [
                full_obs["hidden_opp_res"].float(),
                full_obs["hidden_opp_dev_old"].float(),
                full_obs["hidden_opp_dev_new"].float(),
                full_obs["hidden_player_scalars"].float(),
            ],
            dim=-1,
        )
        hp_tok = self.hid_pl_proj(hp_in) + self.hid_type_emb.weight[0]  # (b, 4, d)

        # 25 ordered remaining dev deck -> 4 summary tokens
        d_cat = full_obs["hidden_dev_deck_cat"].long()
        d_mask = full_obs["hidden_dev_deck_mask"].bool()
        d_x = torch.cat([self.deck_type_emb(d_cat[..., 0]), self.deck_pos_emb(d_cat[..., 1])], dim=-1)
        d_seq = self.deck_in_proj(d_x)
        has_d = d_mask.any(dim=1)
        safe_dm = d_mask.clone()
        if not bool(has_d.all()):
            safe_dm[~has_d, 0] = True
        d_attn = safe_dm[:, None, None, :]
        for blk in self.deck_blocks:
            d_seq = blk(d_seq, attn_mask=d_attn)
        hd_tok = self.deck_pool(d_seq, d_mask) + self.hid_type_emb.weight[1]  # (b, 4, d)

        # 1 hidden global token
        hg_tok = self.hid_glob_proj(full_obs["hidden_global"].float()).unsqueeze(1) + self.hid_type_emb.weight[2]

        tokens = self.full_in_norm(torch.cat([core, hp_tok, hd_tok, hg_tok], dim=1))  # (b, 91, d)
        bias = self.board_enc.build_graphormer_bias(tokens.shape[1], tokens.device, tokens.dtype)

        x = tokens
        for blk in self.blocks:
            x = blk(x, attn_mask=bias)
        x = self.out_norm(x)

        # Readout: public global (81) + ego public player (73) + hidden global (90)
        readout = torch.cat([x[:, 81, :], x[:, 73, :], x[:, 90, :]], dim=-1)
        return self.val_head(readout).squeeze(-1).float()
