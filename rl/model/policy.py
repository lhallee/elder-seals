"""Shared-weights token-embedding ResMLP policy with action-embedding pointer head.

Architecture matches the locked Elder Seals featurization schema:
- Shared learnable token embeddings for roles (7+1), locations (24+1), towns (4+1),
  Old Ones (12+1), Relics (12+1), difficulty (3), player count (3), phase/prompt (16),
  action types (28), and ego-relative player slots (4+1).
- Pre-Norm Residual MLP state encoder (LayerNorm + SiLU).
- Value head predicting PPO expected return V(s) plus a calibrated win-probability
  head predicting P(win | s) via binary cross-entropy.
- Sparse valid-action Pointer Head scoring only legal actions via scaled dot product
  with strict float32 -1e9 masking so illegal slots always receive exact probability 0.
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


MASKED_LOGIT_FILL: float = -1e9

# Canonical location index (0..23) -> town index (0..3); pad index 24 -> pad town 4.
# Order matches src/engine/catalog.ts: 6 Portland, 6 Bangor, 6 Eastport, 6 Bar Harbor.
LOC_TO_TOWN_MAP: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3,
    4,
)


@dataclass(frozen=True)
class PolicyConfig:
    """Hyperparameters and featurizer contract dimensions for ElderSealsPolicy."""

    # Categorical vocabulary sizes (last index is pad/none where applicable)
    num_roles: int = 8  # 0..6 roles, 7=pad
    num_locations: int = 25  # 0..23 locations, 24=pad/none
    num_towns: int = 5  # 0..3 towns, 4=pad/none
    num_old_ones: int = 13  # 0..11 Old Ones, 12=unrevealed/none
    num_relics: int = 13  # 0..11 Relics, 12=none
    num_difficulties: int = 3  # 0=introductory, 1=standard, 2=expert
    num_player_counts: int = 3  # 0=2P, 1=3P, 2=4P
    num_phases: int = 16  # turnPhase + 9 pending interactive prompts
    num_action_types: int = 28  # 0..26 real action types, 27=pad
    num_rel_players: int = 5  # 0..3 ego-relative player, 4=none

    # Dense feature dimensions and player relic-mask slice offsets in state_dense
    state_cat_dim: int = 18
    action_cat_dim: int = 7
    state_dense_dim: int = 344
    action_dense_dim: int = 18
    player_block_offset: int = 216
    player_block_stride: int = 22
    player_relic_mask_local_offset: int = 8
    player_relic_mask_len: int = 12

    # Shared token embedding widths
    role_emb_dim: int = 16
    loc_emb_dim: int = 24
    town_emb_dim: int = 12
    old_one_emb_dim: int = 16
    relic_emb_dim: int = 16
    meta_emb_dim: int = 8
    phase_emb_dim: int = 16
    action_type_emb_dim: int = 24
    rel_player_emb_dim: int = 8

    # Backbone and head widths (~1.39M params -> ~2.65 MB FP16, < 1 ms CPU inference)
    d_model: int = 256
    d_ff: int = 512
    num_res_blocks: int = 4
    d_pointer: int = 128
    d_value_hidden: int = 128
    layer_norm_eps: float = 1e-5

    @property
    def state_input_dim(self) -> int:
        return (
            4 * self.role_emb_dim
            + 4 * self.loc_emb_dim
            + 4 * self.town_emb_dim
            + 7 * self.old_one_emb_dim
            + 4 * self.relic_emb_dim
            + 2 * self.meta_emb_dim
            + self.phase_emb_dim
            + self.state_dense_dim
        )

    @property
    def action_input_dim(self) -> int:
        return (
            self.action_type_emb_dim
            + self.loc_emb_dim
            + self.town_emb_dim
            + self.rel_player_emb_dim
            + self.role_emb_dim
            + self.relic_emb_dim
            + self.old_one_emb_dim
            + self.loc_emb_dim
            + self.action_dense_dim
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PolicyConfig:
        valid_fields = cls.__dataclass_fields__
        filtered = {key: raw[key] for key in valid_fields if key in raw}
        return cls(**filtered)


@dataclass(frozen=True)
class PolicyOutput:
    """Outputs of a single forward pass over a batch of states and legal actions."""

    logits: Tensor  # (b, k) float32, masked to -1e9 on illegal slots
    value: Tensor  # (b,) float32 expected return
    win_logit: Tensor  # (b,) float32 calibrated win probability logit


@dataclass(frozen=True)
class ActionSuggestion:
    """Single ranked legal action suggestion for AI Coach output."""

    action_idx: int
    prob: float
    advantage_delta: float
    label: str | None = None


@dataclass(frozen=True)
class CoachSuggestionOutput:
    """Structured single-state prediction returned by suggest_actions."""

    win_prob: float
    value: float
    suggestions: list[ActionSuggestion]

    def to_dict(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for s in self.suggestions:
            entry: dict[str, Any] = {
                "action_idx": s.action_idx,
                "prob": s.prob,
                "advantage_delta": s.advantage_delta,
            }
            if s.label is not None:
                entry["label"] = s.label
            items.append(entry)
        return {
            "win_prob": self.win_prob,
            "value": self.value,
            "suggestions": items,
        }


def masked_categorical_stats(
    logits: Tensor,
    legal_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute float32 masked log-probabilities, probabilities, and entropy.

    Illegal slots (legal_mask == False) receive exact 0.0 probability and contribute
    exact 0.0 to entropy so NaNs never occur even with large negative mask fills.
    """
    # logits: (b, k); legal_mask: (b, k)
    assert logits.shape == legal_mask.shape, (
        f"logits shape {tuple(logits.shape)} != legal_mask shape {tuple(legal_mask.shape)}"
    )
    assert legal_mask.dtype == torch.bool, f"legal_mask must be bool, got {legal_mask.dtype}"
    # Avoid forcing a CUDA stream synchronization on every GPU minibatch; CPU paths & tests still check.
    if legal_mask.device.type == "cpu":
        assert bool(legal_mask.any(dim=-1).all().item()), "Every state must have at least one legal action"

    logits_f32 = logits.float()  # (b, k)
    masked_logits = logits_f32.masked_fill(~legal_mask, MASKED_LOGIT_FILL)  # (b, k)
    log_probs = F.log_softmax(masked_logits, dim=-1)  # (b, k)
    probs = torch.exp(log_probs).masked_fill(~legal_mask, 0.0)  # (b, k)

    # Renormalize strictly over legal slots to protect against tiny float32 drift.
    prob_sum = probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (b, 1)
    probs = probs / prob_sum  # (b, k)

    safe_log_probs = log_probs.masked_fill(~legal_mask, 0.0)  # (b, k)
    entropy = -(probs * safe_log_probs).sum(dim=-1)  # (b,)
    return log_probs, probs, entropy  # (b, k), (b, k), (b,)


class ResMLPBlock(nn.Module):
    """Pre-Norm residual MLP block: x + W_2(SiLU(W_1(LayerNorm(x))))."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X: Tensor) -> Tensor:
        # X: (b, d)
        H = self.norm(X)  # (b, d)
        H = F.silu(self.fc1(H))  # (b, d_ff)
        H = self.fc2(H)  # (b, d)
        out = X + H  # (b, d)
        return out  # (b, d)


def _init_orthogonal(module: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(module.weight, gain=gain)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class ElderSealsPolicy(nn.Module):
    """Shared-weights ResMLP actor-critic with legal-action pointer head."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else PolicyConfig()
        cfg = self.config

        # Shared token embedding tables (padding_idx freezes pad row at exact zeros)
        self.role_emb = nn.Embedding(cfg.num_roles, cfg.role_emb_dim, padding_idx=cfg.num_roles - 1)
        self.loc_emb = nn.Embedding(cfg.num_locations, cfg.loc_emb_dim, padding_idx=cfg.num_locations - 1)
        self.town_emb = nn.Embedding(cfg.num_towns, cfg.town_emb_dim, padding_idx=cfg.num_towns - 1)
        self.old_one_emb = nn.Embedding(cfg.num_old_ones, cfg.old_one_emb_dim, padding_idx=cfg.num_old_ones - 1)
        self.relic_emb = nn.Embedding(cfg.num_relics, cfg.relic_emb_dim, padding_idx=cfg.num_relics - 1)
        self.difficulty_emb = nn.Embedding(cfg.num_difficulties, cfg.meta_emb_dim)
        self.player_count_emb = nn.Embedding(cfg.num_player_counts, cfg.meta_emb_dim)
        self.phase_emb = nn.Embedding(cfg.num_phases, cfg.phase_emb_dim)
        self.action_type_emb = nn.Embedding(
            cfg.num_action_types,
            cfg.action_type_emb_dim,
            padding_idx=cfg.num_action_types - 1,
        )
        self.rel_player_emb = nn.Embedding(
            cfg.num_rel_players,
            cfg.rel_player_emb_dim,
            padding_idx=cfg.num_rel_players - 1,
        )

        self.register_buffer(
            "loc_to_town",
            torch.tensor(LOC_TO_TOWN_MAP, dtype=torch.long),
            persistent=False,
        )

        # State ResMLP backbone
        self.state_in_proj = nn.Linear(cfg.state_input_dim, cfg.d_model)
        self.state_in_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.res_blocks = nn.ModuleList(
            [ResMLPBlock(cfg.d_model, cfg.d_ff, eps=cfg.layer_norm_eps) for _ in range(cfg.num_res_blocks)]
        )
        self.state_out_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)

        # Value & calibrated win-probability heads
        self.value_fc1 = nn.Linear(cfg.d_model, cfg.d_value_hidden)
        self.value_out = nn.Linear(cfg.d_value_hidden, 1)
        self.win_prob_out = nn.Linear(cfg.d_value_hidden, 1)

        # Action encoder MLP + bilinear/dot-product pointer query
        self.action_fc1 = nn.Linear(cfg.action_input_dim, cfg.d_model)
        self.action_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layer_norm_eps)
        self.action_fc2 = nn.Linear(cfg.d_model, cfg.d_pointer)
        self.pointer_query = nn.Linear(cfg.d_model, cfg.d_pointer)
        self.pointer_scale: float = 1.0 / math.sqrt(cfg.d_pointer)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        cfg = self.config
        emb_layers = (
            self.role_emb,
            self.loc_emb,
            self.town_emb,
            self.old_one_emb,
            self.relic_emb,
            self.difficulty_emb,
            self.player_count_emb,
            self.phase_emb,
            self.action_type_emb,
            self.rel_player_emb,
        )
        for emb in emb_layers:
            nn.init.normal_(emb.weight, mean=0.0, std=0.1)
            if emb.padding_idx is not None:
                with torch.no_grad():
                    emb.weight[emb.padding_idx].zero_()

        sqrt2 = math.sqrt(2.0)
        res_out_gain = 1.0 / math.sqrt(2.0 * max(1, cfg.num_res_blocks))
        _init_orthogonal(self.state_in_proj, gain=sqrt2)
        for block in self.res_blocks:
            assert isinstance(block, ResMLPBlock)
            _init_orthogonal(block.fc1, gain=sqrt2)
            _init_orthogonal(block.fc2, gain=res_out_gain)

        _init_orthogonal(self.value_fc1, gain=sqrt2)
        _init_orthogonal(self.value_out, gain=1.0)
        _init_orthogonal(self.win_prob_out, gain=0.1)

        _init_orthogonal(self.action_fc1, gain=sqrt2)
        _init_orthogonal(self.action_fc2, gain=1.0)
        # Small initial policy query gain encourages near-uniform initial exploration.
        _init_orthogonal(self.pointer_query, gain=0.05)

    def parameter_count(self) -> int:
        return sum(param.numel() for param in self.parameters())

    def encode_state(self, state_cat: Tensor, state_dense: Tensor) -> Tensor:
        """Encode ego-centric categorical + dense state features into h_state."""
        # state_cat: (b, 18) int; state_dense: (b, d_state_dense) float
        cfg = self.config
        b = state_cat.shape[0]
        state_cat_l = state_cat.long()  # (b, 18)

        role_ids = state_cat_l[:, 0:4]  # (b, 4)
        loc_ids = state_cat_l[:, 4:8]  # (b, 4)
        town_ids = self.loc_to_town[loc_ids]  # (b, 4)
        old_one_ids = state_cat_l[:, 8:15]  # (b, 7)
        diff_id = state_cat_l[:, 15]  # (b,)
        pcount_id = state_cat_l[:, 16]  # (b,)
        phase_id = state_cat_l[:, 17]  # (b,)

        e_roles = self.role_emb(role_ids).reshape(b, 4 * cfg.role_emb_dim)  # (b, 4*d_role)
        e_locs = self.loc_emb(loc_ids).reshape(b, 4 * cfg.loc_emb_dim)  # (b, 4*d_loc)
        e_towns = self.town_emb(town_ids).reshape(b, 4 * cfg.town_emb_dim)  # (b, 4*d_town)
        e_old_ones = self.old_one_emb(old_one_ids).reshape(b, 7 * cfg.old_one_emb_dim)  # (b, 7*d_old)

        # Shared relic embedding pooled across each player's held relic binary mask.
        p_start = cfg.player_block_offset
        p_end = p_start + 4 * cfg.player_block_stride
        player_block = state_dense[:, p_start:p_end].reshape(b, 4, cfg.player_block_stride)  # (b, 4, 22)
        r_start = cfg.player_relic_mask_local_offset
        r_end = r_start + cfg.player_relic_mask_len
        relic_masks = player_block[:, :, r_start:r_end]  # (b, 4, 12)
        relic_table = self.relic_emb.weight[: cfg.player_relic_mask_len].to(relic_masks.dtype)  # (12, d_relic)
        e_held_relics = torch.matmul(relic_masks, relic_table).reshape(b, 4 * cfg.relic_emb_dim)  # (b, 4*d_relic)

        e_diff = self.difficulty_emb(diff_id)  # (b, d_meta)
        e_pcount = self.player_count_emb(pcount_id)  # (b, d_meta)
        e_phase = self.phase_emb(phase_id)  # (b, d_phase)

        target_dtype = state_dense.dtype
        state_in = torch.cat(
            (
                e_roles.to(target_dtype),
                e_locs.to(target_dtype),
                e_towns.to(target_dtype),
                e_old_ones.to(target_dtype),
                e_held_relics.to(target_dtype),
                e_diff.to(target_dtype),
                e_pcount.to(target_dtype),
                e_phase.to(target_dtype),
                state_dense,
            ),
            dim=-1,
        )  # (b, state_input_dim)

        H = self.state_in_norm(self.state_in_proj(state_in))  # (b, d_model)
        for block in self.res_blocks:
            H = block(H)  # (b, d_model)
        h_state = self.state_out_norm(H)  # (b, d_model)
        return h_state  # (b, d_model)

    def encode_valid_actions(
        self,
        valid_cat: Tensor,
        valid_dense: Tensor,
        target_role_ids: Tensor,
    ) -> Tensor:
        """Encode only valid legal actions (m, 7) + (m, d_act_dense) -> (m, d_pointer)."""
        # valid_cat: (m, 7) int; valid_dense: (m, d_act_dense) float; target_role_ids: (m,) long
        valid_cat_l = valid_cat.long()  # (m, 7)

        e_act_type = self.action_type_emb(valid_cat_l[:, 0])  # (m, d_act_type)
        e_loc = self.loc_emb(valid_cat_l[:, 1])  # (m, d_loc)
        e_town = self.town_emb(valid_cat_l[:, 2])  # (m, d_town)
        e_relp = self.rel_player_emb(valid_cat_l[:, 3])  # (m, d_relp)
        e_target_role = self.role_emb(target_role_ids)  # (m, d_role)
        e_relic = self.relic_emb(valid_cat_l[:, 4])  # (m, d_relic)
        e_old_one = self.old_one_emb(valid_cat_l[:, 5])  # (m, d_old)
        e_loc2 = self.loc_emb(valid_cat_l[:, 6])  # (m, d_loc)

        target_dtype = valid_dense.dtype
        action_in = torch.cat(
            (
                e_act_type.to(target_dtype),
                e_loc.to(target_dtype),
                e_town.to(target_dtype),
                e_relp.to(target_dtype),
                e_target_role.to(target_dtype),
                e_relic.to(target_dtype),
                e_old_one.to(target_dtype),
                e_loc2.to(target_dtype),
                valid_dense,
            ),
            dim=-1,
        )  # (m, action_input_dim)

        H = F.silu(self.action_norm(self.action_fc1(action_in)))  # (m, d_model)
        action_embs = self.action_fc2(H)  # (m, d_pointer)
        return action_embs  # (m, d_pointer)

    def forward(
        self,
        state_cat: Tensor,
        state_dense: Tensor,
        action_cat: Tensor,
        action_dense: Tensor,
        legal_mask: Tensor,
    ) -> PolicyOutput:
        """Forward pass returning strictly masked float32 logits, value, and win_logit."""
        # state_cat: (b, 18); state_dense: (b, d_state_dense)
        # action_cat: (b, k, 7); action_dense: (b, k, d_act_dense); legal_mask: (b, k)
        b, k = legal_mask.shape
        h_state = self.encode_state(state_cat, state_dense)  # (b, d_model)

        # Value + calibrated win-probability heads computed in float32 for numeric stability
        v_hidden = F.silu(self.value_fc1(h_state))  # (b, d_value_hidden)
        value = self.value_out(v_hidden).squeeze(-1).float()  # (b,)
        win_logit = self.win_prob_out(v_hidden).squeeze(-1).float()  # (b,)

        # Sparse valid-action pointer head: skip all padded slots!
        batch_idx, slot_idx = legal_mask.nonzero(as_tuple=True)  # (m,), (m,)
        valid_cat = action_cat[batch_idx, slot_idx]  # (m, 7)
        valid_dense = action_dense[batch_idx, slot_idx]  # (m, d_act_dense)

        # Resolve ego-relative target player index (0..3, 4=none) -> shared role_id (0..7)
        pad_role = torch.full(
            (b, 1),
            self.config.num_roles - 1,
            dtype=torch.long,
            device=state_cat.device,
        )  # (b, 1)
        role_ids_ext = torch.cat((state_cat[:, 0:4].long(), pad_role), dim=1)  # (b, 5)
        rel_player_ids = valid_cat[:, 3].long()  # (m,)
        target_role_ids = role_ids_ext[batch_idx, rel_player_ids]  # (m,)

        action_embs = self.encode_valid_actions(valid_cat, valid_dense, target_role_ids)  # (m, d_pointer)
        state_query = self.pointer_query(h_state).float()  # (b, d_pointer)
        matched_queries = state_query[batch_idx]  # (m, d_pointer)
        valid_logits = (matched_queries * action_embs.float()).sum(dim=-1) * self.pointer_scale  # (m,)

        logits = torch.full(
            (b, k),
            MASKED_LOGIT_FILL,
            dtype=torch.float32,
            device=state_cat.device,
        )  # (b, k)
        logits[batch_idx, slot_idx] = valid_logits  # (b, k)
        return PolicyOutput(logits=logits, value=value, win_logit=win_logit)

    @torch.no_grad()
    def act(
        self,
        state_cat: Tensor,
        state_dense: Tensor,
        action_cat: Tensor,
        action_dense: Tensor,
        legal_mask: Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample or greedily select legal actions along with log_prob, entropy, value, win_prob."""
        # Inputs batched with batch dimension b and max legal action count k
        out = self.forward(state_cat, state_dense, action_cat, action_dense, legal_mask)
        scaled_logits = out.logits if temperature == 1.0 else out.logits / temperature  # (b, k)
        log_probs, probs, entropy = masked_categorical_stats(scaled_logits, legal_mask)  # (b, k), (b, k), (b,)

        if deterministic:
            actions = scaled_logits.masked_fill(~legal_mask, MASKED_LOGIT_FILL).argmax(dim=-1)  # (b,)
        else:
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (b,)

        batch_arange = torch.arange(actions.shape[0], device=actions.device)  # (b,)
        chosen_log_probs = log_probs[batch_arange, actions]  # (b,)
        win_prob = torch.sigmoid(out.win_logit)  # (b,)
        return actions, chosen_log_probs, entropy, out.value, win_prob  # (b,) each

    def evaluate_actions(
        self,
        state_cat: Tensor,
        state_dense: Tensor,
        action_cat: Tensor,
        action_dense: Tensor,
        legal_mask: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Evaluate log_prob, entropy, value, and win_logit for PPO updates."""
        # actions: (b,) int64 indices of selected legal actions
        out = self.forward(state_cat, state_dense, action_cat, action_dense, legal_mask)
        log_probs, _, entropy = masked_categorical_stats(out.logits, legal_mask)  # (b, k), _, (b,)
        batch_arange = torch.arange(actions.shape[0], device=actions.device)  # (b,)
        chosen_log_probs = log_probs[batch_arange, actions.long()]  # (b,)
        return chosen_log_probs, entropy, out.value, out.win_logit  # (b,) each

    @torch.no_grad()
    def suggest_actions(
        self,
        obs: Mapping[str, np.ndarray | Tensor],
        legal_actions: Sequence[Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Deterministic top-k AI Coach recommendation for a single unbatched state.

        Parameters
        ----------
        obs:
            Mapping with keys ``state_cat``, ``state_dense``, ``action_cat``,
            ``action_dense``, and ``legal_mask`` (either unbatched or batch=1).
        legal_actions:
            Optional sequence of legal action objects or string labels aligned
            with the legal action slots.
        top_k:
            Maximum number of ranked legal action suggestions to return.

        Returns
        -------
        dict with ``win_prob`` in [0, 1], ``value``, and ``suggestions`` list of
        ``{action_idx, prob, advantage_delta[, label]}``.
        """
        device = next(self.parameters()).device

        def _as_batch(arr: np.ndarray | Tensor, expected_rank: int, dtype: torch.dtype) -> Tensor:
            tensor = torch.as_tensor(arr, dtype=dtype, device=device)
            if tensor.ndim == expected_rank - 1:
                tensor = tensor.unsqueeze(0)
            assert tensor.ndim == expected_rank, f"Expected rank {expected_rank}, got {tensor.ndim}"
            assert tensor.shape[0] == 1, f"suggest_actions expects batch=1, got {tensor.shape[0]}"
            return tensor

        state_cat = _as_batch(obs["state_cat"], 2, torch.long)  # (1, 18)
        state_dense = _as_batch(obs["state_dense"], 2, torch.float32)  # (1, d_state_dense)
        action_cat = _as_batch(obs["action_cat"], 3, torch.long)  # (1, k, 7)
        action_dense = _as_batch(obs["action_dense"], 3, torch.float32)  # (1, k, d_act_dense)
        legal_mask = _as_batch(obs["legal_mask"], 2, torch.bool)  # (1, k)

        was_training = self.training
        self.eval()
        try:
            out = self.forward(state_cat, state_dense, action_cat, action_dense, legal_mask)
            _, probs, _ = masked_categorical_stats(out.logits, legal_mask)  # (1, k)
        finally:
            if was_training:
                self.train()

        logits_1d = out.logits[0]  # (k,)
        probs_1d = probs[0]  # (k,)
        mask_1d = legal_mask[0]  # (k,)
        legal_indices = mask_1d.nonzero(as_tuple=True)[0]  # (n_legal,)
        n_legal = int(legal_indices.numel())

        # Softmax-centered logit advantage relative to policy expectation under pi(.|s).
        expected_logit = float((probs_1d[legal_indices] * logits_1d[legal_indices]).sum().item())
        k_take = min(max(1, top_k), n_legal)
        top_probs, top_pos = torch.topk(probs_1d[legal_indices], k=k_take, largest=True, sorted=True)  # (k_take,)

        suggestions: list[ActionSuggestion] = []
        for idx_tensor, prob_tensor in zip(legal_indices[top_pos], top_probs):
            action_idx = int(idx_tensor.item())
            prob = float(prob_tensor.item())
            adv_delta = float(logits_1d[action_idx].item()) - expected_logit
            label: str | None = None
            if legal_actions is not None and action_idx < len(legal_actions):
                item = legal_actions[action_idx]
                label = item if isinstance(item, str) else str(item)
            suggestions.append(
                ActionSuggestion(
                    action_idx=action_idx,
                    prob=prob,
                    advantage_delta=adv_delta,
                    label=label,
                )
            )

        win_prob = float(torch.sigmoid(out.win_logit[0]).item())
        value = float(out.value[0].item())
        return CoachSuggestionOutput(win_prob=win_prob, value=value, suggestions=suggestions).to_dict()
