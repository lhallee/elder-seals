"""Compact CSR V2 rollout buffer for Asymmetric PPO, Omniscient Oracle, and Student Polish.

Stores strictly separated public V2 entity/sequence tensors and optional privileged
``full`` hidden-state tensors alongside variable-length CSR legal actions so high-branching
states never inflate memory or GPU compute. Tracks completed-episode win targets and
exact Turn-0 initial-state masks for calibrated win-probability and Turn-0 winnability heads.
"""

from __future__ import annotations

import numpy as np
import torch

from dataclasses import dataclass
from typing import Any, Mapping
from torch import Tensor


PUBLIC_FIXED_SPECS: tuple[tuple[str, tuple[int, ...], np.dtype], ...] = (
    ("loc_cat", (24, 5), np.dtype(np.int8)),
    ("loc_dense", (24, 16), np.dtype(np.float32)),
    ("inv_cat", (4, 5), np.dtype(np.int8)),
    ("inv_dense", (4, 20), np.dtype(np.float32)),
    ("oo_cat", (7, 2), np.dtype(np.int8)),
    ("oo_dense", (7, 3), np.dtype(np.float32)),
    ("relic_cat", (12, 2), np.dtype(np.int8)),
    ("relic_dense", (12, 3), np.dtype(np.float32)),
    ("folio_cat", (4, 2), np.dtype(np.int8)),
    ("folio_mask", (4,), np.dtype(np.bool_)),
    ("hand_cat", (32, 2), np.dtype(np.int8)),
    ("hand_dense", (32, 4), np.dtype(np.float32)),
    ("hand_mask", (32,), np.dtype(np.bool_)),
    ("pdisc_cat", (60, 3), np.dtype(np.int8)),
    ("pdisc_mask", (60,), np.dtype(np.bool_)),
    ("global_cat", (4,), np.dtype(np.int8)),
    ("global_dense", (44,), np.dtype(np.float32)),
)

FULL_FIXED_SPECS: tuple[tuple[str, tuple[int, ...], np.dtype], ...] = (
    ("hidden_pdeck_cat", (56, 2), np.dtype(np.int8)),
    ("hidden_pdeck_mask", (56,), np.dtype(np.bool_)),
    ("hidden_sdeck_cat", (24, 2), np.dtype(np.int8)),
    ("hidden_sdeck_mask", (24,), np.dtype(np.bool_)),
    ("hidden_oo_id", (7,), np.dtype(np.int8)),
    ("hidden_relic_meta", (12, 3), np.dtype(np.float32)),
    ("hidden_global", (16,), np.dtype(np.float32)),
)

PUBLIC_OBS_KEYS: tuple[str, ...] = tuple(k for k, _, _ in PUBLIC_FIXED_SPECS) + (
    "act_cat",
    "act_dense",
    "legal_mask",
)
FULL_OBS_KEYS: tuple[str, ...] = tuple(k for k, _, _ in FULL_FIXED_SPECS)


def split_obs_v2_to_tensors(
    obs: Mapping[str, Any],
    device: torch.device,
    include_full: bool = False,
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
    """Convert a V2 numpy observation dict into strictly separated public/full device tensor dicts."""
    public_tensors: dict[str, Tensor] = {}
    for key in PUBLIC_OBS_KEYS:
        arr = obs[key]
        if isinstance(arr, Tensor):
            public_tensors[key] = arr.to(device, non_blocking=True)
        else:
            public_tensors[key] = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=True)

    full_tensors: dict[str, Tensor] | None = None
    if include_full:
        src_full = obs["full"] if "full" in obs else obs
        full_tensors = {}
        for key in FULL_OBS_KEYS:
            arr = src_full[key]
            if isinstance(arr, Tensor):
                full_tensors[key] = arr.to(device, non_blocking=True)
            else:
                full_tensors[key] = torch.from_numpy(np.ascontiguousarray(arr)).to(device, non_blocking=True)

    return public_tensors, full_tensors


@dataclass(frozen=True)
class MinibatchV2:
    """Single GPU minibatch gathered from a finalized RolloutBufferV2."""

    public_obs: dict[str, Tensor]
    full_obs: dict[str, Tensor] | None
    actions: Tensor  # (mb,) int64
    old_log_probs: Tensor  # (mb,) float32
    old_values: Tensor  # (mb,) float32
    advantages: Tensor  # (mb,) float32
    returns: Tensor  # (mb,) float32
    win_targets: Tensor  # (mb,) float32 in {0.0, 1.0}
    win_mask: Tensor  # (mb,) bool
    turn0_mask: Tensor  # (mb,) bool


class RolloutBufferV2:
    """On-policy vectorized V2 rollout buffer supporting Asymmetric Critic & Omniscient Oracle PPO."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        include_full: bool = True,
        action_cat_dim: int = 8,
        action_dense_dim: int = 20,
    ) -> None:
        self.rollout_steps = rollout_steps  # t_len
        self.num_envs = num_envs  # b
        self.include_full = include_full
        self.action_cat_dim = action_cat_dim
        self.action_dense_dim = action_dense_dim

        # Fixed-shape per-step public observation storage on CPU
        self.public_arrays: dict[str, np.ndarray] = {
            name: np.zeros((rollout_steps, num_envs, *shape), dtype=dtype)
            for name, shape, dtype in PUBLIC_FIXED_SPECS
        }
        self.full_arrays: dict[str, np.ndarray] | None = (
            {
                name: np.zeros((rollout_steps, num_envs, *shape), dtype=dtype)
                for name, shape, dtype in FULL_FIXED_SPECS
            }
            if include_full
            else None
        )

        # Scalar per-step transition arrays
        self.actions = np.zeros((rollout_steps, num_envs), dtype=np.int64)  # (t_len, b)
        self.log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.values = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.terminal_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.shaping_deltas = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.tactical_shaping = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.free_trade_flags = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.dones = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)
        self.is_turn0 = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)

        # Persistent Turn-0 tracking across rollouts (reset only on env.reset())
        self._next_is_turn0 = np.ones((num_envs,), dtype=np.bool_)  # (b,)

        # Episode tracking for completed-episode win/loss BCE targets
        self.episode_ids = np.zeros((rollout_steps, num_envs), dtype=np.int64)  # (t_len, b)
        self._active_episode_ids = np.arange(num_envs, dtype=np.int64)  # (b,)
        self._next_episode_id: int = num_envs
        self._completed_outcomes: dict[int, float] = {}

        # CSR valid-action accumulators
        self._valid_cat_chunks: list[np.ndarray] = []
        self._valid_dense_chunks: list[np.ndarray] = []
        self._counts = np.zeros((rollout_steps, num_envs), dtype=np.int32)  # (t_len, b)

        # Finalized GAE / supervised target arrays
        self.advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.returns = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.win_targets = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.win_mask = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)
        self.turn0_mask = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)

        self._step_idx: int = 0

    def notify_env_reset(self) -> None:
        """Mark all environments as standing at Turn-0 step 0 after env.reset()."""
        self._next_is_turn0.fill(True)

    def reset(self) -> None:
        """Reset rollout write pointer and CSR action buffers for the next rollout."""
        self._step_idx = 0
        self._valid_cat_chunks.clear()
        self._valid_dense_chunks.clear()
        self._completed_outcomes.clear()
        self._active_episode_ids = np.arange(self.num_envs, dtype=np.int64)  # (b,)
        self._next_episode_id = self.num_envs

    def add(
        self,
        obs: Mapping[str, Any],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        terminal_rewards: np.ndarray,
        shaping_deltas: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Store one vectorized V2 transition step."""
        t = self._step_idx
        assert t < self.rollout_steps, f"RolloutBufferV2 overflow at step {t}"

        legal_mask = np.asarray(obs["legal_mask"], dtype=np.bool_)  # (b, k_t)
        act_cat = np.asarray(obs["act_cat"], dtype=np.int32)  # (b, k_t, 8)
        act_dense = np.asarray(obs["act_dense"], dtype=np.float32)  # (b, k_t, 20)
        actions_i64 = np.asarray(actions, dtype=np.int64)  # (b,)

        b_arange = np.arange(self.num_envs)  # (b,)
        assert bool(legal_mask[b_arange, actions_i64].all()), "Selected an illegal action index"
        compact_ranks = np.cumsum(legal_mask, axis=1, dtype=np.int64) - 1  # (b, k_t)
        compact_actions = compact_ranks[b_arange, actions_i64]  # (b,)

        # Store fixed-shape public tensors
        for key, buf in self.public_arrays.items():
            buf[t] = obs[key]

        # Store privileged full-state tensors when enabled
        if self.full_arrays is not None:
            full_src = obs["full"] if "full" in obs else obs
            for key, buf in self.full_arrays.items():
                buf[t] = full_src[key]

        self.actions[t] = compact_actions  # (b,)
        self.log_probs[t] = log_probs  # (b,)
        self.values[t] = values  # (b,)
        self.terminal_rewards[t] = terminal_rewards  # (b,)
        self.shaping_deltas[t] = shaping_deltas  # (b,)

        # Annealed tactical shaping matching locked V2 featurizer_v2 column indices:
        # global_dense[:, 2] = cultist_supply / 26.0
        # inv_dense[:, 0, 2] = active player actions_rem / 5.0
        # act_dense[:, :, 3/4/5/11/13/19] = cult_rem/4, shog_rem, is_seal, conc_delta/5, is_noop, is_free_rel_trade
        chosen_act_type = act_cat[b_arange, actions_i64, 0]  # (b,)
        chosen_cultists_rem = act_dense[b_arange, actions_i64, 3] * 4.0  # (b,)
        chosen_shog_rem = act_dense[b_arange, actions_i64, 4]  # (b,)
        chosen_gate_seal = act_dense[b_arange, actions_i64, 5]  # (b,)
        chosen_clue_conc = act_dense[b_arange, actions_i64, 11]  # (b,)
        chosen_is_pass = act_dense[b_arange, actions_i64, 13]  # (b,)
        chosen_is_free_rel_trade = act_dense[b_arange, actions_i64, 19]  # (b,)

        cultist_supply_frac = np.asarray(obs["global_dense"], dtype=np.float32)[:, 2]  # (b,)
        urgency = np.where(cultist_supply_frac < (12.0 / 26.0), 2.0, 1.0).astype(np.float32)  # (b,)
        actions_rem_norm = np.asarray(obs["inv_dense"], dtype=np.float32)[:, 0, 2]  # (b,)
        wasted_pass = ((chosen_act_type == 16) & (actions_rem_norm > 0.01)).astype(np.float32) * actions_rem_norm

        self.tactical_shaping[t] = (
            0.025 * urgency * chosen_cultists_rem
            + 0.12 * chosen_shog_rem
            + 0.60 * chosen_gate_seal
            + 0.22 * chosen_clue_conc
            - 0.03 * wasted_pass
            - 0.005 * (chosen_is_pass * (chosen_act_type != 16).astype(np.float32))
        ).astype(np.float32)  # (b,)

        self.free_trade_flags[t] = (chosen_is_free_rel_trade > 0.5).astype(np.float32)  # (b,)
        dones_bool = np.asarray(dones, dtype=np.bool_)  # (b,)
        self.dones[t] = dones_bool  # (b,)

        # Exact Turn-0 flag for initial board state before advancing
        self.is_turn0[t] = self._next_is_turn0  # (b,)
        self._next_is_turn0 = dones_bool.copy()

        # Episode membership tracking
        self.episode_ids[t] = self._active_episode_ids  # (b,)
        if bool(dones_bool.any()):
            done_envs = np.flatnonzero(dones_bool)
            for env_idx in done_envs:
                ep_id = int(self._active_episode_ids[env_idx])
                self._completed_outcomes[ep_id] = 1.0 if float(terminal_rewards[env_idx]) > 0.0 else 0.0
                self._active_episode_ids[env_idx] = self._next_episode_id
                self._next_episode_id += 1

        counts_t = legal_mask.sum(axis=1, dtype=np.int32)  # (b,)
        self._counts[t] = counts_t  # (b,)
        self._valid_cat_chunks.append(act_cat[legal_mask].astype(np.int8, copy=False))  # (m_t, 8)
        self._valid_dense_chunks.append(act_dense[legal_mask].astype(np.float32, copy=False))  # (m_t, 20)
        self._step_idx = t + 1

    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,
        gamma: float,
        gae_lambda: float,
        shaping_weight: float,
        step_penalty: float = 0.0,
        free_trade_penalty: float = 0.02,
    ) -> None:
        """Compute GAE(lambda) returns, advantages, episode win targets, and Turn-0 masks."""
        assert self._step_idx == self.rollout_steps, (
            f"RolloutBufferV2 incomplete: {self._step_idx}/{self.rollout_steps}"
        )
        # Non-negative terminal reward R in {+1.0 win, 0.0 loss}; no terminal -Phi(s) loss cliff
        win_rewards = (self.terminal_rewards > 0.0).astype(np.float32)  # (t_len, b)
        effective_shaping = np.where(self.dones, 0.0, self.shaping_deltas).astype(np.float32)  # (t_len, b)
        loop_tax = (
            shaping_weight * step_penalty
            + max(shaping_weight, 0.05) * free_trade_penalty * self.free_trade_flags
        ).astype(np.float32)  # (t_len, b)
        shaped_bonus = shaping_weight * (effective_shaping + self.tactical_shaping)  # (t_len, b)
        rewards = win_rewards + shaped_bonus - loop_tax  # (t_len, b)

        last_gae = np.zeros((self.num_envs,), dtype=np.float32)  # (b,)
        for t in range(self.rollout_steps - 1, -1, -1):
            next_nonterminal = (~self.dones[t]).astype(np.float32)  # (b,)
            next_val = last_values if t == self.rollout_steps - 1 else self.values[t + 1]  # (b,)
            delta = rewards[t] + gamma * next_val * next_nonterminal - self.values[t]  # (b,)
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae  # (b,)
            self.advantages[t] = last_gae  # (b,)

        self.returns = self.advantages + self.values  # (t_len, b)

        self.win_targets.fill(0.0)
        self.win_mask.fill(False)
        if self._completed_outcomes:
            flat_ep_ids = self.episode_ids.reshape(-1)  # (n,)
            flat_targets = self.win_targets.reshape(-1)  # (n,)
            flat_mask = self.win_mask.reshape(-1)  # (n,)
            for ep_id, outcome in self._completed_outcomes.items():
                ep_positions = flat_ep_ids == ep_id  # (n,)
                flat_targets[ep_positions] = outcome
                flat_mask[ep_positions] = True

        self.turn0_mask = self.win_mask & self.is_turn0  # (t_len, b)

    def to_device_tensors(self, device: torch.device) -> dict[str, Any]:
        """Flatten rollout storage and transfer contiguous tensors to target device."""
        n = self.rollout_steps * self.num_envs
        counts_flat = self._counts.reshape(n)  # (n,)
        offsets_flat = np.zeros((n,), dtype=np.int64)  # (n,)
        if n > 1:
            np.cumsum(counts_flat[:-1], dtype=np.int64, out=offsets_flat[1:])

        flat_act_cat = np.concatenate(self._valid_cat_chunks, axis=0)  # (m_total, 8) int8
        flat_act_dense = np.concatenate(self._valid_dense_chunks, axis=0)  # (m_total, 20) float32

        pub_dev: dict[str, Tensor] = {}
        for name, shape, _ in PUBLIC_FIXED_SPECS:
            pub_dev[name] = torch.from_numpy(self.public_arrays[name].reshape(n, *shape)).to(
                device, non_blocking=True
            )

        full_dev: dict[str, Tensor] | None = None
        if self.full_arrays is not None:
            full_dev = {}
            for name, shape, _ in FULL_FIXED_SPECS:
                full_dev[name] = torch.from_numpy(self.full_arrays[name].reshape(n, *shape)).to(
                    device, non_blocking=True
                )

        return {
            "public": pub_dev,
            "full": full_dev,
            "actions": torch.from_numpy(self.actions.reshape(n)).to(device, non_blocking=True),
            "old_log_probs": torch.from_numpy(self.log_probs.reshape(n)).to(device, non_blocking=True),
            "old_values": torch.from_numpy(self.values.reshape(n)).to(device, non_blocking=True),
            "advantages": torch.from_numpy(self.advantages.reshape(n)).to(device, non_blocking=True),
            "returns": torch.from_numpy(self.returns.reshape(n)).to(device, non_blocking=True),
            "win_targets": torch.from_numpy(self.win_targets.reshape(n)).to(device, non_blocking=True),
            "win_mask": torch.from_numpy(self.win_mask.reshape(n)).to(device, non_blocking=True),
            "turn0_mask": torch.from_numpy(self.turn0_mask.reshape(n)).to(device, non_blocking=True),
            "counts": torch.from_numpy(counts_flat).to(device, non_blocking=True),
            "offsets": torch.from_numpy(offsets_flat).to(device, non_blocking=True),
            "flat_act_cat": torch.from_numpy(flat_act_cat).to(device, non_blocking=True),
            "flat_act_dense": torch.from_numpy(flat_act_dense).to(device, non_blocking=True),
        }

    @staticmethod
    def gather_minibatch(device_data: Mapping[str, Any], mb_indices: Tensor) -> MinibatchV2:
        """Vectorized GPU gather of one minibatch padded only to max K in this minibatch."""
        device = mb_indices.device
        mb_counts = device_data["counts"][mb_indices].long()  # (mb,)
        mb_offsets = device_data["offsets"][mb_indices].long()  # (mb,)
        k_mb = int(mb_counts.max().item())

        col = torch.arange(k_mb, device=device, dtype=torch.long).unsqueeze(0)  # (1, k_mb)
        legal_mask = col < mb_counts.unsqueeze(1)  # (mb, k_mb) bool
        clamped_col = torch.minimum(col, (mb_counts - 1).clamp_min(0).unsqueeze(1))  # (mb, k_mb)
        gather_idx = mb_offsets.unsqueeze(1) + clamped_col  # (mb, k_mb)

        pub_src: Mapping[str, Tensor] = device_data["public"]
        public_obs: dict[str, Tensor] = {k: v[mb_indices] for k, v in pub_src.items()}
        public_obs["act_cat"] = device_data["flat_act_cat"][gather_idx]  # (mb, k_mb, 8) int8
        public_obs["act_dense"] = device_data["flat_act_dense"][gather_idx]  # (mb, k_mb, 20) float32
        public_obs["legal_mask"] = legal_mask  # (mb, k_mb) bool

        full_src: Mapping[str, Tensor] | None = device_data["full"]
        full_obs: dict[str, Tensor] | None = (
            {k: v[mb_indices] for k, v in full_src.items()} if full_src is not None else None
        )

        return MinibatchV2(
            public_obs=public_obs,
            full_obs=full_obs,
            actions=device_data["actions"][mb_indices],
            old_log_probs=device_data["old_log_probs"][mb_indices],
            old_values=device_data["old_values"][mb_indices],
            advantages=device_data["advantages"][mb_indices],
            returns=device_data["returns"][mb_indices],
            win_targets=device_data["win_targets"][mb_indices],
            win_mask=device_data["win_mask"][mb_indices],
            turn0_mask=device_data["turn0_mask"][mb_indices],
        )
