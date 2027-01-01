"""Compact CSR rollout buffer with GAE(lambda) and episode-outcome tracking.

Stores variable-length legal action lists in flattened CSR format so occasional
high-branching states (e.g., Tsathoggua or Chauffeur bus options) never inflate
memory or GPU compute for the rest of the rollout.
"""

from __future__ import annotations

import numpy as np
import torch

from dataclasses import dataclass
from typing import Mapping
from torch import Tensor


@dataclass(frozen=True)
class Minibatch:
    """Single GPU minibatch gathered from a finalized RolloutBuffer."""

    state_cat: Tensor  # (mb, 18) int64/int32
    state_dense: Tensor  # (mb, d_state_dense) float32
    action_cat: Tensor  # (mb, k_mb, 7) int32
    action_dense: Tensor  # (mb, k_mb, d_act_dense) float32
    legal_mask: Tensor  # (mb, k_mb) bool
    actions: Tensor  # (mb,) int64
    old_log_probs: Tensor  # (mb,) float32
    old_values: Tensor  # (mb,) float32
    advantages: Tensor  # (mb,) float32
    returns: Tensor  # (mb,) float32
    win_targets: Tensor  # (mb,) float32 in {0.0, 1.0}
    win_mask: Tensor  # (mb,) bool (True for transitions from finished episodes)


class RolloutBuffer:
    """On-policy vectorized rollout storage for variable-K masked action PPO."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        state_cat_dim: int = 18,
        state_dense_dim: int = 344,
        action_cat_dim: int = 7,
        action_dense_dim: int = 18,
    ) -> None:
        self.rollout_steps = rollout_steps  # t_len
        self.num_envs = num_envs  # b
        self.state_cat_dim = state_cat_dim
        self.state_dense_dim = state_dense_dim
        self.action_cat_dim = action_cat_dim
        self.action_dense_dim = action_dense_dim

        # Fixed-shape per-step rollout arrays on CPU
        self.state_cat = np.zeros((rollout_steps, num_envs, state_cat_dim), dtype=np.int32)  # (t_len, b, 18)
        self.state_dense = np.zeros((rollout_steps, num_envs, state_dense_dim), dtype=np.float32)  # (t_len, b, d_s)
        self.actions = np.zeros((rollout_steps, num_envs), dtype=np.int64)  # (t_len, b)
        self.log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.values = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.terminal_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.shaping_deltas = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.tactical_shaping = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.free_trade_flags = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.dones = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)

        # Episode tracking for exact win-probability BCE targets without leakage
        self.episode_ids = np.zeros((rollout_steps, num_envs), dtype=np.int64)  # (t_len, b)
        self._active_episode_ids = np.arange(num_envs, dtype=np.int64)  # (b,)
        self._next_episode_id: int = num_envs
        self._completed_outcomes: dict[int, float] = {}

        # CSR valid-action accumulators
        self._valid_cat_chunks: list[np.ndarray] = []
        self._valid_dense_chunks: list[np.ndarray] = []
        self._counts = np.zeros((rollout_steps, num_envs), dtype=np.int32)  # (t_len, b)

        # Computed advantages/returns (filled by compute_returns_and_advantages)
        self.advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.returns = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.win_targets = np.zeros((rollout_steps, num_envs), dtype=np.float32)  # (t_len, b)
        self.win_mask = np.zeros((rollout_steps, num_envs), dtype=np.bool_)  # (t_len, b)

        self._step_idx: int = 0

    def reset(self) -> None:
        """Reset rollout write pointer and per-rollout CSR buffers."""
        self._step_idx = 0
        self._valid_cat_chunks.clear()
        self._valid_dense_chunks.clear()
        self._completed_outcomes.clear()
        # Start fresh episode IDs per rollout; only episodes finishing inside this rollout
        # receive supervised win-probability targets.
        self._active_episode_ids = np.arange(self.num_envs, dtype=np.int64)  # (b,)
        self._next_episode_id = self.num_envs

    def add(
        self,
        obs: Mapping[str, np.ndarray],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        terminal_rewards: np.ndarray,
        shaping_deltas: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Store one vectorized step of observations, actions, and rewards."""
        t = self._step_idx
        assert t < self.rollout_steps, f"RolloutBuffer overflow at step {t}"

        legal_mask = np.asarray(obs["legal_mask"], dtype=np.bool_)  # (b, k_t)
        action_cat = np.asarray(obs["action_cat"], dtype=np.int32)  # (b, k_t, 7)
        action_dense = np.asarray(obs["action_dense"], dtype=np.float32)  # (b, k_t, d_a)
        actions_i64 = np.asarray(actions, dtype=np.int64)  # (b,)

        # Compact chosen action index relative to legal slots so non-contiguous masks also work.
        b_arange = np.arange(self.num_envs)  # (b,)
        assert bool(legal_mask[b_arange, actions_i64].all()), "Selected an illegal action index"
        compact_ranks = np.cumsum(legal_mask, axis=1, dtype=np.int64) - 1  # (b, k_t)
        compact_actions = compact_ranks[b_arange, actions_i64]  # (b,)

        self.state_cat[t] = obs["state_cat"]  # (b, 18)
        self.state_dense[t] = obs["state_dense"]  # (b, d_s)
        self.actions[t] = compact_actions  # (b,)
        self.log_probs[t] = log_probs  # (b,)
        self.values[t] = values  # (b,)
        self.terminal_rewards[t] = terminal_rewards  # (b,)
        self.shaping_deltas[t] = shaping_deltas  # (b,)

        # Annealed tactical shaping (multiplied by shaping_weight -> 0.0 in final pure-win-rate epochs):
        # Directly credits the core Elder Seals survival & win loop (cultist/shoggoth control,
        # gate sealing, and clue concentration) without rewarding stalling or unused-action passes.
        chosen_act_type = action_cat[b_arange, actions_i64, 0]  # (b,)
        chosen_cultists_rem = action_dense[b_arange, actions_i64, 3] * 4.0  # (b,) in [0, 4]
        chosen_shog_rem = action_dense[b_arange, actions_i64, 4]  # (b,) in {0, 1}
        chosen_gate_seal = action_dense[b_arange, actions_i64, 5]  # (b,) in {0, 1}
        chosen_clue_conc = action_dense[b_arange, actions_i64, 11]  # (b,) delta / 5.0
        chosen_is_free = action_dense[b_arange, actions_i64, 12]  # (b,)
        chosen_is_pass = action_dense[b_arange, actions_i64, 13]  # (b,)

        # Cultist supply urgency: double cultist removal credit when supply is dangerously low (< 12/26).
        cultist_supply_frac = obs["state_dense"][:, 306]  # (b,)
        urgency = np.where(cultist_supply_frac < (12.0 / 26.0), 2.0, 1.0).astype(np.float32)  # (b,)
        # Penalize passing end_actions (action_type == 16) while actions still remain (player 0 col 2).
        actions_rem_norm = obs["state_dense"][:, 216 + 2]  # (b,) actionsRemaining / 5.0
        wasted_pass = ((chosen_act_type == 16) & (actions_rem_norm > 0.01)).astype(np.float32) * actions_rem_norm

        self.tactical_shaping[t] = (
            0.025 * urgency * chosen_cultists_rem
            + 0.12 * chosen_shog_rem
            + 0.60 * chosen_gate_seal
            + 0.22 * chosen_clue_conc
            - 0.03 * wasted_pass
            - 0.005 * (chosen_is_pass * (chosen_act_type != 16).astype(np.float32))
        ).astype(np.float32)  # (b,)

        # Flag 0-cost free relic trades (action_type 8=give_relic, 9=take_relic with is_free_action=1)
        # so an annealed tie-breaker prevents infinite Illusionist free-trade ping-pong loops.
        is_free_relic_trade = ((chosen_act_type == 8) | (chosen_act_type == 9)) & (chosen_is_free > 0.5)
        self.free_trade_flags[t] = is_free_relic_trade.astype(np.float32)  # (b,)
        dones_bool = np.asarray(dones, dtype=np.bool_)  # (b,)
        self.dones[t] = dones_bool  # (b,)

        # Record episode membership before advancing episode IDs on done envs.
        self.episode_ids[t] = self._active_episode_ids  # (b,)
        if bool(dones_bool.any()):
            done_envs = np.flatnonzero(dones_bool)  # (n_done,)
            for env_idx in done_envs:
                ep_id = int(self._active_episode_ids[env_idx])
                self._completed_outcomes[ep_id] = 1.0 if float(terminal_rewards[env_idx]) > 0.0 else 0.0
                self._active_episode_ids[env_idx] = self._next_episode_id
                self._next_episode_id += 1

        counts_t = legal_mask.sum(axis=1, dtype=np.int32)  # (b,)
        self._counts[t] = counts_t  # (b,)
        self._valid_cat_chunks.append(action_cat[legal_mask].astype(np.int8, copy=False))  # (m_t, 7)
        self._valid_dense_chunks.append(action_dense[legal_mask].astype(np.float32, copy=False))  # (m_t, d_a)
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
        """Compute GAE(lambda) returns, advantages, and episode win-probability targets.

        Uses non-negative terminal reward R in {+1.0 win, 0.0 loss} so stalling or
        looping forever (return 0.0) can never beat playing to win (+1.0). During
        annealed shaping (shaping_weight > 0), combines potential progress with
        tactical cultist/gate credit; once shaping_weight anneals to 0.0, final
        epochs optimize pure undiscounted P(win).
        """
        assert self._step_idx == self.rollout_steps, (
            f"Rollout incomplete: {self._step_idx}/{self.rollout_steps}"
        )
        # last_values: (b,) float32 bootstrap values for state after final step
        win_rewards = (self.terminal_rewards > 0.0).astype(np.float32)  # (t_len, b) in {0.0, 1.0}
        effective_shaping = np.where(self.dones, 0.0, self.shaping_deltas).astype(np.float32)  # (t_len, b)
        # Keep only a tiny permanent tie-breaker on 0-cost free relic ping-pong (0.001 when shaping=0).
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

        # Populate exact supervised win/loss labels for transitions belonging to completed episodes.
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

    def to_device_tensors(self, device: torch.device) -> dict[str, Tensor]:
        """Flatten rollout storage and transfer contiguous CSR tensors to target device."""
        n = self.rollout_steps * self.num_envs
        counts_flat = self._counts.reshape(n)  # (n,)
        offsets_flat = np.zeros((n,), dtype=np.int64)  # (n,)
        if n > 1:
            np.cumsum(counts_flat[:-1], dtype=np.int64, out=offsets_flat[1:])

        flat_action_cat = np.concatenate(self._valid_cat_chunks, axis=0)  # (m_total, 7) int8
        flat_action_dense = np.concatenate(self._valid_dense_chunks, axis=0)  # (m_total, d_a) float32

        return {
            "state_cat": torch.from_numpy(self.state_cat.reshape(n, self.state_cat_dim)).to(device, non_blocking=True),
            "state_dense": torch.from_numpy(self.state_dense.reshape(n, self.state_dense_dim)).to(device, non_blocking=True),
            "actions": torch.from_numpy(self.actions.reshape(n)).to(device, non_blocking=True),
            "old_log_probs": torch.from_numpy(self.log_probs.reshape(n)).to(device, non_blocking=True),
            "old_values": torch.from_numpy(self.values.reshape(n)).to(device, non_blocking=True),
            "advantages": torch.from_numpy(self.advantages.reshape(n)).to(device, non_blocking=True),
            "returns": torch.from_numpy(self.returns.reshape(n)).to(device, non_blocking=True),
            "win_targets": torch.from_numpy(self.win_targets.reshape(n)).to(device, non_blocking=True),
            "win_mask": torch.from_numpy(self.win_mask.reshape(n)).to(device, non_blocking=True),
            "counts": torch.from_numpy(counts_flat).to(device, non_blocking=True),
            "offsets": torch.from_numpy(offsets_flat).to(device, non_blocking=True),
            "flat_action_cat": torch.from_numpy(flat_action_cat).to(device, non_blocking=True),
            "flat_action_dense": torch.from_numpy(flat_action_dense).to(device, non_blocking=True),
        }

    @staticmethod
    def gather_minibatch(device_data: Mapping[str, Tensor], mb_indices: Tensor) -> Minibatch:
        """Vectorized GPU gather of one minibatch with padding only up to max K in this minibatch."""
        # mb_indices: (mb,) int64 on device
        device = mb_indices.device
        mb_counts = device_data["counts"][mb_indices].long()  # (mb,)
        mb_offsets = device_data["offsets"][mb_indices].long()  # (mb,)
        k_mb = int(mb_counts.max().item())

        col = torch.arange(k_mb, device=device, dtype=torch.long).unsqueeze(0)  # (1, k_mb)
        legal_mask = col < mb_counts.unsqueeze(1)  # (mb, k_mb) bool
        clamped_col = torch.minimum(col, (mb_counts - 1).clamp_min(0).unsqueeze(1))  # (mb, k_mb)
        gather_idx = mb_offsets.unsqueeze(1) + clamped_col  # (mb, k_mb)

        action_cat = device_data["flat_action_cat"][gather_idx].to(torch.int32)  # (mb, k_mb, 7)
        action_dense = device_data["flat_action_dense"][gather_idx]  # (mb, k_mb, d_a)

        return Minibatch(
            state_cat=device_data["state_cat"][mb_indices],
            state_dense=device_data["state_dense"][mb_indices],
            action_cat=action_cat,
            action_dense=action_dense,
            legal_mask=legal_mask,
            actions=device_data["actions"][mb_indices],
            old_log_probs=device_data["old_log_probs"][mb_indices],
            old_values=device_data["old_values"][mb_indices],
            advantages=device_data["advantages"][mb_indices],
            returns=device_data["returns"][mb_indices],
            win_targets=device_data["win_targets"][mb_indices],
            win_mask=device_data["win_mask"][mb_indices],
        )
