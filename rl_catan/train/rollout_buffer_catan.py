"""Exact Per-Seat Multi-Agent GAE Rollout Buffer for Isles of Casco Self-Play PPO.

In 3P/4P turn-based competitive Catan, seats act interleaved (including mid-turn
interrupts for 7-discards and domestic trade responses). Standard single-agent GAE
would incorrectly bootstrap seat A's value from seat B's value!

This buffer computes **Exact Per-Seat Multi-Agent GAE**:
- For each parallel env `i` and seat `p in 0..3`, chains consecutive decisions by
  that exact seat `p` within the same episode.
- Accumulates any intermediate shaping reward (e.g., tiny annealed `vp_shaping * delta_vp`)
  between consecutive turns of seat `p`, plus terminal win reward (`+1.0` if `winner == p`,
  `0.0` if `winner != p` or truncated).
- Bootstraps cleanly from `last_values[i, p]` ONLY for ongoing episodes at rollout horizon.
- Masks out non-learner transitions (20% historical league & 10% heuristic anchor seats)
  so PPO policy & critic updates stay 100.0% on-policy, and trims `act_cat`/`act_dense`/
  `legal_mask` dynamically to `max_k_in_mb` per minibatch!
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch import Tensor

from rl_catan.sim.engine import MAX_LEGAL_ACTIONS
from rl_catan.sim.featurizer import (
    ACT_CAT_DIM,
    ACT_DENSE_DIM,
    EDGE_CAT_DIM,
    EDGE_DENSE_DIM,
    FULL_OBS_KEYS,
    GLOBAL_CAT_DIM,
    GLOBAL_DENSE_DIM,
    HEX_CAT_DIM,
    HEX_DENSE_DIM,
    HIDDEN_DEV_DECK_CAT_DIM,
    HIDDEN_DEV_DECK_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PLAYER_SCALAR_DIM,
    HIST_CAT_DIM,
    HIST_DENSE_DIM,
    HIST_MAX_LEN,
    MAX_PLAYERS,
    NUM_DEV_TYPES,
    NUM_EDGES,
    NUM_HEXES,
    NUM_RESOURCES,
    NUM_VERTICES,
    PLAYER_CAT_DIM,
    PLAYER_DENSE_DIM,
    PUBLIC_OBS_KEYS,
    VTX_CAT_DIM,
    VTX_DENSE_DIM,
)


def split_catan_obs_to_tensors(
    obs: Mapping[str, Any], device: torch.device, include_full: bool = False
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
    """Convert NumPy `BatchCatanEnv` observation dict into GPU/CPU PyTorch tensors."""
    pub = {k: torch.as_tensor(obs[k], device=device) for k in PUBLIC_OBS_KEYS}
    full = None
    if include_full and "full" in obs and obs["full"] is not None:
        full = {k: torch.as_tensor(obs["full"][k], device=device) for k in FULL_OBS_KEYS}
    return pub, full


class CatanMultiAgentRolloutBuffer:
    """CPU-pinned rollout buffer with Exact Per-Seat Multi-Agent GAE and dynamic K-trimming."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        include_full: bool = True,
        max_k: int = MAX_LEGAL_ACTIONS,
    ) -> None:
        self.T = int(rollout_steps)
        self.N = int(num_envs)
        self.include_full = bool(include_full)
        self.max_k = int(max_k)
        self.pos = 0

        t, n, k = self.T, self.N, self.max_k
        # Public observation storage
        self.pub: dict[str, np.ndarray] = {
            "hex_cat": np.empty((t, n, NUM_HEXES, HEX_CAT_DIM), dtype=np.int16),
            "hex_dense": np.empty((t, n, NUM_HEXES, HEX_DENSE_DIM), dtype=np.float32),
            "vtx_cat": np.empty((t, n, NUM_VERTICES, VTX_CAT_DIM), dtype=np.int16),
            "vtx_dense": np.empty((t, n, NUM_VERTICES, VTX_DENSE_DIM), dtype=np.float32),
            "edge_cat": np.empty((t, n, NUM_EDGES, EDGE_CAT_DIM), dtype=np.int16),
            "edge_dense": np.empty((t, n, NUM_EDGES, EDGE_DENSE_DIM), dtype=np.float32),
            "player_cat": np.empty((t, n, MAX_PLAYERS, PLAYER_CAT_DIM), dtype=np.int16),
            "player_dense": np.empty((t, n, MAX_PLAYERS, PLAYER_DENSE_DIM), dtype=np.float32),
            "hist_cat": np.empty((t, n, HIST_MAX_LEN, HIST_CAT_DIM), dtype=np.int16),
            "hist_dense": np.empty((t, n, HIST_MAX_LEN, HIST_DENSE_DIM), dtype=np.float32),
            "hist_mask": np.empty((t, n, HIST_MAX_LEN), dtype=np.bool_),
            "global_cat": np.empty((t, n, GLOBAL_CAT_DIM), dtype=np.int16),
            "global_dense": np.empty((t, n, GLOBAL_DENSE_DIM), dtype=np.float32),
            "act_cat": np.zeros((t, n, k, ACT_CAT_DIM), dtype=np.int16),
            "act_dense": np.zeros((t, n, k, ACT_DENSE_DIM), dtype=np.float32),
            "legal_mask": np.zeros((t, n, k), dtype=np.bool_),
        }
        self.full: dict[str, np.ndarray] | None = None
        if self.include_full:
            self.full = {
                "hidden_opp_res": np.empty((t, n, MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32),
                "hidden_opp_dev_old": np.empty((t, n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32),
                "hidden_opp_dev_new": np.empty((t, n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32),
                "hidden_player_scalars": np.empty((t, n, MAX_PLAYERS, HIDDEN_PLAYER_SCALAR_DIM), dtype=np.float32),
                "hidden_dev_deck_cat": np.empty((t, n, HIDDEN_DEV_DECK_MAX_LEN, HIDDEN_DEV_DECK_CAT_DIM), dtype=np.int16),
                "hidden_dev_deck_mask": np.empty((t, n, HIDDEN_DEV_DECK_MAX_LEN), dtype=np.bool_),
                "hidden_global": np.empty((t, n, HIDDEN_GLOBAL_DIM), dtype=np.float32),
            }

        self.legal_counts = np.zeros((t, n), dtype=np.int16)
        self.acting_players = np.zeros((t, n), dtype=np.int8)
        self.is_learner = np.zeros((t, n), dtype=np.bool_)
        self.actions = np.zeros((t, n), dtype=np.int32)
        self.log_probs = np.zeros((t, n), dtype=np.float32)
        self.values = np.zeros((t, n), dtype=np.float32)
        self.aux_values = np.zeros((t, n), dtype=np.float32)
        self.dones = np.zeros((t, n), dtype=np.bool_)
        self.winners = np.full((t, n), -1, dtype=np.int8)
        # Per-seat VP snapshot before/after step for optional tiny annealed shaping
        self.step_vp_delta = np.zeros((t, n, MAX_PLAYERS), dtype=np.float32)

        # Computed per-seat multi-agent targets
        self.advantages = np.zeros((t, n), dtype=np.float32)
        self.returns = np.zeros((t, n), dtype=np.float32)
        self.win_targets = np.zeros((t, n), dtype=np.float32)
        self.win_target_valid = np.zeros((t, n), dtype=np.bool_)
        # Exact training mask: excludes non-learner seats AND unbootstrapped trailing steps for p != bootstrap_actor
        self.train_valid = np.zeros((t, n), dtype=np.bool_)

    def reset(self) -> None:
        self.pos = 0

    def add_pre_step(
        self,
        obs: Mapping[str, Any],
        acting_players: np.ndarray,
        is_learner: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        aux_values: np.ndarray,
    ) -> int:
        """Record state `s_t`, action `a_t`, and policy stats BEFORE `env.step()` mutates `obs`."""
        idx = self.pos
        assert idx < self.T
        k_cur = int(obs["legal_mask"].shape[1])
        for key in PUBLIC_OBS_KEYS:
            if key in ("act_cat", "act_dense", "legal_mask"):
                self.pub[key][idx, :, :k_cur] = obs[key]
                if k_cur < self.max_k:
                    if key == "legal_mask":
                        self.pub[key][idx, :, k_cur:] = False
                    elif key == "act_cat":
                        self.pub[key][idx, :, k_cur:] = 0
                    else:
                        self.pub[key][idx, :, k_cur:] = 0.0
            else:
                self.pub[key][idx] = obs[key]

        if self.include_full and self.full is not None and "full" in obs:
            for key in FULL_OBS_KEYS:
                self.full[key][idx] = obs["full"][key]

        self.legal_counts[idx] = obs["legal_counts"]
        self.acting_players[idx] = acting_players.astype(np.int8, copy=False)
        self.is_learner[idx] = is_learner
        self.actions[idx] = actions
        self.log_probs[idx] = log_probs
        self.values[idx] = values
        self.aux_values[idx] = aux_values
        return idx

    def add_post_step(
        self,
        idx: int,
        dones: np.ndarray,
        winners: np.ndarray,
        step_vp_delta: np.ndarray,
    ) -> None:
        """Record transition outcome `(dones, winners, vp_delta)` AFTER `env.step()`."""
        assert idx == self.pos
        self.dones[idx] = dones
        self.winners[idx] = winners.astype(np.int8, copy=False)
        self.step_vp_delta[idx] = step_vp_delta
        self.pos += 1

    def add(
        self,
        obs: Mapping[str, Any],
        acting_players: np.ndarray,
        is_learner: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        aux_values: np.ndarray,
        dones: np.ndarray,
        winners: np.ndarray,
        step_vp_delta: np.ndarray,
    ) -> None:
        idx = self.add_pre_step(
            obs=obs,
            acting_players=acting_players,
            is_learner=is_learner,
            actions=actions,
            log_probs=log_probs,
            values=values,
            aux_values=aux_values,
        )
        self.add_post_step(idx=idx, dones=dones, winners=winners, step_vp_delta=step_vp_delta)

    def compute_multi_agent_gae(
        self,
        bootstrap_values: np.ndarray,  # (N,) value estimate for the acting player at step T
        bootstrap_actors: np.ndarray,  # (N,) acting player at step T
        gamma: float,
        gae_lambda: float,
        vp_shaping_coef: float,
    ) -> dict[str, float]:
        """Compute Exact Per-Seat Multi-Agent GAE across all `(env, seat)` trajectory chains."""
        t_len = self.pos
        self.advantages.fill(0.0)
        self.returns.fill(0.0)
        self.win_targets.fill(0.0)
        self.win_target_valid.fill(False)
        self.train_valid.fill(False)

        learner_steps = 0
        finished_win_targets = 0

        for i in range(self.N):
            # Walk backward from t_len - 1 down to 0 so each seat p chains strictly
            # onto its OWN next decision or episode termination with ZERO fake constant bootstrap!
            next_val = np.zeros(MAX_PLAYERS, dtype=np.float32)
            has_next_anchor = np.zeros(MAX_PLAYERS, dtype=np.bool_)
            # Seat acting at horizon T has an exact Critic bootstrap value!
            ba = int(bootstrap_actors[i])
            if 0 <= ba < MAX_PLAYERS:
                next_val[ba] = float(bootstrap_values[i])
                has_next_anchor[ba] = True
            next_gae = np.zeros(MAX_PLAYERS, dtype=np.float32)
            pending_shaping = np.zeros(MAX_PLAYERS, dtype=np.float32)
            # Explicit terminal boundary flag per seat (never inferred from value magnitude!)
            seat_next_is_terminal = np.zeros(MAX_PLAYERS, dtype=np.bool_)
            ep_winner = -2  # -2 = ongoing beyond horizon; -1 = truncated; 0..3 = winner seat

            for t in range(t_len - 1, -1, -1):
                if self.dones[t, i]:
                    # Step t terminated an episode! Reset per-seat future accumulators for that episode.
                    w = int(self.winners[t, i])
                    ep_winner = w
                    for p in range(MAX_PLAYERS):
                        next_val[p] = 1.0 if (w == p) else 0.0
                        next_gae[p] = 0.0
                        pending_shaping[p] = 0.0
                        seat_next_is_terminal[p] = True
                        has_next_anchor[p] = True

                # Accumulate tiny annealed potential-based VP shaping reward for ALL seats at step t
                if vp_shaping_coef > 0.0:
                    for p in range(MAX_PLAYERS):
                        dv = float(self.step_vp_delta[t, i, p])
                        if dv != 0.0:
                            pending_shaping[p] += vp_shaping_coef * dv

                actor = int(self.acting_players[t, i])
                if actor < 0 or actor >= MAX_PLAYERS:
                    continue

                if self.is_learner[t, i]:
                    val_t = float(self.values[t, i])
                    r_step = float(pending_shaping[actor])
                    pending_shaping[actor] = 0.0

                    if not has_next_anchor[actor]:
                        # First (last-in-time) step seen for an ongoing seat `p != bootstrap_actor`:
                        # use its exact Critic prediction `val_t` as the bootstrap anchor for all
                        # earlier steps of seat `p` in this rollout, and exclude ONLY this single
                        # unbootstrapped tail step from PPO loss (zero constant-0.25 bias!).
                        next_val[actor] = val_t
                        next_gae[actor] = 0.0
                        has_next_anchor[actor] = True
                        continue

                    if seat_next_is_terminal[actor]:
                        # Last decision by `actor` before episode ended: absorb exact terminal
                        # outcome directly (1.0 win, 0.0 loss/trunc) with zero post-terminal bootstrap!
                        target_r = r_step + float(next_val[actor])
                        delta = target_r - val_t
                        gae = delta
                        seat_next_is_terminal[actor] = False
                    else:
                        delta = r_step + gamma * float(next_val[actor]) - val_t
                        gae = delta + gamma * gae_lambda * float(next_gae[actor])

                    self.advantages[t, i] = gae
                    self.returns[t, i] = gae + val_t
                    self.train_valid[t, i] = True
                    next_val[actor] = val_t
                    next_gae[actor] = gae
                    learner_steps += 1

                    if ep_winner >= 0:
                        self.win_targets[t, i] = 1.0 if ep_winner == actor else 0.0
                        self.win_target_valid[t, i] = True
                        finished_win_targets += 1
                    elif ep_winner == -1:
                        # Truncated episode -> 0.0 win target (incentivize closing to 10 VP)
                        self.win_targets[t, i] = 0.0
                        self.win_target_valid[t, i] = True
                        finished_win_targets += 1
                else:
                    # Non-learner opponent seat: clear its pending shaping
                    pending_shaping[actor] = 0.0

        return {
            "learner_steps": float(learner_steps),
            "finished_win_targets": float(finished_win_targets),
        }

    def iter_minibatches(
        self,
        minibatch_size: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Iterator[dict[str, Any]]:
        """Yield randomized minibatches over learner transitions with dynamic `max_k_in_mb` trimming."""
        t_len = self.pos
        valid_mask = self.train_valid[:t_len].reshape(-1)
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            return

        # Normalize advantages over all valid learner transitions in rollout
        flat_adv = self.advantages[:t_len].reshape(-1)
        v_adv = flat_adv[valid_indices]
        adv_mean = float(v_adv.mean())
        adv_std = float(v_adv.std()) + 1e-8
        norm_adv_all = (flat_adv - adv_mean) / adv_std

        perm = rng.permutation(valid_indices)
        total_n = perm.size

        # Flattened views
        flat_lc = self.legal_counts[:t_len].reshape(-1)
        flat_act = self.actions[:t_len].reshape(-1)
        flat_logp = self.log_probs[:t_len].reshape(-1)
        flat_val = self.values[:t_len].reshape(-1)
        flat_aux_val = self.aux_values[:t_len].reshape(-1)
        flat_ret = self.returns[:t_len].reshape(-1)
        flat_w_tgt = self.win_targets[:t_len].reshape(-1)
        flat_w_val = self.win_target_valid[:t_len].reshape(-1)

        flat_pub = {k: v[:t_len].reshape((t_len * self.N,) + v.shape[2:]) for k, v in self.pub.items()}
        flat_full = (
            {k: v[:t_len].reshape((t_len * self.N,) + v.shape[2:]) for k, v in self.full.items()}
            if (self.include_full and self.full is not None)
            else None
        )

        for start in range(0, total_n, minibatch_size):
            mb_idx = perm[start : start + minibatch_size]
            if mb_idx.size < 8:
                continue
            max_k_mb = max(1, int(flat_lc[mb_idx].max()))

            pub_mb: dict[str, Tensor] = {}
            for key, arr in flat_pub.items():
                if key in ("act_cat", "act_dense", "legal_mask"):
                    pub_mb[key] = torch.as_tensor(arr[mb_idx, :max_k_mb], device=device)
                else:
                    pub_mb[key] = torch.as_tensor(arr[mb_idx], device=device)

            full_mb: dict[str, Tensor] | None = None
            if flat_full is not None:
                full_mb = {key: torch.as_tensor(arr[mb_idx], device=device) for key, arr in flat_full.items()}

            yield {
                "pub": pub_mb,
                "full": full_mb,
                "actions": torch.as_tensor(flat_act[mb_idx], device=device),
                "old_log_probs": torch.as_tensor(flat_logp[mb_idx], device=device),
                "old_values": torch.as_tensor(flat_val[mb_idx], device=device),
                "old_aux_values": torch.as_tensor(flat_aux_val[mb_idx], device=device),
                "returns": torch.as_tensor(flat_ret[mb_idx], device=device),
                "advantages": torch.as_tensor(norm_adv_all[mb_idx], device=device),
                "win_targets": torch.as_tensor(flat_w_tgt[mb_idx], device=device),
                "win_target_valid": torch.as_tensor(flat_w_val[mb_idx], device=device),
            }
