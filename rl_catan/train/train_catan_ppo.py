"""Multi-Agent 3P/4P Asymmetric Self-Play League PPO Trainer for Isles of Casco.

Implements:
1. True 3P & 4P shared-weight multi-agent self-play with exact Per-Seat GAE.
2. League / Opponent Pool (70% latest self + 20% historical frozen snapshots + 10%
   fast Numba Strong Heuristic Anchor) so the policy learns robust trade, robber,
   and expansion strategy without cyclic forgetting.
3. Three unified training modes:
   - `flagship`: Asymmetric PPO (`CatanFlagshipTransformer` actor + `CatanFullStateCritic` critic)
   - `student_polish`: Asymmetric PPO on `CatanCPUStudent` + optional frozen Flagship KL tether
   - `student_solo`: Untethered high-speed pure-WR self-play PPO on `CatanCPUStudent`
4. Elder Seals V2 stabilizers: `ent_guard = 0.55`, `ent_coef <= 0.00015`, fused AdamW,
   dynamic `max_k_in_mb` action padding trimming, BF16 AMP, tiny annealed VP progress
   shaping -> pure `0.0` win-only convergence, and fast built-in 3P/4P evaluation vs
   Strong Heuristic Bot and vs Random!
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl_catan.model import (  # noqa: E402
    CatanCPUStudent,
    CatanCPUStudentConfig,
    CatanFlagshipConfig,
    CatanFlagshipTransformer,
    CatanFullStateCritic,
    masked_categorical_stats,
)
from rl_catan.sim import BatchCatanEnv  # noqa: E402
from rl_catan.sim.engine import O_PLAYERS, P_TOTAL_VP, PLAYER_STRIDE, S_NUM_PLAYERS  # noqa: E402
from rl_catan.sim.heuristic_bot import choose_heuristic_batch_kernel  # noqa: E402
from rl_catan.train.rollout_buffer_catan import (  # noqa: E402
    CatanMultiAgentRolloutBuffer,
    split_catan_obs_to_tensors,
)


# Match mode per parallel env: 0 = 70% pure self-play, 1 = 20% historical league, 2 = 10% heuristic anchor
MATCH_SELF_PLAY: int = 0
MATCH_HISTORICAL: int = 1
MATCH_HEURISTIC: int = 2


@dataclass(frozen=True)
class CatanPPOConfig:
    """Hyperparameters & runtime controls for Isles of Casco Asymmetric Self-Play PPO."""

    mode: str = "flagship"  # flagship | student_polish | student_solo
    preset: str = "custom"
    device: str = "auto"
    amp: str = "bf16"
    seed: int = 42

    # Rollout & batch sizing
    num_envs: int = 128
    rollout_steps: int = 64
    total_steps: int = 2_000_000
    max_wall_seconds: float = 0.0
    max_episode_steps: int = 1200
    ppo_epochs: int = 3
    minibatch_size: int = 256

    # League proportions (sum to 1.0)
    league_self_frac: float = 0.70
    league_hist_frac: float = 0.20
    league_heur_frac: float = 0.10
    league_pool_size: int = 6
    league_snapshot_interval: int = 15

    # Optimization & PPO (incorporating Elder Seals Phase 2B stability lessons!)
    lr_start: float = 2.5e-4
    lr_end: float = 1.5e-5
    critic_lr_mult: float = 1.25
    weight_decay: float = 1e-4
    gamma_start: float = 0.995
    gamma_end: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    aux_vf_coef: float = 0.25
    win_prob_coef: float = 0.30
    kl_anchor_coef: float = 0.0
    ent_coef_start: float = 0.00015
    ent_coef_end: float = 0.00002
    ent_guard: float = 0.55
    max_grad_norm: float = 0.5
    target_kl: float = 0.035

    # Tiny annealed VP shaping -> pure 0.0 win-only convergence
    vp_shaping_start: float = 0.03
    vp_shaping_end: float = 0.0
    vp_shaping_zero_frac: float = 0.45

    # Warm-start / checkpoints
    bc_warmup_iters: int = 0
    bc_epochs: int = 2
    bc_label_smoothing: float = 0.03
    bc_lr: float = 1.0e-3
    critic_warmup_updates: int = 3
    init_actor: str = ""
    init_critic: str = ""
    teacher_ckpt: str = ""
    resume: str = ""

    # Eval & checkpointing
    output_dir: str = "rl_catan/checkpoints/catan_default"
    metrics_path: str = "rl_catan/checkpoints/catan_default/metrics.jsonl"
    log_interval: int = 5
    eval_interval: int = 15
    eval_games_per_mode: int = 40
    save_interval: int = 25


CATAN_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    # 10-minute local RTX 4070 Laptop GPU pilot (8 GB VRAM, BF16)
    "rtx4070_pilot": {
        "mode": "flagship",
        "num_envs": 128,
        "rollout_steps": 64,
        "total_steps": 4_000_000,
        "max_wall_seconds": 600.0,
        "max_episode_steps": 1800,
        "ppo_epochs": 2,
        "minibatch_size": 256,
        "bc_warmup_iters": 12,
        "bc_label_smoothing": 0.06,
        "bc_lr": 4e-4,
        "lr_start": 2.0e-4,
        "lr_end": 2.0e-5,
        "ent_coef_start": 0.00015,
        "ent_coef_end": 0.00003,
        "ent_guard": 0.55,
        "vp_shaping_start": 0.025,
        "vp_shaping_end": 0.0,
        "vp_shaping_zero_frac": 0.45,
        "league_snapshot_interval": 10,
        "log_interval": 3,
        "eval_interval": 10,
        "eval_games_per_mode": 48,
        "save_interval": 20,
        "output_dir": "rl_catan/checkpoints/rtx4070_pilot",
        "metrics_path": "rl_catan/checkpoints/rtx4070_pilot/metrics.jsonl",
    },
    # Fast 8-min RTX 4070 CPUStudent solo pilot (high throughput ~10k sps on laptop!)
    "rtx4070_student_pilot": {
        "mode": "student_solo",
        "num_envs": 256,
        "rollout_steps": 128,
        "total_steps": 12_000_000,
        "max_wall_seconds": 450.0,
        "max_episode_steps": 1800,
        "ppo_epochs": 2,
        "minibatch_size": 1024,
        "bc_warmup_iters": 30,
        "bc_epochs": 2,
        "bc_label_smoothing": 0.025,
        "bc_lr": 1.0e-3,
        "critic_warmup_updates": 4,
        "lr_start": 2.0e-4,
        "lr_end": 2.0e-5,
        "ent_coef_start": 0.00010,
        "ent_coef_end": 0.00001,
        "ent_guard": 0.50,
        "vp_shaping_start": 0.03,
        "vp_shaping_end": 0.0,
        "vp_shaping_zero_frac": 0.45,
        "league_self_frac": 0.50,
        "league_hist_frac": 0.20,
        "league_heur_frac": 0.30,
        "league_snapshot_interval": 12,
        "log_interval": 5,
        "eval_interval": 15,
        "eval_games_per_mode": 64,
        "save_interval": 30,
        "output_dir": "rl_catan/checkpoints/rtx4070_student_pilot",
        "metrics_path": "rl_catan/checkpoints/rtx4070_student_pilot/metrics.jsonl",
    },
    # GH200 Flagship Asymmetric Self-Play convergence run
    "gh200_flagship": {
        "mode": "flagship",
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 120_000_000,
        "max_wall_seconds": 14_400.0,
        "max_episode_steps": 1800,
        "ppo_epochs": 2,
        "minibatch_size": 2048,
        "bc_warmup_iters": 20,
        "bc_label_smoothing": 0.05,
        "bc_lr": 4e-4,
        "critic_warmup_updates": 4,
        "lr_start": 8.0e-5,
        "lr_end": 8.0e-6,
        "ent_coef_start": 0.00008,
        "ent_coef_end": 0.00001,
        "ent_guard": 0.50,
        "vp_shaping_start": 0.025,
        "vp_shaping_end": 0.0,
        "vp_shaping_zero_frac": 0.50,
        "league_self_frac": 0.50,
        "league_hist_frac": 0.20,
        "league_heur_frac": 0.30,
        "league_snapshot_interval": 20,
        "log_interval": 5,
        "eval_interval": 25,
        "eval_games_per_mode": 96,
        "save_interval": 40,
        "output_dir": "rl_catan/checkpoints/gh200_flagship",
        "metrics_path": "rl_catan/checkpoints/gh200_flagship/metrics.jsonl",
    },
    # GH200 Untethered high-speed CPUStudent self-play convergence (warm-started from DAgger)
    "gh200_student_solo": {
        "mode": "student_solo",
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 120_000_000,
        "max_wall_seconds": 5_400.0,
        "max_episode_steps": 1800,
        "ppo_epochs": 2,
        "minibatch_size": 2048,
        "bc_warmup_iters": 0,
        "critic_warmup_updates": 8,
        "lr_start": 4.0e-5,
        "lr_end": 4.0e-6,
        "gamma_start": 0.998,
        "gamma_end": 1.0,
        "target_kl": 0.012,
        "ent_coef_start": 0.00003,
        "ent_coef_end": 0.000005,
        "ent_guard": 0.45,
        "vp_shaping_start": 0.0,
        "vp_shaping_end": 0.0,
        "vp_shaping_zero_frac": 0.0,
        "league_self_frac": 0.50,
        "league_hist_frac": 0.20,
        "league_heur_frac": 0.30,
        "league_snapshot_interval": 25,
        "log_interval": 10,
        "eval_interval": 25,
        "eval_games_per_mode": 96,
        "save_interval": 50,
        "output_dir": "rl_catan/checkpoints/gh200_student_solo",
        "metrics_path": "rl_catan/checkpoints/gh200_student_solo/metrics.jsonl",
    },
}


def cosine_schedule(start: float, end: float, frac: float) -> float:
    f = max(0.0, min(1.0, float(frac)))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * f))


def linear_anneal(start: float, end: float, frac: float, zero_frac: float) -> float:
    if zero_frac <= 0.0 or frac >= zero_frac:
        return end
    return start + (end - start) * (frac / zero_frac)


def resolve_device_and_amp(device_arg: str, amp_arg: str) -> tuple[torch.device, torch.dtype | None]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type != "cuda" or amp_arg == "none":
        return device, None
    if amp_arg == "bf16":
        return device, torch.bfloat16
    if amp_arg == "fp16":
        return device, torch.float16
    return device, None


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _snapshot_all_vps(state_i16: np.ndarray) -> np.ndarray:
    """Return `(N, 4)` float32 exact total VPs for all players across batch."""
    n = state_i16.shape[0]
    out = np.zeros((n, 4), dtype=np.float32)
    for p in range(4):
        out[:, p] = state_i16[:, O_PLAYERS + p * PLAYER_STRIDE + P_TOTAL_VP]
    return out


@torch.no_grad()
def evaluate_catan_policy(
    actor: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    player_count: int,
    opponent: str,  # "heuristic" | "random"
    num_games: int = 40,
    seed: int = 90001,
    max_episode_steps: int = 900,
    deterministic: bool = True,
) -> dict[str, float]:
    """Evaluate 1 learner seat (balanced across all seats 0..P-1) vs (P-1) opponents."""
    actor.eval()
    env = BatchCatanEnv(
        num_envs=num_games,
        player_counts=(player_count,),
        board_layouts=("beginner", "variable"),
        seed=seed,
        include_full=False,
        auto_reset=False,
        max_episode_steps=max_episode_steps,
    )
    obs = env.reset(encode=True)
    learner_seats = np.array([i % player_count for i in range(num_games)], dtype=np.int16)
    active_mask = np.ones(num_games, dtype=np.bool_)
    rng = np.random.default_rng(seed + 777)

    # Track Brier calibration of learner's predicted win probability
    wp_preds: list[tuple[int, float]] = []

    step_i = 0
    while bool(active_mask.any()) and step_i < max_episode_steps + 2:
        step_i += 1
        acting = obs["acting_players"]
        lc = obs["legal_counts"]
        learner_turn = active_mask & (acting == learner_seats) & (lc > 0)
        opp_turn = active_mask & (~learner_turn) & (lc > 0)

        chosen = np.zeros(num_games, dtype=np.int32)

        if bool(learner_turn.any()):
            l_idx = np.flatnonzero(learner_turn)
            max_k = max(1, int(lc[l_idx].max()))
            pub_sub = {}
            for key in obs:
                if key in ("legal_counts", "acting_players", "full"):
                    continue
                arr = obs[key]
                if key in ("act_cat", "act_dense", "legal_mask"):
                    pub_sub[key] = torch.as_tensor(arr[l_idx, :max_k], device=device)
                else:
                    pub_sub[key] = torch.as_tensor(arr[l_idx], device=device)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = actor(pub_sub)
            if deterministic:
                l_acts = out.logits.argmax(dim=-1).cpu().numpy()
            else:
                l_acts, _, _ = masked_categorical_stats(out.logits, pub_sub["legal_mask"])
                l_acts = l_acts.cpu().numpy()
            chosen[l_idx] = l_acts
            if step_i % 20 == 1:
                wps = torch.sigmoid(out.win_logit).float().cpu().numpy()
                for gi, wp in zip(l_idx.tolist(), wps.tolist()):
                    wp_preds.append((gi, wp))

        if bool(opp_turn.any()):
            if opponent == "heuristic":
                tie_seeds = rng.integers(0, 2**31 - 1, size=num_games, dtype=np.uint32)
                choose_heuristic_batch_kernel(
                    env.bufs.state_i16,
                    env.bufs.legal_actions,
                    lc,
                    opp_turn,
                    tie_seeds,
                    chosen,
                )
            else:
                o_idx = np.flatnonzero(opp_turn)
                chosen[o_idx] = (rng.random(o_idx.size) * lc[o_idx]).astype(np.int32)

        obs, dones, winners = env.step(chosen)
        active_mask &= ~dones

    # Collect final outcomes
    st = env.bufs.state_i16
    final_winners = np.array([int(st[i, 17]) for i in range(num_games)], dtype=np.int16)  # S_WINNER = 17
    final_turns = np.array([int(st[i, 5]) for i in range(num_games)], dtype=np.float32)  # S_TURN_NUMBER = 5
    learner_vps = np.array(
        [int(st[i, O_PLAYERS + int(learner_seats[i]) * PLAYER_STRIDE + P_TOTAL_VP]) for i in range(num_games)],
        dtype=np.float32,
    )

    wins = (final_winners == learner_seats).astype(np.float32)
    natural_done = (final_winners >= 0).astype(np.float32)
    brier = 0.25
    if wp_preds:
        sq_errs = [(wp - float(wins[gi])) ** 2 for gi, wp in wp_preds]
        brier = float(np.mean(sq_errs))

    actor.train()
    return {
        "win_rate": float(wins.mean()),
        "natural_finish_rate": float(natural_done.mean()),
        "avg_learner_vp": float(learner_vps.mean()),
        "avg_turns": float(final_turns.mean()),
        "brier": brier,
    }


def _run_bc_warmup(
    actor: nn.Module,
    critic: CatanFullStateCritic | None,
    env: BatchCatanEnv,
    buf: CatanMultiAgentRolloutBuffer,
    cfg: CatanPPOConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fast Behavior-Cloning warm-start from the 100%-fair Numba Strong Heuristic Bot.

    Uses label smoothing so logits stay well-conditioned with healthy exploration entropy
    for subsequent pure Multi-Agent Asymmetric Self-Play League PPO! Also pre-trains the
    value/win heads (and Asymmetric Full-State Critic) on finished-game outcomes so there
    is zero value-head shock at PPO update #1.
    """
    bc_params: list[dict[str, Any]] = [{"params": list(actor.parameters()), "lr": cfg.bc_lr}]
    if critic is not None:
        bc_params.append({"params": list(critic.parameters()), "lr": cfg.bc_lr})
    bc_opt = torch.optim.AdamW(bc_params, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))

    obs = env.reset(encode=True)
    all_true = np.ones(cfg.num_envs, dtype=np.bool_)
    zeros_f = np.zeros(cfg.num_envs, dtype=np.float32)
    zeros_vp = np.zeros((cfg.num_envs, 4), dtype=np.float32)
    t0 = time.perf_counter()

    for it in range(1, cfg.bc_warmup_iters + 1):
        buf.reset()
        for _step in range(cfg.rollout_steps):
            acting = obs["acting_players"].copy()
            lc = obs["legal_counts"].copy()
            chosen = np.zeros(cfg.num_envs, dtype=np.int32)
            tie_seeds = rng.integers(0, 2**31 - 1, size=cfg.num_envs, dtype=np.uint32)
            choose_heuristic_batch_kernel(
                env.bufs.state_i16, env.bufs.legal_actions, lc, all_true, tie_seeds, chosen
            )
            slot = buf.add_pre_step(
                obs=obs,
                acting_players=acting,
                is_learner=all_true,
                actions=chosen,
                log_probs=zeros_f,
                values=zeros_f,
                aux_values=zeros_f,
            )
            obs, dones, winners = env.step(chosen)
            buf.add_post_step(slot, dones=dones, winners=winners, step_vp_delta=zeros_vp)

        # Compute exact win targets for finished games inside this rollout
        buf.compute_multi_agent_gae(
            bootstrap_values=zeros_f,
            bootstrap_actors=obs["acting_players"],
            gamma=1.0,
            gae_lambda=1.0,
            vp_shaping_coef=0.0,
        )
        # Train on ALL heuristic steps (not just bootstrapped subset)
        buf.train_valid[: buf.pos] = True

        actor.train()
        if critic is not None:
            critic.train()
        ce_losses: list[float] = []
        accs: list[float] = []
        ents: list[float] = []
        for _bc_ep in range(max(1, cfg.bc_epochs)):
            for mb in buf.iter_minibatches(cfg.minibatch_size, device, rng):
                pub_mb = mb["pub"]
                full_mb = mb["full"]
                lm = pub_mb["legal_mask"]
                non_forced = lm.sum(dim=-1) > 1
                bc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = actor(pub_mb)
                    val_c = critic(pub_mb, full_mb) if (critic is not None and full_mb is not None) else None

                masked_logits = out.logits.float().masked_fill(~lm, -1e9)
                log_probs_all = F.log_softmax(masked_logits, dim=-1)
                probs_all = torch.exp(log_probs_all) * lm.float()
                targets = mb["actions"].long()

                # Compute policy CE strictly over non-forced (`K > 1`) choices so forced `roll_dice`
                # doesn't dilute setup/maritime/build/robber gradients!
                ce = torch.zeros((), device=device)
                if bool(non_forced.any()):
                    lm_nf = lm[non_forced]
                    lp_nf = log_probs_all[non_forced]
                    tgt_nf = targets[non_forced]
                    n_legal = lm_nf.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                    eps = float(cfg.bc_label_smoothing)
                    soft_tgt = lm_nf.float() * (eps / n_legal)
                    soft_tgt.scatter_add_(1, tgt_nf.unsqueeze(1), torch.full((tgt_nf.shape[0], 1), 1.0 - eps, device=device))
                    ce = -torch.where(lm_nf, soft_tgt * lp_nf, torch.zeros_like(soft_tgt)).sum(dim=-1).mean()

                # Calibrate win_logit & value heads on finished games
                w_valid = mb["win_target_valid"]
                wp_loss = torch.zeros((), device=device)
                v_loss = torch.zeros((), device=device)
                if bool(w_valid.any()):
                    wt = mb["win_targets"][w_valid]
                    wp_loss = F.binary_cross_entropy_with_logits(out.win_logit[w_valid], wt)
                    v_loss = F.mse_loss(out.value[w_valid], wt)
                    if val_c is not None:
                        v_loss = v_loss + F.mse_loss(val_c[w_valid], wt)

                loss = ce + 0.35 * wp_loss + 0.35 * v_loss
                assert torch.isfinite(loss), f"Non-finite BC warmup loss at iter {it}"
                loss.backward()
                all_p = list(actor.parameters()) + (list(critic.parameters()) if critic is not None else [])
                nn.utils.clip_grad_norm_(all_p, 1.0)
                bc_opt.step()

                with torch.no_grad():
                    if bool(non_forced.any()):
                        pred = masked_logits[non_forced].argmax(dim=-1)
                        accs.append(float((pred == targets[non_forced]).float().mean().item()))
                        ent_t = -torch.where(
                            lm[non_forced],
                            probs_all[non_forced] * log_probs_all[non_forced],
                            torch.zeros_like(probs_all[non_forced]),
                        ).sum(dim=-1)
                        ents.append(float(ent_t.mean().item()))
                    ce_losses.append(float(ce.item()))

        if it == 1 or it % 5 == 0 or it == cfg.bc_warmup_iters:
            print(
                f"  [BC WARMUP {it:02d}/{cfg.bc_warmup_iters:02d} | {time.perf_counter()-t0:.1f}s] "
                f"ce={float(np.mean(ce_losses)):.4f} acc={float(np.mean(accs))*100:.1f}% "
                f"ent={float(np.mean(ents)):.3f}"
            )

    return obs


def _assign_league_modes(
    num_envs: int,
    rng: np.random.Generator,
    self_frac: float,
    hist_frac: float,
    pool_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each env a league match mode, learner seat, and historical pool slot."""
    modes = np.zeros(num_envs, dtype=np.int8)
    learner_seats = np.zeros(num_envs, dtype=np.int16)
    pool_slots = np.zeros(num_envs, dtype=np.int16)
    r = rng.random(num_envs)
    for i in range(num_envs):
        if r[i] < self_frac:
            modes[i] = MATCH_SELF_PLAY
        elif r[i] < self_frac + hist_frac and pool_len > 0:
            modes[i] = MATCH_HISTORICAL
            pool_slots[i] = int(rng.integers(0, pool_len))
        else:
            modes[i] = MATCH_HEURISTIC
        learner_seats[i] = int(rng.integers(0, 4))
    return modes, learner_seats, pool_slots


def train_catan_ppo(
    cfg: CatanPPOConfig,
    model_cfg_override: Any | None = None,
) -> dict[str, Any]:
    """Run Multi-Agent Asymmetric Self-Play League PPO for Isles of Casco."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device, amp_dtype = resolve_device_and_amp(cfg.device, cfg.amp)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(cfg.metrics_path)

    use_asymmetric_critic = cfg.mode in ("flagship", "student_polish")

    # Build Actor & optional Asymmetric Full-State Critic
    if cfg.mode == "flagship":
        model_cfg = model_cfg_override if model_cfg_override is not None else CatanFlagshipConfig()
        actor: nn.Module = CatanFlagshipTransformer(model_cfg).to(device)
        arch_name = "flagship_catan"
    else:
        model_cfg = model_cfg_override if model_cfg_override is not None else CatanCPUStudentConfig()
        actor = CatanCPUStudent(model_cfg).to(device)
        arch_name = "cpu_student_catan"

    critic: CatanFullStateCritic | None = None
    if use_asymmetric_critic:
        critic_cfg = model_cfg_override if (cfg.mode == "flagship" and model_cfg_override is not None) else CatanFlagshipConfig()
        critic = CatanFullStateCritic(critic_cfg).to(device)

    teacher: CatanFlagshipTransformer | None = None
    if cfg.teacher_ckpt and cfg.kl_anchor_coef > 0.0:
        t_ckpt = torch.load(cfg.teacher_ckpt, map_location=device, weights_only=False)
        t_cfg = CatanFlagshipConfig.from_dict(t_ckpt["model_config"])
        teacher = CatanFlagshipTransformer(t_cfg).to(device)
        teacher.load_state_dict(t_ckpt["actor_state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if cfg.init_actor:
        a_ckpt = torch.load(cfg.init_actor, map_location=device, weights_only=False)
        actor.load_state_dict(a_ckpt["actor_state_dict"])
    if cfg.init_critic and critic is not None:
        c_ckpt = torch.load(cfg.init_critic, map_location=device, weights_only=False)
        critic.load_state_dict(c_ckpt["critic_state_dict"])

    use_fused = device.type == "cuda"
    param_groups: list[dict[str, Any]] = [{"params": list(actor.parameters()), "lr": cfg.lr_start}]
    if critic is not None:
        param_groups.append({"params": list(critic.parameters()), "lr": cfg.lr_start * cfg.critic_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay, fused=use_fused)

    # Historical League Snapshot Pool (frozen deep-copies of actor)
    league_pool: deque[nn.Module] = deque(maxlen=cfg.league_pool_size)

    env = BatchCatanEnv(
        num_envs=cfg.num_envs,
        player_counts=(3, 4),
        board_layouts=("beginner", "variable"),
        seed=cfg.seed,
        include_full=use_asymmetric_critic,
        auto_reset=True,
        max_episode_steps=cfg.max_episode_steps,
    )
    buf = CatanMultiAgentRolloutBuffer(
        rollout_steps=cfg.rollout_steps,
        num_envs=cfg.num_envs,
        include_full=use_asymmetric_critic,
    )

    rng = np.random.default_rng(cfg.seed + 1337)
    if cfg.bc_warmup_iters > 0 and not cfg.init_actor:
        obs = _run_bc_warmup(actor, critic, env, buf, cfg, device, amp_dtype, rng)
        # Seed league pool with BC anchor snapshot so historical opponent pool is active immediately!
        snap0 = copy.deepcopy(actor).eval()
        for p in snap0.parameters():
            p.requires_grad_(False)
        league_pool.append(snap0)
    else:
        obs = env.reset(encode=True)
        if cfg.init_actor:
            # Anchor historical league pool immediately with the warm-started policy!
            snap0 = copy.deepcopy(actor).eval()
            for p in snap0.parameters():
                p.requires_grad_(False)
            league_pool.append(snap0)
    prev_vps = _snapshot_all_vps(env.bufs.state_i16)

    env_modes, env_learner_raw, env_pool_slots = _assign_league_modes(
        cfg.num_envs, rng, cfg.league_self_frac, cfg.league_hist_frac, len(league_pool)
    )
    env_pcs = env.bufs.state_i16[:, S_NUM_PLAYERS].copy()
    env_learner_seats = (env_learner_raw % env_pcs).astype(np.int16)

    steps_per_update = cfg.num_envs * cfg.rollout_steps
    total_updates = max(1, math.ceil(cfg.total_steps / steps_per_update))
    global_steps = 0
    best_eval_wr = -1.0
    last_eval: dict[str, float] = {}

    # Initial baseline eval (update 0) BEFORE starting training wall-clock timer
    if cfg.eval_games_per_mode > 0:
        ev4_h0 = evaluate_catan_policy(actor, device, amp_dtype, 4, "heuristic", cfg.eval_games_per_mode, 91000, cfg.max_episode_steps)
        ev3_h0 = evaluate_catan_policy(actor, device, amp_dtype, 3, "heuristic", cfg.eval_games_per_mode, 92000, cfg.max_episode_steps)
        ev4_r0 = evaluate_catan_policy(actor, device, amp_dtype, 4, "random", min(32, cfg.eval_games_per_mode), 93000, cfg.max_episode_steps)
        print(
            f"[INIT {cfg.mode} | {arch_name} | {sum(p.numel() for p in actor.parameters()):,}p] "
            f"4P_vs_Heur={ev4_h0['win_rate']*100:.1f}% (VP={ev4_h0['avg_learner_vp']:.2f}) | "
            f"3P_vs_Heur={ev3_h0['win_rate']*100:.1f}% | 4P_vs_Rand={ev4_r0['win_rate']*100:.1f}%"
        )
        overall_heur0 = 0.5 * (ev4_h0["win_rate"] + ev3_h0["win_rate"])
        init_eval = {
            "eval_4p_heur_wr": ev4_h0["win_rate"],
            "eval_3p_heur_wr": ev3_h0["win_rate"],
            "eval_overall_heur_wr": overall_heur0,
            "eval_4p_rand_wr": ev4_r0["win_rate"],
            "eval_4p_heur_vp": ev4_h0["avg_learner_vp"],
            "eval_4p_heur_turns": ev4_h0["avg_turns"],
            "eval_4p_heur_brier": ev4_h0["brier"],
        }
        append_jsonl(
            metrics_path,
            {
                "update": 0,
                "steps": 0,
                "elapsed_sec": 0.0,
                **init_eval,
            },
        )
        if overall_heur0 > best_eval_wr:
            best_eval_wr = overall_heur0
            last_eval = init_eval
            _save_checkpoint(out_dir / "best.pt", arch_name, model_cfg, actor, critic, cfg, 0, init_eval)

    t_start = time.perf_counter()

    for update in range(1, total_updates + 1):
        elapsed = time.perf_counter() - t_start
        if cfg.max_wall_seconds > 0.0 and elapsed >= cfg.max_wall_seconds:
            break

        frac = (
            min(1.0, elapsed / cfg.max_wall_seconds)
            if cfg.max_wall_seconds > 0.0
            else min(1.0, update / float(total_updates))
        )
        cur_lr = cosine_schedule(cfg.lr_start, cfg.lr_end, frac)
        cur_gamma = cosine_schedule(cfg.gamma_start, cfg.gamma_end, frac)
        cur_ent = cosine_schedule(cfg.ent_coef_start, cfg.ent_coef_end, frac)
        cur_vp_shaping = linear_anneal(cfg.vp_shaping_start, cfg.vp_shaping_end, frac, cfg.vp_shaping_zero_frac)

        optimizer.param_groups[0]["lr"] = cur_lr
        if critic is not None:
            optimizer.param_groups[1]["lr"] = cur_lr * cfg.critic_lr_mult

        # --- Rollout Collection ---
        actor.eval()
        if critic is not None:
            critic.eval()
        buf.reset()

        roll_t0 = time.perf_counter()
        ep_done_count = 0
        ep_nat_win_count = 0
        # Pick ONE historical snapshot per rollout for a single fast batched GPU forward pass (3x faster!)
        active_hist_model = league_pool[int(rng.integers(0, len(league_pool)))] if len(league_pool) > 0 else None

        with torch.no_grad():
            for _step in range(cfg.rollout_steps):
                acting = obs["acting_players"].copy()
                lc = obs["legal_counts"].copy()
                is_learner = (env_modes == MATCH_SELF_PLAY) | (acting == env_learner_seats)
                is_hist_opp = (~is_learner) & (env_modes == MATCH_HISTORICAL) & (active_hist_model is not None)
                is_heur_opp = (~is_learner) & (~is_hist_opp)

                chosen = np.zeros(cfg.num_envs, dtype=np.int32)
                log_probs_np = np.zeros(cfg.num_envs, dtype=np.float32)
                values_np = np.zeros(cfg.num_envs, dtype=np.float32)
                aux_values_np = np.zeros(cfg.num_envs, dtype=np.float32)

                # 1. Learner forward pass (on learner-controlled envs)
                if bool(is_learner.any()):
                    l_idx = np.flatnonzero(is_learner)
                    max_k = max(1, int(lc[l_idx].max()))
                    pub_l = {}
                    for key in ("hex_cat", "hex_dense", "vtx_cat", "vtx_dense", "edge_cat", "edge_dense",
                                "player_cat", "player_dense", "hist_cat", "hist_dense", "hist_mask",
                                "global_cat", "global_dense", "act_cat", "act_dense", "legal_mask"):
                        arr = obs[key]
                        if key in ("act_cat", "act_dense", "legal_mask"):
                            pub_l[key] = torch.as_tensor(arr[l_idx, :max_k], device=device)
                        else:
                            pub_l[key] = torch.as_tensor(arr[l_idx], device=device)
                    full_l = (
                        {key: torch.as_tensor(obs["full"][key][l_idx], device=device) for key in obs["full"]}
                        if use_asymmetric_critic
                        else None
                    )
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        out_l = actor(pub_l)
                        val_l = critic(pub_l, full_l) if (critic is not None and full_l is not None) else out_l.value
                    acts_l, lp_l, _ent_l = masked_categorical_stats(out_l.logits, pub_l["legal_mask"])
                    chosen[l_idx] = acts_l.cpu().numpy()
                    log_probs_np[l_idx] = lp_l.cpu().numpy()
                    values_np[l_idx] = val_l.float().cpu().numpy()
                    aux_values_np[l_idx] = out_l.value.float().cpu().numpy()

                # 2. Historical league opponents (single batched forward pass!)
                if bool(is_hist_opp.any()) and active_hist_model is not None:
                    s_idx = np.flatnonzero(is_hist_opp)
                    max_k = max(1, int(lc[s_idx].max()))
                    pub_s = {}
                    for key in ("hex_cat", "hex_dense", "vtx_cat", "vtx_dense", "edge_cat", "edge_dense",
                                "player_cat", "player_dense", "hist_cat", "hist_dense", "hist_mask",
                                "global_cat", "global_dense", "act_cat", "act_dense", "legal_mask"):
                        arr = obs[key]
                        if key in ("act_cat", "act_dense", "legal_mask"):
                            pub_s[key] = torch.as_tensor(arr[s_idx, :max_k], device=device)
                        else:
                            pub_s[key] = torch.as_tensor(arr[s_idx], device=device)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        out_s = active_hist_model(pub_s)
                    acts_s, _, _ = masked_categorical_stats(out_s.logits, pub_s["legal_mask"])
                    chosen[s_idx] = acts_s.cpu().numpy()

                # 3. Strong Heuristic Anchor opponents (Numba parallel kernel!)
                if bool(is_heur_opp.any()):
                    tie_seeds = rng.integers(0, 2**31 - 1, size=cfg.num_envs, dtype=np.uint32)
                    choose_heuristic_batch_kernel(
                        env.bufs.state_i16,
                        env.bufs.legal_actions,
                        lc,
                        is_heur_opp,
                        tie_seeds,
                        chosen,
                    )

                # CRITICAL: record state s_t & policy stats into rollout buffer BEFORE `env.step()`
                # overwrites `BatchCatanEnv`'s preallocated observation buffers in-place!
                slot_idx = buf.add_pre_step(
                    obs=obs,
                    acting_players=acting,
                    is_learner=is_learner,
                    actions=chosen,
                    log_probs=log_probs_np,
                    values=values_np,
                    aux_values=aux_values_np,
                )

                next_obs, dones, winners = env.step(chosen)
                next_vps = _snapshot_all_vps(env.bufs.state_i16)
                # Signed potential-based VP delta prevents Longest Road / Largest Army farming
                vp_delta = np.where(dones[:, None], 0.0, next_vps - prev_vps)

                buf.add_post_step(
                    idx=slot_idx,
                    dones=dones,
                    winners=winners,
                    step_vp_delta=vp_delta,
                )

                # Re-sample league roles on any reset env
                if bool(dones.any()):
                    d_idx = np.flatnonzero(dones)
                    ep_done_count += int(d_idx.size)
                    ep_nat_win_count += int((winners[d_idx] >= 0).sum())
                    new_m, new_ls, new_ps = _assign_league_modes(
                        int(d_idx.size), rng, cfg.league_self_frac, cfg.league_hist_frac, len(league_pool)
                    )
                    env_modes[d_idx] = new_m
                    env_pcs[d_idx] = env.bufs.state_i16[d_idx, S_NUM_PLAYERS]
                    env_learner_seats[d_idx] = (new_ls % env_pcs[d_idx]).astype(np.int16)
                    env_pool_slots[d_idx] = new_ps

                obs = next_obs
                prev_vps = next_vps
                global_steps += cfg.num_envs

            # Bootstrap value at horizon T
            pub_t, full_t = split_catan_obs_to_tensors(obs, device, include_full=use_asymmetric_critic)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out_t = actor(pub_t)
                boot_v = critic(pub_t, full_t) if (critic is not None and full_t is not None) else out_t.value
            boot_v_np = boot_v.float().cpu().numpy()

        roll_dt = time.perf_counter() - roll_t0
        gae_stats = buf.compute_multi_agent_gae(
            bootstrap_values=boot_v_np,
            bootstrap_actors=obs["acting_players"],
            gamma=cur_gamma,
            gae_lambda=cfg.gae_lambda,
            vp_shaping_coef=cur_vp_shaping,
        )

        # --- PPO Optimization ---
        actor.train()
        if critic is not None:
            critic.train()

        opt_t0 = time.perf_counter()
        pg_losses: list[float] = []
        vf_losses: list[float] = []
        wp_losses: list[float] = []
        ents: list[float] = []
        kls: list[float] = []
        clip_fracs: list[float] = []
        early_kl_stop = False

        for _epoch in range(cfg.ppo_epochs):
            if early_kl_stop:
                break
            for mb in buf.iter_minibatches(cfg.minibatch_size, device, rng):
                optimizer.zero_grad(set_to_none=True)
                pub_mb = mb["pub"]
                full_mb = mb["full"]
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = actor(pub_mb)
                    val_pred = critic(pub_mb, full_mb) if (critic is not None and full_mb is not None) else out.value

                _, new_logp, entropy = masked_categorical_stats(out.logits, pub_mb["legal_mask"], mb["actions"])
                log_ratio = new_logp - mb["old_log_probs"]
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))

                adv = mb["advantages"]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).mean()

                # Clipped value loss
                ret = mb["returns"]
                old_v = mb["old_values"]
                v_clipped = old_v + (val_pred - old_v).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                vf_loss = 0.5 * torch.max((val_pred - ret) ** 2, (v_clipped - ret) ** 2).mean()

                # Auxiliary public value head loss when using asymmetric critic
                aux_v_loss = torch.zeros((), device=device)
                if critic is not None and cfg.aux_vf_coef > 0.0:
                    aux_v_loss = 0.5 * ((out.value - ret) ** 2).mean()

                # Calibrated win-prob BCE loss on finished-episode transitions
                wp_loss = torch.zeros((), device=device)
                w_valid = mb["win_target_valid"]
                if bool(w_valid.any()):
                    wp_loss = F.binary_cross_entropy_with_logits(
                        out.win_logit[w_valid], mb["win_targets"][w_valid]
                    )

                # Optional frozen teacher KL anchor
                kl_anchor_loss = torch.zeros((), device=device)
                if teacher is not None and cfg.kl_anchor_coef > 0.0:
                    with torch.no_grad():
                        t_out = teacher(pub_mb)
                    lm = pub_mb["legal_mask"]
                    s_lp = F.log_softmax(out.logits.float().masked_fill(~lm, -1e9), dim=-1)
                    t_p = F.softmax(t_out.logits.float().masked_fill(~lm, -1e9), dim=-1) * lm.float()
                    t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    t_lp = torch.log(t_p.clamp_min(1e-12))
                    kl_anchor_loss = torch.where(lm, t_p * (t_lp - s_lp), torch.zeros_like(t_p)).sum(dim=-1).mean()

                # Elder Seals Phase 2B entropy guard: zero entropy bonus whenever entropy exceeds ent_guard!
                mean_ent = entropy.mean()
                eff_ent_coef = cur_ent if float(mean_ent.item()) < cfg.ent_guard else 0.0

                # Critic warmup right after BC or warm-start prevents value-distribution shock from destabilizing policy!
                pg_weight = (
                    0.0
                    if ((cfg.bc_warmup_iters > 0 or bool(cfg.init_actor)) and update <= cfg.critic_warmup_updates)
                    else 1.0
                )
                loss = (
                    pg_weight * pg_loss
                    + cfg.vf_coef * vf_loss
                    + cfg.aux_vf_coef * aux_v_loss
                    + cfg.win_prob_coef * wp_loss
                    + cfg.kl_anchor_coef * kl_anchor_loss
                    - pg_weight * eff_ent_coef * mean_ent
                )

                assert torch.isfinite(loss), f"Non-finite PPO loss at update {update}!"
                loss.backward()
                all_params = list(actor.parameters()) + (list(critic.parameters()) if critic is not None else [])
                nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item())
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                wp_losses.append(float(wp_loss.item()))
                ents.append(float(mean_ent.item()))
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)

                if cfg.target_kl > 0.0 and approx_kl > 1.5 * cfg.target_kl:
                    early_kl_stop = True
                    break

        opt_dt = time.perf_counter() - opt_t0
        sps = steps_per_update / max(roll_dt + opt_dt, 1e-6)

        # Update historical league snapshot pool periodically
        if update % cfg.league_snapshot_interval == 0:
            snap = copy.deepcopy(actor).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            league_pool.append(snap)

        if update % cfg.log_interval == 0 or update == 1:
            rec = {
                "update": update,
                "steps": global_steps,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "sps": round(sps, 1),
                "roll_sec": round(roll_dt, 2),
                "opt_sec": round(opt_dt, 2),
                "lr": cur_lr,
                "ent_coef": cur_ent,
                "vp_shaping": cur_vp_shaping,
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "wp_loss": float(np.mean(wp_losses)) if wp_losses else 0.0,
                "entropy": float(np.mean(ents)) if ents else 0.0,
                "approx_kl": float(np.mean(kls)) if kls else 0.0,
                "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "ep_done": ep_done_count,
                "ep_nat_wins": ep_nat_win_count,
                "learner_steps": int(gae_stats["learner_steps"]),
                "league_pool": len(league_pool),
            }
            append_jsonl(metrics_path, rec)
            print(
                f"u={update:04d} steps={global_steps:9,d} sps={sps:7,.0f} "
                f"(roll={roll_dt:.2f}s opt={opt_dt:.2f}s) "
                f"ent={rec['entropy']:.3f} kl={rec['approx_kl']:.4f} "
                f"vf={rec['vf_loss']:.4f} wp={rec['wp_loss']:.3f} "
                f"shp={cur_vp_shaping:.3f} nat_wins={ep_nat_win_count}/{ep_done_count}"
            )

        if cfg.eval_games_per_mode > 0 and update % cfg.eval_interval == 0:
            ev4_h = evaluate_catan_policy(
                actor, device, amp_dtype, 4, "heuristic", cfg.eval_games_per_mode, 91000, cfg.max_episode_steps
            )
            ev3_h = evaluate_catan_policy(
                actor, device, amp_dtype, 3, "heuristic", cfg.eval_games_per_mode, 92000, cfg.max_episode_steps
            )
            ev4_r = evaluate_catan_policy(
                actor, device, amp_dtype, 4, "random", min(32, cfg.eval_games_per_mode), 93000, cfg.max_episode_steps
            )
            overall_heur = 0.5 * (ev4_h["win_rate"] + ev3_h["win_rate"])
            last_eval = {
                "eval_4p_heur_wr": ev4_h["win_rate"],
                "eval_3p_heur_wr": ev3_h["win_rate"],
                "eval_overall_heur_wr": overall_heur,
                "eval_4p_rand_wr": ev4_r["win_rate"],
                "eval_4p_heur_vp": ev4_h["avg_learner_vp"],
                "eval_4p_heur_turns": ev4_h["avg_turns"],
                "eval_4p_heur_brier": ev4_h["brier"],
            }
            print(
                f"  [EVAL u={update:04d} | {time.perf_counter()-t_start:.0f}s] "
                f"4P_vs_Heur={ev4_h['win_rate']*100:.1f}% (VP={ev4_h['avg_learner_vp']:.2f}, T={ev4_h['avg_turns']:.0f}, Brier={ev4_h['brier']:.3f}) | "
                f"3P_vs_Heur={ev3_h['win_rate']*100:.1f}% | 4P_vs_Rand={ev4_r['win_rate']*100:.1f}%"
            )
            append_jsonl(
                metrics_path,
                {"update": update, "steps": global_steps, "elapsed_sec": round(time.perf_counter() - t_start, 1), **last_eval},
            )
            if overall_heur > best_eval_wr:
                best_eval_wr = overall_heur
                _save_checkpoint(out_dir / "best.pt", arch_name, model_cfg, actor, critic, cfg, global_steps, last_eval)

        if update % cfg.save_interval == 0:
            _save_checkpoint(out_dir / "latest.pt", arch_name, model_cfg, actor, critic, cfg, global_steps, last_eval)

    # Final eval + save
    if cfg.eval_games_per_mode > 0:
        ev4_hf = evaluate_catan_policy(
            actor, device, amp_dtype, 4, "heuristic", cfg.eval_games_per_mode, 94000, cfg.max_episode_steps
        )
        ev3_hf = evaluate_catan_policy(
            actor, device, amp_dtype, 3, "heuristic", cfg.eval_games_per_mode, 95000, cfg.max_episode_steps
        )
        ev4_rf = evaluate_catan_policy(
            actor, device, amp_dtype, 4, "random", cfg.eval_games_per_mode, 96000, cfg.max_episode_steps
        )
        final_eval = {
            "eval_4p_heur_wr": ev4_hf["win_rate"],
            "eval_3p_heur_wr": ev3_hf["win_rate"],
            "eval_overall_heur_wr": 0.5 * (ev4_hf["win_rate"] + ev3_hf["win_rate"]),
            "eval_4p_rand_wr": ev4_rf["win_rate"],
            "eval_4p_heur_vp": ev4_hf["avg_learner_vp"],
            "eval_4p_heur_turns": ev4_hf["avg_turns"],
            "eval_4p_heur_brier": ev4_hf["brier"],
        }
    else:
        final_eval = {"eval_overall_heur_wr": 0.0}
    _save_checkpoint(out_dir / "latest.pt", arch_name, model_cfg, actor, critic, cfg, global_steps, final_eval)
    if final_eval["eval_overall_heur_wr"] >= best_eval_wr:
        best_eval_wr = final_eval["eval_overall_heur_wr"]
        _save_checkpoint(out_dir / "best.pt", arch_name, model_cfg, actor, critic, cfg, global_steps, final_eval)

    summary = {
        "mode": cfg.mode,
        "arch": arch_name,
        "total_steps": global_steps,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_overall_heur_wr": best_eval_wr,
        "final_eval": final_eval,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}")
    return summary


def _save_checkpoint(
    path: Path,
    arch_name: str,
    model_cfg: Any,
    actor: nn.Module,
    critic: nn.Module | None,
    train_cfg: CatanPPOConfig,
    global_steps: int,
    eval_metrics: dict[str, float],
) -> None:
    payload: dict[str, Any] = {
        "arch": arch_name,
        "model_config": model_cfg.to_dict(),
        "actor_state_dict": actor.state_dict(),
        "train_config": asdict(train_cfg),
        "global_steps": global_steps,
        "eval_metrics": eval_metrics,
    }
    if critic is not None:
        payload["critic_state_dict"] = critic.state_dict()
    torch.save(payload, path)


def parse_args(argv: list[str] | None = None) -> CatanPPOConfig:
    p = argparse.ArgumentParser(description="Isles of Casco Asymmetric Self-Play League PPO Trainer")
    p.add_argument("--preset", type=str, default="custom", choices=["custom", *CATAN_PRESET_OVERRIDES.keys()])
    p.add_argument("--mode", type=str, default=None, choices=["flagship", "student_polish", "student_solo"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--amp", type=str, default=None, choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--max-wall-seconds", type=float, default=None)
    p.add_argument("--ppo-epochs", type=int, default=None)
    p.add_argument("--minibatch-size", type=int, default=None)
    p.add_argument("--lr-start", type=float, default=None)
    p.add_argument("--lr-end", type=float, default=None)
    p.add_argument("--ent-coef-start", type=float, default=None)
    p.add_argument("--ent-coef-end", type=float, default=None)
    p.add_argument("--ent-guard", type=float, default=None)
    p.add_argument("--vp-shaping-start", type=float, default=None)
    p.add_argument("--vp-shaping-zero-frac", type=float, default=None)
    p.add_argument("--league-self-frac", type=float, default=None)
    p.add_argument("--league-hist-frac", type=float, default=None)
    p.add_argument("--league-heur-frac", type=float, default=None)
    p.add_argument("--kl-anchor-coef", type=float, default=None)
    p.add_argument("--bc-warmup-iters", type=int, default=None)
    p.add_argument("--bc-label-smoothing", type=float, default=None)
    p.add_argument("--bc-lr", type=float, default=None)
    p.add_argument("--init-actor", type=str, default=None)
    p.add_argument("--init-critic", type=str, default=None)
    p.add_argument("--teacher-ckpt", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-games-per-mode", type=int, default=None)
    args = p.parse_args(argv)

    base = asdict(CatanPPOConfig())
    if args.preset != "custom":
        base.update(CATAN_PRESET_OVERRIDES[args.preset])
        base["preset"] = args.preset

    for field in dataclasses.fields(CatanPPOConfig):
        val = getattr(args, field.name, None)
        if val is not None:
            base[field.name] = val
    if args.output_dir is not None:
        base["metrics_path"] = str(Path(args.output_dir) / "metrics.jsonl")
    return CatanPPOConfig(**base)


if __name__ == "__main__":
    train_catan_ppo(parse_args())
