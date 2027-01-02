"""V2 Asymmetric Actor-Critic PPO, Omniscient Oracle, and Student Polish Trainer.

Supports three unified training modes on the locked V2 featurization contract:
- ``flagship``: Asymmetric PPO pairing ``FlagshipPublicTransformer`` (strictly public
  actor, ~16.1M params) with ``FullStateCriticV2`` (privileged 64-token critic, ~8.9M
  params) so the public policy learns from low-variance full-deck credit assignment.
- ``omniscient``: Full-state PPO on ``OmniscientOracleV2`` (~16.9M params) with direct
  warm-start from ``FlagshipPublicTransformer`` + ``FullStateCriticV2``, plus supervised
  Turn-0 winnability oracle calibration.
- ``student_polish``: Asymmetric-Critic PPO polish for distilled ``CPUStudentV2`` or
  ``LoopedCPUStudentV2`` with optional frozen-teacher KL anchor.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping
from torch import Tensor


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.model.cpu_student_v2 import CPUStudentV2, CPUStudentV2Config, LoopedCPUStudentV2  # noqa: E402
from rl.model.flagship_v2 import (  # noqa: E402
    FlagshipPublicTransformer,
    FlagshipV2Config,
    FullStateCriticV2,
    OmniscientOracleV2,
)
from rl.model.policy import MASKED_LOGIT_FILL, masked_categorical_stats  # noqa: E402
from rl.train.rollout_buffer_v2 import RolloutBufferV2, split_obs_v2_to_tensors  # noqa: E402
from rl.train.train_ppo import (  # noqa: E402
    CurriculumStage,
    DIFFICULTY_NAMES,
    LOSS_REASON_NAMES,
    append_jsonl,
    cosine_schedule,
    resolve_device_and_amp,
    select_curriculum_stage,
    summarize_episodes,
)


@dataclass(frozen=True)
class V2PPOConfig:
    """Hyperparameters and runtime controls for V2 PPO training."""

    mode: str = "flagship"  # flagship | omniscient | student_polish | student_solo
    student_arch: str = "cpu_student"  # cpu_student | looped_student (for student_polish)
    preset: str = "custom"
    device: str = "auto"
    amp: str = "bf16"
    compile_model: bool = False
    seed: int = 42

    # Rollout & batch sizing
    num_envs: int = 128
    rollout_steps: int = 64
    total_steps: int = 2_000_000
    max_wall_seconds: float = 0.0
    ppo_epochs: int = 4
    minibatch_size: int = 256
    grad_accum_steps: int = 2

    # Optimization & PPO
    lr_start: float = 2.5e-4
    lr_end: float = 2.0e-5
    critic_lr_mult: float = 1.25
    weight_decay: float = 1e-4
    gamma_start: float = 0.995
    gamma_end: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    aux_vf_coef: float = 0.25
    win_prob_coef: float = 0.25
    turn0_win_coef: float = 0.75
    kl_anchor_coef: float = 0.0
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.002
    ent_guard: float = 0.65
    max_grad_norm: float = 0.5
    target_kl: float = 0.035

    # Optional convergence plateau early stopping (0 = disabled)
    early_stop_patience: int = 0
    early_stop_min_sec: float = 0.0
    early_stop_min_delta: float = 0.005

    # Annealed shaping schedule
    shaping_start: float = 1.0
    shaping_end: float = 0.0
    shaping_hold_frac: float = 0.30
    shaping_zero_frac: float = 0.65

    # Curriculum
    curriculum: str = "gh200_full"
    auto_advance_forced: bool = True

    # Warm-start / initialization checkpoints
    warm_start_from: str = ""
    init_student: str = ""
    init_critic: str = ""
    teacher_ckpt: str = ""
    resume: str = ""

    # Eval & checkpointing
    output_dir: str = "rl/checkpoints/v2_default"
    metrics_path: str = "rl/checkpoints/v2_default/metrics.jsonl"
    log_interval: int = 5
    eval_interval: int = 20
    eval_games_per_diff: int = 48
    run_init_eval: bool = True
    save_interval: int = 40


V2_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    # 12-minute local RTX 4070 Laptop GPU (8 GB VRAM, BF16) pilot verifying Flagship-L + FullStateCriticV2
    "rtx4070_pilot": {
        "mode": "flagship",
        "num_envs": 128,
        "rollout_steps": 64,
        "total_steps": 700_000,
        "max_wall_seconds": 720.0,
        "ppo_epochs": 2,
        "minibatch_size": 256,
        "grad_accum_steps": 1,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 3.0e-4,
        "lr_end": 3.0e-5,
        "ent_coef_start": 0.025,
        "ent_coef_end": 0.003,
        "shaping_start": 1.0,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.45,
        "shaping_zero_frac": 0.85,
        "curriculum": "pilot_v2",
        "log_interval": 3,
        "eval_interval": 12,
        "eval_games_per_diff": 36,
        "save_interval": 20,
        "output_dir": "rl/checkpoints/v2_rtx4070_pilot",
        "metrics_path": "rl/checkpoints/v2_rtx4070_pilot/metrics.jsonl",
    },
    # 3.2-hour GH200 Flagship-L + FullStateCriticV2 run (within 6h budget)
    "gh200_flagship": {
        "mode": "flagship",
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 160_000_000,
        "max_wall_seconds": 11_500.0,
        "ppo_epochs": 3,
        "minibatch_size": 2048,
        "grad_accum_steps": 1,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 3.0e-4,
        "lr_end": 1.5e-5,
        "critic_lr_mult": 1.25,
        "ent_coef_start": 0.025,
        "ent_coef_end": 0.0015,
        "shaping_start": 1.0,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.25,
        "shaping_zero_frac": 0.60,
        "curriculum": "gh200_full",
        "log_interval": 5,
        "eval_interval": 25,
        "eval_games_per_diff": 144,
        "save_interval": 50,
        "output_dir": "rl/checkpoints/v2_gh200_flagship",
        "metrics_path": "rl/checkpoints/v2_gh200_flagship/metrics.jsonl",
    },
    # 1.0-hour GH200 OmniscientOracleV2 warm-started from Flagship-L + FullStateCriticV2
    "gh200_omniscient": {
        "mode": "omniscient",
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 75_000_000,
        "max_wall_seconds": 3_600.0,
        "ppo_epochs": 4,
        "minibatch_size": 2048,
        "grad_accum_steps": 1,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 1.0e-4,
        "lr_end": 1.0e-5,
        "gamma_start": 1.0,
        "gamma_end": 1.0,
        "ent_coef_start": 0.00015,
        "ent_coef_end": 0.00003,
        "shaping_start": 0.02,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.0,
        "shaping_zero_frac": 0.60,
        "turn0_win_coef": 1.0,
        "curriculum": "mixed",
        "log_interval": 5,
        "eval_interval": 20,
        "eval_games_per_diff": 144,
        "save_interval": 40,
        "output_dir": "rl/checkpoints/v2_gh200_omniscient",
        "metrics_path": "rl/checkpoints/v2_gh200_omniscient/metrics.jsonl",
    },
    # 25-minute GH200 Asymmetric-Critic PPO polish on the winning distilled student
    "gh200_student_polish": {
        "mode": "student_polish",
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 45_000_000,
        "max_wall_seconds": 1_500.0,
        "ppo_epochs": 4,
        "minibatch_size": 4096,
        "grad_accum_steps": 1,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 1.5e-4,
        "lr_end": 1.5e-5,
        "gamma_start": 1.0,
        "gamma_end": 1.0,
        "ent_coef_start": 0.00015,
        "ent_coef_end": 0.00003,
        "shaping_start": 0.0,
        "shaping_end": 0.0,
        "kl_anchor_coef": 0.02,
        "curriculum": "mixed",
        "log_interval": 5,
        "eval_interval": 20,
        "eval_games_per_diff": 144,
        "save_interval": 40,
        "output_dir": "rl/checkpoints/v2_gh200_student_polish",
        "metrics_path": "rl/checkpoints/v2_gh200_student_polish/metrics.jsonl",
    },
    # 18-minute GH200 untethered high-speed pure-WR PPO sprint on CPUStudentV2 (own value head, ~25-40k sps)
    "gh200_student_solo": {
        "mode": "student_solo",
        "num_envs": 1024,
        "rollout_steps": 128,
        "total_steps": 80_000_000,
        "max_wall_seconds": 1_080.0,
        "ppo_epochs": 3,
        "minibatch_size": 8192,
        "grad_accum_steps": 1,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 1.5e-4,
        "lr_end": 1.5e-5,
        "gamma_start": 1.0,
        "gamma_end": 1.0,
        "ent_coef_start": 0.00015,
        "ent_coef_end": 0.00003,
        "shaping_start": 0.02,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.0,
        "shaping_zero_frac": 0.65,
        "curriculum": "mixed",
        "log_interval": 5,
        "eval_interval": 20,
        "eval_games_per_diff": 144,
        "save_interval": 40,
        "output_dir": "rl/checkpoints/v2_gh200_suite/student_sprint",
        "metrics_path": "rl/checkpoints/v2_gh200_suite/student_sprint/metrics.jsonl",
    },
}


def get_v2_curriculum_stages(name: str) -> tuple[CurriculumStage, ...]:
    """Return ordered V2 curriculum stages."""
    if name == "mixed":
        return (CurriculumStage("all_mixed", 0.0, DIFFICULTY_NAMES, (2, 3, 4), 4),)
    if name == "intro_only":
        return (CurriculumStage("intro_4g", 0.0, ("introductory",), (2, 3, 4), 4),)
    if name == "pilot_v2":
        return (
            CurriculumStage("intro_2g", 0.0, ("introductory",), (2, 3, 4), 2),
            CurriculumStage("intro_3g", 0.14, ("introductory",), (2, 3, 4), 3),
            CurriculumStage("intro_4g", 0.28, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("intro_std", 0.55, ("introductory", "standard"), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.72, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    if name == "gh200_full":
        return (
            CurriculumStage("intro_2g", 0.0, ("introductory",), (2, 3, 4), 2),
            CurriculumStage("intro_3g", 0.03, ("introductory",), (2, 3, 4), 3),
            CurriculumStage("intro_4g", 0.07, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("intro_std", 0.20, ("introductory", "standard"), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.38, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    raise ValueError(f"Unknown V2 curriculum: {name!r}")


def v2_shaping_schedule(cfg: V2PPOConfig, progress: float) -> float:
    frac = min(1.0, max(0.0, progress))
    if frac <= cfg.shaping_hold_frac:
        return cfg.shaping_start
    if frac >= cfg.shaping_zero_frac:
        return cfg.shaping_end
    span = max(1e-6, cfg.shaping_zero_frac - cfg.shaping_hold_frac)
    decay_t = (frac - cfg.shaping_hold_frac) / span
    return cfg.shaping_start + decay_t * (cfg.shaping_end - cfg.shaping_start)


_V2_CAT_MAX: tuple[tuple[str, int], ...] = (
    ("loc_cat", 24),
    ("inv_cat", 24),
    ("oo_cat", 12),
    ("relic_cat", 12),
    ("folio_cat", 17),
    ("hand_cat", 17),
    ("pdisc_cat", 59),
    ("global_cat", 15),
    ("act_cat", 27),
)


def _diag_log_oob_if_any(obs: Mapping[str, Any], step: int, budget: list[int]) -> None:
    """Fast OOB sentinel: logs exact offending categorical tensor without crashing long runs."""
    if budget[0] <= 0:
        return
    for key, hi in _V2_CAT_MAX:
        arr = obs.get(key)
        if arr is None:
            continue
        mn = int(arr.min())
        mx = int(arr.max())
        if mn < 0 or mx > hi:
            budget[0] -= 1
            print(f"[OOB-DIAG step={step}] key={key} min={mn} max={mx} expected=[0..{hi}]", flush=True)
            if budget[0] <= 0:
                return


def _strip_compile_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {
        (k[10:] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }


def _extract_model_state_dict(ckpt: Mapping[str, Any], preferred_key: str) -> dict[str, Tensor]:
    for key in (preferred_key, "actor_state_dict", "student_state_dict", "model_state_dict"):
        if key in ckpt and isinstance(ckpt[key], Mapping):
            return _strip_compile_prefix(ckpt[key])
    raise KeyError(f"Could not find state dict (preferred={preferred_key!r}) in checkpoint keys: {list(ckpt.keys())}")


@torch.no_grad()
def run_v2_validation(
    actor: nn.Module,
    mode: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    games_per_diff: int = 48,
    seed: int = 999_001,
    auto_advance_forced: bool = True,
) -> dict[str, Any]:
    """Deterministic greedy evaluation on full 4-gate games across all 3 difficulties x 2P/3P/4P."""
    from rl.sim.vec_env import BatchEnvV2

    need_full = mode == "omniscient"
    was_training = actor.training
    actor.eval()

    all_episodes: list[dict[str, Any]] = []
    wp_preds: list[float] = []
    wp_labels: list[float] = []
    t0_preds: list[float] = []
    t0_labels: list[float] = []

    try:
        # Batch all 3 difficulties in one env pass for small smoke evals; keep per-difficulty passes in production.
        diff_groups: tuple[tuple[str, ...], ...] = (
            (DIFFICULTY_NAMES,) if games_per_diff <= 16 else tuple((d,) for d in DIFFICULTY_NAMES)
        )
        for d_idx, diff_group in enumerate(diff_groups):
            target_total = games_per_diff * len(diff_group)
            n_envs = max(1, min(64, target_total))
            env = BatchEnvV2(
                num_envs=n_envs,
                difficulties=diff_group,
                player_counts=(2, 3, 4),
                gates_to_win=4,
                seed=seed + d_idx * 100_003,
                auto_advance_forced=auto_advance_forced,
                include_full=need_full,
                loss_reward=0.0,
            )
            obs = env.reset()
            ep_preds: list[list[float]] = [[] for _ in range(n_envs)]
            ep_t0_pred: list[float | None] = [None for _ in range(n_envs)]
            ep_steps = np.zeros((n_envs,), dtype=np.int32)
            consec_free_trades = np.zeros((n_envs,), dtype=np.int32)
            collected = 0
            max_safety_steps = 800

            while collected < target_total:
                pub_t, full_t = split_obs_v2_to_tensors(obs, device, include_full=need_full)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    if need_full:
                        assert full_t is not None
                        out, t0_logit = actor(pub_t, full_t)
                        t0_prob_np = torch.sigmoid(t0_logit).cpu().numpy()
                    else:
                        out = actor(pub_t)
                        t0_prob_np = None

                logits_masked = out.logits.masked_fill(~pub_t["legal_mask"], MASKED_LOGIT_FILL)  # (b, k)
                actions_t = logits_masked.argmax(dim=-1)  # (b,)
                win_probs_np = torch.sigmoid(out.win_logit).cpu().numpy()  # (b,)
                actions_np = actions_t.cpu().numpy().astype(np.int32)  # (b,)

                # Guard against rare deterministic free-relic ping-pong cycles
                act_dense_np = obs["act_dense"]  # (b, k, 20)
                legal_mask_np = obs["legal_mask"]  # (b, k)
                b_ar = np.arange(n_envs)
                is_free_rel = act_dense_np[b_ar, actions_np, 19] > 0.5
                consec_free_trades = np.where(is_free_rel, consec_free_trades + 1, 0)
                stuck = np.flatnonzero(consec_free_trades >= 4)
                if stuck.size > 0:
                    logits_cpu = logits_masked.cpu().numpy()
                    for ei in stuck:
                        non_free = legal_mask_np[ei] & (act_dense_np[ei, :, 19] <= 0.5)
                        if bool(non_free.any()):
                            masked_l = np.where(non_free, logits_cpu[ei], -1e9)
                            actions_np[ei] = int(np.argmax(masked_l))
                            consec_free_trades[ei] = 0

                for ei in range(n_envs):
                    if ep_steps[ei] == 0 and t0_prob_np is not None:
                        ep_t0_pred[ei] = float(t0_prob_np[ei])
                    ep_preds[ei].append(float(win_probs_np[ei]))

                obs, _, _, dones, info = env.step(actions_np)
                ep_steps += 1
                if bool(dones.any()):
                    consec_free_trades[dones] = 0
                    ep_steps[dones] = 0

                for ep in info.get("finished_episodes", []):
                    ei = int(ep["env_idx"])
                    if collected < target_total:
                        all_episodes.append(dict(ep))
                        outcome = 1.0 if bool(ep["won"]) else 0.0
                        for p_val in ep_preds[ei]:
                            wp_preds.append(p_val)
                            wp_labels.append(outcome)
                        if ep_t0_pred[ei] is not None:
                            t0_preds.append(ep_t0_pred[ei])
                            t0_labels.append(outcome)
                        collected += 1
                    ep_preds[ei].clear()
                    ep_t0_pred[ei] = None

                if int(ep_steps.max()) >= max_safety_steps:
                    break
    finally:
        if was_training:
            actor.train()

    summary = summarize_episodes(all_episodes)
    brier = (
        float(np.mean((np.asarray(wp_preds, dtype=np.float64) - np.asarray(wp_labels, dtype=np.float64)) ** 2))
        if wp_preds
        else 0.0
    )
    summary["win_prob_brier"] = round(brier, 5)
    if t0_preds:
        t0_brier = float(
            np.mean((np.asarray(t0_preds, dtype=np.float64) - np.asarray(t0_labels, dtype=np.float64)) ** 2)
        )
        summary["turn0_brier"] = round(t0_brier, 5)
    return summary


def save_v2_checkpoint(
    path: Path,
    mode: str,
    actor: nn.Module,
    critic: nn.Module | None,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer | None,
    train_cfg: V2PPOConfig,
    step: int,
    update: int,
    best_val_score: float,
    val_metrics: Mapping[str, Any],
) -> None:
    """Atomically save a V2 PPO checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    actor_raw = getattr(actor, "_orig_mod", actor)
    critic_raw = getattr(critic, "_orig_mod", critic) if critic is not None else None
    payload: dict[str, Any] = {
        "format": "elder_seals_v2_ppo",
        "mode": mode,
        "student_arch": train_cfg.student_arch if mode in ("student_polish", "student_solo") else "",
        "model_config": asdict(actor_raw.config),
        "critic_config": asdict(critic_raw.config) if critic_raw is not None else None,
        "train_config": asdict(train_cfg),
        "actor_state_dict": actor_raw.state_dict(),
        "critic_state_dict": critic_raw.state_dict() if critic_raw is not None else None,
        "actor_opt_state_dict": actor_opt.state_dict(),
        "critic_opt_state_dict": critic_opt.state_dict() if critic_opt is not None else None,
        "step": step,
        "update": update,
        "best_val_score": best_val_score,
        "val_metrics": dict(val_metrics),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train_v2(
    cfg: V2PPOConfig,
    flagship_cfg: FlagshipV2Config | None = None,
    student_cfg: CPUStudentV2Config | None = None,
) -> dict[str, Any]:
    """Run the V2 PPO training loop across flagship, omniscient, or student_polish modes."""
    from rl.sim.vec_env import BatchEnvV2

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device, amp_dtype = resolve_device_and_amp(cfg.device, cfg.amp)
    use_grad_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    # Build models according to mode
    critic: FullStateCriticV2 | None = None
    teacher_anchor: FlagshipPublicTransformer | None = None
    include_full = cfg.mode != "student_solo"

    if cfg.mode == "flagship":
        f_cfg = flagship_cfg if flagship_cfg is not None else FlagshipV2Config()
        actor: nn.Module = FlagshipPublicTransformer(f_cfg).to(device)
        critic = FullStateCriticV2(f_cfg).to(device)
        if cfg.warm_start_from:
            ws_ckpt = torch.load(cfg.warm_start_from, map_location="cpu", weights_only=False)
            actor.load_state_dict(_extract_model_state_dict(ws_ckpt, "actor_state_dict"))
            if ws_ckpt.get("critic_state_dict") is not None:
                critic.load_state_dict(_strip_compile_prefix(ws_ckpt["critic_state_dict"]))
            print(f"[WARM-START] Loaded Flagship-L + FullStateCriticV2 weights from {cfg.warm_start_from}", flush=True)
    elif cfg.mode == "omniscient":
        if flagship_cfg is not None:
            f_cfg = flagship_cfg
        elif cfg.warm_start_from:
            ws_meta = torch.load(cfg.warm_start_from, map_location="cpu", weights_only=False)
            f_cfg = FlagshipV2Config(**ws_meta.get("model_config", {}))
        else:
            f_cfg = FlagshipV2Config()
        actor = OmniscientOracleV2(f_cfg).to(device)
        if cfg.warm_start_from:
            ws_ckpt = torch.load(cfg.warm_start_from, map_location="cpu", weights_only=False)
            flag_sd = _extract_model_state_dict(ws_ckpt, "actor_state_dict")
            crit_sd = (
                _strip_compile_prefix(ws_ckpt["critic_state_dict"])
                if ws_ckpt.get("critic_state_dict") is not None
                else None
            )
            ws_info = actor.load_warm_start(flag_sd, crit_sd)
            print(f"[WARM-START] Loaded OmniscientOracleV2 from {cfg.warm_start_from}: {ws_info}", flush=True)
    elif cfg.mode == "student_polish":
        if student_cfg is not None:
            s_cfg = student_cfg
        elif cfg.init_student:
            st_meta = torch.load(cfg.init_student, map_location="cpu", weights_only=False)
            s_cfg = CPUStudentV2Config(**st_meta.get("model_config", {}))
        else:
            s_cfg = CPUStudentV2Config()
        if cfg.student_arch == "looped_student":
            actor = LoopedCPUStudentV2(s_cfg).to(device)
        else:
            actor = CPUStudentV2(s_cfg).to(device)
        if cfg.init_student:
            st_ckpt = torch.load(cfg.init_student, map_location="cpu", weights_only=False)
            actor.load_state_dict(_extract_model_state_dict(st_ckpt, "student_state_dict"))
            print(f"[INIT] Loaded student weights from {cfg.init_student}", flush=True)

        if flagship_cfg is not None:
            f_cfg = flagship_cfg
        elif cfg.init_critic:
            cr_meta = torch.load(cfg.init_critic, map_location="cpu", weights_only=False)
            f_cfg = FlagshipV2Config(**(cr_meta.get("critic_config") or cr_meta.get("model_config") or {}))
        else:
            f_cfg = FlagshipV2Config()
        critic = FullStateCriticV2(f_cfg).to(device)
        if cfg.init_critic:
            cr_ckpt = torch.load(cfg.init_critic, map_location="cpu", weights_only=False)
            if cr_ckpt.get("critic_state_dict") is not None:
                critic.load_state_dict(_strip_compile_prefix(cr_ckpt["critic_state_dict"]))
                print(f"[INIT] Loaded FullStateCriticV2 from {cfg.init_critic}", flush=True)

        if cfg.kl_anchor_coef > 0.0 and cfg.teacher_ckpt:
            t_ckpt = torch.load(cfg.teacher_ckpt, map_location="cpu", weights_only=False)
            t_cfg = FlagshipV2Config(**t_ckpt.get("model_config", {}))
            teacher_anchor = FlagshipPublicTransformer(t_cfg).to(device)
            teacher_anchor.load_state_dict(_extract_model_state_dict(t_ckpt, "actor_state_dict"))
            teacher_anchor.eval()
            for p in teacher_anchor.parameters():
                p.requires_grad_(False)
            print(f"[KL-ANCHOR] Loaded frozen Flagship teacher from {cfg.teacher_ckpt}", flush=True)
    elif cfg.mode == "student_solo":
        if student_cfg is not None:
            s_cfg = student_cfg
        elif cfg.init_student:
            st_meta = torch.load(cfg.init_student, map_location="cpu", weights_only=False)
            s_cfg = CPUStudentV2Config(**st_meta.get("model_config", {}))
        else:
            s_cfg = CPUStudentV2Config()
        if cfg.student_arch == "looped_student":
            actor = LoopedCPUStudentV2(s_cfg).to(device)
        else:
            actor = CPUStudentV2(s_cfg).to(device)
        if cfg.init_student:
            st_ckpt = torch.load(cfg.init_student, map_location="cpu", weights_only=False)
            actor.load_state_dict(_extract_model_state_dict(st_ckpt, "student_state_dict"))
            print(f"[INIT] Loaded untethered student_solo weights from {cfg.init_student}", flush=True)
    else:
        raise ValueError(f"Unknown V2 training mode: {cfg.mode!r}")

    def _make_adamw(params: Any, lr_val: float) -> torch.optim.AdamW:
        if device.type == "cuda":
            try:
                return torch.optim.AdamW(params, lr=lr_val, weight_decay=cfg.weight_decay, eps=1e-5, fused=True)
            except TypeError:
                pass
        return torch.optim.AdamW(params, lr=lr_val, weight_decay=cfg.weight_decay, eps=1e-5)

    actor_opt = _make_adamw(actor.parameters(), cfg.lr_start)
    critic_opt = _make_adamw(critic.parameters(), cfg.lr_start * cfg.critic_lr_mult) if critic is not None else None

    global_step = 0
    start_update = 0
    best_val_score = -1.0

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        actor.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))
        if critic is not None and ckpt.get("critic_state_dict") is not None:
            critic.load_state_dict(_strip_compile_prefix(ckpt["critic_state_dict"]))
        if "actor_opt_state_dict" in ckpt:
            actor_opt.load_state_dict(ckpt["actor_opt_state_dict"])
        if critic_opt is not None and ckpt.get("critic_opt_state_dict") is not None:
            critic_opt.load_state_dict(ckpt["critic_opt_state_dict"])
        global_step = int(ckpt.get("step", 0))
        start_update = int(ckpt.get("update", 0))
        best_val_score = float(ckpt.get("best_val_score", -1.0))
        print(f"[RESUME] Resumed from {cfg.resume} at step={global_step:,} update={start_update}", flush=True)

    if cfg.compile_model and hasattr(torch, "compile") and device.type == "cuda":
        actor = torch.compile(actor, dynamic=True)  # type: ignore[assignment]
        if critic is not None:
            critic = torch.compile(critic, dynamic=True)  # type: ignore[assignment]

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = Path(cfg.metrics_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)

    stages = get_v2_curriculum_stages(cfg.curriculum)
    active_stage = select_curriculum_stage(stages, 0.0)
    env = BatchEnvV2(
        num_envs=cfg.num_envs,
        difficulties=active_stage.difficulties,
        player_counts=active_stage.player_counts,
        gates_to_win=active_stage.gates_to_win,
        seed=cfg.seed,
        auto_advance_forced=cfg.auto_advance_forced,
        shaping_gamma=cfg.gamma_start,
        include_full=include_full,
        loss_reward=0.0,
    )
    obs = env.reset()

    buffer = RolloutBufferV2(
        rollout_steps=cfg.rollout_steps,
        num_envs=cfg.num_envs,
        include_full=include_full,
    )
    buffer.notify_env_reset()

    steps_per_update = cfg.num_envs * cfg.rollout_steps
    total_updates = max(1, math.ceil(cfg.total_steps / steps_per_update))

    actor_params = sum(p.numel() for p in actor.parameters())
    critic_params = sum(p.numel() for p in critic.parameters()) if critic is not None else 0
    print(
        f"[V2-PPO] mode={cfg.mode} device={device} amp={amp_dtype} "
        f"actor={actor_params:,} critic={critic_params:,} "
        f"envs={cfg.num_envs} T={cfg.rollout_steps} mb={cfg.minibatch_size}x{cfg.grad_accum_steps} "
        f"curriculum={cfg.curriculum} target_steps={cfg.total_steps:,} max_sec={cfg.max_wall_seconds:.0f}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    recent_episodes: deque[dict[str, Any]] = deque(maxlen=1000)
    total_games_completed = 0
    val_history: list[dict[str, Any]] = []

    if cfg.run_init_eval:
        init_val = run_v2_validation(
            actor=actor,
            mode=cfg.mode,
            device=device,
            amp_dtype=amp_dtype,
            games_per_diff=cfg.eval_games_per_diff,
            seed=cfg.seed + 900_000,
            auto_advance_forced=cfg.auto_advance_forced,
        )
        last_val_metrics = init_val
        val_history.append({"step": global_step, "elapsed_sec": 0.0, **init_val})
        # When warm-starting Flagship/Student, anchor best_val_score at step-0 baseline so best.pt only improves!
        if cfg.warm_start_from or cfg.init_student:
            init_score = float(init_val["win_rate"]) + 1e-4 * float(init_val["avg_gates_sealed"])
            if init_score > best_val_score:
                best_val_score = init_score
                save_v2_checkpoint(
                    out_dir / "best.pt",
                    cfg.mode,
                    actor,
                    critic,
                    actor_opt,
                    critic_opt,
                    cfg,
                    global_step,
                    start_update,
                    best_val_score,
                    init_val,
                )
        print(
            f"[VAL step=0] overall_wr={init_val['win_rate']*100:.1f}% "
            f"by_diff={init_val['win_rate_by_difficulty']} "
            f"gates={init_val['avg_gates_sealed']:.2f} turns={init_val['avg_turns']:.1f} "
            f"brier={init_val['win_prob_brier']:.4f}",
            flush=True,
        )
        append_jsonl(
            metrics_file,
            {"event": "validation", "mode": cfg.mode, "step": global_step, "update": start_update, "elapsed_sec": 0.0, **init_val},
        )
    else:
        init_val = {"win_rate": 0.0, "avg_gates_sealed": 0.0, "avg_turns": 0.0, "win_prob_brier": 0.25}
        last_val_metrics = init_val

    prev_ent_mean = 0.50
    oob_diag_budget = [10]
    evals_without_gain = 0
    plateau_ref_wr = float(init_val["win_rate"])
    update = start_update
    for update_idx in range(start_update + 1, total_updates + 1):
        update = update_idx
        elapsed = time.perf_counter() - start_time
        if cfg.max_wall_seconds > 0.0 and elapsed >= cfg.max_wall_seconds:
            print(f"[V2-PPO] Reached wall-clock budget ({elapsed:.1f}s >= {cfg.max_wall_seconds:.1f}s).", flush=True)
            break

        step_prog = min(1.0, global_step / max(1, cfg.total_steps))
        time_prog = min(1.0, elapsed / cfg.max_wall_seconds) if cfg.max_wall_seconds > 0.0 else 0.0
        progress = max(step_prog, time_prog)

        next_stage = select_curriculum_stage(stages, progress)
        if next_stage.name != active_stage.name:
            active_stage = next_stage
            env.set_curriculum(
                difficulties=active_stage.difficulties,
                player_counts=active_stage.player_counts,
                gates_to_win=active_stage.gates_to_win,
            )
            print(
                f"[CURRICULUM] update={update} progress={progress:.2f} -> {active_stage.name} "
                f"(diffs={active_stage.difficulties}, gates={active_stage.gates_to_win})",
                flush=True,
            )

        lr = cosine_schedule(cfg.lr_start, cfg.lr_end, progress)
        ent_coef = cosine_schedule(cfg.ent_coef_start, cfg.ent_coef_end, progress)
        shaping_weight = v2_shaping_schedule(cfg, progress)
        # Prevent collapsing into a zero-reward desert if shaping_start > 0 and wins have not appeared yet
        floor_s = min(0.15, cfg.shaping_start)
        if floor_s > 0.0 and shaping_weight < floor_s and recent_episodes:
            recent_wr = sum(1 for ep in recent_episodes if bool(ep["won"])) / len(recent_episodes)
            if recent_wr < 0.01:
                shaping_weight = floor_s
        # Sparse pure-WR entropy cap & blow-up guard: prevent entropy bonus from swamping terminal pg_loss
        if shaping_weight < 0.05:
            ent_coef = min(ent_coef, 0.00015)
            if shaping_weight <= 1e-6:
                ent_coef = min(ent_coef, 0.00005)
            if prev_ent_mean > cfg.ent_guard:
                ent_coef = 0.0
        gamma = cfg.gamma_start + progress * (cfg.gamma_end - cfg.gamma_start)

        for group in actor_opt.param_groups:
            group["lr"] = lr
        if critic_opt is not None:
            for group in critic_opt.param_groups:
                group["lr"] = lr * cfg.critic_lr_mult

        # 1. Collect vectorized rollout
        rollout_t0 = time.perf_counter()
        actor.eval()
        if critic is not None:
            critic.eval()
        buffer.reset()

        with torch.no_grad():
            for _ in range(cfg.rollout_steps):
                _diag_log_oob_if_any(obs, global_step, oob_diag_budget)
                pub_t, full_t = split_obs_v2_to_tensors(obs, device, include_full=include_full)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    if cfg.mode == "omniscient":
                        assert full_t is not None
                        actions_t, log_probs_t, _, values_t, _ = actor.act(pub_t, full_t, deterministic=False)
                    elif cfg.mode == "student_solo":
                        actions_t, log_probs_t, _, values_t, _ = actor.act(pub_t, deterministic=False)
                    else:
                        assert full_t is not None and critic is not None
                        actions_t, log_probs_t, _, _, _ = actor.act(pub_t, deterministic=False)
                        values_t, _ = critic(pub_t, full_t)

                actions_np = actions_t.cpu().numpy().astype(np.int32)
                log_probs_np = log_probs_t.cpu().numpy()
                values_np = values_t.cpu().numpy()

                next_obs, term_r, shape_d, dones, info = env.step(actions_np)
                buffer.add(
                    obs=obs,
                    actions=actions_np,
                    log_probs=log_probs_np,
                    values=values_np,
                    terminal_rewards=term_r,
                    shaping_deltas=shape_d,
                    dones=dones,
                )
                obs = next_obs

                finished = info.get("finished_episodes", [])
                if finished:
                    total_games_completed += len(finished)
                    for ep in finished:
                        recent_episodes.append(dict(ep))

            # Bootstrap final value using the privileged critic / omniscient / student value head
            pub_t, full_t = split_obs_v2_to_tensors(obs, device, include_full=include_full)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                if cfg.mode == "omniscient":
                    assert full_t is not None
                    _, _, _, last_values_t, _ = actor.act(pub_t, full_t, deterministic=True)
                elif cfg.mode == "student_solo":
                    _, _, _, last_values_t, _ = actor.act(pub_t, deterministic=True)
                else:
                    assert full_t is not None and critic is not None
                    last_values_t, _ = critic(pub_t, full_t)
            last_values_np = last_values_t.cpu().numpy()

        rollout_sec = time.perf_counter() - rollout_t0
        buffer.compute_returns_and_advantages(
            last_values=last_values_np,
            gamma=gamma,
            gae_lambda=cfg.gae_lambda,
            shaping_weight=shaping_weight,
        )

        # 2. PPO optimization epochs
        opt_t0 = time.perf_counter()
        actor.train()
        if critic is not None:
            critic.train()

        device_data = buffer.to_device_tensors(device)
        n_samples = steps_per_update
        adv_all = device_data["advantages"]
        device_data["advantages"] = (adv_all - adv_all.mean()) / adv_all.std(unbiased=False).clamp_min(1e-6)

        pg_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        vf_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        wp_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        t0_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        ent_acc = torch.zeros((), device=device, dtype=torch.float32)
        kl_acc = torch.zeros((), device=device, dtype=torch.float32)
        clip_acc = torch.zeros((), device=device, dtype=torch.float32)
        total_mb_steps = 0
        early_stopped = False

        accum_steps = max(1, cfg.grad_accum_steps)

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            epoch_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            epoch_mb_count = 0
            actor_opt.zero_grad(set_to_none=True)
            if critic_opt is not None:
                critic_opt.zero_grad(set_to_none=True)

            starts = list(range(0, n_samples, cfg.minibatch_size))
            for mb_i, start in enumerate(starts):
                mb_idx = perm[start : start + cfg.minibatch_size]
                mb = RolloutBufferV2.gather_minibatch(device_data, mb_idx)

                win_mask_f = mb.win_mask.float()
                win_denom = win_mask_f.sum().clamp_min(1.0)
                scale_div = float(accum_steps)
                t0_loss = torch.zeros((), device=device, dtype=torch.float32)

                if cfg.mode == "omniscient":
                    assert mb.full_obs is not None
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        new_log_probs, entropy, critic_values, win_logits, turn0_logits = actor.evaluate_actions(
                            mb.public_obs, mb.full_obs, mb.actions
                        )
                    log_ratio = (new_log_probs - mb.old_log_probs).float()
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac_t = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                    surr1 = mb.advantages * ratio
                    surr2 = mb.advantages * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = -torch.minimum(surr1, surr2).mean()
                    v_clipped = mb.old_values + (critic_values - mb.old_values).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                    vf_loss = 0.5 * torch.maximum(
                        (critic_values - mb.returns).pow(2),
                        (v_clipped - mb.returns).pow(2),
                    ).mean()
                    actor_wp_loss = (
                        F.binary_cross_entropy_with_logits(win_logits, mb.win_targets, reduction="none") * win_mask_f
                    ).sum() / win_denom
                    t0_mask_f = mb.turn0_mask.float()
                    t0_loss = (
                        F.binary_cross_entropy_with_logits(turn0_logits, mb.win_targets, reduction="none") * t0_mask_f
                    ).sum() / t0_mask_f.sum().clamp_min(1.0)
                    entropy_mean = entropy.mean()
                    actor_loss = (
                        pg_loss
                        + cfg.vf_coef * vf_loss
                        + cfg.win_prob_coef * actor_wp_loss
                        + cfg.turn0_win_coef * t0_loss
                        - ent_coef * entropy_mean
                    )
                    if use_grad_scaler:
                        scaler.scale(actor_loss / scale_div).backward()
                    else:
                        (actor_loss / scale_div).backward()
                elif cfg.mode == "student_solo":
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        new_log_probs, entropy, actor_values, win_logits = actor.evaluate_actions(
                            mb.public_obs, mb.actions
                        )
                    log_ratio = (new_log_probs - mb.old_log_probs).float()
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac_t = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                    surr1 = mb.advantages * ratio
                    surr2 = mb.advantages * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = -torch.minimum(surr1, surr2).mean()
                    v_clipped = mb.old_values + (actor_values - mb.old_values).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                    vf_loss = 0.5 * torch.maximum(
                        (actor_values - mb.returns).pow(2),
                        (v_clipped - mb.returns).pow(2),
                    ).mean()
                    actor_wp_loss = (
                        F.binary_cross_entropy_with_logits(win_logits, mb.win_targets, reduction="none") * win_mask_f
                    ).sum() / win_denom
                    entropy_mean = entropy.mean()
                    actor_loss = (
                        pg_loss
                        + cfg.vf_coef * vf_loss
                        + cfg.win_prob_coef * actor_wp_loss
                        - ent_coef * entropy_mean
                    )
                    if use_grad_scaler:
                        scaler.scale(actor_loss / scale_div).backward()
                    else:
                        (actor_loss / scale_div).backward()
                else:
                    assert mb.full_obs is not None
                    # Sequential actor fwd+bwd then critic fwd+bwd cuts peak VRAM by ~40%
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        new_log_probs, entropy, actor_values, win_logits = actor.evaluate_actions(
                            mb.public_obs, mb.actions
                        )
                    log_ratio = (new_log_probs - mb.old_log_probs).float()
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    with torch.no_grad():
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac_t = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                    surr1 = mb.advantages * ratio
                    surr2 = mb.advantages * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = -torch.minimum(surr1, surr2).mean()
                    actor_wp_loss = (
                        F.binary_cross_entropy_with_logits(win_logits, mb.win_targets, reduction="none") * win_mask_f
                    ).sum() / win_denom
                    entropy_mean = entropy.mean()
                    aux_vf_loss = 0.5 * (actor_values - mb.returns).pow(2).mean()
                    actor_loss = (
                        pg_loss
                        + cfg.aux_vf_coef * aux_vf_loss
                        + cfg.win_prob_coef * actor_wp_loss
                        - ent_coef * entropy_mean
                    )
                    if teacher_anchor is not None and cfg.kl_anchor_coef > 0.0:
                        with torch.no_grad():
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                                t_out = teacher_anchor(mb.public_obs)
                            t_lp, t_p, _ = masked_categorical_stats(t_out.logits, mb.public_obs["legal_mask"])
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                            s_out = actor(mb.public_obs)
                        s_lp, _, _ = masked_categorical_stats(s_out.logits, mb.public_obs["legal_mask"])
                        kl_anchor = (t_p * (t_lp - s_lp)).masked_fill(~mb.public_obs["legal_mask"], 0.0).sum(dim=-1).mean()
                        actor_loss = actor_loss + cfg.kl_anchor_coef * kl_anchor

                    if use_grad_scaler:
                        scaler.scale(actor_loss / scale_div).backward()
                    else:
                        (actor_loss / scale_div).backward()

                    # Free actor activations before privileged FullStateCriticV2 forward+backward
                    assert critic is not None
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        critic_values, critic_win_logits = critic(mb.public_obs, mb.full_obs)
                    v_clipped = mb.old_values + (critic_values - mb.old_values).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                    vf_loss = 0.5 * torch.maximum(
                        (critic_values - mb.returns).pow(2),
                        (v_clipped - mb.returns).pow(2),
                    ).mean()
                    critic_wp_loss = (
                        F.binary_cross_entropy_with_logits(critic_win_logits, mb.win_targets, reduction="none")
                        * win_mask_f
                    ).sum() / win_denom
                    critic_loss = cfg.vf_coef * vf_loss + cfg.win_prob_coef * critic_wp_loss
                    if use_grad_scaler:
                        scaler.scale(critic_loss / scale_div).backward()
                    else:
                        (critic_loss / scale_div).backward()

                should_step = ((mb_i + 1) % accum_steps == 0) or (mb_i + 1 == len(starts))
                if should_step:
                    if use_grad_scaler:
                        scaler.unscale_(actor_opt)
                        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                        scaler.step(actor_opt)
                        if critic_opt is not None and critic is not None:
                            scaler.unscale_(critic_opt)
                            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                            scaler.step(critic_opt)
                        scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                        actor_opt.step()
                        if critic_opt is not None and critic is not None:
                            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                            critic_opt.step()
                    actor_opt.zero_grad(set_to_none=True)
                    if critic_opt is not None:
                        critic_opt.zero_grad(set_to_none=True)

                pg_loss_acc += pg_loss.detach()
                vf_loss_acc += vf_loss.detach()
                wp_loss_acc += actor_wp_loss.detach()
                t0_loss_acc += t0_loss.detach()
                ent_acc += entropy_mean.detach()
                kl_acc += approx_kl_t
                clip_acc += clip_frac_t
                epoch_kl_sum += approx_kl_t
                epoch_mb_count += 1
                total_mb_steps += 1

            if cfg.target_kl > 0.0 and epoch_mb_count > 0:
                if float((epoch_kl_sum / epoch_mb_count).item()) > cfg.target_kl:
                    early_stopped = True
                    break

        denom_mb = max(1, total_mb_steps)
        pg_mean = float((pg_loss_acc / denom_mb).item())
        vf_mean = float((vf_loss_acc / denom_mb).item())
        wp_mean = float((wp_loss_acc / denom_mb).item())
        t0_mean = float((t0_loss_acc / denom_mb).item())
        ent_mean = float((ent_acc / denom_mb).item())
        prev_ent_mean = ent_mean
        kl_mean = float((kl_acc / denom_mb).item())
        clip_mean = float((clip_acc / denom_mb).item())

        opt_sec = time.perf_counter() - opt_t0
        global_step += steps_per_update
        total_elapsed = time.perf_counter() - start_time
        update_sps = steps_per_update / max(1e-6, rollout_sec + opt_sec)
        overall_sps = (global_step - start_update * steps_per_update) / max(1e-6, total_elapsed)
        peak_vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        )

        # 3. Logging
        if update % cfg.log_interval == 0 or update == total_updates:
            ep_stats = summarize_episodes(list(recent_episodes))
            record = {
                "event": "train",
                "mode": cfg.mode,
                "update": update,
                "step": global_step,
                "elapsed_sec": round(total_elapsed, 2),
                "steps_per_sec": round(update_sps, 1),
                "overall_steps_per_sec": round(overall_sps, 1),
                "rollout_sec": round(rollout_sec, 3),
                "opt_sec": round(opt_sec, 3),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "games_completed": total_games_completed,
                "curriculum_stage": active_stage.name,
                "shaping_weight": round(shaping_weight, 4),
                "gamma": round(gamma, 5),
                "lr": round(lr, 7),
                "ent_coef": round(ent_coef, 5),
                "policy_loss": round(pg_mean, 5),
                "value_loss": round(vf_mean, 5),
                "win_prob_loss": round(wp_mean, 5),
                "turn0_loss": round(t0_mean, 5),
                "entropy": round(ent_mean, 4),
                "kl": round(kl_mean, 5),
                "clip_frac": round(clip_mean, 4),
                "kl_early_stop": early_stopped,
                "win_rate_overall": ep_stats["win_rate"],
                "win_rate_by_difficulty": ep_stats["win_rate_by_difficulty"],
                "win_rate_by_players": ep_stats["win_rate_by_players"],
                "avg_gates_sealed": ep_stats["avg_gates_sealed"],
                "avg_turns": ep_stats["avg_turns"],
                "loss_reason_breakdown": ep_stats["loss_reason_breakdown"],
            }
            append_jsonl(metrics_file, record)
            print(
                f"[u={update:04d} step={global_step:>9,d} t={total_elapsed:6.1f}s] "
                f"sps={update_sps:6.0f} (roll={rollout_sec:.2f}s opt={opt_sec:.2f}s) "
                f"vram={peak_vram_gb:.2f}GB stage={active_stage.name} pbrs={shaping_weight:.2f} "
                f"wr={ep_stats['win_rate']*100:5.1f}% gates={ep_stats['avg_gates_sealed']:.2f} "
                f"ent={ent_mean:.3f} kl={kl_mean:.4f}",
                flush=True,
            )

        # 4. Held-out validation & best-checkpoint selection
        if update % cfg.eval_interval == 0 or update == total_updates:
            val_metrics = run_v2_validation(
                actor=actor,
                mode=cfg.mode,
                device=device,
                amp_dtype=amp_dtype,
                games_per_diff=cfg.eval_games_per_diff,
                seed=cfg.seed + 900_000,
                auto_advance_forced=cfg.auto_advance_forced,
            )
            last_val_metrics = val_metrics
            val_history.append({"step": global_step, "elapsed_sec": round(total_elapsed, 2), **val_metrics})
            val_score = float(val_metrics["win_rate"]) + 1e-4 * float(val_metrics["avg_gates_sealed"])
            is_best = val_score > best_val_score
            if is_best:
                best_val_score = val_score
                save_v2_checkpoint(
                    out_dir / "best.pt",
                    cfg.mode,
                    actor,
                    critic,
                    actor_opt,
                    critic_opt,
                    cfg,
                    global_step,
                    update,
                    best_val_score,
                    val_metrics,
                )
            append_jsonl(
                metrics_file,
                {
                    "event": "validation",
                    "mode": cfg.mode,
                    "update": update,
                    "step": global_step,
                    "elapsed_sec": round(total_elapsed, 2),
                    "is_best": is_best,
                    **val_metrics,
                },
            )
            print(
                f"[VAL u={update:04d} step={global_step:,d}] "
                f"overall_wr={val_metrics['win_rate']*100:.1f}% "
                f"by_diff={val_metrics['win_rate_by_difficulty']} "
                f"by_p={val_metrics['win_rate_by_players']} "
                f"gates={val_metrics['avg_gates_sealed']:.2f} "
                f"brier={val_metrics['win_prob_brier']:.4f} "
                f"{'*BEST*' if is_best else ''}",
                flush=True,
            )

            # Optional plateau early-stopping once min wall-clock time has passed
            cur_wr = float(val_metrics["win_rate"])
            if cur_wr >= plateau_ref_wr + cfg.early_stop_min_delta:
                plateau_ref_wr = cur_wr
                evals_without_gain = 0
            elif total_elapsed >= cfg.early_stop_min_sec:
                evals_without_gain += 1
                if cfg.early_stop_patience > 0 and evals_without_gain >= cfg.early_stop_patience:
                    print(
                        f"[EARLY-STOP] Plateau reached after {total_elapsed:.0f}s: "
                        f"{evals_without_gain} consecutive evals < +{cfg.early_stop_min_delta*100:.1f}pp "
                        f"above {plateau_ref_wr*100:.1f}%.",
                        flush=True,
                    )
                    break

        if update % cfg.save_interval == 0:
            save_v2_checkpoint(
                out_dir / "latest.pt",
                cfg.mode,
                actor,
                critic,
                actor_opt,
                critic_opt,
                cfg,
                global_step,
                update,
                best_val_score,
                last_val_metrics,
            )

    # Final validation & checkpoint save
    total_elapsed = time.perf_counter() - start_time
    final_val = run_v2_validation(
        actor=actor,
        mode=cfg.mode,
        device=device,
        amp_dtype=amp_dtype,
        games_per_diff=cfg.eval_games_per_diff,
        seed=cfg.seed + 900_000,
        auto_advance_forced=cfg.auto_advance_forced,
    )
    val_history.append({"step": global_step, "elapsed_sec": round(total_elapsed, 2), **final_val})
    final_score = float(final_val["win_rate"]) + 1e-4 * float(final_val["avg_gates_sealed"])
    if final_score > best_val_score:
        best_val_score = final_score
        save_v2_checkpoint(
            out_dir / "best.pt",
            cfg.mode,
            actor,
            critic,
            actor_opt,
            critic_opt,
            cfg,
            global_step,
            update,
            best_val_score,
            final_val,
        )
    save_v2_checkpoint(
        out_dir / "latest.pt",
        cfg.mode,
        actor,
        critic,
        actor_opt,
        critic_opt,
        cfg,
        global_step,
        update,
        best_val_score,
        final_val,
    )

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    summary = {
        "mode": cfg.mode,
        "total_steps": global_step,
        "total_games": total_games_completed,
        "elapsed_sec": round(total_elapsed, 2),
        "overall_steps_per_sec": round(global_step / max(1e-6, total_elapsed), 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "actor_params": actor_params,
        "critic_params": critic_params,
        "best_val_score": round(best_val_score, 6),
        "final_val": final_val,
        "val_history": val_history,
        "best_checkpoint": str(out_dir / "best.pt"),
        "latest_checkpoint": str(out_dir / "latest.pt"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[V2-PPO DONE] mode={cfg.mode} steps={global_step:,d} games={total_games_completed:,d} "
        f"elapsed={total_elapsed:.1f}s sps={summary['overall_steps_per_sec']:.0f} "
        f"peak_vram={peak_vram_gb:.2f}GB final_wr={final_val['win_rate']*100:.1f}%",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> V2PPOConfig:
    parser = argparse.ArgumentParser(description="Train Elder Seals V2 models via Asymmetric / Full-State PPO.")
    parser.add_argument("--preset", choices=("custom", *V2_PRESET_OVERRIDES.keys()), default="custom")
    parser.add_argument("--mode", choices=("flagship", "omniscient", "student_polish", "student_solo"), default=None)
    parser.add_argument("--student-arch", choices=("cpu_student", "looped_student"), default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default=None)
    parser.add_argument("--compile", dest="compile_model", action="store_true", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=float, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr-start", type=float, default=None)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--ent-coef-start", type=float, default=None)
    parser.add_argument("--ent-coef-end", type=float, default=None)
    parser.add_argument("--ent-guard", type=float, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--early-stop-min-sec", type=float, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=None)
    parser.add_argument("--shaping-start", type=float, default=None)
    parser.add_argument("--shaping-end", type=float, default=None)
    parser.add_argument("--curriculum", type=str, default=None)
    parser.add_argument("--warm-start-from", type=str, default=None)
    parser.add_argument("--init-student", type=str, default=None)
    parser.add_argument("--init-critic", type=str, default=None)
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--kl-anchor-coef", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--metrics-path", type=str, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-games-per-diff", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)

    ns = parser.parse_args(argv)
    values = asdict(V2PPOConfig())
    values["preset"] = ns.preset
    if ns.preset in V2_PRESET_OVERRIDES:
        values.update(V2_PRESET_OVERRIDES[ns.preset])

    for f in dataclasses.fields(V2PPOConfig):
        if f.name == "preset":
            continue
        if hasattr(ns, f.name):
            cli_val = getattr(ns, f.name)
            if cli_val is not None:
                values[f.name] = cli_val
    return V2PPOConfig(**values)


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    train_v2(cfg)


if __name__ == "__main__":
    main()
