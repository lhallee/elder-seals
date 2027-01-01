"""Masked action-embedding PPO trainer with annealed PBRS and curriculum.

Supports both fast local RTX 4070 pilots and high-throughput Linux Lambda
H100 / GH200 runs with BF16 autocast, vectorized Numba BatchEnv rollouts,
annealed Potential-Based Reward Shaping (1.0 -> 0.0), difficulty/player-count
curriculum scheduling, validation-based best-checkpoint selection, and JSONL
telemetry logging to rl/checkpoints/metrics.jsonl.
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


# Ensure project root (containing `rl/`) is importable when invoked as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.model.policy import ElderSealsPolicy, PolicyConfig  # noqa: E402
from rl.train.rollout_buffer import RolloutBuffer  # noqa: E402


DIFFICULTY_NAMES: tuple[str, ...] = ("introductory", "standard", "expert")
LOSS_REASON_NAMES: tuple[str, ...] = (
    "cthulhu_awakened",
    "no_cultists_in_supply",
    "no_shoggoths_in_supply",
    "player_deck_exhausted",
    "all_investigators_insane",
)


@dataclass(frozen=True)
class CurriculumStage:
    """One curriculum stage active once training progress >= start_frac."""

    name: str
    start_frac: float
    difficulties: tuple[str, ...]
    player_counts: tuple[int, ...]
    gates_to_win: int = 4


@dataclass(frozen=True)
class PPOConfig:
    """Training hyperparameters and runtime knobs."""

    # Compute & batching
    preset: str = "custom"
    device: str = "auto"
    amp: str = "bf16"  # bf16 | fp16 | none
    compile_model: bool = False
    seed: int = 42

    # Rollout & optimization budget
    num_envs: int = 128
    rollout_steps: int = 128
    total_steps: int = 2_000_000
    max_wall_seconds: float = 0.0  # 0 = unlimited; >0 stops cleanly on time budget
    ppo_epochs: int = 4
    minibatch_size: int = 1024

    # PPO & GAE hyperparameters
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    weight_decay: float = 1e-4
    gamma_start: float = 0.995
    gamma_end: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    win_prob_coef: float = 0.25
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.002
    max_grad_norm: float = 0.5
    target_kl: float = 0.035

    # Annealed PBRS schedule: hold at start until hold_frac, decay to end by zero_frac
    shaping_start: float = 1.0
    shaping_end: float = 0.0
    shaping_hold_frac: float = 0.15
    shaping_zero_frac: float = 0.75

    # Curriculum & environment knobs
    curriculum: str = "intro_to_mixed"  # intro_only | mixed | intro_to_mixed | pilot_mixed | staged_full
    auto_advance_forced: bool = True

    # Model size
    d_model: int = 256
    d_ff: int = 512
    num_res_blocks: int = 4
    d_pointer: int = 128

    # Evaluation & checkpointing
    output_dir: str = "rl/checkpoints/run_default"
    metrics_path: str = "rl/checkpoints/metrics.jsonl"
    log_interval: int = 2
    eval_interval: int = 10
    eval_games_per_diff: int = 48
    save_interval: int = 20
    resume: str = ""


PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    # Fast 9.5-minute pilot on RTX 4070 Laptop GPU + 32 CPU threads (~21-24k steps/sec -> ~12M steps)
    "local_pilot": {
        "num_envs": 256,
        "rollout_steps": 128,
        "total_steps": 14_000_000,
        "max_wall_seconds": 570.0,
        "ppo_epochs": 4,
        "minibatch_size": 2048,
        "lr_start": 3.5e-4,
        "lr_end": 3e-5,
        "ent_coef_start": 0.025,
        "ent_coef_end": 0.002,
        "shaping_start": 1.0,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.55,
        "shaping_zero_frac": 0.90,
        "curriculum": "staged_full",
        "log_interval": 10,
        "eval_interval": 25,
        "eval_games_per_diff": 64,
        "save_interval": 35,
        "output_dir": "rl/checkpoints/local_pilot",
        "metrics_path": "rl/checkpoints/metrics.jsonl",
    },
    # 1-hour cloud run on Lambda 1x H100 PCIe/SXM (26-30 vCPU + H100 80 GB)
    "lambda_h100": {
        "num_envs": 512,
        "rollout_steps": 128,
        "total_steps": 150_000_000,
        "max_wall_seconds": 3500.0,
        "ppo_epochs": 4,
        "minibatch_size": 4096,
        "amp": "bf16",
        "compile_model": True,
        "lr_start": 3e-4,
        "lr_end": 2e-5,
        "ent_coef_start": 0.035,
        "ent_coef_end": 0.003,
        "shaping_start": 2.0,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.15,
        "shaping_zero_frac": 0.75,
        "curriculum": "staged_full",
        "log_interval": 5,
        "eval_interval": 25,
        "eval_games_per_diff": 96,
        "save_interval": 50,
        "output_dir": "rl/checkpoints/lambda_h100",
        "metrics_path": "rl/checkpoints/metrics.jsonl",
    },
    # 1-hour cloud run on Lambda 1x GH200 Grace Hopper (64-72 ARM CPU cores + 96 GB H100)
    "lambda_gh200": {
        "num_envs": 512,
        "rollout_steps": 256,
        "total_steps": 320_000_000,
        "max_wall_seconds": 3300.0,
        "ppo_epochs": 4,
        "minibatch_size": 8192,
        "amp": "bf16",
        "compile_model": False,
        "lr_start": 3.5e-4,
        "lr_end": 2.5e-5,
        "ent_coef_start": 0.025,
        "ent_coef_end": 0.002,
        "shaping_start": 1.0,
        "shaping_end": 0.0,
        "shaping_hold_frac": 0.35,
        "shaping_zero_frac": 0.70,
        "curriculum": "gh200_full",
        "log_interval": 5,
        "eval_interval": 25,
        "eval_games_per_diff": 144,
        "save_interval": 50,
        "output_dir": "rl/checkpoints/gh200_run",
        "metrics_path": "rl/checkpoints/gh200_run/metrics.jsonl",
    },
}


def get_curriculum_stages(name: str) -> tuple[CurriculumStage, ...]:
    """Return ordered curriculum stages for the requested schedule name."""
    if name == "intro_only":
        return (
            CurriculumStage("intro_4g", 0.0, ("introductory",), (2, 3, 4), 4),
        )
    if name == "mixed":
        return (
            CurriculumStage("all_mixed", 0.0, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    if name == "pilot_mixed":
        # Spend first 65% mastering full 4-gate Introductory, then mix all 3 difficulties.
        return (
            CurriculumStage("intro_4g", 0.0, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.65, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    if name == "intro_to_mixed":
        return (
            CurriculumStage("intro_4g", 0.0, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("intro_std", 0.25, ("introductory", "standard"), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.50, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    if name == "staged_full":
        return (
            CurriculumStage("intro_2g", 0.0, ("introductory",), (2, 3, 4), 2),
            CurriculumStage("intro_3g", 0.12, ("introductory",), (2, 3, 4), 3),
            CurriculumStage("intro_4g", 0.24, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("intro_std", 0.55, ("introductory", "standard"), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.72, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    if name == "gh200_full":
        # Fast 2g/3g bootstrap (~7%), then 4g Intro -> Intro+Std -> final 58% across all 9 buckets,
        # paired with shaping_weight -> 0.0 by progress=0.70 (final 30% pure undiscounted P(win)).
        return (
            CurriculumStage("intro_2g", 0.0, ("introductory",), (2, 3, 4), 2),
            CurriculumStage("intro_3g", 0.03, ("introductory",), (2, 3, 4), 3),
            CurriculumStage("intro_4g", 0.07, ("introductory",), (2, 3, 4), 4),
            CurriculumStage("intro_std", 0.22, ("introductory", "standard"), (2, 3, 4), 4),
            CurriculumStage("all_mixed", 0.42, DIFFICULTY_NAMES, (2, 3, 4), 4),
        )
    raise ValueError(f"Unknown curriculum preset: {name!r}")


def select_curriculum_stage(stages: tuple[CurriculumStage, ...], progress: float) -> CurriculumStage:
    active = stages[0]
    for stage in stages:
        if progress >= stage.start_frac:
            active = stage
    return active


def cosine_schedule(start: float, end: float, progress: float) -> float:
    frac = min(1.0, max(0.0, progress))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac))


def shaping_schedule(cfg: PPOConfig, progress: float) -> float:
    """Anneal PBRS weight from shaping_start -> shaping_end so final epochs optimize pure P(win)."""
    frac = min(1.0, max(0.0, progress))
    if frac <= cfg.shaping_hold_frac:
        return cfg.shaping_start
    if frac >= cfg.shaping_zero_frac:
        return cfg.shaping_end
    span = max(1e-6, cfg.shaping_zero_frac - cfg.shaping_hold_frac)
    decay_t = (frac - cfg.shaping_hold_frac) / span
    return cfg.shaping_start + decay_t * (cfg.shaping_end - cfg.shaping_start)


def resolve_device_and_amp(device_arg: str, amp_arg: str) -> tuple[torch.device, torch.dtype | None]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    if device.type != "cuda" or amp_arg == "none":
        return device, None
    if amp_arg == "bf16":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float16
    if amp_arg == "fp16":
        return device, torch.float16
    raise ValueError(f"Unsupported amp mode: {amp_arg!r}")


def build_policy_config_from_sim(cfg: PPOConfig) -> PolicyConfig:
    """Construct PolicyConfig synchronized with rl.sim.featurizer constants when available."""
    kwargs: dict[str, Any] = {
        "d_model": cfg.d_model,
        "d_ff": cfg.d_ff,
        "num_res_blocks": cfg.num_res_blocks,
        "d_pointer": cfg.d_pointer,
    }
    try:
        from rl.sim import featurizer as sim_feat

        for attr, field_name in (
            ("STATE_CAT_DIM", "state_cat_dim"),
            ("ACTION_CAT_DIM", "action_cat_dim"),
            ("STATE_DENSE_DIM", "state_dense_dim"),
            ("ACTION_DENSE_DIM", "action_dense_dim"),
            ("NUM_ACTION_TYPES", "num_action_types"),
            ("PLAYER_BLOCK_OFFSET", "player_block_offset"),
            ("PLAYER_BLOCK_STRIDE", "player_block_stride"),
            ("PLAYER_RELIC_MASK_LOCAL_OFFSET", "player_relic_mask_local_offset"),
            ("PLAYER_RELIC_MASK_LEN", "player_relic_mask_len"),
        ):
            if hasattr(sim_feat, attr):
                kwargs[field_name] = int(getattr(sim_feat, attr))
    except ImportError:
        pass
    return PolicyConfig(**kwargs)


def obs_to_tensors(
    obs: Mapping[str, np.ndarray],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Convert contiguous numpy observation dict to device tensors."""
    state_cat = torch.from_numpy(np.ascontiguousarray(obs["state_cat"])).to(device, non_blocking=True)  # (b, 18)
    state_dense = torch.from_numpy(np.ascontiguousarray(obs["state_dense"])).to(device, non_blocking=True)  # (b, d_s)
    action_cat = torch.from_numpy(np.ascontiguousarray(obs["action_cat"])).to(device, non_blocking=True)  # (b, k, 7)
    action_dense = torch.from_numpy(np.ascontiguousarray(obs["action_dense"])).to(device, non_blocking=True)  # (b, k, d_a)
    legal_mask = torch.from_numpy(np.ascontiguousarray(obs["legal_mask"])).to(device, non_blocking=True)  # (b, k)
    return state_cat, state_dense, action_cat, action_dense, legal_mask


def summarize_episodes(episodes: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate win rates by difficulty & player count, gates sealed, turns, and loss causes."""
    if not episodes:
        return {
            "count": 0,
            "win_rate": 0.0,
            "win_rate_by_difficulty": {},
            "win_rate_by_players": {},
            "avg_gates_sealed": 0.0,
            "avg_turns": 0.0,
            "loss_reason_breakdown": {},
        }

    total = len(episodes)
    wins = sum(1 for ep in episodes if bool(ep["won"]))
    avg_gates = sum(float(ep["gates_sealed"]) for ep in episodes) / total
    avg_turns = sum(float(ep["turns"]) for ep in episodes) / total

    by_diff: dict[str, list[int]] = {}
    by_players: dict[str, list[int]] = {}
    loss_counts: dict[str, int] = {reason: 0 for reason in LOSS_REASON_NAMES}
    total_losses = 0

    for ep in episodes:
        diff_raw = ep["difficulty"]
        diff_name = DIFFICULTY_NAMES[int(diff_raw)] if isinstance(diff_raw, (int, np.integer)) else str(diff_raw)
        by_diff.setdefault(diff_name, []).append(1 if ep["won"] else 0)

        p_key = f"{int(ep['player_count'])}p"
        by_players.setdefault(p_key, []).append(1 if ep["won"] else 0)

        if not ep["won"]:
            total_losses += 1
            reason = ep.get("loss_reason")
            if isinstance(reason, (int, np.integer)) and 0 <= int(reason) < len(LOSS_REASON_NAMES):
                reason_key = LOSS_REASON_NAMES[int(reason)]
            elif reason is not None:
                reason_key = str(reason)
            else:
                reason_key = "unknown"
            loss_counts[reason_key] = loss_counts.get(reason_key, 0) + 1

    loss_fracs = (
        {k: round(v / total_losses, 4) for k, v in loss_counts.items() if v > 0}
        if total_losses > 0
        else {}
    )

    return {
        "count": total,
        "win_rate": round(wins / total, 4),
        "win_rate_by_difficulty": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_diff.items())},
        "win_rate_by_players": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_players.items())},
        "avg_gates_sealed": round(avg_gates, 3),
        "avg_turns": round(avg_turns, 2),
        "loss_reason_breakdown": loss_fracs,
    }


@torch.no_grad()
def run_fast_validation(
    policy: ElderSealsPolicy,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    games_per_diff: int,
    seed: int = 900_000,
    difficulties: tuple[str, ...] = DIFFICULTY_NAMES,
    player_counts: tuple[int, ...] = (2, 3, 4),
    auto_advance_forced: bool = True,
) -> dict[str, Any]:
    """Deterministic validation across full 4-gate games for checkpoint selection."""
    from rl.sim.vec_env import BatchEnv

    was_training = policy.training
    policy.eval()
    all_episodes: list[dict[str, Any]] = []
    brier_sum = 0.0
    brier_count = 0

    try:
        for d_idx, diff in enumerate(difficulties):
            n_envs = min(games_per_diff, 64)
            eval_env = BatchEnv(
                num_envs=n_envs,
                difficulties=(diff,),
                player_counts=player_counts,
                gates_to_win=4,
                seed=seed + d_idx * 10_000,
                auto_advance_forced=auto_advance_forced,
                shaping_gamma=1.0,
            )
            obs = eval_env.reset()
            # Track initial predicted win_prob per active episode for calibration check.
            init_win_probs = np.full((n_envs,), np.nan, dtype=np.float32)  # (n_envs,)
            collected: list[dict[str, Any]] = []

            step_guard = 0
            while len(collected) < games_per_diff and step_guard < 4000:
                step_guard += 1
                state_cat, state_dense, action_cat, action_dense, legal_mask = obs_to_tensors(obs, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    actions_t, _, _, _, win_probs_t = policy.act(
                        state_cat,
                        state_dense,
                        action_cat,
                        action_dense,
                        legal_mask,
                        deterministic=True,
                    )
                wp_np = win_probs_t.cpu().numpy()  # (n_envs,)
                needs_init = np.isnan(init_win_probs)  # (n_envs,)
                init_win_probs[needs_init] = wp_np[needs_init]

                actions_np = actions_t.cpu().numpy().astype(np.int32)  # (n_envs,)
                obs, _, _, dones, info = eval_env.step(actions_np)

                finished = info.get("finished_episodes", [])
                done_indices = np.flatnonzero(dones)
                for local_idx, ep in enumerate(finished):
                    if len(collected) >= games_per_diff:
                        break
                    collected.append(dict(ep))
                    if local_idx < len(done_indices) or "env_idx" in ep:
                        env_i = int(ep["env_idx"]) if "env_idx" in ep else int(done_indices[local_idx])
                        pred_p = float(init_win_probs[env_i])
                        if not math.isnan(pred_p):
                            y = 1.0 if ep["won"] else 0.0
                            brier_sum += (pred_p - y) ** 2
                            brier_count += 1
                        init_win_probs[env_i] = np.nan

            all_episodes.extend(collected)
    finally:
        if was_training:
            policy.train()

    summary = summarize_episodes(all_episodes)
    summary["win_prob_brier"] = round(brier_sum / max(1, brier_count), 4)
    return summary


def save_checkpoint(
    path: Path,
    policy: ElderSealsPolicy,
    optimizer: torch.optim.Optimizer,
    ppo_cfg: PPOConfig,
    global_step: int,
    update: int,
    best_val_score: float,
    val_metrics: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save model weights, optimizer state, and full config metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = policy._orig_mod if hasattr(policy, "_orig_mod") else policy
    payload = {
        "policy_config": raw_model.config.to_dict(),
        "ppo_config": asdict(ppo_cfg),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "update": update,
        "best_val_score": best_val_score,
        "val_metrics": dict(val_metrics) if val_metrics is not None else {},
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def train(cfg: PPOConfig) -> dict[str, Any]:
    """Run vectorized masked PPO training and return final summary metrics."""
    from rl.sim.vec_env import BatchEnv

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device, amp_dtype = resolve_device_and_amp(cfg.device, cfg.amp)
    use_grad_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    policy_cfg = build_policy_config_from_sim(cfg)
    policy = ElderSealsPolicy(policy_cfg).to(device)
    if cfg.compile_model and hasattr(torch, "compile"):
        # Compile the two graph-break-free dense encoders rather than outer nonzero() scatter.
        policy.encode_state = torch.compile(policy.encode_state)  # type: ignore[method-assign]
        policy.encode_valid_actions = torch.compile(policy.encode_valid_actions)  # type: ignore[method-assign]

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.lr_start,
        weight_decay=cfg.weight_decay,
        eps=1e-5,
    )

    global_step = 0
    start_update = 0
    best_val_score = -1.0

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        raw_model = policy._orig_mod if hasattr(policy, "_orig_mod") else policy
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update", 0))
        best_val_score = float(ckpt.get("best_val_score", -1.0))

    stages = get_curriculum_stages(cfg.curriculum)
    active_stage = select_curriculum_stage(stages, 0.0)

    env = BatchEnv(
        num_envs=cfg.num_envs,
        difficulties=active_stage.difficulties,
        player_counts=active_stage.player_counts,
        gates_to_win=active_stage.gates_to_win,
        seed=cfg.seed,
        auto_advance_forced=cfg.auto_advance_forced,
        shaping_gamma=1.0,
    )
    obs = env.reset()

    buffer = RolloutBuffer(
        rollout_steps=cfg.rollout_steps,
        num_envs=cfg.num_envs,
        state_cat_dim=policy_cfg.state_cat_dim,
        state_dense_dim=policy_cfg.state_dense_dim,
        action_cat_dim=policy_cfg.action_cat_dim,
        action_dense_dim=policy_cfg.action_dense_dim,
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = Path(cfg.metrics_path)

    steps_per_update = cfg.num_envs * cfg.rollout_steps
    total_updates = max(1, math.ceil(cfg.total_steps / steps_per_update))

    raw_model = policy._orig_mod if hasattr(policy, "_orig_mod") else policy
    print(
        f"[PPO] device={device} amp={amp_dtype} params={raw_model.parameter_count():,} "
        f"envs={cfg.num_envs} rollout={cfg.rollout_steps} batch={steps_per_update:,} "
        f"curriculum={cfg.curriculum} target_steps={cfg.total_steps:,} max_sec={cfg.max_wall_seconds:.0f}",
        flush=True,
    )

    start_time = time.perf_counter()
    recent_episodes: deque[dict[str, Any]] = deque(maxlen=1000)
    total_games_completed = 0
    last_val_metrics: dict[str, Any] = {}
    val_history: list[dict[str, Any]] = []

    # Baseline validation before update 1
    init_val = run_fast_validation(
        policy=policy,
        device=device,
        amp_dtype=amp_dtype,
        games_per_diff=cfg.eval_games_per_diff,
        seed=cfg.seed + 900_000,
        auto_advance_forced=cfg.auto_advance_forced,
    )
    last_val_metrics = init_val
    val_history.append({"step": global_step, "elapsed_sec": 0.0, **init_val})
    print(
        f"[VAL step=0] overall_wr={init_val['win_rate']*100:.1f}% "
        f"by_diff={init_val['win_rate_by_difficulty']} "
        f"gates={init_val['avg_gates_sealed']:.2f} turns={init_val['avg_turns']:.1f} "
        f"brier={init_val['win_prob_brier']:.4f}",
        flush=True,
    )
    append_jsonl(
        metrics_file,
        {
            "event": "validation",
            "step": global_step,
            "update": start_update,
            "elapsed_sec": 0.0,
            **init_val,
        },
    )

    update = start_update
    for update_idx in range(start_update + 1, total_updates + 1):
        update = update_idx
        elapsed = time.perf_counter() - start_time
        if cfg.max_wall_seconds > 0.0 and elapsed >= cfg.max_wall_seconds:
            print(f"[PPO] Reached wall-clock budget ({elapsed:.1f}s >= {cfg.max_wall_seconds:.1f}s).", flush=True)
            break

        # Progress uses whichever fraction advances faster (step budget or wall-clock budget)
        step_prog = min(1.0, global_step / max(1, cfg.total_steps))
        time_prog = min(1.0, elapsed / cfg.max_wall_seconds) if cfg.max_wall_seconds > 0.0 else 0.0
        progress = max(step_prog, time_prog)

        # Update curriculum stage if threshold crossed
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
        shaping_weight = shaping_schedule(cfg, progress)
        gamma = cfg.gamma_start + progress * (cfg.gamma_end - cfg.gamma_start)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # 1. Collect vectorized rollout
        rollout_t0 = time.perf_counter()
        policy.eval()
        buffer.reset()
        update_episodes: list[dict[str, Any]] = []

        with torch.no_grad():
            for _ in range(cfg.rollout_steps):
                state_cat, state_dense, action_cat, action_dense, legal_mask = obs_to_tensors(obs, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    actions_t, log_probs_t, _, values_t, _ = policy.act(
                        state_cat,
                        state_dense,
                        action_cat,
                        action_dense,
                        legal_mask,
                        deterministic=False,
                    )
                actions_np = actions_t.cpu().numpy().astype(np.int32)  # (b,)
                log_probs_np = log_probs_t.cpu().numpy()  # (b,)
                values_np = values_t.cpu().numpy()  # (b,)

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
                        ep_dict = dict(ep)
                        update_episodes.append(ep_dict)
                        recent_episodes.append(ep_dict)

            # Bootstrap final value
            state_cat, state_dense, action_cat, action_dense, legal_mask = obs_to_tensors(obs, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                _, _, _, last_values_t, _ = policy.act(
                    state_cat,
                    state_dense,
                    action_cat,
                    action_dense,
                    legal_mask,
                    deterministic=True,
                )
            last_values_np = last_values_t.cpu().numpy()  # (b,)

        rollout_sec = time.perf_counter() - rollout_t0
        buffer.compute_returns_and_advantages(
            last_values=last_values_np,
            gamma=gamma,
            gae_lambda=cfg.gae_lambda,
            shaping_weight=shaping_weight,
        )

        # 2. PPO optimization epochs
        opt_t0 = time.perf_counter()
        policy.train()
        device_data = buffer.to_device_tensors(device)
        n_samples = steps_per_update

        # Normalize advantages over the entire rollout once for stability
        adv_all = device_data["advantages"]  # (n,)
        adv_mean = adv_all.mean()
        adv_std = adv_all.std(unbiased=False).clamp_min(1e-6)
        device_data["advantages"] = (adv_all - adv_mean) / adv_std  # (n,)

        pg_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        vf_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        wp_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        ent_acc = torch.zeros((), device=device, dtype=torch.float32)
        kl_acc = torch.zeros((), device=device, dtype=torch.float32)
        clip_acc = torch.zeros((), device=device, dtype=torch.float32)
        total_mb_steps = 0
        early_stopped = False

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)  # (n,)
            epoch_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
            epoch_mb_count = 0

            for start in range(0, n_samples, cfg.minibatch_size):
                mb_idx = perm[start : start + cfg.minibatch_size]  # (mb,)
                mb = RolloutBuffer.gather_minibatch(device_data, mb_idx)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    new_log_probs, entropy, new_values, win_logits = policy.evaluate_actions(
                        mb.state_cat,
                        mb.state_dense,
                        mb.action_cat,
                        mb.action_dense,
                        mb.legal_mask,
                        mb.actions,
                    )

                log_ratio = (new_log_probs - mb.old_log_probs).float()  # (mb,)
                ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))  # (mb,)

                with torch.no_grad():
                    approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac_t = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()

                surr1 = mb.advantages * ratio  # (mb,)
                surr2 = mb.advantages * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)  # (mb,)
                pg_loss = -torch.minimum(surr1, surr2).mean()

                # Clipped value loss
                v_clipped = mb.old_values + (new_values - mb.old_values).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                vf_loss_unclipped = (new_values - mb.returns).pow(2)
                vf_loss_clipped = (v_clipped - mb.returns).pow(2)
                vf_loss = 0.5 * torch.maximum(vf_loss_unclipped, vf_loss_clipped).mean()

                # Zero-sync masked BCE loss for calibrated win-probability head on completed episodes
                win_mask_f = mb.win_mask.float()  # (mb,)
                wp_bce = F.binary_cross_entropy_with_logits(win_logits, mb.win_targets, reduction="none")  # (mb,)
                wp_loss = (wp_bce * win_mask_f).sum() / win_mask_f.sum().clamp_min(1.0)

                entropy_mean = entropy.mean()
                total_loss = (
                    pg_loss
                    + cfg.vf_coef * vf_loss
                    + cfg.win_prob_coef * wp_loss
                    - ent_coef * entropy_mean
                )

                optimizer.zero_grad(set_to_none=True)
                if use_grad_scaler:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                pg_loss_acc += pg_loss.detach()
                vf_loss_acc += vf_loss.detach()
                wp_loss_acc += wp_loss.detach()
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
        pg_loss_mean = float((pg_loss_acc / denom_mb).item())
        vf_loss_mean = float((vf_loss_acc / denom_mb).item())
        wp_loss_mean = float((wp_loss_acc / denom_mb).item())
        ent_mean = float((ent_acc / denom_mb).item())
        kl_mean = float((kl_acc / denom_mb).item())
        clip_mean = float((clip_acc / denom_mb).item())

        opt_sec = time.perf_counter() - opt_t0
        global_step += steps_per_update
        total_elapsed = time.perf_counter() - start_time
        update_sps = steps_per_update / max(1e-6, rollout_sec + opt_sec)
        overall_sps = (global_step - start_update * steps_per_update) / max(1e-6, total_elapsed)

        # 3. Logging
        if update % cfg.log_interval == 0 or update == total_updates:
            ep_stats = summarize_episodes(list(recent_episodes))
            record = {
                "event": "train",
                "update": update,
                "step": global_step,
                "elapsed_sec": round(total_elapsed, 2),
                "steps_per_sec": round(update_sps, 1),
                "overall_steps_per_sec": round(overall_sps, 1),
                "rollout_sec": round(rollout_sec, 3),
                "opt_sec": round(opt_sec, 3),
                "games_completed": total_games_completed,
                "curriculum_stage": active_stage.name,
                "shaping_weight": round(shaping_weight, 4),
                "gamma": round(gamma, 5),
                "lr": round(lr, 7),
                "ent_coef": round(ent_coef, 5),
                "policy_loss": round(pg_loss_mean, 5),
                "value_loss": round(vf_loss_mean, 5),
                "win_prob_loss": round(wp_loss_mean, 5),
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
                f"sps={update_sps:7.0f} (roll={rollout_sec:.2f}s opt={opt_sec:.2f}s) "
                f"stage={active_stage.name} pbrs={shaping_weight:.2f} "
                f"wr={ep_stats['win_rate']*100:5.1f}% diff={ep_stats['win_rate_by_difficulty']} "
                f"gates={ep_stats['avg_gates_sealed']:.2f} ent={record['entropy']:.3f} kl={record['kl']:.4f}",
                flush=True,
            )

        # 4. Validation & best-checkpoint selection
        if update % cfg.eval_interval == 0 or update == total_updates:
            val_metrics = run_fast_validation(
                policy=policy,
                device=device,
                amp_dtype=amp_dtype,
                games_per_diff=cfg.eval_games_per_diff,
                seed=cfg.seed + 900_000,
                auto_advance_forced=cfg.auto_advance_forced,
            )
            last_val_metrics = val_metrics
            val_history.append({"step": global_step, "elapsed_sec": round(total_elapsed, 2), **val_metrics})
            # Rank checkpoints by primary overall full-game win rate, breaking ties by avg gates sealed.
            val_score = float(val_metrics["win_rate"]) + 1e-4 * float(val_metrics["avg_gates_sealed"])
            is_best = val_score > best_val_score
            if is_best:
                best_val_score = val_score
                save_checkpoint(
                    out_dir / "best.pt",
                    policy,
                    optimizer,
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
                f"turns={val_metrics['avg_turns']:.1f} "
                f"brier={val_metrics['win_prob_brier']:.4f} "
                f"{'*BEST*' if is_best else ''}",
                flush=True,
            )

        if update % cfg.save_interval == 0:
            save_checkpoint(
                out_dir / "latest.pt",
                policy,
                optimizer,
                cfg,
                global_step,
                update,
                best_val_score,
                last_val_metrics,
            )

    # Always run final validation & save latest.pt + best.pt fallback if never improved
    final_elapsed = time.perf_counter() - start_time
    final_val = run_fast_validation(
        policy=policy,
        device=device,
        amp_dtype=amp_dtype,
        games_per_diff=cfg.eval_games_per_diff,
        seed=cfg.seed + 900_000,
        auto_advance_forced=cfg.auto_advance_forced,
    )
    val_history.append({"step": global_step, "elapsed_sec": round(final_elapsed, 2), **final_val})
    final_score = float(final_val["win_rate"]) + 1e-4 * float(final_val["avg_gates_sealed"])
    if final_score > best_val_score or not (out_dir / "best.pt").exists():
        best_val_score = final_score
        save_checkpoint(
            out_dir / "best.pt",
            policy,
            optimizer,
            cfg,
            global_step,
            update,
            best_val_score,
            final_val,
        )
    save_checkpoint(
        out_dir / "latest.pt",
        policy,
        optimizer,
        cfg,
        global_step,
        update,
        best_val_score,
        final_val,
    )
    append_jsonl(
        metrics_file,
        {
            "event": "validation_final",
            "update": update,
            "step": global_step,
            "elapsed_sec": round(final_elapsed, 2),
            **final_val,
        },
    )

    overall_sps = global_step / max(1e-6, final_elapsed)
    summary = {
        "preset": cfg.preset,
        "device": str(device),
        "amp": str(amp_dtype),
        "params": raw_model.parameter_count(),
        "total_steps": global_step,
        "total_updates": update,
        "elapsed_sec": round(final_elapsed, 2),
        "overall_steps_per_sec": round(overall_sps, 1),
        "games_completed": total_games_completed,
        "best_checkpoint": str(out_dir / "best.pt"),
        "latest_checkpoint": str(out_dir / "latest.pt"),
        "final_validation": final_val,
        "validation_curve": val_history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] steps={global_step:,d} games={total_games_completed:,d} "
        f"elapsed={final_elapsed:.1f}s sps={overall_sps:.0f} "
        f"final_val_wr={final_val['win_rate']*100:.1f}% "
        f"by_diff={final_val['win_rate_by_difficulty']} "
        f"best={out_dir / 'best.pt'}",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> PPOConfig:
    parser = argparse.ArgumentParser(description="Train Elder Seals masked PPO policy.")
    parser.add_argument(
        "--preset",
        choices=("custom", *PRESET_OVERRIDES.keys()),
        default="custom",
        help="Apply a tuned hardware/duration preset before CLI overrides.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default=None)
    parser.add_argument("--compile", dest="compile_model", action="store_true", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=float, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--lr-start", type=float, default=None)
    parser.add_argument("--lr-end", type=float, default=None)
    parser.add_argument("--gamma-start", type=float, default=None)
    parser.add_argument("--gamma-end", type=float, default=None)
    parser.add_argument("--ent-coef-start", type=float, default=None)
    parser.add_argument("--ent-coef-end", type=float, default=None)
    parser.add_argument("--shaping-start", type=float, default=None)
    parser.add_argument("--shaping-end", type=float, default=None)
    parser.add_argument("--shaping-hold-frac", type=float, default=None)
    parser.add_argument("--shaping-zero-frac", type=float, default=None)
    parser.add_argument(
        "--curriculum",
        choices=("intro_only", "mixed", "pilot_mixed", "intro_to_mixed", "staged_full", "gh200_full"),
        default=None,
    )
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--num-res-blocks", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--metrics-path", default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-games-per-diff", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--resume", default=None)

    args = parser.parse_args(argv)
    values = asdict(PPOConfig())
    values["preset"] = args.preset
    if args.preset in PRESET_OVERRIDES:
        values.update(PRESET_OVERRIDES[args.preset])

    for field in dataclasses.fields(PPOConfig):
        if field.name == "preset":
            continue
        cli_val = getattr(args, field.name, None)
        if cli_val is not None:
            values[field.name] = cli_val
    return PPOConfig(**values)


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    train(cfg)


if __name__ == "__main__":
    main()
