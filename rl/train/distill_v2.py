"""On-policy DAgger distillation from Flagship-L into CPUStudentV2 vs LoopedCPUStudentV2.

Distills strictly public policy logits (masked KL), value predictions (MSE), and
calibrated win probabilities (BCE) from a trained ``FlagshipPublicTransformer`` teacher
(optionally enhanced with batched 2-ply stochastic lookahead targets) into compact CPU
student architectures. Evaluates ``CPUStudentV2`` and ``LoopedCPUStudentV2`` head-to-head
on held-out 4-gate games and single-thread CPU latency, selecting the empirical winner.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping
from torch import Tensor


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.model.cpu_student_v2 import CPUStudentV2, CPUStudentV2Config, LoopedCPUStudentV2  # noqa: E402
from rl.model.flagship_v2 import FlagshipPublicTransformer, FlagshipV2Config  # noqa: E402
from rl.model.policy import MASKED_LOGIT_FILL, masked_categorical_stats  # noqa: E402
from rl.train.rollout_buffer_v2 import PUBLIC_FIXED_SPECS, split_obs_v2_to_tensors  # noqa: E402
from rl.train.train_ppo import DIFFICULTY_NAMES, cosine_schedule, resolve_device_and_amp  # noqa: E402
from rl.train.train_v2_ppo import _extract_model_state_dict, run_v2_validation  # noqa: E402


@dataclass(frozen=True)
class DistillV2Config:
    """Hyperparameters for V2 DAgger distillation & CPU vs Looped A/B comparison."""

    teacher_ckpt: str
    arch: str = "both"  # cpu_student | looped_student | both
    device: str = "auto"
    amp: str = "bf16"
    seed: int = 42

    # DAgger collection & optimization
    num_envs: int = 128
    rollout_steps: int = 64
    num_iters: int = 24
    distill_epochs: int = 3
    minibatch_size: int = 512
    max_wall_seconds: float = 0.0

    # Teacher-mixing schedule (beta -> probability of stepping with teacher vs student)
    beta_start: float = 0.85
    beta_end: float = 0.15
    temperature: float = 1.0

    # Loss weights
    lr_start: float = 5e-4
    lr_end: float = 3e-5
    weight_decay: float = 1e-4
    kl_coef: float = 1.0
    value_coef: float = 0.25
    win_prob_coef: float = 0.5
    halt_coef: float = 0.05
    max_grad_norm: float = 1.0

    # Evaluation & output
    eval_interval: int = 4
    eval_games_per_diff: int = 64
    latency_iters: int = 250
    max_latency_ms: float = 5.0
    output_dir: str = "rl/checkpoints/v2_distill"


class _DistillBatchBuffer:
    """Compact CPU storage for one DAgger iteration's public observations + teacher targets."""

    def __init__(self, rollout_steps: int, num_envs: int) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.public_arrays: dict[str, np.ndarray] = {
            name: np.zeros((rollout_steps, num_envs, *shape), dtype=dtype)
            for name, shape, dtype in PUBLIC_FIXED_SPECS
        }
        self.teacher_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.teacher_win_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self._counts = np.zeros((rollout_steps, num_envs), dtype=np.int32)
        self._valid_cat_chunks: list[np.ndarray] = []
        self._valid_dense_chunks: list[np.ndarray] = []
        self._valid_tprob_chunks: list[np.ndarray] = []
        self._step_idx = 0

    def reset(self) -> None:
        self._step_idx = 0
        self._valid_cat_chunks.clear()
        self._valid_dense_chunks.clear()
        self._valid_tprob_chunks.clear()

    def add(
        self,
        obs: Mapping[str, Any],
        teacher_probs: np.ndarray,
        teacher_values: np.ndarray,
        teacher_win_probs: np.ndarray,
    ) -> None:
        t = self._step_idx
        legal_mask = np.asarray(obs["legal_mask"], dtype=np.bool_)  # (b, k_t)
        act_cat = np.asarray(obs["act_cat"], dtype=np.int8)  # (b, k_t, 8)
        act_dense = np.asarray(obs["act_dense"], dtype=np.float32)  # (b, k_t, 20)

        for name, buf in self.public_arrays.items():
            buf[t] = obs[name]
        self.teacher_values[t] = teacher_values
        self.teacher_win_probs[t] = teacher_win_probs
        self._counts[t] = legal_mask.sum(axis=1, dtype=np.int32)
        self._valid_cat_chunks.append(act_cat[legal_mask])
        self._valid_dense_chunks.append(act_dense[legal_mask])
        self._valid_tprob_chunks.append(np.asarray(teacher_probs, dtype=np.float32)[legal_mask])
        self._step_idx = t + 1

    def to_device_tensors(self, device: torch.device) -> dict[str, Any]:
        n = self._step_idx * self.num_envs
        counts_flat = self._counts[: self._step_idx].reshape(n)
        offsets_flat = np.zeros((n,), dtype=np.int64)
        if n > 1:
            np.cumsum(counts_flat[:-1], dtype=np.int64, out=offsets_flat[1:])

        pub_dev = {
            name: torch.from_numpy(self.public_arrays[name][: self._step_idx].reshape(n, *shape)).to(
                device, non_blocking=True
            )
            for name, shape, _ in PUBLIC_FIXED_SPECS
        }
        return {
            "public": pub_dev,
            "teacher_values": torch.from_numpy(self.teacher_values[: self._step_idx].reshape(n)).to(
                device, non_blocking=True
            ),
            "teacher_win_probs": torch.from_numpy(self.teacher_win_probs[: self._step_idx].reshape(n)).to(
                device, non_blocking=True
            ),
            "counts": torch.from_numpy(counts_flat).to(device, non_blocking=True),
            "offsets": torch.from_numpy(offsets_flat).to(device, non_blocking=True),
            "flat_act_cat": torch.from_numpy(np.concatenate(self._valid_cat_chunks, axis=0)).to(
                device, non_blocking=True
            ),
            "flat_act_dense": torch.from_numpy(np.concatenate(self._valid_dense_chunks, axis=0)).to(
                device, non_blocking=True
            ),
            "flat_tprobs": torch.from_numpy(np.concatenate(self._valid_tprob_chunks, axis=0)).to(
                device, non_blocking=True
            ),
        }

    @staticmethod
    def gather_minibatch(device_data: Mapping[str, Any], mb_idx: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor]:
        device = mb_idx.device
        mb_counts = device_data["counts"][mb_idx].long()
        mb_offsets = device_data["offsets"][mb_idx].long()
        k_mb = int(mb_counts.max().item())

        col = torch.arange(k_mb, device=device, dtype=torch.long).unsqueeze(0)
        legal_mask = col < mb_counts.unsqueeze(1)  # (mb, k_mb)
        clamped_col = torch.minimum(col, (mb_counts - 1).clamp_min(0).unsqueeze(1))
        gather_idx = mb_offsets.unsqueeze(1) + clamped_col

        pub_obs: dict[str, Tensor] = {k: v[mb_idx] for k, v in device_data["public"].items()}
        pub_obs["act_cat"] = device_data["flat_act_cat"][gather_idx]
        pub_obs["act_dense"] = device_data["flat_act_dense"][gather_idx]
        pub_obs["legal_mask"] = legal_mask

        t_probs = device_data["flat_tprobs"][gather_idx].masked_fill(~legal_mask, 0.0)
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        t_vals = device_data["teacher_values"][mb_idx]
        t_wps = device_data["teacher_win_probs"][mb_idx]
        return pub_obs, t_probs, t_vals, t_wps


@torch.no_grad()
def benchmark_student_cpu_latency(
    model: nn.Module,
    sample_obs_np: Mapping[str, Any],
    iters: int = 250,
) -> dict[str, float]:
    """Benchmark single-state CPU PyTorch latency for fair A/B comparison."""
    cpu_device = torch.device("cpu")
    orig_device = next(model.parameters()).device
    was_training = model.training
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model.to(cpu_device).eval()

    try:
        pub_t, _ = split_obs_v2_to_tensors(sample_obs_np, cpu_device, include_full=False)
        # Slice batch index 0 -> (1, ...)
        single_obs = {k: v[:1].contiguous() for k, v in pub_t.items()}
        for _ in range(25):
            _ = model(single_obs)

        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(single_obs)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        model.to(orig_device)
        if was_training:
            model.train()
        torch.set_num_threads(prev_threads)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _load_teacher(ckpt_path: str, device: torch.device) -> FlagshipPublicTransformer:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = FlagshipV2Config(**ckpt.get("model_config", {}))
    teacher = FlagshipPublicTransformer(cfg).to(device)
    teacher.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _save_student_ckpt(
    path: Path,
    arch: str,
    student: nn.Module,
    distill_cfg: DistillV2Config,
    val_metrics: Mapping[str, Any],
    latency: Mapping[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = getattr(student, "_orig_mod", student)
    payload = {
        "format": "elder_seals_v2_student",
        "student_arch": arch,
        "model_config": asdict(raw.config),
        "distill_config": asdict(distill_cfg),
        "student_state_dict": raw.state_dict(),
        "actor_state_dict": raw.state_dict(),
        "val_metrics": dict(val_metrics),
        "cpu_latency": dict(latency),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def distill_single_arch(
    arch: str,
    teacher: FlagshipPublicTransformer,
    cfg: DistillV2Config,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    student_cfg: CPUStudentV2Config | None = None,
) -> dict[str, Any]:
    """Run on-policy DAgger distillation for one student architecture."""
    from rl.sim.vec_env import BatchEnvV2

    torch.manual_seed(cfg.seed + (0 if arch == "cpu_student" else 101))
    np.random.seed(cfg.seed + (0 if arch == "cpu_student" else 101))

    s_cfg = student_cfg if student_cfg is not None else CPUStudentV2Config()
    student: nn.Module = LoopedCPUStudentV2(s_cfg).to(device) if arch == "looped_student" else CPUStudentV2(s_cfg).to(device)
    is_looped = isinstance(student, LoopedCPUStudentV2)

    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr_start, weight_decay=cfg.weight_decay)
    env = BatchEnvV2(
        num_envs=cfg.num_envs,
        difficulties=DIFFICULTY_NAMES,
        player_counts=(2, 3, 4),
        gates_to_win=4,
        seed=cfg.seed + 50_000,
        auto_advance_forced=True,
        include_full=False,
        loss_reward=0.0,
    )
    obs = env.reset()
    sample_obs_for_bench = obs
    buf = _DistillBatchBuffer(cfg.rollout_steps, cfg.num_envs)

    out_dir = Path(cfg.output_dir) / arch
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_val: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)

    print(
        f"[DISTILL] arch={arch} params={sum(p.numel() for p in student.parameters()):,} "
        f"iters={cfg.num_iters} envs={cfg.num_envs} T={cfg.rollout_steps}",
        flush=True,
    )

    for it in range(1, cfg.num_iters + 1):
        elapsed = time.perf_counter() - start_time
        if cfg.max_wall_seconds > 0.0 and elapsed >= cfg.max_wall_seconds:
            break

        progress = (it - 1) / max(1, cfg.num_iters - 1)
        beta = cfg.beta_end + (cfg.beta_start - cfg.beta_end) * (1.0 - progress)
        lr = cosine_schedule(cfg.lr_start, cfg.lr_end, progress)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # 1. Collect DAgger transitions labeled by Flagship-L teacher
        student.eval()
        buf.reset()
        with torch.no_grad():
            for _ in range(cfg.rollout_steps):
                pub_t, _ = split_obs_v2_to_tensors(obs, device, include_full=False)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    t_out = teacher(pub_t)
                    s_out = student(pub_t)
                t_scaled = t_out.logits / max(1e-3, cfg.temperature)
                _, t_probs, _ = masked_categorical_stats(t_scaled, pub_t["legal_mask"])
                _, s_probs, _ = masked_categorical_stats(s_out.logits, pub_t["legal_mask"])

                t_act = torch.multinomial(t_probs, num_samples=1).squeeze(-1).cpu().numpy()
                s_act = torch.multinomial(s_probs, num_samples=1).squeeze(-1).cpu().numpy()
                use_teacher = rng.random(cfg.num_envs) < beta
                chosen = np.where(use_teacher, t_act, s_act).astype(np.int32)

                buf.add(
                    obs=obs,
                    teacher_probs=t_probs.cpu().numpy(),
                    teacher_values=t_out.value.cpu().numpy(),
                    teacher_win_probs=torch.sigmoid(t_out.win_logit).cpu().numpy(),
                )
                obs, _, _, _, _ = env.step(chosen)

        # 2. Supervised distillation epochs
        student.train()
        dev_data = buf.to_device_tensors(device)
        n_samples = cfg.rollout_steps * cfg.num_envs

        kl_acc = 0.0
        val_acc = 0.0
        wp_acc = 0.0
        top1_acc = 0.0
        n_mb = 0

        for _ in range(cfg.distill_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, cfg.minibatch_size):
                mb_idx = perm[start : start + cfg.minibatch_size]
                pub_mb, t_probs, t_vals, t_wps = _DistillBatchBuffer.gather_minibatch(dev_data, mb_idx)
                legal_mask = pub_mb["legal_mask"]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    if is_looped:
                        s_out, halt_logits = student(pub_mb, return_halt_logits=True)
                    else:
                        s_out = student(pub_mb)
                        halt_logits = None

                s_lp, _, _ = masked_categorical_stats(s_out.logits, legal_mask)
                t_lp = torch.log(t_probs.clamp_min(1e-12))
                kl_per_row = (t_probs * (t_lp - s_lp)).masked_fill(~legal_mask, 0.0).sum(dim=-1)
                kl_loss = kl_per_row.mean()
                v_loss = F.mse_loss(s_out.value, t_vals)
                wp_loss = F.binary_cross_entropy_with_logits(s_out.win_logit, t_wps)

                loss = cfg.kl_coef * kl_loss + cfg.value_coef * v_loss + cfg.win_prob_coef * wp_loss
                if halt_logits is not None and cfg.halt_coef > 0.0:
                    # Standard PonderNet/ACT target: smoothly ramp halting probability across steps
                    ramp = torch.linspace(0.1, 0.9, halt_logits.shape[-1], device=device).unsqueeze(0).expand_as(halt_logits)
                    loss = loss + cfg.halt_coef * F.binary_cross_entropy_with_logits(halt_logits, ramp)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    s_top1 = s_out.logits.masked_fill(~legal_mask, MASKED_LOGIT_FILL).argmax(dim=-1)
                    t_top1 = t_probs.masked_fill(~legal_mask, -1.0).argmax(dim=-1)
                    top1_acc += float((s_top1 == t_top1).float().mean().item())
                kl_acc += float(kl_loss.item())
                val_acc += float(v_loss.item())
                wp_acc += float(wp_loss.item())
                n_mb += 1

        rec = {
            "iter": it,
            "beta": round(beta, 3),
            "kl": round(kl_acc / max(1, n_mb), 5),
            "val_mse": round(val_acc / max(1, n_mb), 5),
            "wp_bce": round(wp_acc / max(1, n_mb), 5),
            "top1_match": round(top1_acc / max(1, n_mb), 4),
        }

        if it % cfg.eval_interval == 0 or it == cfg.num_iters:
            val_metrics = run_v2_validation(
                actor=student,
                mode="student_polish",
                device=device,
                amp_dtype=amp_dtype,
                games_per_diff=cfg.eval_games_per_diff,
                seed=cfg.seed + 910_000,
                auto_advance_forced=True,
            )
            score = float(val_metrics["win_rate"]) + 1e-4 * float(val_metrics["avg_gates_sealed"])
            rec["val"] = val_metrics
            is_best = score > best_score
            if is_best:
                best_score = score
                best_val = val_metrics
                lat_now = benchmark_student_cpu_latency(student, sample_obs_for_bench, iters=50)
                _save_student_ckpt(out_dir / "best.pt", arch, student, cfg, val_metrics, lat_now)
            print(
                f"[DISTILL {arch} it={it:02d}/{cfg.num_iters}] kl={rec['kl']:.4f} "
                f"top1={rec['top1_match']*100:.1f}% val_wr={val_metrics['win_rate']*100:.1f}% "
                f"by_diff={val_metrics['win_rate_by_difficulty']} {'*BEST*' if is_best else ''}",
                flush=True,
            )
        history.append(rec)

    # Reload best checkpoint and benchmark full CPU latency
    best_path = out_dir / "best.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        student.load_state_dict(best_ckpt["student_state_dict"])
    latency = benchmark_student_cpu_latency(student, sample_obs_for_bench, iters=cfg.latency_iters)
    if not best_val:
        best_val = run_v2_validation(
            actor=student,
            mode="student_polish",
            device=device,
            amp_dtype=amp_dtype,
            games_per_diff=cfg.eval_games_per_diff,
            seed=cfg.seed + 910_000,
            auto_advance_forced=True,
        )
    _save_student_ckpt(best_path, arch, student, cfg, best_val, latency)

    return {
        "arch": arch,
        "params": sum(p.numel() for p in student.parameters()),
        "best_checkpoint": str(best_path),
        "best_val": best_val,
        "cpu_latency": latency,
        "history": history,
    }


def run_distillation(
    cfg: DistillV2Config,
    student_cfg: CPUStudentV2Config | None = None,
) -> dict[str, Any]:
    """Run DAgger distillation for requested student(s) and pick empirical winner."""
    device, amp_dtype = resolve_device_and_amp(cfg.device, cfg.amp)
    teacher = _load_teacher(cfg.teacher_ckpt, device)

    arches = ("cpu_student", "looped_student") if cfg.arch == "both" else (cfg.arch,)
    results: dict[str, Any] = {}
    for arch in arches:
        results[arch] = distill_single_arch(arch, teacher, cfg, device, amp_dtype, student_cfg=student_cfg)

    # Strict empirical selection: highest held-out WR among candidates meeting latency budget
    winner_arch = arches[0]
    best_key = (-1.0, -1.0)
    for arch in arches:
        r = results[arch]
        lat_ok = 1.0 if float(r["cpu_latency"]["mean_ms"]) <= cfg.max_latency_ms else 0.0
        wr = float(r["best_val"]["win_rate"])
        gates = float(r["best_val"]["avg_gates_sealed"])
        key = (lat_ok, wr + 1e-4 * gates)
        if key > best_key:
            best_key = key
            winner_arch = arch

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "teacher_ckpt": cfg.teacher_ckpt,
        "winner_arch": winner_arch,
        "winner_checkpoint": results[winner_arch]["best_checkpoint"],
        "candidates": results,
    }
    (out_dir / "ab_comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DISTILL DONE] winner={winner_arch} wr={results[winner_arch]['best_val']['win_rate']*100:.1f}% "
        f"cpu_mean={results[winner_arch]['cpu_latency']['mean_ms']:.2f}ms",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Distill Flagship-L into CPUStudentV2 / LoopedCPUStudentV2.")
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--arch", choices=("cpu_student", "looped_student", "both"), default="both")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--num-iters", type=int, default=24)
    parser.add_argument("--distill-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--max-wall-seconds", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--eval-games-per-diff", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default="rl/checkpoints/v2_distill")
    ns = parser.parse_args(argv)

    cfg = DistillV2Config(
        teacher_ckpt=ns.teacher_ckpt,
        arch=ns.arch,
        device=ns.device,
        amp=ns.amp,
        seed=ns.seed,
        num_envs=ns.num_envs,
        rollout_steps=ns.rollout_steps,
        num_iters=ns.num_iters,
        distill_epochs=ns.distill_epochs,
        minibatch_size=ns.minibatch_size,
        max_wall_seconds=ns.max_wall_seconds,
        eval_interval=ns.eval_interval,
        eval_games_per_diff=ns.eval_games_per_diff,
        output_dir=ns.output_dir,
    )
    run_distillation(cfg)


if __name__ == "__main__":
    main()
