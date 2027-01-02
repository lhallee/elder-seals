"""On-Policy DAgger Distillation (`CatanFlagshipTransformer` -> `CatanCPUStudent`).

Distills the converged ~14.3M `CatanFlagshipTransformer` teacher into the ~2.17M
browser-ready `CatanCPUStudent` (`< 4.5 MB` FP16, `< 4 ms` pure JS) using:
- On-policy DAgger state visitation (linearly decaying teacher rollout control
  `beta: 1.0 -> 0.25` across mixed 3P/4P `beginner`/`variable` matches, plus 15%
  Strong Heuristic Anchor opponent tables for tactical out-of-distribution coverage).
- Masked KL policy distillation loss: `KL(pi_teacher || pi_student)` over `legal_mask`.
- Calibrated win-probability BCE loss against teacher `sigmoid(win_logit)` plus
  value-head MSE matching teacher `value`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl_catan.model import (  # noqa: E402
    CatanCPUStudent,
    CatanCPUStudentConfig,
    CatanFlagshipConfig,
    CatanFlagshipTransformer,
    masked_categorical_stats,
)
from rl_catan.sim import BatchCatanEnv  # noqa: E402
from rl_catan.sim.featurizer import PUBLIC_OBS_KEYS  # noqa: E402
from rl_catan.sim.heuristic_bot import choose_heuristic_batch_kernel  # noqa: E402
from rl_catan.train.train_catan_ppo import (  # noqa: E402
    append_jsonl,
    cosine_schedule,
    evaluate_catan_policy,
    resolve_device_and_amp,
)


@dataclass(frozen=True)
class CatanDistillConfig:
    """Hyperparameters for on-policy DAgger distillation into `CatanCPUStudent`."""

    teacher_ckpt: str = ""
    init_student: str = ""
    device: str = "auto"
    amp: str = "bf16"
    seed: int = 101

    num_envs: int = 128
    rollout_steps: int = 64
    num_iters: int = 120
    epochs_per_iter: int = 2
    minibatch_size: int = 512
    max_episode_steps: int = 1000
    max_wall_seconds: float = 0.0

    beta_start: float = 1.0
    beta_end: float = 0.25
    heur_table_frac: float = 0.15
    temperature: float = 1.0

    lr_start: float = 5e-4
    lr_end: float = 3e-5
    weight_decay: float = 1e-4
    value_loss_coef: float = 0.25
    win_loss_coef: float = 0.35
    max_grad_norm: float = 1.0

    output_dir: str = "rl_catan/checkpoints/catan_distill"
    eval_interval: int = 15
    eval_games_per_mode: int = 40


def compute_distill_losses(
    student_logits: torch.Tensor,
    student_value: torch.Tensor,
    student_win_logit: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_value: torch.Tensor,
    teacher_win_logit: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(kl_loss, val_loss, win_loss, top1_agreement)`."""
    inv_t = 1.0 / max(float(temperature), 1e-4)
    lm = legal_mask.bool()
    t_masked = (teacher_logits.float() * inv_t).masked_fill(~lm, -1e9)
    s_masked = (student_logits.float() * inv_t).masked_fill(~lm, -1e9)

    t_probs = F.softmax(t_masked, dim=-1) * lm.float()
    t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    t_logp = torch.log(t_probs.clamp_min(1e-12))
    s_logp = F.log_softmax(s_masked, dim=-1)

    kl = torch.where(lm, t_probs * (t_logp - s_logp), torch.zeros_like(t_probs)).sum(dim=-1).mean()
    kl = kl * (float(temperature) ** 2)
    val_loss = F.mse_loss(student_value.float(), teacher_value.float())
    t_wp = torch.sigmoid(teacher_win_logit.float()).clamp(1e-5, 1.0 - 1e-5)
    win_loss = F.binary_cross_entropy_with_logits(student_win_logit.float(), t_wp)

    agree = (student_logits.float().masked_fill(~lm, -1e9).argmax(dim=-1) == teacher_logits.float().masked_fill(~lm, -1e9).argmax(dim=-1)).float().mean()
    return kl, val_loss, win_loss, agree


def distill_catan(
    cfg: CatanDistillConfig,
    teacher_override: CatanFlagshipTransformer | None = None,
    student_cfg_override: CatanCPUStudentConfig | None = None,
) -> dict[str, Any]:
    """Run on-policy DAgger distillation from Flagship teacher into `CatanCPUStudent`."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device, amp_dtype = resolve_device_and_amp(cfg.device, cfg.amp)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "distill_metrics.jsonl"

    if teacher_override is not None:
        teacher = teacher_override.to(device).eval()
    else:
        assert cfg.teacher_ckpt, "Either `teacher_ckpt` or `teacher_override` must be provided."
        t_ckpt = torch.load(cfg.teacher_ckpt, map_location=device, weights_only=False)
        t_cfg = CatanFlagshipConfig.from_dict(t_ckpt["model_config"])
        teacher = CatanFlagshipTransformer(t_cfg).to(device)
        teacher.load_state_dict(t_ckpt["actor_state_dict"])
        teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student_cfg = student_cfg_override if student_cfg_override is not None else CatanCPUStudentConfig()
    student = CatanCPUStudent(student_cfg).to(device)
    if cfg.init_student:
        s_ckpt = torch.load(cfg.init_student, map_location=device, weights_only=False)
        student.load_state_dict(s_ckpt["actor_state_dict"])

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg.lr_start,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    env = BatchCatanEnv(
        num_envs=cfg.num_envs,
        player_counts=(3, 4),
        board_layouts=("beginner", "variable"),
        seed=cfg.seed,
        include_full=False,
        auto_reset=True,
        max_episode_steps=cfg.max_episode_steps,
    )
    rng = np.random.default_rng(cfg.seed + 409)
    obs = env.reset(encode=True)

    t_start = time.perf_counter()
    best_wr = -1.0
    total_samples = 0
    last_metrics: dict[str, float] = {}
    last_eval_it = 0

    def _eval_and_save(cur_it: int) -> None:
        nonlocal best_wr, last_eval_it
        last_eval_it = cur_it
        if cfg.eval_games_per_mode > 0:
            ev4 = evaluate_catan_policy(student, device, amp_dtype, 4, "heuristic", cfg.eval_games_per_mode, 97000, cfg.max_episode_steps)
            ev3 = evaluate_catan_policy(student, device, amp_dtype, 3, "heuristic", cfg.eval_games_per_mode, 97500, cfg.max_episode_steps)
            overall = 0.5 * (ev4["win_rate"] + ev3["win_rate"])
            eval_rec = {
                "iter": cur_it,
                "eval_4p_heur_wr": ev4["win_rate"],
                "eval_3p_heur_wr": ev3["win_rate"],
                "eval_overall_heur_wr": overall,
                "eval_4p_brier": ev4["brier"],
            }
            append_jsonl(metrics_path, eval_rec)
            print(
                f"  [DISTILL EVAL it={cur_it:03d}] 4P_vs_Heur={ev4['win_rate']*100:.1f}% | "
                f"3P_vs_Heur={ev3['win_rate']*100:.1f}% | Brier={ev4['brier']:.3f}"
            )
        else:
            overall = 0.0
            eval_rec = {"iter": cur_it, "eval_overall_heur_wr": 0.0}
        payload = {
            "arch": "cpu_student_catan",
            "model_config": student_cfg.to_dict(),
            "actor_state_dict": student.state_dict(),
            "distill_config": asdict(cfg),
            "eval_metrics": eval_rec,
        }
        torch.save(payload, out_dir / "latest.pt")
        if overall >= best_wr or not (out_dir / "best.pt").exists():
            best_wr = max(best_wr, overall)
            torch.save(payload, out_dir / "best.pt")

    last_completed_it = 0
    for it in range(1, cfg.num_iters + 1):
        elapsed = time.perf_counter() - t_start
        if cfg.max_wall_seconds > 0.0 and elapsed >= cfg.max_wall_seconds:
            break

        frac = (
            min(1.0, elapsed / cfg.max_wall_seconds)
            if cfg.max_wall_seconds > 0.0
            else min(1.0, (it - 1) / float(max(1, cfg.num_iters - 1)))
        )
        beta = cfg.beta_start + (cfg.beta_end - cfg.beta_start) * frac
        cur_lr = cosine_schedule(cfg.lr_start, cfg.lr_end, frac)
        optimizer.param_groups[0]["lr"] = cur_lr

        # Collect on-policy DAgger batch with teacher targets
        buf_pub: dict[str, list[np.ndarray]] = {k: [] for k in PUBLIC_OBS_KEYS}
        buf_lc: list[np.ndarray] = []
        buf_t_logits: list[np.ndarray] = []
        buf_t_val: list[np.ndarray] = []
        buf_t_win: list[np.ndarray] = []
        max_k_roll = 1

        student.eval()
        heur_table = rng.random(cfg.num_envs) < cfg.heur_table_frac
        heur_seat = rng.integers(0, 4, size=cfg.num_envs)

        with torch.no_grad():
            for _step in range(cfg.rollout_steps):
                lc = obs["legal_counts"].copy()
                k_cur = max(1, int(lc.max()))
                max_k_roll = max(max_k_roll, k_cur)

                pub_t = {
                    k: torch.as_tensor(obs[k][:, :k_cur] if k in ("act_cat", "act_dense", "legal_mask") else obs[k], device=device)
                    for k in PUBLIC_OBS_KEYS
                }
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    t_out = teacher(pub_t)
                    s_out = student(pub_t)

                for k in PUBLIC_OBS_KEYS:
                    arr = obs[k][:, :k_cur] if k in ("act_cat", "act_dense", "legal_mask") else obs[k]
                    buf_pub[k].append(arr.copy())
                buf_lc.append(lc)
                buf_t_logits.append(t_out.logits.float().cpu().numpy())
                buf_t_val.append(t_out.value.float().cpu().numpy())
                buf_t_win.append(t_out.win_logit.float().cpu().numpy())

                # Rollout action selection: beta teacher vs (1-beta) student, plus optional heuristic opponent seat
                t_acts, _, _ = masked_categorical_stats(t_out.logits, pub_t["legal_mask"])
                s_acts, _, _ = masked_categorical_stats(s_out.logits, pub_t["legal_mask"])
                use_teacher = rng.random(cfg.num_envs) < beta
                chosen = np.where(use_teacher, t_acts.cpu().numpy(), s_acts.cpu().numpy()).astype(np.int32)

                heur_turn = heur_table & (obs["acting_players"] != (heur_seat % np.where(obs["global_cat"][:, 0] == 0, 3, 4)))
                if bool(heur_turn.any()):
                    tie_seeds = rng.integers(0, 2**31 - 1, size=cfg.num_envs, dtype=np.uint32)
                    choose_heuristic_batch_kernel(
                        env.bufs.state_i16,
                        env.bufs.legal_actions,
                        lc,
                        heur_turn,
                        tie_seeds,
                        chosen,
                    )

                obs, _, _ = env.step(chosen)

        # Pad variable-K steps to `max_k_roll` and flatten `(T*N, ...)`
        n_total = cfg.rollout_steps * cfg.num_envs
        total_samples += n_total

        flat_pub: dict[str, np.ndarray] = {}
        for k in PUBLIC_OBS_KEYS:
            if k in ("act_cat", "act_dense", "legal_mask"):
                shape_tail = buf_pub[k][0].shape[2:]
                dtype = buf_pub[k][0].dtype
                out_arr = np.zeros((cfg.rollout_steps, cfg.num_envs, max_k_roll) + shape_tail, dtype=dtype)
                for s_i, arr in enumerate(buf_pub[k]):
                    kc = arr.shape[1]
                    out_arr[s_i, :, :kc] = arr
                flat_pub[k] = out_arr.reshape((n_total, max_k_roll) + shape_tail)
            else:
                flat_pub[k] = np.concatenate(buf_pub[k], axis=0)

        flat_lc = np.concatenate(buf_lc, axis=0)
        t_logits_arr = np.full((cfg.rollout_steps, cfg.num_envs, max_k_roll), -1e9, dtype=np.float32)
        for s_i, arr in enumerate(buf_t_logits):
            t_logits_arr[s_i, :, : arr.shape[1]] = arr
        flat_t_logits = t_logits_arr.reshape(n_total, max_k_roll)
        flat_t_val = np.concatenate(buf_t_val, axis=0)
        flat_t_win = np.concatenate(buf_t_win, axis=0)

        # Optimize student over collected DAgger dataset
        student.train()
        kls: list[float] = []
        vls: list[float] = []
        wls: list[float] = []
        agrees: list[float] = []

        for _ep in range(cfg.epochs_per_iter):
            perm = rng.permutation(n_total)
            for start in range(0, n_total, cfg.minibatch_size):
                mb_idx = perm[start : start + cfg.minibatch_size]
                if mb_idx.size < 8:
                    continue
                k_mb = max(1, int(flat_lc[mb_idx].max()))
                pub_mb = {
                    k: torch.as_tensor(
                        flat_pub[k][mb_idx, :k_mb] if k in ("act_cat", "act_dense", "legal_mask") else flat_pub[k][mb_idx],
                        device=device,
                    )
                    for k in PUBLIC_OBS_KEYS
                }
                t_log_mb = torch.as_tensor(flat_t_logits[mb_idx, :k_mb], device=device)
                t_val_mb = torch.as_tensor(flat_t_val[mb_idx], device=device)
                t_win_mb = torch.as_tensor(flat_t_win[mb_idx], device=device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    s_out = student(pub_mb)
                kl, v_loss, w_loss, agree = compute_distill_losses(
                    s_out.logits,
                    s_out.value,
                    s_out.win_logit,
                    t_log_mb,
                    t_val_mb,
                    t_win_mb,
                    pub_mb["legal_mask"],
                    temperature=cfg.temperature,
                )
                loss = kl + cfg.value_loss_coef * v_loss + cfg.win_loss_coef * w_loss
                assert torch.isfinite(loss), f"Non-finite distillation loss at iter {it}"
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                optimizer.step()

                kls.append(float(kl.item()))
                vls.append(float(v_loss.item()))
                wls.append(float(w_loss.item()))
                agrees.append(float(agree.item()))

        last_metrics = {
            "iter": it,
            "samples": total_samples,
            "beta": round(beta, 3),
            "kl": float(np.mean(kls)) if kls else 0.0,
            "val_mse": float(np.mean(vls)) if vls else 0.0,
            "win_bce": float(np.mean(wls)) if wls else 0.0,
            "top1_agree": float(np.mean(agrees)) if agrees else 0.0,
        }
        append_jsonl(metrics_path, last_metrics)
        if it == 1 or it % 5 == 0:
            print(
                f"[DISTILL it={it:03d}] samples={total_samples:8,d} beta={beta:.2f} "
                f"kl={last_metrics['kl']:.4f} agree={last_metrics['top1_agree']*100:.1f}% "
                f"val={last_metrics['val_mse']:.4f} wp={last_metrics['win_bce']:.4f}"
            )

        last_completed_it = it
        if it % cfg.eval_interval == 0 or it == cfg.num_iters:
            _eval_and_save(it)

    # Guarantee final eval + `best.pt` even when `max_wall_seconds` stops early!
    if last_eval_it != last_completed_it or not (out_dir / "best.pt").exists():
        _eval_and_save(last_completed_it)

    summary = {
        "total_samples": total_samples,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_overall_heur_wr": best_wr,
        "last_metrics": last_metrics,
    }
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> CatanDistillConfig:
    p = argparse.ArgumentParser(description="On-Policy DAgger Distillation for Isles of Casco")
    p.add_argument("--teacher-ckpt", type=str, required=True)
    p.add_argument("--init-student", type=str, default="")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--num-iters", type=int, default=120)
    p.add_argument("--epochs-per-iter", type=int, default=2)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--max-wall-seconds", type=float, default=0.0)
    p.add_argument("--output-dir", type=str, default="rl_catan/checkpoints/catan_distill")
    p.add_argument("--eval-interval", type=int, default=15)
    p.add_argument("--eval-games-per-mode", type=int, default=40)
    args = p.parse_args(argv)
    return CatanDistillConfig(**vars(args))


if __name__ == "__main__":
    distill_catan(parse_args())
