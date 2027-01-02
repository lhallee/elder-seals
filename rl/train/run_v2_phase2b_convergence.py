"""Phase 2B True-Convergence GH200 Pipeline for the Elder Seals V2 AI Suite.

Drives all three V2 flagship artifacts to full held-out convergence starting from the
verified Phase 2A baseline (40M steps: 16.91% Flagship-L, 18.37% Omniscient, 14.91% Student):

- Stage 1B (`flagship_converged`): Pure-WR (`pbrs=0.0, gamma=1.0, ent_guard=0.55`)
  convergence of `Flagship-L` (`16.1M`) + `FullStateCriticV2` (`8.9M`) up to `5.5h`
  with plateau early-stopping (`4` consecutive 648-game evals `< +0.5pp` after `3.5h`).
- Stage 2B (`omniscient_converged`): ControlNet zero-init warm-start of `OmniscientOracleV2`
  (`16.9M`) from converged `Flagship-L` (`~1.75h`, `~30-40M` pure-WR steps).
- Stage 3B (`distill_converged`): 48-iter on-policy DAgger distillation from converged
  `Flagship-L` into winning `CPUStudentV2` (`2.39M`, `~10 min`).
- Stage 4B (`student_converged`): Untethered high-speed pure-WR PPO (`--mode student_solo`,
  built-in value head only, zero critic/KL tether -> `~20k-35k sps` = `~90-140M` steps in
  `~1.15h`) pushing the `< 5 MB`, `~2.9 ms` browser bot decisively past `v1` on every bucket!
- Stage 5B (Final Exports & Deep Strategy Suite): Export converged `coach_weights_v2.bin` +
  `flagship_v2_webgpu.onnx`, run full `5,400`-game matched ladder (`Random`, `v1`,
  `CPUStudentV2-converged`, `Flagship-L-converged` greedy & 1-ply search, `OmniscientOracleV2`),
  run `16-try` Fair-vs-Omniscient solvability sweep (`900` seeds), emit `strategy_cards.json`,
  and mine fresh `300/300` x 9-bucket V2 Proven-Winnable Seed Bank (`winnable_seeds.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.eval.deep_strategy_analysis import (  # noqa: E402
    run_deep_strategy_analysis,
    run_multi_attempt_solvability_sweep,
)
from rl.export.export_v2_web import (  # noqa: E402
    export_cpu_student_v2,
    export_flagship_onnx,
    mine_v2_winnable_seeds,
    verify_cpu_student_export,
)
from rl.train.distill_v2 import DistillV2Config, run_distillation  # noqa: E402
from rl.train.train_v2_ppo import V2PPOConfig, train_v2  # noqa: E402


def run_phase2b(
    init_flagship: str,
    resume_flagship: str = "",
    start_stage: str = "1b",
    v1_ckpt: str = "rl/checkpoints/gh200_run/best.pt",
    output_root: str = "rl/checkpoints/v2_gh200_converged",
    flagship_max_sec: float = 19_800.0,
    flagship_min_sec: float = 12_600.0,
    flagship_lr_start: float = 6.0e-5,
    flagship_lr_end: float = 5.0e-6,
    omniscient_sec: float = 6_300.0,
    distill_iters: int = 48,
    student_solo_sec: float = 4_200.0,
    eval_games_per_cell: int = 600,
    search_games_per_cell: int = 50,
    counterfactual_games_per_pc: int = 200,
    solvability_seeds_per_cell: int = 100,
    solvability_attempts: int = 16,
    winnable_target_per_bucket: int = 300,
) -> dict[str, Any]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Stage 1B: Flagship-L True Convergence (pure P(win), ent_guard=0.55, 648-game evals)
    flag_dir = root / "flagship_converged"
    if start_stage == "2b":
        flag_ckpt = init_flagship or str(flag_dir / "best.pt")
        sum_p = flag_dir / "summary.json"
        flag_summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {"best_checkpoint": flag_ckpt}
        print(f"\n=== SKIPPING STAGE 1B (--start-stage 2b): using {flag_ckpt} ===", flush=True)
    else:
        print("\n=== STAGE 1B: Flagship-L True Convergence (Pure P(win), ent_guard=0.55) ===", flush=True)
        flag_summary = train_v2(
            V2PPOConfig(
                mode="flagship",
                warm_start_from="" if resume_flagship else init_flagship,
                resume=resume_flagship,
                num_envs=1024,
                rollout_steps=128,
                total_steps=300_000_000,
                max_wall_seconds=flagship_max_sec,
                ppo_epochs=2,
                minibatch_size=4096,
                grad_accum_steps=1,
                amp="bf16",
                lr_start=flagship_lr_start,
                lr_end=flagship_lr_end,
                critic_lr_mult=1.25,
                gamma_start=1.0,
                gamma_end=1.0,
                ent_coef_start=0.00010,
                ent_coef_end=0.00001,
                ent_guard=0.55,
                shaping_start=0.0,
                shaping_end=0.0,
                shaping_hold_frac=0.0,
                shaping_zero_frac=0.01,
                curriculum="mixed",
                log_interval=5,
                eval_interval=30,
                eval_games_per_diff=216,
                save_interval=30,
                early_stop_patience=4,
                early_stop_min_sec=flagship_min_sec,
                early_stop_min_delta=0.005,
                output_dir=str(flag_dir),
                metrics_path=str(flag_dir / "metrics.jsonl"),
            )
        )
        flag_ckpt = flag_summary["best_checkpoint"]

    # Stage 2B: OmniscientOracleV2 True Convergence (ControlNet warm-start from converged Flagship-L)
    print("\n=== STAGE 2B: OmniscientOracleV2 True Convergence ===", flush=True)
    omni_dir = root / "omniscient_converged"
    omni_summary = train_v2(
        V2PPOConfig(
            mode="omniscient",
            warm_start_from=flag_ckpt,
            num_envs=1024,
            rollout_steps=128,
            total_steps=120_000_000,
            max_wall_seconds=omniscient_sec,
            ppo_epochs=2,
            minibatch_size=4096,
            grad_accum_steps=1,
            amp="bf16",
            lr_start=7.0e-5,
            lr_end=5.0e-6,
            gamma_start=1.0,
            gamma_end=1.0,
            ent_coef_start=0.00010,
            ent_coef_end=0.00001,
            ent_guard=0.55,
            shaping_start=0.0,
            shaping_end=0.0,
            shaping_hold_frac=0.0,
            shaping_zero_frac=0.01,
            turn0_win_coef=1.0,
            curriculum="mixed",
            log_interval=5,
            eval_interval=25,
            eval_games_per_diff=216,
            save_interval=30,
            output_dir=str(omni_dir),
            metrics_path=str(omni_dir / "metrics.jsonl"),
        )
    )
    omni_ckpt = omni_summary["best_checkpoint"]

    # Stage 3B: 48-iter DAgger Distillation from Converged Flagship-L -> CPUStudentV2
    print("\n=== STAGE 3B: 48-Iter DAgger Distillation (Converged Flagship-L -> CPUStudentV2) ===", flush=True)
    distill_dir = root / "distill_converged"
    distill_summary = run_distillation(
        DistillV2Config(
            teacher_ckpt=flag_ckpt,
            arch="cpu_student",
            num_envs=512,
            rollout_steps=128,
            num_iters=distill_iters,
            distill_epochs=3,
            minibatch_size=4096,
            max_wall_seconds=1_200.0,
            eval_interval=6,
            eval_games_per_diff=144,
            output_dir=str(distill_dir),
        )
    )
    distilled_student_ckpt = distill_summary["winner_checkpoint"]

    # Stage 4B: Untethered High-Speed Pure-WR PPO on CPUStudentV2 (~20-35k sps -> 90-140M steps!)
    print("\n=== STAGE 4B: Untethered High-Speed Pure-WR PPO (CPUStudentV2 Solo) ===", flush=True)
    student_dir = root / "student_converged"
    student_summary = train_v2(
        V2PPOConfig(
            mode="student_solo",
            student_arch="cpu_student",
            init_student=distilled_student_ckpt,
            num_envs=1024,
            rollout_steps=128,
            total_steps=250_000_000,
            max_wall_seconds=student_solo_sec,
            ppo_epochs=3,
            minibatch_size=8192,
            grad_accum_steps=1,
            amp="bf16",
            lr_start=1.5e-4,
            lr_end=1.0e-5,
            gamma_start=1.0,
            gamma_end=1.0,
            ent_coef_start=0.00010,
            ent_coef_end=0.00001,
            ent_guard=0.55,
            shaping_start=0.0,
            shaping_end=0.0,
            shaping_hold_frac=0.0,
            shaping_zero_frac=0.01,
            curriculum="mixed",
            log_interval=10,
            eval_interval=40,
            eval_games_per_diff=216,
            save_interval=50,
            output_dir=str(student_dir),
            metrics_path=str(student_dir / "metrics.jsonl"),
        )
    )
    final_student_ckpt = student_summary["best_checkpoint"]

    # Stage 5B: Final Web Exports + 5,400-game Matched Ladder + 16-try Solvability + 300/300 V2 Seed Bank
    print("\n=== STAGE 5B: Final Exports + 5,400-Game Ladder + 16-Try Solvability + V2 Seed Bank ===", flush=True)
    export_dir = root / "web_export"
    bin_p, man_p = export_cpu_student_v2(final_student_ckpt, export_dir, prefix="coach_weights_v2", precision="fp16")
    cpu_ver = verify_cpu_student_export(final_student_ckpt, man_p, bin_p, num_states=128, latency_iters=400)
    onnx_rep = export_flagship_onnx(flag_ckpt, export_dir / "flagship_v2_webgpu.onnx", fp16=True)

    analysis_dir = root / "analysis"
    rep_path = analysis_dir / "deep_strategy_report.json"
    cards_path = analysis_dir / "strategy_cards.json"
    analysis_rep = run_deep_strategy_analysis(
        flagship_ckpt=flag_ckpt,
        omniscient_ckpt=omni_ckpt,
        student_ckpt=final_student_ckpt,
        v1_ckpt=v1_ckpt,
        games_per_cell=eval_games_per_cell,
        search_games_per_cell=search_games_per_cell,
        counterfactual_games_per_pc=counterfactual_games_per_pc,
        output_json=str(rep_path),
        strategy_cards_out=str(cards_path),
    )

    solv_rep = run_multi_attempt_solvability_sweep(
        flagship_ckpt=flag_ckpt,
        omniscient_ckpt=omni_ckpt,
        seeds_per_cell=solvability_seeds_per_cell,
        num_attempts=solvability_attempts,
        seed_base=202_700,
    )
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    rep_data["solvability_sweep"] = solv_rep
    rep_path.write_text(json.dumps(rep_data, indent=2) + "\n", encoding="utf-8")

    seed_bank = mine_v2_winnable_seeds(
        checkpoint_path=flag_ckpt,
        output_json=export_dir / "winnable_seeds.json",
        target_per_bucket=winnable_target_per_bucket,
        max_candidates_per_bucket=max(2500, winnable_target_per_bucket * 12),
        batch_size=256,
        attempts_per_seed=4,
    )

    total_sec = time.perf_counter() - t_start
    manifest = {
        "phase": "2B_converged",
        "total_elapsed_sec": round(total_sec, 1),
        "flagship_summary": flag_summary,
        "omniscient_summary": omni_summary,
        "distill_summary": distill_summary,
        "student_summary": student_summary,
        "cpu_export_verify": cpu_ver,
        "flagship_onnx": onnx_rep,
        "solvability_overall": solv_rep["overall"],
        "winnable_seeds_summary": {
            "path": str(export_dir / "winnable_seeds.json"),
            "overall_greedy_raw_seed_win_rate": seed_bank["overall_greedy_raw_seed_win_rate"],
            "overall_proven_winnable_rate": seed_bank["overall_proven_winnable_rate"],
            "total_saved": sum(len(v) for dm in seed_bank["seeds"].values() for v in dm.values()),
        },
        "analysis_report_path": str(rep_path),
        "strategy_cards_path": str(cards_path),
        "ladder_summary": {k: {"wr": v["win_rate"], "ci95": v["ci95"]} for k, v in analysis_rep["ladder"].items()},
    }
    (root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PHASE 2B CONVERGENCE COMPLETE] elapsed={total_sec/3600:.2f}h manifest={root / 'suite_manifest.json'}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2B True Convergence GH200 Pipeline.")
    parser.add_argument("--init-flagship", type=str, default="")
    parser.add_argument("--resume-flagship", type=str, default="")
    parser.add_argument("--start-stage", choices=("1b", "2b"), default="1b")
    parser.add_argument("--v1-ckpt", type=str, default="rl/checkpoints/gh200_run/best.pt")
    parser.add_argument("--output-root", type=str, default="rl/checkpoints/v2_gh200_converged")
    parser.add_argument("--flagship-max-sec", type=float, default=19_800.0)
    parser.add_argument("--flagship-min-sec", type=float, default=12_600.0)
    parser.add_argument("--flagship-lr-start", type=float, default=6.0e-5)
    parser.add_argument("--flagship-lr-end", type=float, default=5.0e-6)
    parser.add_argument("--omniscient-sec", type=float, default=6_300.0)
    parser.add_argument("--distill-iters", type=int, default=48)
    parser.add_argument("--student-solo-sec", type=float, default=4_200.0)
    ns = parser.parse_args(argv)
    run_phase2b(
        init_flagship=ns.init_flagship,
        resume_flagship=ns.resume_flagship,
        start_stage=ns.start_stage,
        v1_ckpt=ns.v1_ckpt,
        output_root=ns.output_root,
        flagship_max_sec=ns.flagship_max_sec,
        flagship_min_sec=ns.flagship_min_sec,
        flagship_lr_start=ns.flagship_lr_start,
        flagship_lr_end=ns.flagship_lr_end,
        omniscient_sec=ns.omniscient_sec,
        distill_iters=ns.distill_iters,
        student_solo_sec=ns.student_solo_sec,
    )


if __name__ == "__main__":
    main()
