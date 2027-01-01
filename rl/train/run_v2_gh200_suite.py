"""Single-command GH200 Phase 2 orchestrator for the complete Elder Seals V2 AI Suite.

Executes all five stages sequentially inside a strict wall-clock budget (default ~5.5h < 6h cap):
0. Optional 60-second GH200 Roofline Auto-Tuner sweeping ``(num_envs, minibatch_size, ppo_epochs,
   compile_model)`` under a ``< 75 GB`` VRAM safety cap to saturate Hopper BF16 + 64 Grace cores.
1. Flagship-L (~16.1M) + FullStateCriticV2 (~8.9M) Asymmetric PPO (~3.2h).
2. OmniscientOracleV2 (~16.9M) warm-started from Flagship-L + FullStateCriticV2 (~1.0h).
3. On-policy DAgger Distillation A/B (CPUStudentV2 vs LoopedCPUStudentV2, ~0.45h).
4. Asymmetric-Critic PPO Polish on empirical winning student with KL anchor (~0.40h).
5. Web Exports (``coach_weights_v2.bin`` + ``flagship_v2_webgpu.onnx``) + 5,400-game Matched-Seed
   Deep Strategy Analysis (``deep_strategy_report.json`` + ``strategy_cards.json``) + fresh V2
   300/300 x 9-bucket Proven-Winnable Seed Bank (``winnable_seeds.json``) (~0.35h).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import torch
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.eval.deep_strategy_analysis import run_deep_strategy_analysis  # noqa: E402
from rl.export.export_v2_web import (  # noqa: E402
    export_cpu_student_v2,
    export_flagship_onnx,
    mine_v2_winnable_seeds,
    verify_cpu_student_export,
)
from rl.train.distill_v2 import DistillV2Config, run_distillation  # noqa: E402
from rl.train.train_v2_ppo import V2PPOConfig, V2_PRESET_OVERRIDES, train_v2  # noqa: E402


def _cfg_from_preset(preset: str, **overrides: Any) -> V2PPOConfig:
    vals = dict(V2_PRESET_OVERRIDES[preset])
    vals["preset"] = preset
    vals.update(overrides)
    return V2PPOConfig(**vals)


def benchmark_gh200_roofline(
    max_vram_gb: float = 75.0,
    test_compile: bool = False,
) -> dict[str, Any]:
    """Run a quick ~45-60s live roofline sweep on GH200 to pick peak steps/sec with VRAM < 75 GB."""
    candidates: list[dict[str, Any]] = [
        {"num_envs": 512, "rollout_steps": 128, "minibatch_size": 2048, "ppo_epochs": 3, "compile_model": False},
        {"num_envs": 512, "rollout_steps": 128, "minibatch_size": 4096, "ppo_epochs": 3, "compile_model": False},
        {"num_envs": 1024, "rollout_steps": 128, "minibatch_size": 4096, "ppo_epochs": 2, "compile_model": False},
        {"num_envs": 1024, "rollout_steps": 128, "minibatch_size": 8192, "ppo_epochs": 2, "compile_model": False},
    ]
    results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] = dict(candidates[0])
    best_sps = -1.0

    print("\n=== STAGE 0: GH200 Roofline Saturation Benchmark ===", flush=True)
    for cand in candidates:
        with tempfile.TemporaryDirectory(prefix="gh200_roofline_") as td:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Run 2 full updates (skipping heavy val by setting eval_games_per_diff=3 & eval_interval=99)
                steps_2u = cand["num_envs"] * cand["rollout_steps"] * 2
                res = train_v2(
                    _cfg_from_preset(
                        "gh200_flagship",
                        num_envs=cand["num_envs"],
                        rollout_steps=cand["rollout_steps"],
                        minibatch_size=cand["minibatch_size"],
                        ppo_epochs=cand["ppo_epochs"],
                        compile_model=cand["compile_model"],
                        total_steps=steps_2u,
                        max_wall_seconds=90.0,
                        eval_interval=999,
                        eval_games_per_diff=3,
                        log_interval=1,
                        save_interval=999,
                        output_dir=td,
                        metrics_path=f"{td}/m.jsonl",
                    )
                )
                sps = float(res["overall_steps_per_sec"])
                vram = float(res["peak_vram_gb"])
                rec = {**cand, "sps": sps, "peak_vram_gb": vram, "ok": vram < max_vram_gb}
                results.append(rec)
                print(
                    f"[ROOFLINE] envs={cand['num_envs']} mb={cand['minibatch_size']} ep={cand['ppo_epochs']} "
                    f"compile={cand['compile_model']} -> sps={sps:.0f} vram={vram:.2f}GB ok={rec['ok']}",
                    flush=True,
                )
                if rec["ok"] and sps > best_sps:
                    best_sps = sps
                    best_cfg = dict(cand)
            except Exception as exc:
                results.append({**cand, "error": str(exc), "ok": False})
                print(f"[ROOFLINE] FAILED {cand}: {exc}", flush=True)

    # Optionally test torch.compile(dynamic=True) on the top eager winner
    if test_compile and best_sps > 0.0:
        comp_cand = {**best_cfg, "compile_model": True}
        with tempfile.TemporaryDirectory(prefix="gh200_roofline_compile_") as td:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                steps_3u = comp_cand["num_envs"] * comp_cand["rollout_steps"] * 3
                res = train_v2(
                    _cfg_from_preset(
                        "gh200_flagship",
                        num_envs=comp_cand["num_envs"],
                        rollout_steps=comp_cand["rollout_steps"],
                        minibatch_size=comp_cand["minibatch_size"],
                        ppo_epochs=comp_cand["ppo_epochs"],
                        compile_model=True,
                        total_steps=steps_3u,
                        max_wall_seconds=150.0,
                        eval_interval=999,
                        eval_games_per_diff=3,
                        log_interval=1,
                        save_interval=999,
                        output_dir=td,
                        metrics_path=f"{td}/m.jsonl",
                    )
                )
                sps = float(res["overall_steps_per_sec"])
                vram = float(res["peak_vram_gb"])
                rec = {**comp_cand, "sps": sps, "peak_vram_gb": vram, "ok": vram < max_vram_gb}
                results.append(rec)
                print(f"[ROOFLINE COMPILE] sps={sps:.0f} vram={vram:.2f}GB ok={rec['ok']}", flush=True)
                if rec["ok"] and sps > best_sps * 1.05:
                    best_sps = sps
                    best_cfg = comp_cand
            except Exception as exc:
                results.append({**comp_cand, "error": str(exc), "ok": False})
                print(f"[ROOFLINE COMPILE] FAILED: {exc}", flush=True)

    print(f"[ROOFLINE WINNER] {best_cfg} ({best_sps:.0f} sps)", flush=True)
    return {"winner": best_cfg, "winner_sps": best_sps, "trials": results}


def run_suite(
    output_root: str = "rl/checkpoints/v2_gh200_suite",
    v1_ckpt: str = "",
    flagship_warm_start: str = "",
    skip_stage1: bool = False,
    num_envs: int | None = None,
    minibatch_size: int | None = None,
    ppo_epochs: int | None = None,
    compile_model: bool | None = None,
    auto_tune_roofline: bool = True,
    test_compile: bool = False,
    flagship_sec: float = 11_500.0,
    omniscient_sec: float = 3_600.0,
    distill_sec: float = 1_600.0,
    polish_sec: float = 1_400.0,
    eval_games_per_cell: int = 600,
    search_games_per_cell: int = 50,
    counterfactual_games_per_pc: int = 200,
    winnable_target_per_bucket: int = 300,
) -> dict[str, Any]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Stage 0: Roofline auto-tuning unless explicit knobs are manually pinned
    roofline_report: dict[str, Any] | None = None
    tuned_envs = num_envs
    tuned_mb = minibatch_size
    tuned_ep = ppo_epochs
    tuned_compile = compile_model

    if auto_tune_roofline and (num_envs is None and minibatch_size is None and ppo_epochs is None):
        roofline_report = benchmark_gh200_roofline(max_vram_gb=75.0, test_compile=test_compile)
        w = roofline_report["winner"]
        tuned_envs = int(w["num_envs"])
        tuned_mb = int(w["minibatch_size"])
        tuned_ep = int(w["ppo_epochs"])
        tuned_compile = bool(w["compile_model"])
    else:
        tuned_envs = tuned_envs if tuned_envs is not None else 512
        tuned_mb = tuned_mb if tuned_mb is not None else 4096
        tuned_ep = tuned_ep if tuned_ep is not None else 3
        tuned_compile = bool(tuned_compile) if tuned_compile is not None else False

    # Stage 1: Flagship-L + FullStateCriticV2 Asymmetric PPO (fresh, warm-start, or skipped if completed)
    flag_dir = root / "flagship"
    if skip_stage1 and (flag_dir / "best.pt").exists():
        print(f"\n=== STAGE 1: SKIPPED (reusing completed {flag_dir / 'best.pt'}) ===", flush=True)
        flag_ckpt = str(flag_dir / "best.pt")
        sum_p = flag_dir / "summary.json"
        flag_summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {"best_checkpoint": flag_ckpt}
    else:
        print(
            f"\n=== STAGE 1: Flagship-L + FullStateCriticV2 Asymmetric PPO "
            f"(envs={tuned_envs}, mb={tuned_mb}, ep={tuned_ep}, compile={tuned_compile}, warm_start={bool(flagship_warm_start)}) ===",
            flush=True,
        )
        stage1_overrides: dict[str, Any] = {
            "num_envs": tuned_envs,
            "minibatch_size": tuned_mb,
            "ppo_epochs": tuned_ep,
            "compile_model": tuned_compile,
            "total_steps": 300_000_000,  # wall-clock capped cleanly at flagship_sec
            "max_wall_seconds": flagship_sec,
            "output_dir": str(flag_dir),
            "metrics_path": str(flag_dir / "metrics.jsonl"),
        }
        if flagship_warm_start:
            stage1_overrides.update(
                {
                    "warm_start_from": flagship_warm_start,
                    "lr_start": 8.0e-5,
                    "lr_end": 1.0e-5,
                    "ent_coef_start": 0.00015,
                    "ent_coef_end": 0.00003,
                    "gamma_start": 1.0,
                    "gamma_end": 1.0,
                    "shaping_start": 0.03,
                    "shaping_end": 0.0,
                    "shaping_hold_frac": 0.0,
                    "shaping_zero_frac": 0.75,
                    "curriculum": "mixed",
                    "eval_interval": 20,
                }
            )
        flag_summary = train_v2(_cfg_from_preset("gh200_flagship", **stage1_overrides))
        flag_ckpt = flag_summary["best_checkpoint"]

    # Stage 2: OmniscientOracleV2 warm-started from Flagship-L + FullStateCriticV2
    print("\n=== STAGE 2: OmniscientOracleV2 Warm-Started Full-State PPO ===", flush=True)
    omni_dir = root / "omniscient"
    omni_summary = train_v2(
        _cfg_from_preset(
            "gh200_omniscient",
            warm_start_from=flag_ckpt,
            num_envs=tuned_envs,
            minibatch_size=tuned_mb,
            ppo_epochs=tuned_ep,
            compile_model=tuned_compile,
            total_steps=120_000_000,  # wall-clock capped cleanly at omniscient_sec
            max_wall_seconds=omniscient_sec,
            output_dir=str(omni_dir),
            metrics_path=str(omni_dir / "metrics.jsonl"),
        )
    )
    omni_ckpt = omni_summary["best_checkpoint"]

    # Stage 3: DAgger Distillation A/B (CPUStudentV2 vs LoopedCPUStudentV2)
    print("\n=== STAGE 3: DAgger Distillation A/B (CPUStudentV2 vs LoopedCPUStudentV2) ===", flush=True)
    distill_dir = root / "distill"
    distill_summary = run_distillation(
        DistillV2Config(
            teacher_ckpt=flag_ckpt,
            arch="both",
            num_envs=min(512, tuned_envs),
            rollout_steps=128,
            num_iters=32,
            distill_epochs=3,
            minibatch_size=min(4096, tuned_mb),
            max_wall_seconds=distill_sec / 2.0,
            eval_interval=4,
            eval_games_per_diff=144,
            output_dir=str(distill_dir),
        )
    )
    winner_arch = distill_summary["winner_arch"]
    winner_distill_ckpt = distill_summary["winner_checkpoint"]

    # Stage 4: Asymmetric-Critic PPO Polish on empirical winning student
    print(f"\n=== STAGE 4: Asymmetric-Critic PPO Polish ({winner_arch}) ===", flush=True)
    polish_dir = root / "student_polish"
    polish_summary = train_v2(
        _cfg_from_preset(
            "gh200_student_polish",
            student_arch=winner_arch,
            init_student=winner_distill_ckpt,
            init_critic=flag_ckpt,
            teacher_ckpt=flag_ckpt,
            num_envs=tuned_envs,
            minibatch_size=max(4096, tuned_mb),
            total_steps=80_000_000,  # wall-clock capped cleanly at polish_sec
            max_wall_seconds=polish_sec,
            output_dir=str(polish_dir),
            metrics_path=str(polish_dir / "metrics.jsonl"),
        )
    )
    final_student_ckpt = polish_summary["best_checkpoint"]

    # Stage 5: Web Exports + 5,400-game Matched-Seed Deep Strategy Analysis + V2 Winnable Seed Bank
    print("\n=== STAGE 5: Web Exports + Deep Strategy Analysis + V2 Winnable Seed Bank ===", flush=True)
    export_dir = root / "web_export"
    bin_p, man_p = export_cpu_student_v2(final_student_ckpt, export_dir, prefix="coach_weights_v2", precision="fp16")
    cpu_ver = verify_cpu_student_export(final_student_ckpt, man_p, bin_p, num_states=128, latency_iters=400)
    onnx_rep = export_flagship_onnx(flag_ckpt, export_dir / "flagship_v2_webgpu.onnx", fp16=True)

    analysis_dir = root / "analysis"
    analysis_rep = run_deep_strategy_analysis(
        flagship_ckpt=flag_ckpt,
        omniscient_ckpt=omni_ckpt,
        student_ckpt=final_student_ckpt,
        v1_ckpt=v1_ckpt,
        games_per_cell=eval_games_per_cell,
        search_games_per_cell=search_games_per_cell,
        counterfactual_games_per_pc=counterfactual_games_per_pc,
        output_json=str(analysis_dir / "deep_strategy_report.json"),
        strategy_cards_out=str(analysis_dir / "strategy_cards.json"),
    )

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
        "total_elapsed_sec": round(total_sec, 1),
        "roofline": roofline_report,
        "selected_hyperparams": {
            "num_envs": tuned_envs,
            "minibatch_size": tuned_mb,
            "ppo_epochs": tuned_ep,
            "compile_model": tuned_compile,
        },
        "flagship_summary": flag_summary,
        "omniscient_summary": omni_summary,
        "distill_winner": winner_arch,
        "polish_summary": polish_summary,
        "cpu_export_verify": cpu_ver,
        "flagship_onnx": onnx_rep,
        "winnable_seeds_summary": {
            "path": str(export_dir / "winnable_seeds.json"),
            "overall_greedy_raw_seed_win_rate": seed_bank["overall_greedy_raw_seed_win_rate"],
            "overall_proven_winnable_rate": seed_bank["overall_proven_winnable_rate"],
            "total_saved": sum(len(v) for dm in seed_bank["seeds"].values() for v in dm.values()),
        },
        "analysis_report_path": str(analysis_dir / "deep_strategy_report.json"),
        "strategy_cards_path": str(analysis_dir / "strategy_cards.json"),
        "ladder_summary": {k: {"wr": v["win_rate"], "ci95": v["ci95"]} for k, v in analysis_rep["ladder"].items()},
    }
    (root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V2 GH200 SUITE COMPLETE] elapsed={total_sec/3600:.2f}h manifest={root / 'suite_manifest.json'}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the complete 5-stage GH200 V2 AI Suite.")
    parser.add_argument("--output-root", type=str, default="rl/checkpoints/v2_gh200_suite")
    parser.add_argument("--v1-ckpt", type=str, default="")
    parser.add_argument("--flagship-warm-start", type=str, default="")
    parser.add_argument("--skip-stage1", action="store_true", default=False)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--compile", dest="compile_model", action="store_true", default=None)
    parser.add_argument("--no-auto-tune", dest="auto_tune_roofline", action="store_false", default=True)
    parser.add_argument("--test-compile", action="store_true", default=False)
    parser.add_argument("--flagship-sec", type=float, default=11_500.0)
    parser.add_argument("--omniscient-sec", type=float, default=3_600.0)
    parser.add_argument("--distill-sec", type=float, default=1_600.0)
    parser.add_argument("--polish-sec", type=float, default=1_400.0)
    parser.add_argument("--eval-games-per-cell", type=int, default=600)
    parser.add_argument("--search-games-per-cell", type=int, default=50)
    parser.add_argument("--counterfactual-games-per-pc", type=int, default=200)
    parser.add_argument("--winnable-target-per-bucket", type=int, default=300)
    ns = parser.parse_args(argv)
    run_suite(
        output_root=ns.output_root,
        v1_ckpt=ns.v1_ckpt,
        flagship_warm_start=ns.flagship_warm_start,
        skip_stage1=ns.skip_stage1,
        num_envs=ns.num_envs,
        minibatch_size=ns.minibatch_size,
        ppo_epochs=ns.ppo_epochs,
        compile_model=ns.compile_model,
        auto_tune_roofline=ns.auto_tune_roofline,
        test_compile=ns.test_compile,
        flagship_sec=ns.flagship_sec,
        omniscient_sec=ns.omniscient_sec,
        distill_sec=ns.distill_sec,
        polish_sec=ns.polish_sec,
        eval_games_per_cell=ns.eval_games_per_cell,
        search_games_per_cell=ns.search_games_per_cell,
        counterfactual_games_per_pc=ns.counterfactual_games_per_pc,
        winnable_target_per_bucket=ns.winnable_target_per_bucket,
    )


if __name__ == "__main__":
    main()
