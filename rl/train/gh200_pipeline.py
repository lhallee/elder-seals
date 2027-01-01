"""End-to-end GH200 Docker pipeline: 60s pilot -> 1-hour PPO -> deep eval -> seed sweep -> FP16 export.

Run inside an ARM64 PyTorch CUDA Docker container (--gpus all --ipc=host) on the GH200.
Produces all final artifacts under ``rl/checkpoints/gh200_run/`` ready for local download,
SHA-256 verification, private personal HF upload, and live browser AI Coach deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from pathlib import Path


def _run(cmd: list[str], label: str) -> float:
    print(f"\n================ [{label}] ================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step [{label}] failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"[{label}] finished cleanly in {dt:.1f}s", flush=True)
    return dt


def _write_sha256_manifest(root: Path) -> None:
    entries: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "SHA256_MANIFEST.json":
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rel = path.relative_to(root).as_posix()
        entries[rel] = {"bytes": path.stat().st_size, "sha256": h.hexdigest()}
    (root / "SHA256_MANIFEST.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Elder Seals GH200 RL pipeline.")
    parser.add_argument("--out-dir", default="rl/checkpoints/gh200_run")
    parser.add_argument("--train-seconds", type=float, default=3300.0, help="Main PPO training budget in seconds.")
    parser.add_argument("--pilot-seconds", type=float, default=60.0)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--eval-games-per-cell", type=int, default=600)
    parser.add_argument("--lookahead-games-per-diff", type=int, default=300)
    parser.add_argument("--seed-target", type=int, default=300)
    parser.add_argument("--seed-max-candidates", type=int, default=4000)
    parser.add_argument("--seed-attempts", type=int, default=8)
    args = parser.parse_args()

    py = sys.executable
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    # 1. ARM64 unit sanity check
    timings["unit_tests"] = _run([py, "rl/train/test_rl_components.py"], "UNIT TESTS")

    # 2. 60-second GH200 throughput & zero-OOM pilot
    if not args.skip_pilot:
        pilot_dir = out_dir / "_pilot60"
        timings["pilot_60s"] = _run(
            [
                py,
                "rl/train/train_ppo.py",
                "--preset",
                "lambda_gh200",
                "--num-envs",
                str(args.num_envs),
                "--rollout-steps",
                str(args.rollout_steps),
                "--minibatch-size",
                str(args.minibatch_size),
                "--max-wall-seconds",
                str(args.pilot_seconds),
                "--total-steps",
                "20000000",
                "--log-interval",
                "2",
                "--eval-interval",
                "999",
                "--output-dir",
                str(pilot_dir),
                "--metrics-path",
                str(pilot_dir / "pilot_metrics.jsonl"),
            ],
            "60S GH200 PILOT",
        )

    # 3. Full ~1-hour GH200 PPO training run
    timings["train_1h"] = _run(
        [
            py,
            "rl/train/train_ppo.py",
            "--preset",
            "lambda_gh200",
            "--num-envs",
            str(args.num_envs),
            "--rollout-steps",
            str(args.rollout_steps),
            "--minibatch-size",
            str(args.minibatch_size),
            "--max-wall-seconds",
            str(args.train_seconds),
            "--output-dir",
            str(out_dir),
            "--metrics-path",
            str(out_dir / "metrics.jsonl"),
        ],
        "1-HOUR GH200 PPO TRAINING",
    )

    best_ckpt = out_dir / "best.pt"
    assert best_ckpt.is_file(), f"Missing best checkpoint: {best_ckpt}"

    # 4. Random baseline (1,800 games) + 5,400-game held-out 3x3 deep eval + 900-game paired 1-ply lookahead
    timings["eval_random"] = _run(
        [
            py,
            "rl/eval/evaluate.py",
            "--random",
            "--games-per-cell",
            "200",
            "--num-envs",
            "256",
            "--out",
            str(out_dir / "random_baseline_eval.json"),
        ],
        "RANDOM BASELINE (1,800 GAMES)",
    )

    timings["eval_best_5400"] = _run(
        [
            py,
            "rl/eval/evaluate.py",
            "--checkpoint",
            str(best_ckpt),
            "--games-per-cell",
            str(args.eval_games_per_cell),
            "--num-envs",
            "256",
            "--lookahead",
            "1ply",
            "--lookahead-games",
            str(args.lookahead_games_per_diff),
            "--lookahead-top-k",
            "5",
            "--lookahead-mc",
            "2",
            "--lookahead-batch",
            "48",
            "--out",
            str(out_dir / "eval_report.json"),
            "--lookahead-out",
            str(out_dir / "lookahead_report.json"),
        ],
        "DEEP EVAL (5,400 GAMES) + 1-PLY LOOKAHEAD (900 GAMES)",
    )

    # 5. Export compact FP16 web weights + verify numerical parity (< 1e-3) and latency (< 2 ms)
    timings["web_export"] = _run(
        [
            py,
            "rl/export/export_web_weights.py",
            "--checkpoint",
            str(best_ckpt),
            "--output-dir",
            str(out_dir / "web_export"),
            "--basename",
            "elder_seals_policy",
        ],
        "FP16 WEB WEIGHT EXPORT & PARITY VERIFY",
    )

    # 6. Proven-winnable seed bank sweep across all 9/9 (difficulty, player_count) buckets
    timings["winnable_seeds"] = _run(
        [
            py,
            "rl/export/generate_winnable_seeds.py",
            "--checkpoint",
            str(best_ckpt),
            "--target-per-bucket",
            str(args.seed_target),
            "--max-candidates",
            str(args.seed_max_candidates),
            "--batch-size",
            "512",
            "--attempts",
            str(args.seed_attempts),
            "--retry-temp",
            "0.35",
            "--out-json",
            str(out_dir / "winnable_seeds.json"),
            "--out-ts",
            str(out_dir / "winnable_seeds.ts"),
        ],
        "9/9 BUCKET PROVEN-WINNABLE SEED SWEEP",
    )

    (out_dir / "pipeline_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    _write_sha256_manifest(out_dir)
    print("\n[GH200 PIPELINE COMPLETE] Timings:", json.dumps(timings, indent=2), flush=True)


if __name__ == "__main__":
    main()
