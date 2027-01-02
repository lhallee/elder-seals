"""Automated 4-Stage GH200 End-to-End Training, Distillation, Eval & Export Suite
for Isles of Casco (100% Base 3-4P 5e Catan).

Stages:
  1. Flagship Asymmetric Self-Play League PPO (`CatanFlagshipTransformer` + `CatanFullStateCritic`)
  2. On-Policy DAgger Distillation (`CatanFlagshipTransformer` -> `CatanCPUStudent`)
  3. Untethered High-Speed Student Solo Self-Play PPO Polish (`CatanCPUStudent`)
  4. Full Matched-Seed 3P/4P Strategy Evaluation + Web FP16 Binary (`< 4.5 MB`) & WebGPU ONNX Export
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl_catan.eval.catan_strategy_analysis import run_strategy_analysis  # noqa: E402
from rl_catan.export.export_catan_web import (  # noqa: E402
    export_catan_cpu_student_web,
    export_catan_flagship_onnx,
)
from rl_catan.train.distill_catan import CatanDistillConfig, distill_catan  # noqa: E402
from rl_catan.train.train_catan_ppo import (  # noqa: E402
    CATAN_PRESET_OVERRIDES,
    CatanPPOConfig,
    train_catan_ppo,
)


def run_catan_gh200_suite(
    output_root: Path,
    preset: str = "gh200",
    device: str = "auto",
    amp: str = "bf16",
    seed: int = 42,
    export_web_dir: Path | None = None,
    stage1_wall_seconds: float | None = None,
    stage2_wall_seconds: float | None = None,
    stage3_wall_seconds: float | None = None,
    eval_games_override: int | None = None,
    start_stage: int = 1,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run (or dry-run plan) the complete 4-stage Isles of Casco GH200 RL suite."""
    output_root = Path(output_root)
    stage1_dir = output_root / "stage1_flagship"
    stage2_dir = output_root / "stage2_distill"
    stage3_dir = output_root / "stage3_student_solo"
    stage4_dir = output_root / "stage4_eval_export"
    web_dir = Path(export_web_dir) if export_web_dir is not None else (stage4_dir / "web_assets")

    if preset == "local_smoke":
        s1_cfg = CatanPPOConfig(
            mode="flagship",
            preset="local_smoke",
            device=device,
            amp=amp,
            seed=seed,
            num_envs=16,
            rollout_steps=16,
            total_steps=512,
            ppo_epochs=1,
            minibatch_size=64,
            eval_interval=2,
            eval_games_per_mode=8,
            save_interval=2,
            output_dir=str(stage1_dir),
            metrics_path=str(stage1_dir / "metrics.jsonl"),
        )
        s2_cfg = CatanDistillConfig(
            teacher_ckpt=str(stage1_dir / "best.pt"),
            device=device,
            amp=amp,
            seed=seed + 10,
            num_envs=16,
            rollout_steps=16,
            num_iters=2,
            epochs_per_iter=1,
            minibatch_size=64,
            eval_interval=2,
            eval_games_per_mode=8,
            output_dir=str(stage2_dir),
        )
        s3_cfg = CatanPPOConfig(
            mode="student_solo",
            preset="local_smoke",
            device=device,
            amp=amp,
            seed=seed + 20,
            num_envs=16,
            rollout_steps=16,
            total_steps=512,
            ppo_epochs=1,
            minibatch_size=64,
            init_actor=str(stage2_dir / "best.pt"),
            eval_interval=2,
            eval_games_per_mode=8,
            save_interval=2,
            output_dir=str(stage3_dir),
            metrics_path=str(stage3_dir / "metrics.jsonl"),
        )
        eval_games = 8
    else:
        s1_raw = {**asdict(CatanPPOConfig()), **CATAN_PRESET_OVERRIDES["gh200_flagship"]}
        s1_raw.update(
            device=device,
            amp=amp,
            seed=seed,
            preset="gh200_flagship",
            output_dir=str(stage1_dir),
            metrics_path=str(stage1_dir / "metrics.jsonl"),
        )
        if stage1_wall_seconds is not None:
            s1_raw["max_wall_seconds"] = float(stage1_wall_seconds)
        s1_cfg = CatanPPOConfig(**s1_raw)

        s2_cfg = CatanDistillConfig(
            teacher_ckpt=str(stage1_dir / "best.pt"),
            device=device,
            amp=amp,
            seed=seed + 100,
            num_envs=256,
            rollout_steps=64,
            num_iters=180,
            epochs_per_iter=2,
            minibatch_size=1024,
            max_wall_seconds=float(stage2_wall_seconds) if stage2_wall_seconds is not None else 2400.0,
            eval_interval=15,
            eval_games_per_mode=64,
            output_dir=str(stage2_dir),
        )

        s3_raw = {**asdict(CatanPPOConfig()), **CATAN_PRESET_OVERRIDES["gh200_student_solo"]}
        s3_raw.update(
            mode="student_polish",
            device=device,
            amp=amp,
            seed=seed + 200,
            preset="gh200_student_polish",
            init_actor=str(stage2_dir / "best.pt"),
            init_critic=str(stage1_dir / "best.pt"),
            teacher_ckpt=str(stage1_dir / "best.pt"),
            kl_anchor_coef=0.03,
            critic_warmup_updates=3,
            lr_start=5.0e-5,
            lr_end=5.0e-6,
            target_kl=0.015,
            ent_guard=0.45,
            vp_shaping_start=0.015,
            vp_shaping_end=0.005,
            vp_shaping_zero_frac=0.85,
            output_dir=str(stage3_dir),
            metrics_path=str(stage3_dir / "metrics.jsonl"),
        )
        if stage3_wall_seconds is not None:
            s3_raw["max_wall_seconds"] = float(stage3_wall_seconds)
        s3_cfg = CatanPPOConfig(**s3_raw)
        eval_games = int(eval_games_override) if eval_games_override is not None else 120

    plan = {
        "preset": preset,
        "output_root": str(output_root),
        "web_dir": str(web_dir),
        "stage1_flagship": asdict(s1_cfg),
        "stage2_distill": asdict(s2_cfg),
        "stage3_student_solo": asdict(s3_cfg),
        "eval_games": eval_games,
    }
    if dry_run:
        return {"dry_run": True, "plan": plan}

    output_root.mkdir(parents=True, exist_ok=True)
    stage4_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if start_stage <= 1:
        print("=== STAGE 1/4: Flagship Asymmetric Self-Play League PPO ===")
        s1_res = train_catan_ppo(s1_cfg)
    else:
        s1_sum = stage1_dir / "train_summary.json"
        s1_res = json.loads(s1_sum.read_text(encoding="utf-8")) if s1_sum.exists() else {"reused": True}
        print(f"=== STAGE 1/4: Reusing existing {stage1_dir / 'best.pt'} ===")

    if start_stage <= 2:
        print("=== STAGE 2/4: On-Policy DAgger Distillation -> CatanCPUStudent ===")
        s2_res = distill_catan(s2_cfg)
    else:
        s2_sum = stage2_dir / "distill_summary.json"
        s2_res = json.loads(s2_sum.read_text(encoding="utf-8")) if s2_sum.exists() else {"reused": True}
        print(f"=== STAGE 2/4: Reusing existing {stage2_dir / 'best.pt'} ===")

    if start_stage <= 3:
        print("=== STAGE 3/4: Untethered CatanCPUStudent Self-Play PPO Polish ===")
        s3_res = train_catan_ppo(s3_cfg)
    else:
        s3_sum = stage3_dir / "train_summary.json"
        s3_res = json.loads(s3_sum.read_text(encoding="utf-8")) if s3_sum.exists() else {"reused": True}
        print(f"=== STAGE 3/4: Reusing existing {stage3_dir / 'best.pt'} ===")

    print("=== STAGE 4/4: Matched-Seed Strategy Analysis & Web/ONNX Export ===")
    flagship_best = stage1_dir / "best.pt"
    student_best = stage3_dir / "best.pt"

    analysis = run_strategy_analysis(
        student_ckpt=str(student_best),
        flagship_ckpt=str(flagship_best),
        num_games=eval_games,
        device=device,
        amp=amp,
        output_json=stage4_dir / "strategy_analysis.json",
    )
    web_report = export_catan_cpu_student_web(
        ckpt_path=student_best,
        output_dir=web_dir,
        verify=True,
    )
    onnx_report = export_catan_flagship_onnx(
        ckpt_path=flagship_best,
        output_path=web_dir / "catan_flagship_webgpu.onnx",
        require_onnx=False,
    )

    manifest = {
        "preset": preset,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_flagship": s1_res,
        "stage2_distill": s2_res,
        "stage3_student_solo": s3_res,
        "stage4_analysis": analysis,
        "web_export": web_report,
        "onnx_export": onnx_report,
    }
    (output_root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isles of Casco GH200 End-to-End RL Suite")
    p.add_argument("--output-root", type=str, default="rl_catan/checkpoints/gh200_suite")
    p.add_argument("--export-web-dir", type=str, default="")
    p.add_argument("--preset", type=str, default="gh200", choices=["gh200", "local_smoke"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage1-wall-seconds", type=float, default=None)
    p.add_argument("--stage2-wall-seconds", type=float, default=None)
    p.add_argument("--stage3-wall-seconds", type=float, default=None)
    p.add_argument("--eval-games", type=int, default=None)
    p.add_argument("--start-stage", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    res = run_catan_gh200_suite(
        output_root=Path(a.output_root),
        preset=a.preset,
        device=a.device,
        amp=a.amp,
        seed=a.seed,
        export_web_dir=Path(a.export_web_dir) if a.export_web_dir else None,
        stage1_wall_seconds=a.stage1_wall_seconds,
        stage2_wall_seconds=a.stage2_wall_seconds,
        stage3_wall_seconds=a.stage3_wall_seconds,
        eval_games_override=a.eval_games,
        start_stage=a.start_stage,
        dry_run=a.dry_run,
    )
    print(json.dumps(res, indent=2))
