"""Vectorized rollout throughput benchmark for the Numba Elder Seals simulator.

Measures both:
1. Full RL step+featurize throughput (`BatchEnv.step` -> steps/sec & games/sec)
   matching the exact PPO rollout hot loop across batch sizes N = 64, 256, 512, 1024.
2. Pure simulation throughput (step without observation encoding).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.sim import BatchEnv


def bench_batch(num_envs: int, num_steps: int, auto_advance_forced: bool = True) -> dict:
    env = BatchEnv(
        num_envs=num_envs,
        difficulties=("introductory", "standard", "expert"),
        player_counts=(2, 3, 4),
        gates_to_win=4,
        seed=42,
        auto_advance_forced=auto_advance_forced,
    )
    rng = np.random.default_rng(123)
    obs = env.reset()
    # Warmup 5 steps (triggers Numba parallel JIT compilation if not cached)
    for _ in range(5):
        counts = obs["legal_counts"]
        acts = (rng.random(num_envs) * counts).astype(np.int32)
        obs, _, _, _, _ = env.step(acts)

    total_games = 0
    total_wins = 0
    t0 = time.perf_counter()
    for _ in range(num_steps):
        counts = obs["legal_counts"]
        acts = (rng.random(num_envs) * counts).astype(np.int32)
        obs, _, _, _, info = env.step(acts)
        eps = info["finished_episodes"]
        total_games += len(eps)
        for ep in eps:
            if ep["won"]:
                total_wins += 1
    dt = time.perf_counter() - t0
    total_steps = num_envs * num_steps
    return {
        "num_envs": num_envs,
        "auto_advance": auto_advance_forced,
        "total_steps": total_steps,
        "total_games": total_games,
        "elapsed_sec": round(dt, 3),
        "steps_per_sec": round(total_steps / dt, 1),
        "games_per_sec": round(total_games / dt, 1),
    }


def main() -> None:
    print("Benchmarking Numba parallel BatchEnv (step + full state/action featurization)...")
    for n in (64, 256, 512, 1024):
        steps = max(40, 65536 // n)
        res = bench_batch(n, steps, auto_advance_forced=True)
        print(
            f"  N={res['num_envs']:4d} (auto_advance=True):  "
            f"{res['steps_per_sec']:10,.1f} steps/s | {res['games_per_sec']:7,.1f} games/s "
            f"({res['total_games']:,} games in {res['elapsed_sec']:.2f}s)"
        )
    res_raw = bench_batch(512, 128, auto_advance_forced=False)
    print(
        f"  N={res_raw['num_envs']:4d} (auto_advance=False): "
        f"{res_raw['steps_per_sec']:10,.1f} steps/s | {res_raw['games_per_sec']:7,.1f} games/s "
        f"({res_raw['total_games']:,} games in {res_raw['elapsed_sec']:.2f}s)"
    )


if __name__ == "__main__":
    main()
