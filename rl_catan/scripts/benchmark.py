"""Vectorized CPU throughput benchmark for the L1-cache-packed Numba Isles of Casco simulator.

Measures at N = 1024 (plus N = 256, 512):
1. Pure simulation throughput (`BatchCatanEnv.step_raw` -> target > 100,000 steps/sec on CPU!).
2. Fused step + complete 16-tensor public (+ optional 7-tensor full-state critic) featurization.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_catan.sim import BatchCatanEnv


def bench_raw(num_envs: int, num_steps: int) -> dict[str, float]:
    env = BatchCatanEnv(num_envs=num_envs, seed=42, include_full=False, auto_reset=True)
    rng = np.random.default_rng(123)
    obs = env.reset(encode=False)
    lc = obs["legal_counts"]
    # Warmup JIT
    for _ in range(5):
        acts = (rng.random(num_envs) * lc).astype(np.int32)
        lc, _, _ = env.step_raw(acts)

    total_games = 0
    t0 = time.perf_counter()
    for _ in range(num_steps):
        acts = (rng.random(num_envs) * lc).astype(np.int32)
        lc, dones, _ = env.step_raw(acts)
        total_games += int(dones.sum())
    dt = time.perf_counter() - t0
    total_steps = num_envs * num_steps
    return {
        "num_envs": num_envs,
        "steps_per_sec": total_steps / dt,
        "games_per_sec": total_games / dt,
        "elapsed_sec": dt,
        "total_games": total_games,
    }


def bench_fused(num_envs: int, num_steps: int, include_full: bool) -> dict[str, float]:
    env = BatchCatanEnv(num_envs=num_envs, seed=42, include_full=include_full, auto_reset=True)
    rng = np.random.default_rng(123)
    obs = env.reset(encode=True)
    # Warmup JIT
    for _ in range(3):
        acts = (rng.random(num_envs) * obs["legal_counts"]).astype(np.int32)
        obs, _, _ = env.step(acts)

    total_games = 0
    t0 = time.perf_counter()
    for _ in range(num_steps):
        acts = (rng.random(num_envs) * obs["legal_counts"]).astype(np.int32)
        obs, dones, _ = env.step(acts)
        total_games += int(dones.sum())
    dt = time.perf_counter() - t0
    total_steps = num_envs * num_steps
    return {
        "num_envs": num_envs,
        "steps_per_sec": total_steps / dt,
        "games_per_sec": total_games / dt,
        "elapsed_sec": dt,
        "total_games": total_games,
    }


def main() -> None:
    print("Benchmarking Isles of Casco Numba @njit(parallel=True) Simulator...")
    for n in (256, 512, 1024):
        steps = max(120, 262144 // n)
        r = bench_raw(n, steps)
        print(
            f"  RAW   N={n:4d}: {r['steps_per_sec']:11,.1f} steps/s | "
            f"{r['games_per_sec']:7,.1f} games/s ({r['total_games']:,} games in {r['elapsed_sec']:.2f}s)"
        )
    for include_full in (False, True):
        f = bench_fused(1024, 128, include_full=include_full)
        print(
            f"  FUSED N=1024 (include_full={str(include_full):5s}): {f['steps_per_sec']:11,.1f} steps/s | "
            f"{f['games_per_sec']:7,.1f} games/s ({f['total_games']:,} games in {f['elapsed_sec']:.2f}s)"
        )


if __name__ == "__main__":
    main()
