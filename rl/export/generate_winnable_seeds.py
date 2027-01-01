"""Generate a mathematically verified bank of winnable Elder Seals starting deals.

Sweeps candidate 32-bit seeds across every (difficulty, player_count) bucket
(introductory | standard | expert x 2P | 3P | 4P), generates the canonical starting
investigator roster matching ``src/engine/resolver.ts:pickRandomInvestigators``,
runs 100% legal batched rollouts on the parity-verified Numba simulator using a
trained ElderSealsPolicy (greedy attempt 1, plus optional low-temperature retries),
and writes a compact JSON (and optional TypeScript) seed bank containing ONLY
seeds proven winnable via an actual legal playthrough (zero RNG fudging).

Also reports the empirical percentage of raw random seeds won on first greedy pass
and across multi-attempt verification for every (difficulty, player_count) cell.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import numpy as np
import torch

from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.export.export_web_weights import load_policy_from_checkpoint  # noqa: E402
from rl.model.policy import ElderSealsPolicy  # noqa: E402
from rl.train.train_ppo import DIFFICULTY_NAMES  # noqa: E402


def _wilson_ci(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = 0.0 if wins == 0 else max(0.0, center - half_width)
    hi = 1.0 if wins == total else min(1.0, center + half_width)
    return (lo, hi)


def _make_canonical_roles_batch(player_count: int, seeds: np.ndarray) -> np.ndarray:
    """Compute exact TS-parity starting rosters matching pickRandomInvestigators(count, seed)."""
    from rl.sim.engine import pick_random_roles

    b = int(seeds.shape[0])
    roles = np.full((b, 4), 7, dtype=np.int8)  # (b, 4)
    tmp = np.empty((4,), dtype=np.int16)  # (4,)
    for i in range(b):
        pick_random_roles(np.int32(player_count), np.int64(seeds[i]), tmp)
        for j in range(4):
            roles[i, j] = np.int8(tmp[j])
    return roles  # (b, 4)


@torch.no_grad()
def _run_fixed_seed_batch(
    policy: ElderSealsPolicy | None,
    device: torch.device,
    difficulty: str,
    player_count: int,
    seeds: np.ndarray,
    roles: np.ndarray,
    deterministic: bool = True,
    temperature: float = 0.25,
    rng: np.random.Generator | None = None,
    auto_advance_forced: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play one fixed batch of (seed, roles) games to completion without auto-reset.

    Returns
    -------
    won : bool (b,)
    turns : int32 (b,)
    steps : int32 (b,)
    """
    from rl.sim.catalog import DIFF_TO_IDX, OUTCOME_ONGOING, OUTCOME_WON
    from rl.sim.engine import (
        EnvBuffers,
        MAX_LEGAL_ACTIONS,
        S_OUTCOME,
        S_TURN_NUMBER,
    )
    from rl.sim.featurizer import (
        ACTION_CAT_DIM,
        ACTION_DENSE_DIM,
        STATE_CAT_DIM,
        STATE_DENSE_DIM,
        encode_batch_kernel,
        reset_batch_kernel,
        step_batch_kernel,
    )

    b = int(seeds.shape[0])
    diff_idx = int(DIFF_TO_IDX[difficulty])
    bufs = EnvBuffers.allocate(b)
    potentials = np.zeros((b,), dtype=np.float32)  # (b,)

    diffs_arr = np.full((b,), diff_idx, dtype=np.int8)  # (b,)
    pcs_arr = np.full((b,), player_count, dtype=np.int8)  # (b,)
    reset_batch_kernel(
        bufs.state_i16,
        bufs.rng_state,
        bufs.seed,
        bufs.legal_actions,
        bufs.legal_counts,
        np.ascontiguousarray(seeds, dtype=np.int64),
        diffs_arr,
        pcs_arr,
        np.ascontiguousarray(roles, dtype=np.int8),
        4,
        auto_advance_forced,
        potentials,
    )

    state_cat_buf = np.empty((b, STATE_CAT_DIM), dtype=np.int32)  # (b, 18)
    state_dense_buf = np.empty((b, STATE_DENSE_DIM), dtype=np.float32)  # (b, 344)
    act_cat_buf = np.empty((b, MAX_LEGAL_ACTIONS, ACTION_CAT_DIM), dtype=np.int32)  # (b, Kmax, 7)
    act_dense_buf = np.empty((b, MAX_LEGAL_ACTIONS, ACTION_DENSE_DIM), dtype=np.float32)  # (b, Kmax, 18)
    legal_mask_buf = np.empty((b, MAX_LEGAL_ACTIONS), dtype=np.bool_)  # (b, Kmax)

    out_term = np.zeros((b,), dtype=np.float32)  # (b,)
    out_shape = np.zeros((b,), dtype=np.float32)  # (b,)
    out_done = np.zeros((b,), dtype=np.bool_)  # (b,)
    fin_meta = np.zeros((b, 9), dtype=np.int32)  # (b, 9)
    fin_roles = np.zeros((b, 4), dtype=np.int8)  # (b, 4)
    fin_relics = np.zeros((b, 12), dtype=np.int8)  # (b, 12)
    dummy_seeds = np.zeros((b,), dtype=np.int64)  # (b,)

    won = np.zeros((b,), dtype=np.bool_)  # (b,)
    turns = np.zeros((b,), dtype=np.int32)  # (b,)
    steps = np.zeros((b,), dtype=np.int32)  # (b,)
    finished = bufs.state_i16[:, S_OUTCOME] != OUTCOME_ONGOING  # (b,)

    # Handle the rare edge case where setup immediately finishes a game.
    if bool(finished.any()):
        for idx in np.flatnonzero(finished):
            won[idx] = int(bufs.state_i16[idx, S_OUTCOME]) == OUTCOME_WON
            turns[idx] = int(bufs.state_i16[idx, S_TURN_NUMBER])

    step_guard = 0
    local_rng = rng if rng is not None else np.random.default_rng(0)

    while not bool(finished.all()) and step_guard < 2000:
        step_guard += 1
        active_idx = np.flatnonzero(~finished)  # (m,)
        max_k = int(bufs.legal_counts[active_idx].max())
        k_pad = max(1, max_k)

        act_cat_view = act_cat_buf[:, :k_pad, :]  # (b, k_pad, 7)
        act_dense_view = act_dense_buf[:, :k_pad, :]  # (b, k_pad, 18)
        mask_view = legal_mask_buf[:, :k_pad]  # (b, k_pad)

        encode_batch_kernel(
            bufs.state_i16,
            bufs.legal_actions,
            bufs.legal_counts,
            k_pad,
            state_cat_buf,
            state_dense_buf,
            act_cat_view,
            act_dense_view,
            mask_view,
        )

        actions_all = np.zeros((b,), dtype=np.int32)  # (b,)
        if policy is None:
            for ei in active_idx:
                cnt = max(1, int(bufs.legal_counts[ei]))
                actions_all[ei] = int(local_rng.integers(0, cnt))
        else:
            sc_t = torch.from_numpy(np.ascontiguousarray(state_cat_buf[active_idx])).to(device, non_blocking=True)
            sd_t = torch.from_numpy(np.ascontiguousarray(state_dense_buf[active_idx])).to(device, non_blocking=True)
            ac_t = torch.from_numpy(np.ascontiguousarray(act_cat_view[active_idx])).to(device, non_blocking=True)
            ad_t = torch.from_numpy(np.ascontiguousarray(act_dense_view[active_idx])).to(device, non_blocking=True)
            lm_t = torch.from_numpy(np.ascontiguousarray(mask_view[active_idx])).to(device, non_blocking=True)

            acts_t, _, _, _, _ = policy.act(
                sc_t,
                sd_t,
                ac_t,
                ad_t,
                lm_t,
                deterministic=deterministic,
                temperature=1.0 if deterministic else temperature,
            )
            actions_all[active_idx] = acts_t.cpu().numpy().astype(np.int32)

        step_batch_kernel(
            bufs.state_i16,
            bufs.rng_state,
            bufs.seed,
            bufs.legal_actions,
            bufs.legal_counts,
            actions_all,
            auto_advance_forced,
            False,
            np.float32(1.0),
            dummy_seeds,
            diffs_arr,
            pcs_arr,
            4,
            potentials,
            out_term,
            out_shape,
            out_done,
            fin_meta,
            fin_roles,
            fin_relics,
        )

        newly_done = (~finished) & (out_done | (bufs.state_i16[:, S_OUTCOME] != OUTCOME_ONGOING))  # (b,)
        if bool(newly_done.any()):
            for ei in np.flatnonzero(newly_done):
                finished[ei] = True
                if out_done[ei]:
                    won[ei] = bool(fin_meta[ei, 0])
                    turns[ei] = int(fin_meta[ei, 5])
                    steps[ei] = int(fin_meta[ei, 6])
                else:
                    won[ei] = int(bufs.state_i16[ei, S_OUTCOME]) == OUTCOME_WON
                    turns[ei] = int(bufs.state_i16[ei, S_TURN_NUMBER])
                    steps[ei] = step_guard

    return won, turns, steps


def generate_seed_bank(
    policy: ElderSealsPolicy | None,
    device: torch.device,
    target_per_bucket: int = 500,
    max_candidates_per_bucket: int = 2500,
    batch_size: int = 256,
    attempts_per_seed: int = 1,
    retry_temperature: float = 0.25,
    base_seed: int = 100_000,
    difficulties: tuple[str, ...] = DIFFICULTY_NAMES,
    player_counts: tuple[int, ...] = (2, 3, 4),
) -> dict[str, Any]:
    """Sweep candidate seeds across all (difficulty, player_count) buckets and collect proven winners."""
    from rl.sim.catalog import ROLE_IDS

    t0 = time.perf_counter()
    if policy is not None:
        policy.eval()

    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {}
    coverage_stats: dict[str, dict[str, dict[str, Any]]] = {}
    total_tested = 0
    total_greedy_wins = 0
    total_proven_wins = 0

    for d_idx, diff in enumerate(difficulties):
        buckets[diff] = {}
        coverage_stats[diff] = {}
        for p_idx, pcount in enumerate(player_counts):
            bucket_key = f"{pcount}p"
            proven: list[dict[str, Any]] = []
            tested = 0
            greedy_wins = 0
            proven_wins = 0
            next_seed_cursor = base_seed + d_idx * 10_000_000 + p_idx * 1_000_000
            rng = np.random.default_rng(next_seed_cursor)

            while len(proven) < target_per_bucket and tested < max_candidates_per_bucket:
                n_batch = min(batch_size, max_candidates_per_bucket - tested)
                cand_seeds = np.arange(next_seed_cursor, next_seed_cursor + n_batch, dtype=np.int64)  # (n_batch,)
                next_seed_cursor += n_batch
                cand_roles = _make_canonical_roles_batch(pcount, cand_seeds)  # (n_batch, 4)

                # Attempt 1: deterministic greedy policy rollout (measures raw-seed greedy win rate)
                won_g, turns_g, steps_g = _run_fixed_seed_batch(
                    policy=policy,
                    device=device,
                    difficulty=diff,
                    player_count=pcount,
                    seeds=cand_seeds,
                    roles=cand_roles,
                    deterministic=True,
                    rng=rng,
                )

                tested += n_batch
                greedy_wins += int(won_g.sum())
                solved_mask = won_g.copy()  # (n_batch,)
                best_turns = turns_g.copy()  # (n_batch,)
                best_steps = steps_g.copy()  # (n_batch,)
                solved_attempt = np.where(won_g, 1, 0).astype(np.int32)  # (n_batch,)

                # Optional retries using low-temperature stochastic sampling on unsolved seeds
                for attempt in range(2, attempts_per_seed + 1):
                    rem_idx = np.flatnonzero(~solved_mask)
                    if rem_idx.size == 0:
                        break
                    won_r, turns_r, steps_r = _run_fixed_seed_batch(
                        policy=policy,
                        device=device,
                        difficulty=diff,
                        player_count=pcount,
                        seeds=cand_seeds[rem_idx],
                        roles=cand_roles[rem_idx],
                        deterministic=False,
                        temperature=retry_temperature,
                        rng=rng,
                    )
                    for local_i, orig_i in enumerate(rem_idx):
                        if won_r[local_i]:
                            solved_mask[orig_i] = True
                            best_turns[orig_i] = turns_r[local_i]
                            best_steps[orig_i] = steps_r[local_i]
                            solved_attempt[orig_i] = attempt

                proven_wins += int(solved_mask.sum())
                for i in np.flatnonzero(solved_mask):
                    if len(proven) >= target_per_bucket:
                        break
                    role_names = [ROLE_IDS[int(cand_roles[i, j])] for j in range(pcount)]
                    proven.append(
                        {
                            "seed": int(cand_seeds[i]),
                            "roles": role_names,
                            "turns": int(best_turns[i]),
                            "steps": int(best_steps[i]),
                            "attempt": int(solved_attempt[i]),
                        }
                    )

            total_tested += tested
            total_greedy_wins += greedy_wins
            total_proven_wins += proven_wins
            g_lo, g_hi = _wilson_ci(greedy_wins, tested)
            p_lo, p_hi = _wilson_ci(proven_wins, tested)
            buckets[diff][bucket_key] = proven
            coverage_stats[diff][bucket_key] = {
                "candidates_tested": tested,
                "proven_seeds_saved": len(proven),
                "greedy_wins": greedy_wins,
                "greedy_raw_seed_win_rate": round(greedy_wins / max(1, tested), 4),
                "greedy_ci95": [round(g_lo, 4), round(g_hi, 4)],
                "proven_winnable_count": proven_wins,
                "proven_winnable_rate": round(proven_wins / max(1, tested), 4),
                "proven_ci95": [round(p_lo, 4), round(p_hi, 4)],
                "avg_winning_turns": round(
                    sum(item["turns"] for item in proven) / max(1, len(proven)), 2
                )
                if proven
                else 0.0,
            }
            print(
                f"[SEEDS {diff:12s} {bucket_key}] saved={len(proven):3d}/{target_per_bucket} "
                f"tested={tested:4d} greedy_raw_wr={greedy_wins/max(1,tested)*100:5.1f}% "
                f"proven_wr={proven_wins/max(1,tested)*100:5.1f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "format_version": 1,
        "roster_rule": "pickRandomInvestigators(playerCount, seed)",
        "attempts_per_seed": attempts_per_seed,
        "retry_temperature": retry_temperature if attempts_per_seed > 1 else None,
        "target_per_bucket": target_per_bucket,
        "total_candidates_tested": total_tested,
        "overall_greedy_raw_seed_win_rate": round(total_greedy_wins / max(1, total_tested), 4),
        "overall_proven_winnable_rate": round(total_proven_wins / max(1, total_tested), 4),
        "elapsed_sec": round(elapsed, 2),
        "coverage": coverage_stats,
        "seeds": buckets,
    }


def write_ts_seed_module(bank: dict[str, Any], ts_path: Path) -> None:
    """Emit a compact, zero-dependency TypeScript seed bank module ready for future Lobby import."""
    compact_seeds: dict[str, dict[str, list[list[Any]]]] = {}
    for diff, pmap in bank["seeds"].items():
        compact_seeds[diff] = {}
        for pkey, entries in pmap.items():
            # Compact tuple format: [seed, roles, winningTurns]
            compact_seeds[diff][pkey] = [[e["seed"], e["roles"], e["turns"]] for e in entries]

    lines = [
        "/**",
        " * Proven-winnable Elder Seals starting configurations generated by",
        " * rl/export/generate_winnable_seeds.py.",
        " *",
        " * Every entry [seed, roles, winningTurns] is mathematically verified via a",
        " * 100% legal playthrough on the bit-exact simulator (zero RNG fudging).",
        " * Roles match pickRandomInvestigators(playerCount, seed).",
        " */",
        "",
        "export type WinnableSeedTuple = readonly [seed: number, roles: readonly string[], winningTurns: number];",
        "",
        f"export const WINNABLE_SEEDS: Readonly<Record<string, Readonly<Record<string, readonly WinnableSeedTuple[]>>>> = {json.dumps(compact_seeds, separators=(',', ':'))};",
        "",
    ]
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    ts_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate proven-winnable Elder Seals seed bank.")
    parser.add_argument("--checkpoint", default=None, help="Path to trained .pt checkpoint (or use --random).")
    parser.add_argument("--random", action="store_true", help="Use uniform random actions instead of a checkpoint.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-per-bucket", type=int, default=500)
    parser.add_argument("--max-candidates", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--attempts", type=int, default=1, help="Legal attempts per seed (1=greedy, >1 adds low-temp retries).")
    parser.add_argument("--retry-temp", type=float, default=0.25)
    parser.add_argument("--base-seed", type=int, default=100_000)
    parser.add_argument("--out-json", default="rl/checkpoints/winnable_seeds.json")
    parser.add_argument("--out-ts", default="", help="Optional compact .ts output path (strictly inside rl/).")
    args = parser.parse_args(argv)

    if args.checkpoint is None and not args.random:
        parser.error("Provide --checkpoint <path.pt> or --random.")

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    policy: ElderSealsPolicy | None = None
    if not args.random:
        policy, _ = load_policy_from_checkpoint(args.checkpoint)
        policy = policy.to(device)

    bank = generate_seed_bank(
        policy=policy,
        device=device,
        target_per_bucket=args.target_per_bucket,
        max_candidates_per_bucket=args.max_candidates,
        batch_size=args.batch_size,
        attempts_per_seed=args.attempts,
        retry_temperature=args.retry_temp,
        base_seed=args.base_seed,
    )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    print(
        f"\nSaved winnable seed bank to {out_json} "
        f"(overall greedy raw-seed WR={bank['overall_greedy_raw_seed_win_rate']*100:.1f}%, "
        f"proven winnable={bank['overall_proven_winnable_rate']*100:.1f}%, "
        f"elapsed={bank['elapsed_sec']:.1f}s)"
    )

    if args.out_ts:
        out_ts = Path(args.out_ts)
        write_ts_seed_module(bank, out_ts)
        print(f"Saved compact TS seed module to {out_ts}")


if __name__ == "__main__":
    main()
