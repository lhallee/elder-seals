"""Strategy evaluation, batched 1-ply stochastic lookahead, and heuristic discovery suite.

Evaluates any trained checkpoint (or uniform random baseline) across the full
3 x 3 matrix (Introductory / Standard / Expert x 2P / 3P / 4P), reporting:
- Win rates with exact Wilson 95% confidence intervals.
- Average Gates sealed, average turns, and loss-cause breakdown.
- Win-probability reliability diagrams (10 calibration bins, ECE, Brier score)
  across both opening states and all mid-game states.
- Turn-by-turn win-probability trajectories for wins vs losses (turns 1..26).
- Action-type distribution stratified by game phase (early: T1-5, mid: T6-12, late: T13+).
- Top and bottom 4-investigator rosters, per-investigator win-rate lift (all 7 roles),
  Relic win-rate lift (all 12 Relics), and opening action heuristics.
- Fast batched 1-ply stochastic / beam rollout lookahead using SingleEnv.clone()
  compared head-to-head against matched-seed greedy policy to tighten the upper-bound
  win-rate estimate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import numpy as np
import torch

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.export.export_web_weights import DEFAULT_CANONICAL_IDS, load_policy_from_checkpoint  # noqa: E402
from rl.model.policy import ElderSealsPolicy, masked_categorical_stats  # noqa: E402
from rl.train.train_ppo import DIFFICULTY_NAMES, LOSS_REASON_NAMES, obs_to_tensors  # noqa: E402


def wilson_ci(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return Wilson score 95% confidence interval (low, high) for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = 0.0 if wins == 0 else max(0.0, center - half_width)
    hi = 1.0 if wins == total else min(1.0, center + half_width)
    return (lo, hi)


def _resolve_names() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    try:
        from rl.sim import featurizer as sim_feat

        roles = tuple(getattr(sim_feat, "ROLE_IDS", DEFAULT_CANONICAL_IDS["roles"]))
        relics = tuple(getattr(sim_feat, "RELIC_IDS", DEFAULT_CANONICAL_IDS["relics"]))
        act_types = tuple(getattr(sim_feat, "ACTION_TYPE_IDS", DEFAULT_CANONICAL_IDS["action_types"]))
        return roles, relics, act_types
    except ImportError:
        return (
            tuple(DEFAULT_CANONICAL_IDS["roles"]),
            tuple(DEFAULT_CANONICAL_IDS["relics"]),
            tuple(DEFAULT_CANONICAL_IDS["action_types"]),
        )


def _format_cell_stats(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(episodes)
    wins = sum(1 for ep in episodes if ep["won"])
    wr = wins / total if total > 0 else 0.0
    ci_lo, ci_hi = wilson_ci(wins, total)

    avg_gates = sum(float(ep["gates_sealed"]) for ep in episodes) / max(1, total)
    avg_turns = sum(float(ep["turns"]) for ep in episodes) / max(1, total)
    avg_steps = sum(float(ep.get("steps", 0)) for ep in episodes) / max(1, total)

    loss_counts: dict[str, int] = {r: 0 for r in LOSS_REASON_NAMES}
    losses = 0
    for ep in episodes:
        if not ep["won"]:
            losses += 1
            reason = ep.get("loss_reason")
            if isinstance(reason, (int, np.integer)) and 0 <= int(reason) < len(LOSS_REASON_NAMES):
                key = LOSS_REASON_NAMES[int(reason)]
            elif reason is not None:
                key = str(reason)
            else:
                key = "unknown"
            loss_counts[key] = loss_counts.get(key, 0) + 1

    loss_breakdown = (
        {k: round(v / losses, 4) for k, v in loss_counts.items() if v > 0}
        if losses > 0
        else {}
    )
    return {
        "games": total,
        "wins": wins,
        "win_rate": round(wr, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "avg_gates_sealed": round(avg_gates, 3),
        "avg_turns": round(avg_turns, 2),
        "avg_steps": round(avg_steps, 1),
        "loss_reason_breakdown": loss_breakdown,
    }


def _compute_reliability_stats(preds: list[float], labels: list[float], num_bins: int = 10) -> dict[str, Any]:
    """Compute Brier score, ECE, and equal-width calibration reliability bins."""
    n = len(preds)
    if n == 0:
        return {
            "samples": 0,
            "mean_predicted_win_prob": 0.0,
            "actual_win_rate": 0.0,
            "brier_score": 0.0,
            "ece": 0.0,
            "reliability_bins": [],
        }

    p_arr = np.asarray(preds, dtype=np.float64)  # (n,)
    y_arr = np.asarray(labels, dtype=np.float64)  # (n,)
    brier = float(np.mean((p_arr - y_arr) ** 2))

    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b_idx in range(num_bins):
        lo = b_idx / num_bins
        hi = (b_idx + 1) / num_bins
        if b_idx == num_bins - 1:
            in_bin = (p_arr >= lo) & (p_arr <= hi)
        else:
            in_bin = (p_arr >= lo) & (p_arr < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            mean_p = float(p_arr[in_bin].mean())
            actual_p = float(y_arr[in_bin].mean())
            ece += (cnt / n) * abs(mean_p - actual_p)
            bins.append(
                {
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": cnt,
                    "mean_pred": round(mean_p, 4),
                    "actual_win_rate": round(actual_p, 4),
                }
            )
        else:
            bins.append(
                {
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": 0,
                    "mean_pred": None,
                    "actual_win_rate": None,
                }
            )

    return {
        "samples": n,
        "mean_predicted_win_prob": round(float(p_arr.mean()), 4),
        "actual_win_rate": round(float(y_arr.mean()), 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "reliability_bins": bins,
    }


def _summarize_turn_trajectories(
    win_by_turn: Mapping[int, list[float]],
    loss_by_turn: Mapping[int, list[float]],
    max_turn: int = 26,
) -> dict[str, list[dict[str, Any]]]:
    """Summarize turn-by-turn predicted win_prob distributions for wins vs losses."""
    def _build(bucket: Mapping[int, list[float]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for turn in range(1, max_turn + 1):
            vals = bucket.get(turn, [])
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            rows.append(
                {
                    "turn": turn,
                    "count": int(arr.size),
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std(ddof=0)), 4),
                    "p25": round(float(np.percentile(arr, 25)), 4),
                    "p50": round(float(np.percentile(arr, 50)), 4),
                    "p75": round(float(np.percentile(arr, 75)), 4),
                }
            )
        return rows

    return {"won": _build(win_by_turn), "lost": _build(loss_by_turn)}


def _summarize_phase_actions(
    phase_counts: Mapping[str, Mapping[int, int]],
    action_type_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Convert raw action-type counts per game phase into normalized shares."""
    out: dict[str, dict[str, Any]] = {}
    for phase in ("early", "mid", "late"):
        counts = phase_counts.get(phase, {})
        total = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        shares: dict[str, float] = {}
        for act_id, cnt in ranked:
            name = action_type_names[act_id] if 0 <= act_id < len(action_type_names) else f"action_{act_id}"
            shares[name] = round(cnt / max(1, total), 4)
        out[phase] = {"total_actions": total, "action_shares": shares}
    return out


def _analyze_strategy_discoveries(
    episodes: list[dict[str, Any]],
    min_roster_games: int = 3,
) -> dict[str, Any]:
    """Compute roster strength, per-investigator lift, Relic value, and opening heuristics."""
    role_names, relic_names, action_type_names = _resolve_names()
    overall_wr = sum(1 for ep in episodes if ep["won"]) / max(1, len(episodes))

    role_stats: dict[str, list[int]] = defaultdict(list)
    roster_4p: dict[tuple[str, ...], list[int]] = defaultdict(list)
    relic_stats: dict[str, list[int]] = defaultdict(list)
    opening_stats: dict[str, list[int]] = defaultdict(list)

    for ep in episodes:
        won_i = 1 if ep["won"] else 0
        raw_roles = ep.get("role_ids", ())
        named_roles = tuple(
            sorted(
                role_names[int(r)] if 0 <= int(r) < len(role_names) else f"role_{r}"
                for r in raw_roles
                if int(r) < len(role_names)
            )
        )
        for rname in named_roles:
            role_stats[rname].append(won_i)
        if int(ep.get("player_count", len(named_roles))) == 4 and len(named_roles) == 4:
            roster_4p[named_roles].append(won_i)

        played_relics = set(int(r) for r in ep.get("relics_played", ()) if 0 <= int(r) < len(relic_names))
        for rid in played_relics:
            relic_stats[relic_names[rid]].append(won_i)

        first_act = ep.get("first_action_type")
        if first_act is not None and int(first_act) >= 0:
            idx = int(first_act)
            aname = action_type_names[idx] if idx < len(action_type_names) else f"action_{idx}"
            opening_stats[aname].append(won_i)

    investigator_ranking = []
    for rname, outcomes in role_stats.items():
        wr = sum(outcomes) / len(outcomes)
        lo, hi = wilson_ci(sum(outcomes), len(outcomes))
        investigator_ranking.append(
            {
                "investigator": rname,
                "games": len(outcomes),
                "wins": sum(outcomes),
                "win_rate": round(wr, 4),
                "lift_vs_overall": round(wr - overall_wr, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
        )
    investigator_ranking.sort(key=lambda x: x["win_rate"], reverse=True)

    # Compute 4P baseline for fair 4P roster comparison.
    total_4p = sum(len(v) for v in roster_4p.values())
    wins_4p = sum(sum(v) for v in roster_4p.values())
    wr_4p = wins_4p / max(1, total_4p)

    roster_entries = []
    for roster, outcomes in roster_4p.items():
        if len(outcomes) >= min_roster_games:
            wr = sum(outcomes) / len(outcomes)
            lo, hi = wilson_ci(sum(outcomes), len(outcomes))
            roster_entries.append(
                {
                    "roster": list(roster),
                    "games": len(outcomes),
                    "wins": sum(outcomes),
                    "win_rate": round(wr, 4),
                    "lift_vs_4p": round(wr - wr_4p, 4),
                    "ci95": [round(lo, 4), round(hi, 4)],
                }
            )
    roster_entries.sort(key=lambda x: (x["win_rate"], x["games"]), reverse=True)

    relic_ranking = []
    for relic_name, outcomes in relic_stats.items():
        wr = sum(outcomes) / len(outcomes)
        lo, hi = wilson_ci(sum(outcomes), len(outcomes))
        relic_ranking.append(
            {
                "relic": relic_name,
                "games_played": len(outcomes),
                "wins": sum(outcomes),
                "play_rate": round(len(outcomes) / max(1, len(episodes)), 4),
                "win_rate_when_played": round(wr, 4),
                "lift_vs_overall": round(wr - overall_wr, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
        )
    relic_ranking.sort(key=lambda x: x["win_rate_when_played"], reverse=True)

    opening_ranking = []
    for aname, outcomes in opening_stats.items():
        wr = sum(outcomes) / len(outcomes)
        opening_ranking.append(
            {
                "first_action_type": aname,
                "games": len(outcomes),
                "share": round(len(outcomes) / max(1, len(episodes)), 4),
                "win_rate": round(wr, 4),
            }
        )
    opening_ranking.sort(key=lambda x: x["games"], reverse=True)

    return {
        "investigator_ranking": investigator_ranking,
        "top_4p_rosters": roster_entries[:10],
        "bottom_4p_rosters": list(reversed(roster_entries[-10:])) if roster_entries else [],
        "relic_value_ranking": relic_ranking,
        "opening_heuristics": opening_ranking[:10],
    }


@torch.no_grad()
def evaluate_grid(
    policy: ElderSealsPolicy | None,
    device: torch.device,
    games_per_cell: int = 100,
    difficulties: tuple[str, ...] = DIFFICULTY_NAMES,
    player_counts: tuple[int, ...] = (2, 3, 4),
    deterministic: bool = True,
    seed: int = 500_000,
    num_envs: int = 128,
    auto_advance_forced: bool = True,
) -> dict[str, Any]:
    """Evaluate a policy (or uniform random baseline if policy is None) across difficulty x player_count."""
    from rl.sim.vec_env import BatchEnv

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _, _, action_type_names = _resolve_names()
    grid: dict[str, dict[str, Any]] = {}
    all_episodes: list[dict[str, Any]] = []
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_players: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Rich behavioral & calibration accumulators
    phase_action_counts: dict[str, dict[int, int]] = {
        "early": defaultdict(int),
        "mid": defaultdict(int),
        "late": defaultdict(int),
    }
    opening_preds: list[float] = []
    opening_labels: list[float] = []
    all_state_preds: list[float] = []
    all_state_labels: list[float] = []
    win_turn_probs: dict[int, list[float]] = defaultdict(list)
    loss_turn_probs: dict[int, list[float]] = defaultdict(list)

    if policy is not None:
        policy.eval()

    for d_idx, diff in enumerate(difficulties):
        grid[diff] = {}
        for p_idx, pcount in enumerate(player_counts):
            batch_size = min(num_envs, games_per_cell)
            env = BatchEnv(
                num_envs=batch_size,
                difficulties=(diff,),
                player_counts=(pcount,),
                gates_to_win=4,
                seed=seed + d_idx * 100_000 + p_idx * 10_000,
                auto_advance_forced=auto_advance_forced,
                shaping_gamma=1.0,
            )
            obs = env.reset()
            cell_episodes: list[dict[str, Any]] = []
            # Per-env active episode traces: turn -> first observed win_prob on that turn
            env_turn_traces: list[dict[int, float]] = [{} for _ in range(batch_size)]
            env_step_preds: list[list[float]] = [[] for _ in range(batch_size)]

            step_guard = 0
            while len(cell_episodes) < games_per_cell and step_guard < 5000:
                step_guard += 1
                turns_now = np.rint(obs["state_dense"][:, 337] * 30.0).astype(np.int32)  # (b,)
                turns_now = np.maximum(turns_now, 1)

                if policy is None:
                    counts = obs["legal_mask"].sum(axis=1)
                    actions_np = np.array(
                        [int(rng.integers(0, int(c))) for c in counts],
                        dtype=np.int32,
                    )
                    wp_np = None
                else:
                    sc, sd, ac, ad, lm = obs_to_tensors(obs, device)
                    actions_t, _, _, _, wp_t = policy.act(sc, sd, ac, ad, lm, deterministic=deterministic)
                    wp_np = wp_t.cpu().numpy()  # (b,)
                    actions_np = actions_t.cpu().numpy().astype(np.int32)  # (b,)

                # Record action-type distribution by game phase & per-turn win_prob traces
                b_arange = np.arange(batch_size)
                chosen_types = obs["action_cat"][b_arange, actions_np, 0]  # (b,)
                for env_i in range(batch_size):
                    t_num = int(turns_now[env_i])
                    phase_key = "early" if t_num <= 5 else ("mid" if t_num <= 12 else "late")
                    phase_action_counts[phase_key][int(chosen_types[env_i])] += 1
                    if wp_np is not None:
                        p_val = float(wp_np[env_i])
                        if t_num not in env_turn_traces[env_i]:
                            env_turn_traces[env_i][t_num] = p_val
                        env_step_preds[env_i].append(p_val)

                obs, _, _, dones, info = env.step(actions_np)
                finished = info.get("finished_episodes", [])
                done_indices = np.flatnonzero(dones)
                for local_i, ep in enumerate(finished):
                    env_i = int(ep["env_idx"]) if "env_idx" in ep else int(done_indices[local_i])
                    trace = env_turn_traces[env_i]
                    step_ps = env_step_preds[env_i]
                    env_turn_traces[env_i] = {}
                    env_step_preds[env_i] = []

                    if len(cell_episodes) >= games_per_cell:
                        continue
                    ep_dict = dict(ep)
                    cell_episodes.append(ep_dict)
                    all_episodes.append(ep_dict)
                    by_diff[diff].append(ep_dict)
                    by_players[f"{pcount}p"].append(ep_dict)

                    if policy is not None and step_ps:
                        y = 1.0 if ep_dict["won"] else 0.0
                        opening_preds.append(step_ps[0])
                        opening_labels.append(y)
                        # Sample up to 12 evenly spaced states per game for balanced all-state calibration
                        stride = max(1, len(step_ps) // 12)
                        for p_val in step_ps[::stride]:
                            all_state_preds.append(p_val)
                            all_state_labels.append(y)
                        target_bucket = win_turn_probs if ep_dict["won"] else loss_turn_probs
                        for t_num, p_val in trace.items():
                            if 1 <= t_num <= 26:
                                target_bucket[t_num].append(p_val)

            grid[diff][f"{pcount}p"] = _format_cell_stats(cell_episodes)

    elapsed = time.perf_counter() - t0
    min_roster = 5 if len(all_episodes) >= 1500 else 3
    report: dict[str, Any] = {
        "policy": "random" if policy is None else "checkpoint",
        "deterministic": deterministic,
        "games_per_cell": games_per_cell,
        "total_games": len(all_episodes),
        "elapsed_sec": round(elapsed, 2),
        "overall": _format_cell_stats(all_episodes),
        "by_difficulty": {d: _format_cell_stats(by_diff[d]) for d in difficulties},
        "by_players": {f"{p}p": _format_cell_stats(by_players[f"{p}p"]) for p in player_counts},
        "grid": grid,
        "phase_action_distribution": _summarize_phase_actions(phase_action_counts, action_type_names),
        "discoveries": _analyze_strategy_discoveries(all_episodes, min_roster_games=min_roster),
    }
    if opening_preds:
        opening_cal = _compute_reliability_stats(opening_preds, opening_labels, num_bins=10)
        all_cal = _compute_reliability_stats(all_state_preds, all_state_labels, num_bins=10)
        report["calibration"] = {
            **all_cal,
            "opening": opening_cal,
        }
        report["turn_trajectories"] = _summarize_turn_trajectories(win_turn_probs, loss_turn_probs)
    return report


@torch.no_grad()
def _score_single_env_batch(
    policy: ElderSealsPolicy,
    obs_list: list[Mapping[str, np.ndarray]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Batch-score a list of unbatched SingleEnv observations -> (values, win_probs, prob_vectors)."""
    b = len(obs_list)
    k_max = max(int(obs["legal_mask"].shape[0]) for obs in obs_list)
    d_act = int(obs_list[0]["action_dense"].shape[1])

    state_cat = np.stack([obs["state_cat"] for obs in obs_list], axis=0)  # (b, 18)
    state_dense = np.stack([obs["state_dense"] for obs in obs_list], axis=0)  # (b, d_s)
    action_cat = np.zeros((b, k_max, 7), dtype=np.int32)
    action_dense = np.zeros((b, k_max, d_act), dtype=np.float32)
    legal_mask = np.zeros((b, k_max), dtype=np.bool_)

    for i, obs in enumerate(obs_list):
        k_i = int(obs["legal_mask"].shape[0])
        action_cat[i, :k_i] = obs["action_cat"]
        action_dense[i, :k_i] = obs["action_dense"]
        legal_mask[i, :k_i] = obs["legal_mask"]

    sc = torch.from_numpy(state_cat).to(device, non_blocking=True)
    sd = torch.from_numpy(state_dense).to(device, non_blocking=True)
    ac = torch.from_numpy(action_cat).to(device, non_blocking=True)
    ad = torch.from_numpy(action_dense).to(device, non_blocking=True)
    lm = torch.from_numpy(legal_mask).to(device, non_blocking=True)

    out = policy(sc, sd, ac, ad, lm)
    _, probs_t, _ = masked_categorical_stats(out.logits, lm)
    values = out.value.cpu().numpy()  # (b,)
    win_probs = torch.sigmoid(out.win_logit).cpu().numpy()  # (b,)
    probs_np = probs_t.cpu().numpy()  # (b, k_max)
    prob_list = [probs_np[i, : int(obs_list[i]["legal_mask"].shape[0])] for i in range(b)]
    return values, win_probs, prob_list


@torch.no_grad()
def select_lookahead_action(
    env: Any,
    policy: ElderSealsPolicy,
    device: torch.device,
    top_k: int = 5,
    beam_width: int = 3,
    depth: int = 1,
    value_blend: float = 0.7,
    mc_samples: int = 1,
) -> int:
    """Single-env 1-ply or depth-D beam lookahead over the learned policy+value network."""
    obs = env.featurize()
    legal_indices = np.flatnonzero(obs["legal_mask"])
    if legal_indices.size == 1:
        return int(legal_indices[0])

    _, _, prob_list = _score_single_env_batch(policy, [obs], device)
    root_probs = prob_list[0]  # (k,)
    sorted_legal = legal_indices[np.argsort(-root_probs[legal_indices])]
    candidates = [int(a) for a in sorted_legal[: min(top_k, int(sorted_legal.size))]]

    # Frontier items: (root_action, cloned_env, score_if_terminal_or_none)
    frontier: list[tuple[int, Any, float | None]] = []
    for act in candidates:
        is_stoch = float(obs["action_dense"][act, 1]) > 0.5 or int(obs["action_cat"][act, 0]) == 16
        n_roll = mc_samples if (depth == 1 and is_stoch and mc_samples > 1) else 1
        for s_i in range(n_roll):
            child = env.clone()
            if s_i > 0 and hasattr(child, "bufs") and hasattr(child.bufs, "rng_state"):
                child.bufs.rng_state[0] = np.uint32(
                    (int(child.bufs.rng_state[0]) ^ (0x9E3779B9 * (s_i + 1))) & 0xFFFFFFFF
                )
            _, term_r, _, done, _ = child.step(act)
            if done:
                frontier.append((act, child, 1.0 if term_r > 0.0 else 0.0))
            else:
                frontier.append((act, child, None))

    def _eval_frontier(items: list[tuple[int, Any, float | None]]) -> list[tuple[float, int, Any, bool, np.ndarray | None]]:
        live_positions = [i for i, (_, _, sc) in enumerate(items) if sc is None]
        live_obs = [items[i][1].featurize() for i in live_positions]
        if live_obs:
            vals, wps, plist = _score_single_env_batch(policy, live_obs, device)
            blended = value_blend * wps + (1.0 - value_blend) * np.clip(vals, 0.0, 1.0)
        else:
            blended = np.zeros((0,), dtype=np.float32)
            plist = []

        scored: list[tuple[float, int, Any, bool, np.ndarray | None]] = []
        live_cursor = 0
        for root_a, child_env, term_score in items:
            if term_score is not None:
                scored.append((term_score, root_a, child_env, True, None))
            else:
                scored.append((float(blended[live_cursor]), root_a, child_env, False, plist[live_cursor]))
                live_cursor += 1
        return scored

    scored = _eval_frontier(frontier)
    for _ in range(1, max(1, depth)):
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored[0][3] and scored[0][0] >= 1.0:
            return scored[0][1]

        next_frontier: list[tuple[int, Any, float | None]] = []
        for sc_val, root_a, child_env, is_done, child_probs in scored[:beam_width]:
            if is_done:
                next_frontier.append((root_a, child_env, sc_val))
                continue
            assert child_probs is not None
            child_obs = child_env.featurize()
            child_legal = np.flatnonzero(child_obs["legal_mask"])
            child_sorted = child_legal[np.argsort(-child_probs[child_legal])]
            for sub_act in child_sorted[: min(beam_width, int(child_sorted.size))]:
                grandchild = child_env.clone()
                _, term_r, _, done, _ = grandchild.step(int(sub_act))
                if done:
                    next_frontier.append((root_a, grandchild, 1.0 if term_r > 0.0 else 0.0))
                else:
                    next_frontier.append((root_a, grandchild, None))
        scored = _eval_frontier(next_frontier)

    # Average scores across MC samples per root action when depth == 1, else max branch score
    if depth == 1:
        by_root: dict[int, list[float]] = defaultdict(list)
        for sc_val, root_a, _, _, _ in scored:
            by_root[root_a].append(sc_val)
        return max(by_root.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[0]

    best_by_root: dict[int, float] = {}
    for sc_val, root_a, _, _, _ in scored:
        if root_a not in best_by_root or sc_val > best_by_root[root_a]:
            best_by_root[root_a] = sc_val
    return max(best_by_root.items(), key=lambda kv: kv[1])[0]


@torch.no_grad()
def _run_batched_1ply_chunk(
    policy: ElderSealsPolicy,
    device: torch.device,
    difficulty: str,
    specs: list[tuple[int, int]],
    top_k: int = 5,
    mc_samples: int = 2,
    value_blend: float = 0.5,
    min_cand_prob: float = 0.05,
    prior_weight: float = 0.015,
    use_lookahead: bool = True,
) -> list[dict[str, Any]]:
    """Run a batch of SingleEnvs in lockstep, scoring all lookahead children in 1 GPU pass per step."""
    from rl.sim.vec_env import SingleEnv

    envs: list[Any] = []
    for pcount, game_seed in specs:
        e = SingleEnv(
            difficulty=difficulty,
            player_count=pcount,
            gates_to_win=4,
            seed=game_seed,
            auto_advance_forced=True,
        )
        e.reset()
        envs.append(e)

    n = len(envs)
    done_flags = [bool(e.is_done) for e in envs]
    results: list[dict[str, Any] | None] = [None] * n
    prev_free_trade = [False] * n
    step_count = 0

    while not all(done_flags) and step_count < 350:
        step_count += 1
        active = [i for i in range(n) if not done_flags[i]]
        obs_active = [envs[i].featurize() for i in active]
        _, _, prob_list = _score_single_env_batch(policy, obs_active, device)

        chosen_actions: dict[int, int] = {}

        if not use_lookahead:
            for pos, env_i in enumerate(active):
                obs_cur = obs_active[pos]
                legal_idx = np.flatnonzero(obs_cur["legal_mask"])
                probs = prob_list[pos]
                chosen_actions[env_i] = int(legal_idx[int(np.argmax(probs[legal_idx]))])
        else:
            # Expand top-k candidates for all non-trivial active envs in one batched GPU evaluation.
            # child_meta entries: (env_i, root_act, terminal_score_or_none)
            child_meta: list[tuple[int, int, float | None]] = []
            child_obs_to_score: list[Mapping[str, np.ndarray]] = []
            child_score_positions: list[int] = []

            for pos, env_i in enumerate(active):
                obs_cur = obs_active[pos]
                legal_idx = np.flatnonzero(obs_cur["legal_mask"])
                if legal_idx.size == 1:
                    chosen_actions[env_i] = int(legal_idx[0])
                    continue

                probs = prob_list[pos]
                sorted_legal = legal_idx[np.argsort(-probs[legal_idx])]
                top_candidates = [int(a) for a in sorted_legal[: min(top_k, int(sorted_legal.size))]]
                # Prune low-probability noise moves while always keeping top-1 greedy candidate.
                cands = [top_candidates[0]] + [
                    a for a in top_candidates[1:] if float(probs[a]) >= min_cand_prob
                ]
                if len(cands) == 1:
                    chosen_actions[env_i] = cands[0]
                    continue

                # Filter repeating 0-cost free relic trades if previous step was also a free trade.
                if prev_free_trade[env_i]:
                    non_ft = [
                        a
                        for a in cands
                        if not (int(obs_cur["action_cat"][a, 0]) in (8, 9) and float(obs_cur["action_dense"][a, 12]) > 0.5)
                    ]
                    if non_ft:
                        cands = non_ft
                if len(cands) == 1:
                    chosen_actions[env_i] = cands[0]
                    continue

                for act in cands:
                    is_stoch = float(obs_cur["action_dense"][act, 1]) > 0.5 or int(obs_cur["action_cat"][act, 0]) == 16
                    n_roll = mc_samples if (is_stoch and mc_samples > 1) else 1
                    for s_i in range(n_roll):
                        child = envs[env_i].clone()
                        if s_i > 0:
                            child.bufs.rng_state[0] = np.uint32(
                                (int(child.bufs.rng_state[0]) ^ (0x9E3779B9 * (s_i + 1))) & 0xFFFFFFFF
                            )
                        _, term_r, _, c_done, _ = child.step(act)
                        if c_done:
                            child_meta.append((env_i, act, 1.0 if term_r > 0.0 else 0.0))
                        else:
                            child_score_positions.append(len(child_meta))
                            child_meta.append((env_i, act, None))
                            child_obs_to_score.append(child.featurize())

            if child_obs_to_score:
                vals, wps, _ = _score_single_env_batch(policy, child_obs_to_score, device)
                blended = value_blend * wps + (1.0 - value_blend) * np.clip(vals, 0.0, 1.0)
                score_by_pos = {child_score_positions[j]: float(blended[j]) for j in range(len(child_score_positions))}
            else:
                score_by_pos = {}

            scores_per_env: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
            for idx_m, (env_i, act, term_sc) in enumerate(child_meta):
                sc_val = term_sc if term_sc is not None else score_by_pos[idx_m]
                scores_per_env[env_i][act].append(sc_val)

            env_pos_map = {env_i: pos for pos, env_i in enumerate(active)}
            for env_i, act_map in scores_per_env.items():
                probs = prob_list[env_pos_map[env_i]]
                best_act = max(
                    act_map.items(),
                    key=lambda kv: (sum(kv[1]) / len(kv[1])) + prior_weight * math.log(max(float(probs[kv[0]]), 1e-4)),
                )[0]
                chosen_actions[env_i] = best_act

        # Step every active env
        for pos, env_i in enumerate(active):
            obs_cur = obs_active[pos]
            act = chosen_actions[env_i]
            act_type = int(obs_cur["action_cat"][act, 0])
            is_free = float(obs_cur["action_dense"][act, 12]) > 0.5
            prev_free_trade[env_i] = (act_type in (8, 9)) and is_free
            _, _, _, d, info = envs[env_i].step(act)
            if d:
                done_flags[env_i] = True
                fin = info.get("finished_episodes", [])
                results[env_i] = dict(fin[0]) if fin else dict(info)

    return [r for r in results if r is not None]


@torch.no_grad()
def evaluate_with_lookahead(
    policy: ElderSealsPolicy,
    device: torch.device,
    games_per_diff: int = 300,
    difficulties: tuple[str, ...] = DIFFICULTY_NAMES,
    player_counts: tuple[int, ...] = (2, 3, 4),
    depth: int = 1,
    top_k: int = 5,
    beam_width: int = 3,
    mc_samples: int = 2,
    batch_size: int = 32,
    seed: int = 700_000,
) -> dict[str, Any]:
    """Run paired greedy vs 1-ply stochastic (or beam) lookahead across all difficulties."""
    policy.eval()
    t0 = time.perf_counter()
    la_by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gr_by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    la_all: list[dict[str, Any]] = []
    gr_all: list[dict[str, Any]] = []

    for d_idx, diff in enumerate(difficulties):
        specs = [
            (player_counts[g_idx % len(player_counts)], seed + d_idx * 100_000 + g_idx)
            for g_idx in range(games_per_diff)
        ]

        # Paired greedy evaluation on identical (seed, difficulty, player_count)
        for start in range(0, len(specs), batch_size):
            chunk = specs[start : start + batch_size]
            gr_eps = _run_batched_1ply_chunk(
                policy=policy,
                device=device,
                difficulty=diff,
                specs=chunk,
                top_k=1,
                mc_samples=1,
                use_lookahead=False,
            )
            gr_by_diff[diff].extend(gr_eps)
            gr_all.extend(gr_eps)

        # Lookahead evaluation on identical seeds
        if depth == 1:
            for start in range(0, len(specs), batch_size):
                chunk = specs[start : start + batch_size]
                la_eps = _run_batched_1ply_chunk(
                    policy=policy,
                    device=device,
                    difficulty=diff,
                    specs=chunk,
                    top_k=top_k,
                    mc_samples=mc_samples,
                    use_lookahead=True,
                )
                la_by_diff[diff].extend(la_eps)
                la_all.extend(la_eps)
        else:
            from rl.sim.vec_env import SingleEnv

            for pcount, game_seed in specs:
                env = SingleEnv(
                    difficulty=diff,
                    player_count=pcount,
                    gates_to_win=4,
                    seed=game_seed,
                    auto_advance_forced=True,
                )
                env.reset()
                done = False
                steps_taken = 0
                ep_info: dict[str, Any] = {}
                while not done and steps_taken < 350:
                    steps_taken += 1
                    act = select_lookahead_action(
                        env=env,
                        policy=policy,
                        device=device,
                        top_k=top_k,
                        beam_width=beam_width,
                        depth=depth,
                        mc_samples=mc_samples,
                    )
                    _, _, _, done, info = env.step(act)
                    if done:
                        fin = info.get("finished_episodes", [])
                        ep_info = dict(fin[0]) if fin else dict(info)
                if ep_info:
                    la_by_diff[diff].append(ep_info)
                    la_all.append(ep_info)

        la_d = _format_cell_stats(la_by_diff[diff])
        gr_d = _format_cell_stats(gr_by_diff[diff])
        print(
            f"[LOOKAHEAD {diff:12s} n={len(la_by_diff[diff])}] "
            f"greedy={gr_d['win_rate']*100:5.1f}% -> lookahead={la_d['win_rate']*100:5.1f}% "
            f"(delta={(la_d['win_rate']-gr_d['win_rate'])*100:+5.1f}pp, "
            f"gates {gr_d['avg_gates_sealed']:.2f}->{la_d['avg_gates_sealed']:.2f})",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    la_ov = _format_cell_stats(la_all)
    gr_ov = _format_cell_stats(gr_all)
    return {
        "mode": f"lookahead_d{depth}_k{top_k}_mc{mc_samples}_w{beam_width}",
        "total_games": len(la_all),
        "elapsed_sec": round(elapsed, 2),
        "overall": la_ov,
        "matched_greedy_overall": gr_ov,
        "overall_lift_pp": round((la_ov["win_rate"] - gr_ov["win_rate"]) * 100.0, 2),
        "by_difficulty": {d: _format_cell_stats(la_by_diff[d]) for d in difficulties},
        "matched_greedy_by_difficulty": {d: _format_cell_stats(gr_by_diff[d]) for d in difficulties},
    }


def _print_report(report: Mapping[str, Any]) -> None:
    ov = report["overall"]
    print(
        f"\n=== Elder Seals Evaluation ({report['policy']}, {report['total_games']} games, "
        f"{report['elapsed_sec']:.1f}s) ==="
    )
    print(
        f"Overall: {ov['win_rate']*100:.2f}% "
        f"(95% CI [{ov['ci95'][0]*100:.1f}%, {ov['ci95'][1]*100:.1f}%]) | "
        f"avg_gates={ov['avg_gates_sealed']:.2f} | avg_turns={ov['avg_turns']:.1f} | "
        f"losses={ov['loss_reason_breakdown']}"
    )
    if "calibration" in report:
        cal = report["calibration"]
        print(
            f"Win-Prob Calibration (all-state): pred={cal['mean_predicted_win_prob']*100:.1f}% vs "
            f"actual={cal['actual_win_rate']*100:.1f}% | Brier={cal['brier_score']:.4f} | ECE={cal['ece']:.4f}"
        )

    print("\nWin Rate by Difficulty x Player Count:")
    for diff, pmap in report["grid"].items():
        row_parts = []
        for pkey, stats in pmap.items():
            row_parts.append(
                f"{pkey}={stats['win_rate']*100:5.1f}% "
                f"[{stats['ci95'][0]*100:4.1f}-{stats['ci95'][1]*100:4.1f}]"
            )
        d_agg = report["by_difficulty"][diff]
        print(f"  {diff:12s}: agg={d_agg['win_rate']*100:5.1f}% (gates={d_agg['avg_gates_sealed']:.2f}) | " + " | ".join(row_parts))

    disc = report["discoveries"]
    if disc["investigator_ranking"]:
        top_inv = ", ".join(
            f"{x['investigator']} ({x['win_rate']*100:.1f}%, {x['lift_vs_overall']*100:+.1f}pp)"
            for x in disc["investigator_ranking"][:4]
        )
        print(f"\nTop Investigators: {top_inv}")
    if disc["relic_value_ranking"]:
        top_rel = ", ".join(
            f"{x['relic']} ({x['win_rate_when_played']*100:.1f}%, n={x['games_played']})"
            for x in disc["relic_value_ranking"][:5]
        )
        print(f"Top Relics: {top_rel}")
    if disc["opening_heuristics"]:
        top_open = ", ".join(
            f"{x['first_action_type']} ({x['share']*100:.1f}% share, {x['win_rate']*100:.1f}% WR)"
            for x in disc["opening_heuristics"][:5]
        )
        print(f"Top Openings: {top_open}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Elder Seals RL policy across difficulties and player counts.")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint (omit with --random for random baseline).")
    parser.add_argument("--random", action="store_true", help="Evaluate uniform random legal baseline.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--games-per-cell", type=int, default=100)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax.")
    parser.add_argument("--seed", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--lookahead", choices=("none", "1ply", "beam"), default="none")
    parser.add_argument("--lookahead-games", type=int, default=300, help="Lookahead games per difficulty.")
    parser.add_argument("--lookahead-top-k", type=int, default=5)
    parser.add_argument("--lookahead-mc", type=int, default=2, help="MC rollouts per stochastic action in 1-ply.")
    parser.add_argument("--lookahead-batch", type=int, default=32)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--beam-depth", type=int, default=2)
    parser.add_argument("--out", default="")
    parser.add_argument("--lookahead-out", default="")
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

    report = evaluate_grid(
        policy=policy,
        device=device,
        games_per_cell=args.games_per_cell,
        deterministic=not args.stochastic,
        seed=args.seed,
        num_envs=args.num_envs,
    )
    _print_report(report)

    if args.lookahead != "none" and policy is not None:
        depth = 1 if args.lookahead == "1ply" else args.beam_depth
        la_report = evaluate_with_lookahead(
            policy=policy,
            device=device,
            games_per_diff=args.lookahead_games,
            depth=depth,
            top_k=args.lookahead_top_k,
            beam_width=args.beam_width,
            mc_samples=args.lookahead_mc,
            batch_size=args.lookahead_batch,
            seed=args.seed + 200_000,
        )
        report["lookahead"] = la_report
        la_ov = la_report["overall"]
        gr_ov = la_report["matched_greedy_overall"]
        print(
            f"\nLookahead ({la_report['mode']}, {la_report['total_games']} games, {la_report['elapsed_sec']:.1f}s): "
            f"greedy={gr_ov['win_rate']*100:.1f}% -> lookahead={la_ov['win_rate']*100:.1f}% "
            f"({la_report['overall_lift_pp']:+.2f}pp)",
            flush=True,
        )
        if args.lookahead_out:
            la_path = Path(args.lookahead_out)
            la_path.parent.mkdir(parents=True, exist_ok=True)
            la_path.write_text(json.dumps(la_report, indent=2), encoding="utf-8")
            print(f"Saved lookahead report to {la_path}", flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
