"""Comprehensive Matched-Seed 3P/4P Strategy Analysis & Calibration Evaluator
for Isles of Casco (100% Base 3-4P 5e Catan).

Evaluates Random, Strong Heuristic Bot, `CatanCPUStudent`, and
`CatanFlagshipTransformer` across matched 3P & 4P (`beginner` & `variable`) games:
- Win rate overall + per-seat fairness (`PL0..PL3`)
- Natural completion rate (`< max_episode_steps` reaching 10 VP)
- Average learner VP, opponent VP, and match length (turns)
- Strategic capture rates: Longest Road, Largest Army, avg Cities, Outposts, Roads, Played Knights
- Calibrated `win_prob` Brier score!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl_catan.model import (  # noqa: E402
    CatanCPUStudent,
    CatanCPUStudentConfig,
    CatanFlagshipConfig,
    CatanFlagshipTransformer,
)
from rl_catan.sim import BatchCatanEnv  # noqa: E402
from rl_catan.sim.engine import (  # noqa: E402
    O_PLAYERS,
    P_CITIES_BUILT,
    P_OUTPOSTS_BUILT,
    P_PLAYED_KNIGHTS,
    P_ROADS_BUILT,
    P_TOTAL_VP,
    PLAYER_STRIDE,
    S_LARGEST_ARMY_OWNER,
    S_LONGEST_ROAD_OWNER,
    S_TURN_NUMBER,
    S_WINNER,
)
from rl_catan.sim.featurizer import PUBLIC_OBS_KEYS  # noqa: E402
from rl_catan.sim.heuristic_bot import choose_heuristic_batch_kernel  # noqa: E402
from rl_catan.train.train_catan_ppo import resolve_device_and_amp  # noqa: E402


def load_catan_actor_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[nn.Module, str]:
    """Load either `CatanCPUStudent` or `CatanFlagshipTransformer` from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(ckpt.get("arch", "cpu_student_catan"))
    if arch == "flagship_catan":
        model: nn.Module = CatanFlagshipTransformer(
            CatanFlagshipConfig.from_dict(ckpt["model_config"])
        ).to(device)
    else:
        model = CatanCPUStudent(
            CatanCPUStudentConfig.from_dict(ckpt["model_config"])
        ).to(device)
    model.load_state_dict(ckpt["actor_state_dict"])
    model.eval()
    return model, arch


@torch.no_grad()
def evaluate_matchup_detailed(
    subject: str | nn.Module,  # "random" | "heuristic" | nn.Module
    opponent: str | nn.Module,  # "random" | "heuristic" | "mirror" | nn.Module
    player_count: int = 4,
    board_layouts: tuple[str, ...] = ("beginner", "variable"),
    num_games: int = 80,
    seed: int = 202701,
    max_episode_steps: int = 2200,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Run matched-seed evaluation for 1 subject seat (balanced across 0..P-1) vs (P-1) opponents."""
    dev = device or torch.device("cpu")
    env = BatchCatanEnv(
        num_envs=num_games,
        player_counts=(player_count,),
        board_layouts=board_layouts,
        seed=seed,
        include_full=False,
        auto_reset=False,
        max_episode_steps=max_episode_steps,
    )
    obs = env.reset(encode=True)
    subject_seats = np.array([i % player_count for i in range(num_games)], dtype=np.int16)
    active_mask = np.ones(num_games, dtype=np.bool_)
    rng = np.random.default_rng(seed + 999)

    wp_preds: list[tuple[int, float]] = []

    def _run_model(
        model: nn.Module, idx: np.ndarray, record_wp: bool
    ) -> np.ndarray:
        max_k = max(1, int(obs["legal_counts"][idx].max()))
        pub_sub = {
            k: torch.as_tensor(
                obs[k][idx, :max_k] if k in ("act_cat", "act_dense", "legal_mask") else obs[k][idx],
                device=dev,
            )
            for k in PUBLIC_OBS_KEYS
        }
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(pub_sub)
        acts = out.logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
        if record_wp:
            wps = torch.sigmoid(out.win_logit).float().cpu().numpy()
            for gi, wp in zip(idx.tolist(), wps.tolist()):
                wp_preds.append((gi, wp))
        return acts

    step_i = 0
    while bool(active_mask.any()) and step_i < max_episode_steps + 2:
        step_i += 1
        acting = obs["acting_players"]
        lc = obs["legal_counts"]
        subj_turn = active_mask & (acting == subject_seats) & (lc > 0)
        opp_turn = active_mask & (~subj_turn) & (lc > 0)
        chosen = np.zeros(num_games, dtype=np.int32)

        if bool(subj_turn.any()):
            if isinstance(subject, nn.Module):
                s_idx = np.flatnonzero(subj_turn)
                chosen[s_idx] = _run_model(subject, s_idx, record_wp=(step_i % 15 == 1))
            elif subject == "heuristic":
                tie_seeds = rng.integers(0, 2**31 - 1, size=num_games, dtype=np.uint32)
                choose_heuristic_batch_kernel(
                    env.bufs.state_i16, env.bufs.legal_actions, lc, subj_turn, tie_seeds, chosen
                )
            else:
                s_idx = np.flatnonzero(subj_turn)
                chosen[s_idx] = (rng.random(s_idx.size) * lc[s_idx]).astype(np.int32)

        if bool(opp_turn.any()):
            opp_eff = subject if opponent == "mirror" else opponent
            if isinstance(opp_eff, nn.Module):
                o_idx = np.flatnonzero(opp_turn)
                chosen[o_idx] = _run_model(opp_eff, o_idx, record_wp=False)
            elif opp_eff == "heuristic":
                tie_seeds = rng.integers(0, 2**31 - 1, size=num_games, dtype=np.uint32)
                choose_heuristic_batch_kernel(
                    env.bufs.state_i16, env.bufs.legal_actions, lc, opp_turn, tie_seeds, chosen
                )
            else:
                o_idx = np.flatnonzero(opp_turn)
                chosen[o_idx] = (rng.random(o_idx.size) * lc[o_idx]).astype(np.int32)

        obs, dones, _ = env.step(chosen)
        active_mask &= ~dones

    st = env.bufs.state_i16
    winners = st[:, S_WINNER].astype(np.int16)
    turns = st[:, S_TURN_NUMBER].astype(np.float32)

    wins = (winners == subject_seats).astype(np.float32)
    nat_finish = (winners >= 0).astype(np.float32)

    subj_vp = np.zeros(num_games, dtype=np.float32)
    subj_roads = np.zeros(num_games, dtype=np.float32)
    subj_outposts = np.zeros(num_games, dtype=np.float32)
    subj_cities = np.zeros(num_games, dtype=np.float32)
    subj_knights = np.zeros(num_games, dtype=np.float32)
    subj_lr = np.zeros(num_games, dtype=np.float32)
    subj_la = np.zeros(num_games, dtype=np.float32)

    for i in range(num_games):
        p = int(subject_seats[i])
        po = O_PLAYERS + p * PLAYER_STRIDE
        subj_vp[i] = float(st[i, po + P_TOTAL_VP])
        subj_roads[i] = float(st[i, po + P_ROADS_BUILT])
        subj_outposts[i] = float(st[i, po + P_OUTPOSTS_BUILT])
        subj_cities[i] = float(st[i, po + P_CITIES_BUILT])
        subj_knights[i] = float(st[i, po + P_PLAYED_KNIGHTS])
        subj_lr[i] = 1.0 if int(st[i, S_LONGEST_ROAD_OWNER]) == p else 0.0
        subj_la[i] = 1.0 if int(st[i, S_LARGEST_ARMY_OWNER]) == p else 0.0

    # Per-seat win rate fairness across PL0..PL{P-1}
    seat_wr: dict[str, float] = {}
    for p in range(player_count):
        mask_p = subject_seats == p
        seat_wr[f"PL{p}"] = float(wins[mask_p].mean()) if bool(mask_p.any()) else 0.0

    # Mirror overall table seat-fairness (all seats winning distribution)
    table_seat_wr: dict[str, float] = {}
    for p in range(player_count):
        table_seat_wr[f"PL{p}"] = float((winners == p).mean())

    brier = float(np.mean([(wp - float(wins[gi])) ** 2 for gi, wp in wp_preds])) if wp_preds else None

    return {
        "player_count": player_count,
        "num_games": num_games,
        "win_rate": round(float(wins.mean()), 4),
        "equal_strength_baseline": round(1.0 / float(player_count), 4),
        "natural_finish_rate": round(float(nat_finish.mean()), 4),
        "avg_vp": round(float(subj_vp.mean()), 3),
        "avg_turns": round(float(turns.mean()), 2),
        "longest_road_rate": round(float(subj_lr.mean()), 4),
        "largest_army_rate": round(float(subj_la.mean()), 4),
        "avg_roads": round(float(subj_roads.mean()), 2),
        "avg_outposts": round(float(subj_outposts.mean()), 2),
        "avg_cities": round(float(subj_cities.mean()), 2),
        "avg_knights": round(float(subj_knights.mean()), 2),
        "subject_seat_win_rates": {k: round(v, 4) for k, v in seat_wr.items()},
        "table_seat_win_rates": {k: round(v, 4) for k, v in table_seat_wr.items()},
        "brier": round(brier, 4) if brier is not None else None,
    }


def run_strategy_analysis(
    student_ckpt: str = "",
    flagship_ckpt: str = "",
    num_games: int = 80,
    device: str = "auto",
    amp: str = "bf16",
    seed: int = 202701,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Run full Isles of Casco benchmark ladder across 3P & 4P."""
    dev, amp_dtype = resolve_device_and_amp(device, amp)
    results: dict[str, Any] = {
        "num_games": num_games,
        "seed": seed,
        "baselines": {},
        "models": {},
    }

    # Baseline sanity ladder: Heuristic vs Random & Heuristic Mirror fairness
    results["baselines"]["heuristic_vs_random_4p"] = evaluate_matchup_detailed(
        "heuristic", "random", player_count=4, num_games=num_games, seed=seed, device=dev, amp_dtype=amp_dtype
    )
    results["baselines"]["heuristic_mirror_4p"] = evaluate_matchup_detailed(
        "heuristic", "mirror", player_count=4, num_games=num_games, seed=seed + 1000, device=dev, amp_dtype=amp_dtype
    )

    loaded_models: dict[str, nn.Module] = {}
    if student_ckpt:
        m, _ = load_catan_actor_checkpoint(student_ckpt, dev)
        loaded_models["cpu_student"] = m
    if flagship_ckpt:
        m, _ = load_catan_actor_checkpoint(flagship_ckpt, dev)
        loaded_models["flagship"] = m

    for name, model in loaded_models.items():
        results["models"][name] = {
            "vs_heuristic_4p": evaluate_matchup_detailed(
                model, "heuristic", player_count=4, num_games=num_games, seed=seed + 2000, device=dev, amp_dtype=amp_dtype
            ),
            "vs_heuristic_3p": evaluate_matchup_detailed(
                model, "heuristic", player_count=3, num_games=num_games, seed=seed + 3000, device=dev, amp_dtype=amp_dtype
            ),
            "vs_random_4p": evaluate_matchup_detailed(
                model, "random", player_count=4, num_games=num_games, seed=seed + 4000, device=dev, amp_dtype=amp_dtype
            ),
            "mirror_4p": evaluate_matchup_detailed(
                model, "mirror", player_count=4, num_games=num_games, seed=seed + 5000, device=dev, amp_dtype=amp_dtype
            ),
        }

    if "flagship" in loaded_models and "cpu_student" in loaded_models:
        results["head_to_head"] = {
            "flagship_vs_3x_student_4p": evaluate_matchup_detailed(
                loaded_models["flagship"],
                loaded_models["cpu_student"],
                player_count=4,
                num_games=num_games,
                seed=seed + 6000,
                device=dev,
                amp_dtype=amp_dtype,
            ),
            "student_vs_3x_flagship_4p": evaluate_matchup_detailed(
                loaded_models["cpu_student"],
                loaded_models["flagship"],
                player_count=4,
                num_games=num_games,
                seed=seed + 7000,
                device=dev,
                amp_dtype=amp_dtype,
            ),
        }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isles of Casco 3P/4P Strategy & Calibration Evaluation")
    p.add_argument("--student-ckpt", type=str, default="")
    p.add_argument("--flagship-ckpt", type=str, default="")
    p.add_argument("--num-games", type=int, default=80)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=202701)
    p.add_argument("--output-json", type=str, default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    out = run_strategy_analysis(
        student_ckpt=args.student_ckpt,
        flagship_ckpt=args.flagship_ckpt,
        num_games=args.num_games,
        device=args.device,
        amp=args.amp,
        seed=args.seed,
        output_json=Path(args.output_json) if args.output_json else None,
    )
    print(json.dumps(out, indent=2))
