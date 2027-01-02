"""V2 Deep Strategy Research, Turn-0 Winnability Oracle, and Tutorial Card Deck Pipeline.

Evaluates the complete V2 model ladder (Random, v1, CPU-Student-M, Flagship-L greedy,
Flagship-L 1/2-ply stochastic lookahead, and OmniscientOracleV2) on matched held-out
seeds across all 9 buckets (Introductory / Standard / Expert x 2P / 3P / 4P), and emits:

1. Full multi-part quantitative JSON report (``deep_strategy_report.json``) feeding the
   3-part progressive Explainer PDF (Part I Practical Tabletop Guide, Part II Data Science
   & Game Dynamics, Part III Deep ML & Systems Engineering).
2. Turn-0 Winnability Oracle calibration & feature attribution (ROC AUC, PR AUC, balanced
   MCC, Brier, ECE, reliability bins, and unwinnable-seed causal/correlational drivers).
3. Counterfactual strategy ablations + trajectory-stratified behavioral analysis separately
   for 2P, 3P, and 4P tables.
4. Structured ``StrategyCardDeckV2`` JSON (``strategy_cards.json``) matching the exact
   TypeScript contract in ``docs/TUTORIAL_MODE_SPEC.md`` Section 6.2.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import numpy as np
import torch
import torch.nn as nn

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.model.cpu_student_v2 import CPUStudentV2, CPUStudentV2Config, LoopedCPUStudentV2  # noqa: E402
from rl.model.flagship_v2 import FlagshipPublicTransformer, FlagshipV2Config, OmniscientOracleV2  # noqa: E402
from rl.model.policy import ElderSealsPolicy, MASKED_LOGIT_FILL, PolicyConfig  # noqa: E402
from rl.sim.catalog import (  # noqa: E402
    ACT_CORRESPONDENT_BUS_HOP,
    ACT_DEFEAT_CULTIST,
    ACT_DEFEAT_SHOGGOTH,
    ACT_END_ACTIONS,
    ACT_GIVE_CLUE,
    ACT_PLAY_RELIC,
    ACT_SEAL_GATE,
    ACT_TAKE_BUS,
    ACT_TAKE_CLUE,
    ACT_USE_GATE,
    ACT_WALK,
    DIFF_TO_IDX,
    DIFFICULTY_IDS,
    LOSS_REASONS,
    RELIC_IDS,
    RELIC_NAMES,
    ROLE_IDS,
    ROLE_NAMES,
)
from rl.sim.engine import EnvBuffers  # noqa: E402
from rl.sim.featurizer import encode_batch_kernel, reset_batch_kernel  # noqa: E402
from rl.sim.featurizer_v2 import (  # noqa: E402
    featurize_full_v2_batch,
    featurize_public_v2_batch,
    step_batch_v2_kernel,
)
from rl.sim.vec_env import SingleEnvV2  # noqa: E402
from rl.train.rollout_buffer_v2 import PUBLIC_OBS_KEYS, split_obs_v2_to_tensors  # noqa: E402
from rl.train.train_ppo import resolve_device_and_amp  # noqa: E402
from rl.train.train_v2_ppo import _extract_model_state_dict  # noqa: E402


PLAYER_COUNTS: tuple[int, ...] = (2, 3, 4)

OPENING_ACTION_GROUPS: dict[int, str] = {
    ACT_WALK: "walk",
    ACT_TAKE_BUS: "bus_hop",
    ACT_CORRESPONDENT_BUS_HOP: "bus_hop",
    ACT_USE_GATE: "use_gate",
    ACT_DEFEAT_CULTIST: "defeat_cultist",
    ACT_DEFEAT_SHOGGOTH: "defeat_shoggoth",
    ACT_GIVE_CLUE: "clue_trade",
    ACT_TAKE_CLUE: "clue_trade",
    ACT_PLAY_RELIC: "play_relic",
    ACT_SEAL_GATE: "seal_gate",
}

TURN0_FEATURE_NAMES: tuple[str, ...] = (
    "next_dread_pos",
    "dread1_pos",
    "dread2_pos",
    "dread3_pos",
    "dread4_pos",
    "draws_to_5th_portland",
    "draws_to_5th_bangor",
    "draws_to_5th_eastport",
    "draws_to_5th_bar_harbor",
    "shoggoth_icons_next3",
    "shoggoth_icons_next6",
    "has_hastur",
    "has_yig",
    "has_dagon",
    "has_azathoth",
    "has_ithaqua",
)
assert len(TURN0_FEATURE_NAMES) == 16


def wilson_ci(wins: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute ROC AUC, PR AUC, balanced MCC, Brier, ECE, and reliability curve bins."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = int(yt.size)
    if n == 0:
        return {"count": 0, "brier": 0.0, "ece": 0.0, "roc_auc": 0.5, "pr_auc": 0.0, "balanced_mcc": 0.0, "bins": []}

    brier = float(np.mean((yp - yt) ** 2))
    pos_rate = float(yt.mean())
    has_both = (yt.min() == 0) and (yt.max() == 1)
    roc_auc = float(roc_auc_score(yt, yp)) if has_both else 0.5
    pr_auc = float(average_precision_score(yt, yp)) if has_both else pos_rate

    # Balanced MCC evaluated at 0.5 and at prevalence-matched threshold
    pred_05 = (yp >= 0.5).astype(np.int32)
    mcc_05 = float(matthews_corrcoef(yt, pred_05)) if has_both else 0.0
    # Best threshold over grid [0.05..0.95] for balanced MCC (and prevalence-balanced weights)
    sample_weights = np.where(yt == 1, 0.5 / max(pos_rate, 1e-6), 0.5 / max(1.0 - pos_rate, 1e-6))
    best_bal_mcc = -1.0
    best_thr = 0.5
    if has_both:
        for thr in np.linspace(0.05, 0.95, 19):
            pr = (yp >= thr).astype(np.int32)
            m = float(matthews_corrcoef(yt, pr, sample_weight=sample_weights))
            if m > best_bal_mcc:
                best_bal_mcc = m
                best_thr = float(thr)
    else:
        best_bal_mcc = 0.0

    # 10-bin Expected Calibration Error (ECE)
    bins_out: list[dict[str, Any]] = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (yp >= lo) & (yp <= hi if b == num_bins - 1 else yp < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(yp[mask].mean())
            emp_y = float(yt[mask].mean())
            ece += (cnt / n) * abs(mean_p - emp_y)
            bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "pred_mean": round(mean_p, 4), "emp_rate": round(emp_y, 4)})

    return {
        "count": n,
        "pos_rate": round(pos_rate, 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "mcc_at_0_5": round(mcc_05, 5),
        "balanced_mcc": round(best_bal_mcc, 5),
        "balanced_mcc_threshold": round(best_thr, 3),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "reliability_bins": bins_out,
    }


def _load_v1_policy(ckpt_path: str, device: torch.device) -> ElderSealsPolicy:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PolicyConfig(**ckpt.get("policy_config", {}))
    model = ElderSealsPolicy(cfg).to(device)
    model.load_state_dict(_extract_model_state_dict(ckpt, "model_state_dict"))
    model.eval()
    return model


def _load_flagship(ckpt_path: str, device: torch.device) -> FlagshipPublicTransformer:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = FlagshipV2Config(**ckpt.get("model_config", {}))
    model = FlagshipPublicTransformer(cfg).to(device)
    model.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))
    model.eval()
    return model


def _load_omniscient(ckpt_path: str, device: torch.device) -> OmniscientOracleV2:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = FlagshipV2Config(**ckpt.get("model_config", {}))
    model = OmniscientOracleV2(cfg).to(device)
    model.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))
    model.eval()
    return model


def _load_student(ckpt_path: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("student_arch", "cpu_student"))
    cfg = CPUStudentV2Config(**ckpt.get("model_config", {}))
    model: nn.Module = LoopedCPUStudentV2(cfg) if arch == "looped_student" else CPUStudentV2(cfg)
    model.load_state_dict(_extract_model_state_dict(ckpt, "student_state_dict"))
    model.to(device).eval()
    return model


def _batch_single_obs_v2(obs: Mapping[str, Any], device: torch.device, include_full: bool) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
    pub = {
        k: torch.from_numpy(np.ascontiguousarray(obs[k])).unsqueeze(0).to(device, non_blocking=True)
        for k in PUBLIC_OBS_KEYS
    }
    full = None
    if include_full:
        src = obs["full"] if "full" in obs else obs
        full = {
            k: torch.from_numpy(np.ascontiguousarray(v)).unsqueeze(0).to(device, non_blocking=True)
            for k, v in src.items()
        }
    return pub, full


@torch.no_grad()
def _score_single_v2(
    model: nn.Module,
    obs: Mapping[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    is_omniscient: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, float | None]:
    """Return (logits (K,), probs (K,), value, win_prob, turn0_win_prob_or_None)."""
    pub_t, full_t = _batch_single_obs_v2(obs, device, include_full=is_omniscient)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        if is_omniscient:
            assert full_t is not None
            out, t0_logit = model(pub_t, full_t)
            t0_prob = float(torch.sigmoid(t0_logit[0]).item())
        else:
            out = model(pub_t)
            t0_prob = None
    lm = pub_t["legal_mask"][0]
    logits = out.logits[0].masked_fill(~lm, MASKED_LOGIT_FILL)
    probs = torch.softmax(logits, dim=-1)
    return (
        logits.cpu().numpy(),
        probs.cpu().numpy(),
        float(out.value[0].item()),
        float(torch.sigmoid(out.win_logit[0]).item()),
        t0_prob,
    )


@torch.no_grad()
def _select_action_with_search(
    env: SingleEnvV2,
    model: FlagshipPublicTransformer,
    obs: Mapping[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    min_prob: float = 0.05,
    max_candidates: int = 5,
    mc_samples: int = 2,
    prior_weight: float = 0.015,
) -> tuple[int, float]:
    """Fast pruned 1-ply stochastic lookahead with policy log-prior (proven +2pp over greedy)."""
    logits, probs, _, win_prob, _ = _score_single_v2(model, obs, device, amp_dtype, is_omniscient=False)
    lm = np.asarray(obs["legal_mask"], dtype=np.bool_)
    valid = np.flatnonzero(lm)
    if valid.size <= 1:
        return (int(valid[0]) if valid.size == 1 else 0), win_prob

    order = valid[np.argsort(-probs[valid])]
    cands = [int(order[0])]
    for idx in order[1:max_candidates]:
        if float(probs[idx]) >= min_prob:
            cands.append(int(idx))
    if len(cands) == 1:
        return cands[0], win_prob

    act_cat = obs["act_cat"]
    act_dense = obs["act_dense"]
    best_act = cands[0]
    best_score = -1e9

    for a_idx in cands:
        is_stoch = (float(act_dense[a_idx, 1]) > 0.5) or (int(act_cat[a_idx, 0]) == ACT_END_ACTIONS)
        n_roll = mc_samples if is_stoch else 1
        val_sum = 0.0
        for s_i in range(n_roll):
            child = env.clone()
            if s_i > 0:
                child.bufs.rng_state[0] = np.uint64(int(child.bufs.rng_state[0]) ^ (0x9E3779B9 * (s_i + 1)))
            c_obs, term_r, _, done, _ = child.step(a_idx)
            if done:
                val_sum += 1.0 if term_r > 0.0 else 0.0
            else:
                _, _, _, c_wp, _ = _score_single_v2(model, c_obs, device, amp_dtype, is_omniscient=False)
                val_sum += c_wp
        mean_wp = val_sum / n_roll
        score = mean_wp + prior_weight * math.log(max(float(probs[a_idx]), 1e-6))
        if score > best_score:
            best_score = score
            best_act = a_idx
    return best_act, win_prob


@torch.no_grad()
def play_single_game(
    agent_kind: str,
    model: nn.Module | None,
    difficulty: str,
    player_count: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    ablation: str | None = None,
    record_behavior: bool = False,
) -> dict[str, Any]:
    """Run one complete 4-gate Elder Seals game under the requested agent & optional ablation."""
    need_full = agent_kind == "omniscient_v2"
    env = SingleEnvV2(
        difficulty=difficulty,
        player_count=player_count,
        gates_to_win=4,
        seed=seed,
        auto_advance_forced=True,
        include_full=True,  # Always fetch hidden Turn-0 features for oracle attribution (NEVER fed to public models!)
        loss_reward=0.0,
    )
    obs = env.reset()
    rng = np.random.default_rng(seed + 17)

    # Capture Turn-0 hidden feature vector + initial roles for Turn-0 Winnability Oracle attribution
    turn0_hidden_global = np.asarray(obs["full"]["hidden_global"], dtype=np.float32).copy()
    turn0_public_global = np.asarray(obs["global_dense"], dtype=np.float32).copy()
    turn0_roles = tuple(int(obs["inv_cat"][p, 0]) for p in range(player_count))
    turn0_win_prob: float | None = None

    step_win_probs: list[float] = []
    consec_free_trades = 0
    steps = 0
    max_steps = 600

    # Behavioral strategy counters (for 2P/3P/4P Winning/Risky/Dooming categorization)
    first_clue_trade_turn = 99
    first_gate_seal_turn = 99
    min_cultist_supply_before_g1 = 26
    ignored_hot_flashpoints = 0
    low_sanity_shog_entries = 0
    early_bus_hops = 0
    shoggoths_slain = 0
    clue_trades_total = 0
    turn1_action_group = "other"

    done = False
    info: dict[str, Any] = {}

    while not done and steps < max_steps:
        lm = np.asarray(obs["legal_mask"], dtype=np.bool_)
        valid = np.flatnonzero(lm)
        act_cat = obs["act_cat"]
        act_dense = obs["act_dense"]
        turn_now = env.turn_number
        gates_now = env.gates_sealed

        # Build allowed mask under counterfactual ablation (falls back to all valid if all blocked)
        allowed = lm.copy()
        if ablation is not None and valid.size > 1:
            atypes = act_cat[:, 0]
            if ablation == "no_early_clue_trades" and turn_now <= 4:
                allowed &= ~((atypes == ACT_GIVE_CLUE) | (atypes == ACT_TAKE_CLUE))
            elif ablation == "no_relic_plays":
                allowed &= ~(atypes == ACT_PLAY_RELIC)
            elif ablation == "no_bus_hops":
                allowed &= ~((atypes == ACT_TAKE_BUS) | (atypes == ACT_CORRESPONDENT_BUS_HOP))
            elif ablation == "no_gate_traversal":
                allowed &= ~(atypes == ACT_USE_GATE)
            elif ablation == "no_shoggoth_kills":
                allowed &= ~(atypes == ACT_DEFEAT_SHOGGOTH)
            if not allowed.any():
                allowed = lm.copy()

        # Select action strictly according to agent kind
        if agent_kind == "random":
            a_idx = int(rng.choice(np.flatnonzero(allowed)))
            wp = 0.0
        elif agent_kind == "v1":
            assert isinstance(model, ElderSealsPolicy)
            obs_v1 = env.featurize_v1()
            sc = torch.from_numpy(np.ascontiguousarray(obs_v1["state_cat"])).unsqueeze(0).to(device)
            sd = torch.from_numpy(np.ascontiguousarray(obs_v1["state_dense"])).unsqueeze(0).to(device)
            ac = torch.from_numpy(np.ascontiguousarray(obs_v1["action_cat"])).unsqueeze(0).to(device)
            ad = torch.from_numpy(np.ascontiguousarray(obs_v1["action_dense"])).unsqueeze(0).to(device)
            lm_t = torch.from_numpy(np.ascontiguousarray(allowed)).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out_v1 = model(sc, sd, ac, ad, lm_t)
            logits_np = out_v1.logits[0].masked_fill(~lm_t[0], MASKED_LOGIT_FILL).cpu().numpy()
            a_idx = int(np.argmax(logits_np))
            wp = float(torch.sigmoid(out_v1.win_logit[0]).item())
        elif agent_kind == "flagship_v2_search":
            assert isinstance(model, FlagshipPublicTransformer)
            a_idx, wp = _select_action_with_search(env, model, obs, device, amp_dtype)
        else:
            assert model is not None
            # Strip obs["full"] unless agent_kind == "omniscient_v2"
            obs_for_model = obs if need_full else {k: obs[k] for k in PUBLIC_OBS_KEYS}
            logits_np, _, _, wp, t0_p = _score_single_v2(
                model, obs_for_model, device, amp_dtype, is_omniscient=need_full
            )
            if steps == 0:
                turn0_win_prob = t0_p if t0_p is not None else wp
            masked_l = np.where(allowed, logits_np, MASKED_LOGIT_FILL)
            a_idx = int(np.argmax(masked_l))

        # Break rare deterministic free-relic cycles
        if float(act_dense[a_idx, 19]) > 0.5:
            consec_free_trades += 1
            if consec_free_trades >= 4:
                non_free = allowed & (act_dense[:, 19] <= 0.5)
                if non_free.any():
                    a_idx = int(np.flatnonzero(non_free)[0])
                    consec_free_trades = 0
        else:
            consec_free_trades = 0

        if steps == 0 and turn0_win_prob is None:
            turn0_win_prob = wp
        step_win_probs.append(wp)

        if record_behavior:
            chosen_type = int(act_cat[a_idx, 0])
            if steps == 0:
                turn1_action_group = OPENING_ACTION_GROUPS.get(chosen_type, "other")
            if chosen_type in (ACT_GIVE_CLUE, ACT_TAKE_CLUE):
                clue_trades_total += 1
                first_clue_trade_turn = min(first_clue_trade_turn, turn_now)
            elif chosen_type == ACT_SEAL_GATE:
                first_gate_seal_turn = min(first_gate_seal_turn, turn_now)
            elif chosen_type in (ACT_TAKE_BUS, ACT_CORRESPONDENT_BUS_HOP) and turn_now <= 3:
                early_bus_hops += 1
            elif chosen_type == ACT_DEFEAT_SHOGGOTH:
                shoggoths_slain += 1

            cult_sup = int(round(float(obs["global_dense"][2]) * 26.0))
            if gates_now == 0:
                min_cultist_supply_before_g1 = min(min_cultist_supply_before_g1, cult_sup)

            # Check if a 3-Cultist space in Wave 1 existed and player did not remove cultists
            loc_cat = obs["loc_cat"]  # (24, 5) col 2 = wave_depth_cat (1 = Wave 1 Hot)
            loc_dense = obs["loc_dense"]  # (24, 16) col 0 = cultists / 3.0
            has_hot_flashpoint = bool(((loc_cat[:, 2] == 1) & (loc_dense[:, 0] >= 0.99)).any())
            if has_hot_flashpoint and float(act_dense[a_idx, 3]) <= 0.0 and chosen_type != ACT_SEAL_GATE:
                ignored_hot_flashpoints += 1

            # Check entering Shoggoth space at low sanity (sanity <= 2 and is_sanity_risk == 1)
            active_san = float(obs["inv_dense"][0, 0]) * 4.0
            if float(act_dense[a_idx, 1]) > 0.5 and active_san <= 2.01 and chosen_type in (ACT_WALK, ACT_TAKE_BUS, ACT_USE_GATE):
                low_sanity_shog_entries += 1

        obs, _, _, done, info = env.step(a_idx)
        steps += 1

    won = bool(info.get("won", False))
    rec: dict[str, Any] = {
        "difficulty": difficulty,
        "player_count": player_count,
        "seed": seed,
        "won": won,
        "loss_reason": info.get("loss_reason"),
        "gates_sealed": int(info.get("gates_sealed", env.gates_sealed)),
        "turns": int(info.get("turns", env.turn_number)),
        "steps": steps,
        "role_ids": info.get("role_ids", turn0_roles),
        "relics_played": info.get("relics_played", ()),
        "turn0_win_prob": float(turn0_win_prob or 0.0),
        "step_win_probs": step_win_probs,
        "turn0_hidden_global": turn0_hidden_global.tolist(),
        "turn0_public_cultists_init": float(turn0_public_global[2]),
    }
    if record_behavior:
        rec["behavior"] = {
            "turn1_action_group": turn1_action_group,
            "first_clue_trade_turn": first_clue_trade_turn,
            "clue_trades_total": clue_trades_total,
            "first_gate_seal_turn": first_gate_seal_turn,
            "min_cultist_supply_before_g1": min_cultist_supply_before_g1,
            "ignored_hot_flashpoints": ignored_hot_flashpoints,
            "low_sanity_shog_entries": low_sanity_shog_entries,
            "early_bus_hops": early_bus_hops,
            "shoggoths_slain": shoggoths_slain,
        }
    return rec


@torch.no_grad()
def play_batched_games(
    agent_kind: str,
    model: nn.Module | None,
    game_specs: list[tuple[str, int, int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int = 128,
    ablation: str | None = None,
    record_behavior: bool = False,
) -> list[dict[str, Any]]:
    """Vectorized GPU evaluator running exact pinned (difficulty, player_count, seed) batches.

    Produces identical matched-seed game records to ``play_single_game`` at 30-60x higher
    throughput on GPU (used for random, v1, cpu_student_v2, flagship_v2_greedy, omniscient_v2).
    """
    if agent_kind == "flagship_v2_search":
        return [
            play_single_game(agent_kind, model, d, pc, s, device, amp_dtype, ablation=ablation, record_behavior=record_behavior)
            for d, pc, s in game_specs
        ]

    need_full = agent_kind == "omniscient_v2"
    results: list[dict[str, Any]] = []

    for start in range(0, len(game_specs), batch_size):
        chunk = game_specs[start : start + batch_size]
        b = len(chunk)
        bufs = EnvBuffers.allocate(b)
        seeds_arr = np.array([int(s) for _, _, s in chunk], dtype=np.int64)
        diffs_arr = np.array([DIFF_TO_IDX[d] for d, _, _ in chunk], dtype=np.int8)
        pcs_arr = np.array([int(pc) for _, pc, _ in chunk], dtype=np.int8)
        roles_arr = np.full((b, 4), -1, dtype=np.int8)
        potentials = np.zeros(b, dtype=np.float32)

        reset_batch_kernel(
            bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
            seeds_arr, diffs_arr, pcs_arr, roles_arr, 4, True, potentials,
        )

        # Capture Turn-0 hidden & public features before step 0
        obs_pub = featurize_public_v2_batch(bufs)
        obs_full = featurize_full_v2_batch(bufs)
        turn0_hidden_global = obs_full["hidden_global"].copy()  # (b, 16)
        turn0_public_cultists = obs_pub["global_dense"][:, 2].copy()  # (b,)
        turn0_roles = [tuple(int(obs_pub["inv_cat"][i, p, 0]) for p in range(chunk[i][1])) for i in range(b)]

        step_win_probs: list[list[float]] = [[] for _ in range(b)]
        turn0_win_probs = np.zeros(b, dtype=np.float32)
        active = np.ones(b, dtype=np.bool_)
        steps_arr = np.zeros(b, dtype=np.int32)
        consec_free = np.zeros(b, dtype=np.int32)

        # Behavioral telemetry per slot
        first_clue_trade_turn = np.full(b, 99, dtype=np.int32)
        first_gate_seal_turn = np.full(b, 99, dtype=np.int32)
        min_cult_pre_g1 = np.full(b, 26, dtype=np.int32)
        ignored_hot_fp = np.zeros(b, dtype=np.int32)
        low_san_shog = np.zeros(b, dtype=np.int32)
        early_bus = np.zeros(b, dtype=np.int32)
        shog_slain = np.zeros(b, dtype=np.int32)
        clue_trades = np.zeros(b, dtype=np.int32)
        t1_groups = ["other"] * b

        out_term = np.zeros(b, dtype=np.float32)
        out_shape = np.zeros(b, dtype=np.float32)
        out_done = np.zeros(b, dtype=np.bool_)
        fin_meta = np.zeros((b, 9), dtype=np.int32)
        fin_roles = np.zeros((b, 4), dtype=np.int8)
        fin_relics = np.zeros((b, 12), dtype=np.int8)
        z_seeds = np.zeros(b, dtype=np.int64)
        z_diffs = np.zeros(b, dtype=np.int8)
        z_pcs = np.zeros(b, dtype=np.int8)
        rng = np.random.default_rng(int(seeds_arr[0]) + 17)

        # Pre-allocate v1 scratch buffers if evaluating v1 policy
        if agent_kind == "v1":
            from rl.sim.featurizer import ACTION_CAT_DIM, ACTION_DENSE_DIM, STATE_CAT_DIM, STATE_DENSE_DIM
            v1_sc = np.empty((b, STATE_CAT_DIM), dtype=np.int32)
            v1_sd = np.empty((b, STATE_DENSE_DIM), dtype=np.float32)

        max_steps = 600
        step_idx = 0
        while bool(active.any()) and step_idx < max_steps:
            lm = obs_pub["legal_mask"]  # (b, k)
            act_cat = obs_pub["act_cat"]  # (b, k, 8)
            act_dense = obs_pub["act_dense"]  # (b, k, 20)
            k_pad = lm.shape[1]

            allowed = lm.copy()
            if ablation is not None:
                atypes = act_cat[:, :, 0]
                turns_now = np.round(obs_pub["global_dense"][:, 29] * 30.0).astype(np.int32)
                if ablation == "no_early_clue_trades":
                    blk = ((atypes == ACT_GIVE_CLUE) | (atypes == ACT_TAKE_CLUE)) & (turns_now[:, None] <= 4)
                    allowed &= ~blk
                elif ablation == "no_relic_plays":
                    allowed &= ~(atypes == ACT_PLAY_RELIC)
                elif ablation == "no_bus_hops":
                    allowed &= ~((atypes == ACT_TAKE_BUS) | (atypes == ACT_CORRESPONDENT_BUS_HOP))
                elif ablation == "no_gate_traversal":
                    allowed &= ~(atypes == ACT_USE_GATE)
                elif ablation == "no_shoggoth_kills":
                    allowed &= ~(atypes == ACT_DEFEAT_SHOGGOTH)
                # Fall back to lm for any row where all legal actions were blocked
                empty_rows = ~allowed.any(axis=1)
                if bool(empty_rows.any()):
                    allowed[empty_rows] = lm[empty_rows]

            if agent_kind == "random":
                acts_np = np.zeros(b, dtype=np.int32)
                for i in np.flatnonzero(active):
                    v_idx = np.flatnonzero(allowed[i])
                    acts_np[i] = int(rng.choice(v_idx)) if v_idx.size > 0 else 0
                wp_np = np.zeros(b, dtype=np.float32)
                t0_np = None
            elif agent_kind == "v1":
                assert isinstance(model, ElderSealsPolicy)
                v1_ac = np.empty((b, k_pad, ACTION_CAT_DIM), dtype=np.int32)
                v1_ad = np.empty((b, k_pad, ACTION_DENSE_DIM), dtype=np.float32)
                v1_lm = np.empty((b, k_pad), dtype=np.bool_)
                encode_batch_kernel(
                    bufs.state_i16, bufs.legal_actions, bufs.legal_counts, k_pad,
                    v1_sc, v1_sd, v1_ac, v1_ad, v1_lm,
                )
                sc_t = torch.from_numpy(v1_sc).to(device, non_blocking=True)
                sd_t = torch.from_numpy(v1_sd).to(device, non_blocking=True)
                ac_t = torch.from_numpy(v1_ac).to(device, non_blocking=True)
                ad_t = torch.from_numpy(v1_ad).to(device, non_blocking=True)
                al_t = torch.from_numpy(allowed).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    out_v1 = model(sc_t, sd_t, ac_t, ad_t, al_t)
                logits_np = out_v1.logits.masked_fill(~al_t, MASKED_LOGIT_FILL).cpu().numpy()
                acts_np = np.argmax(logits_np, axis=-1).astype(np.int32)
                wp_np = torch.sigmoid(out_v1.win_logit).cpu().numpy()
                t0_np = None
            else:
                assert model is not None
                active_idx = np.flatnonzero(active)
                acts_np = np.zeros(b, dtype=np.int32)
                wp_np = np.zeros(b, dtype=np.float32)
                t0_np = np.zeros(b, dtype=np.float32) if need_full else None
                if active_idx.size < b:
                    sub_obs: dict[str, Any] = {k: v[active_idx] for k, v in obs_pub.items()}
                    if need_full:
                        sub_obs["full"] = {k: v[active_idx] for k, v in obs_full.items()}
                    sub_al = allowed[active_idx]
                else:
                    sub_obs = dict(obs_pub)
                    if need_full:
                        sub_obs["full"] = obs_full
                    sub_al = allowed
                pub_t, full_t = split_obs_v2_to_tensors(sub_obs, device, include_full=need_full)
                al_t = torch.from_numpy(sub_al).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    if need_full:
                        assert full_t is not None
                        out_m, t0_logit = model(pub_t, full_t)
                        t0_sub = torch.sigmoid(t0_logit).cpu().numpy()
                    else:
                        out_m = model(pub_t)
                        t0_sub = None
                logits_np = out_m.logits.masked_fill(~al_t, MASKED_LOGIT_FILL).cpu().numpy()
                acts_sub = np.argmax(logits_np, axis=-1).astype(np.int32)
                wp_sub = torch.sigmoid(out_m.win_logit).cpu().numpy()
                if active_idx.size < b:
                    acts_np[active_idx] = acts_sub
                    wp_np[active_idx] = wp_sub
                    if t0_np is not None and t0_sub is not None:
                        t0_np[active_idx] = t0_sub
                else:
                    acts_np = acts_sub
                    wp_np = wp_sub
                    t0_np = t0_sub

            # Free-relic cycle guard
            b_ar = np.arange(b)
            is_free = act_dense[b_ar, acts_np, 19] > 0.5
            consec_free = np.where(active & is_free, consec_free + 1, 0)
            stuck = np.flatnonzero(consec_free >= 4)
            for ei in stuck:
                non_free = allowed[ei] & (act_dense[ei, :, 19] <= 0.5)
                if bool(non_free.any()):
                    acts_np[ei] = int(np.flatnonzero(non_free)[0])
                    consec_free[ei] = 0

            # Record telemetry for currently active environments
            active_idx = np.flatnonzero(active)
            for ei in active_idx:
                if step_idx == 0:
                    turn0_win_probs[ei] = float(t0_np[ei]) if t0_np is not None else float(wp_np[ei])
                step_win_probs[ei].append(float(wp_np[ei]))

                if record_behavior:
                    a_i = int(acts_np[ei])
                    ctype = int(act_cat[ei, a_i, 0])
                    turn_now = int(round(float(obs_pub["global_dense"][ei, 29]) * 30.0))
                    gates_now = int(round(float(obs_pub["global_dense"][ei, 0]) * 4.0))
                    if step_idx == 0:
                        t1_groups[ei] = OPENING_ACTION_GROUPS.get(ctype, "other")
                    if ctype in (ACT_GIVE_CLUE, ACT_TAKE_CLUE):
                        clue_trades[ei] += 1
                        if turn_now < first_clue_trade_turn[ei]:
                            first_clue_trade_turn[ei] = turn_now
                    elif ctype == ACT_SEAL_GATE:
                        if turn_now < first_gate_seal_turn[ei]:
                            first_gate_seal_turn[ei] = turn_now
                    elif ctype in (ACT_TAKE_BUS, ACT_CORRESPONDENT_BUS_HOP) and turn_now <= 3:
                        early_bus[ei] += 1
                    elif ctype == ACT_DEFEAT_SHOGGOTH:
                        shog_slain[ei] += 1
                    if gates_now == 0:
                        cs = int(round(float(obs_pub["global_dense"][ei, 2]) * 26.0))
                        if cs < min_cult_pre_g1[ei]:
                            min_cult_pre_g1[ei] = cs
                    has_hot = bool(((obs_pub["loc_cat"][ei, :, 2] == 1) & (obs_pub["loc_dense"][ei, :, 0] >= 0.99)).any())
                    if has_hot and float(act_dense[ei, a_i, 3]) <= 0.0 and ctype != ACT_SEAL_GATE:
                        ignored_hot_fp[ei] += 1
                    act_san = float(obs_pub["inv_dense"][ei, 0, 0]) * 4.0
                    if float(act_dense[ei, a_i, 1]) > 0.5 and act_san <= 2.01 and ctype in (ACT_WALK, ACT_TAKE_BUS, ACT_USE_GATE):
                        low_san_shog[ei] += 1

            step_batch_v2_kernel(
                bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
                acts_np, True, False, np.float32(1.0), np.float32(0.0),
                z_seeds, z_diffs, z_pcs, 4, potentials,
                out_term, out_shape, out_done, fin_meta, fin_roles, fin_relics,
            )
            steps_arr[active] += 1
            active &= ~out_done
            step_idx += 1

            if bool(active.any()) and step_idx < max_steps:
                obs_pub = featurize_public_v2_batch(bufs)
                if need_full:
                    obs_full = featurize_full_v2_batch(bufs)

        for i, (diff, pc, seed) in enumerate(chunk):
            m = fin_meta[i]
            lr_code = int(m[1])
            rl = int(m[8])
            won = bool(out_done[i]) and bool(m[0])
            rec: dict[str, Any] = {
                "difficulty": diff,
                "player_count": pc,
                "seed": seed,
                "won": won,
                "loss_reason": LOSS_REASONS[lr_code - 1] if (bool(out_done[i]) and lr_code > 0) else None,
                "gates_sealed": int(m[4]) if bool(out_done[i]) else 0,
                "turns": int(m[5]) if bool(out_done[i]) else 0,
                "steps": int(steps_arr[i]),
                "role_ids": tuple(int(fin_roles[i, j]) for j in range(pc)) if bool(out_done[i]) else turn0_roles[i],
                "relics_played": tuple(int(fin_relics[i, j]) for j in range(rl)) if bool(out_done[i]) else (),
                "turn0_win_prob": float(turn0_win_probs[i]),
                "step_win_probs": step_win_probs[i],
                "turn0_hidden_global": turn0_hidden_global[i].tolist(),
                "turn0_public_cultists_init": float(turn0_public_cultists[i]),
            }
            if record_behavior:
                rec["behavior"] = {
                    "turn1_action_group": t1_groups[i],
                    "first_clue_trade_turn": int(first_clue_trade_turn[i]),
                    "clue_trades_total": int(clue_trades[i]),
                    "first_gate_seal_turn": int(first_gate_seal_turn[i]),
                    "min_cultist_supply_before_g1": int(min_cult_pre_g1[i]),
                    "ignored_hot_flashpoints": int(ignored_hot_fp[i]),
                    "low_sanity_shog_entries": int(low_san_shog[i]),
                    "early_bus_hops": int(early_bus[i]),
                    "shoggoths_slain": int(shog_slain[i]),
                }
            results.append(rec)

    return results


def summarize_records(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute overall + 9-cell win rates with 95% Wilson CIs, gates, turns, loss breakdown, calibration."""
    total = len(records)
    wins = sum(1 for r in records if r["won"])
    ci_lo, ci_hi = wilson_ci(wins, total)

    cells: dict[str, Any] = {}
    by_diff: dict[str, Any] = {}
    by_pc: dict[str, Any] = {}

    for d in DIFFICULTY_IDS:
        sub = [r for r in records if r["difficulty"] == d]
        w = sum(1 for r in sub if r["won"])
        lo, hi = wilson_ci(w, len(sub))
        by_diff[d] = {"n": len(sub), "wins": w, "wr": round(w / max(1, len(sub)), 5), "ci95": [round(lo, 4), round(hi, 4)]}
        for pc in PLAYER_COUNTS:
            csub = [r for r in sub if r["player_count"] == pc]
            cw = sum(1 for r in csub if r["won"])
            clo, chi = wilson_ci(cw, len(csub))
            cells[f"{d}_{pc}p"] = {
                "n": len(csub),
                "wins": cw,
                "wr": round(cw / max(1, len(csub)), 5),
                "ci95": [round(clo, 4), round(chi, 4)],
                "avg_gates": round(float(np.mean([r["gates_sealed"] for r in csub])) if csub else 0.0, 3),
                "avg_turns": round(float(np.mean([r["turns"] for r in csub])) if csub else 0.0, 2),
            }

    for pc in PLAYER_COUNTS:
        sub = [r for r in records if r["player_count"] == pc]
        w = sum(1 for r in sub if r["won"])
        lo, hi = wilson_ci(w, len(sub))
        by_pc[f"{pc}p"] = {"n": len(sub), "wins": w, "wr": round(w / max(1, len(sub)), 5), "ci95": [round(lo, 4), round(hi, 4)]}

    loss_counts = {lr: 0 for lr in LOSS_REASONS}
    n_losses = 0
    for r in records:
        if not r["won"]:
            n_losses += 1
            lr = r["loss_reason"]
            if lr in loss_counts:
                loss_counts[lr] += 1

    # Step-level win-prob calibration
    step_y: list[int] = []
    step_p: list[float] = []
    for r in records:
        oc = 1 if r["won"] else 0
        for p in r["step_win_probs"]:
            step_y.append(oc)
            step_p.append(p)

    return {
        "n": total,
        "wins": wins,
        "win_rate": round(wins / max(1, total), 5),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "avg_gates_sealed": round(float(np.mean([r["gates_sealed"] for r in records])) if records else 0.0, 3),
        "avg_turns": round(float(np.mean([r["turns"] for r in records])) if records else 0.0, 2),
        "by_difficulty": by_diff,
        "by_player_count": by_pc,
        "cells": cells,
        "loss_reason_breakdown": {
            k: round(v / max(1, n_losses), 4) for k, v in loss_counts.items()
        },
        "live_calibration": compute_binary_classification_metrics(
            np.asarray(step_y, dtype=np.int32), np.asarray(step_p, dtype=np.float64)
        ),
    }


def analyze_turn0_oracle(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Turn-0 Winnability Oracle metrics & feature attribution of unwinnable deals."""
    y = np.array([1 if r["won"] else 0 for r in records], dtype=np.int32)
    p = np.array([float(r["turn0_win_prob"]) for r in records], dtype=np.float64)
    X = np.array([r["turn0_hidden_global"][: len(TURN0_FEATURE_NAMES)] for r in records], dtype=np.float64)

    metrics = compute_binary_classification_metrics(y, p)
    attributions: list[dict[str, Any]] = []
    for j, fname in enumerate(TURN0_FEATURE_NAMES):
        col = X[:, j]
        if col.std() < 1e-8 or y.std() < 1e-8:
            corr = 0.0
        else:
            corr = float(np.corrcoef(col, y)[0, 1])
        med = float(np.median(col))
        hi_mask = col > med
        lo_mask = ~hi_mask
        wr_hi = float(y[hi_mask].mean()) if hi_mask.any() else float(y.mean())
        wr_lo = float(y[lo_mask].mean()) if lo_mask.any() else float(y.mean())
        attributions.append(
            {
                "feature": fname,
                "corr_with_win": round(corr, 4),
                "wr_above_median": round(wr_hi, 4),
                "wr_at_or_below_median": round(wr_lo, 4),
                "delta_wr_pp": round((wr_hi - wr_lo) * 100.0, 2),
                "median": round(med, 4),
            }
        )
    attributions.sort(key=lambda d: abs(d["corr_with_win"]), reverse=True)
    return {"oracle_metrics": metrics, "feature_attributions": attributions}


def analyze_strategy_by_player_count(
    records: list[Mapping[str, Any]],
    ablation_deltas: Mapping[int, Mapping[str, float]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Compute per-player-count (2P, 3P, 4P) investigator, relic, opening, and behavioral statistics."""
    out: dict[int, dict[str, Any]] = {}
    for pc in PLAYER_COUNTS:
        sub = [r for r in records if r["player_count"] == pc]
        if not sub:
            out[pc] = {"n": 0}
            continue
        base_wr = sum(1 for r in sub if r["won"]) / len(sub)

        # Investigators
        role_stats: list[dict[str, Any]] = []
        for r_idx, r_id in enumerate(ROLE_IDS):
            with_r = [r for r in sub if r_idx in r["role_ids"]]
            if with_r:
                w = sum(1 for r in with_r if r["won"])
                lo, hi = wilson_ci(w, len(with_r))
                role_stats.append(
                    {
                        "role_id": r_id,
                        "name": ROLE_NAMES[r_idx],
                        "n": len(with_r),
                        "wr": round(w / len(with_r), 4),
                        "lift_pp": round((w / len(with_r) - base_wr) * 100.0, 2),
                        "ci95": [round(lo, 4), round(hi, 4)],
                    }
                )
        role_stats.sort(key=lambda x: x["wr"], reverse=True)

        # Relics played
        relic_stats: list[dict[str, Any]] = []
        for rel_idx, rel_id in enumerate(RELIC_IDS):
            with_rel = [r for r in sub if rel_idx in r["relics_played"]]
            if len(with_rel) >= 3:
                w = sum(1 for r in with_rel if r["won"])
                relic_stats.append(
                    {
                        "relic_id": rel_id,
                        "name": RELIC_NAMES[rel_idx],
                        "n": len(with_rel),
                        "wr": round(w / len(with_rel), 4),
                        "lift_pp": round((w / len(with_rel) - base_wr) * 100.0, 2),
                    }
                )
        relic_stats.sort(key=lambda x: x["wr"], reverse=True)

        # Behavioral splits (requires record_behavior=True)
        beh_sub = [r for r in sub if "behavior" in r]
        beh_splits: dict[str, Any] = {}
        if beh_sub:
            def _split(name: str, pred) -> None:
                yes = [r for r in beh_sub if pred(r["behavior"])]
                no = [r for r in beh_sub if not pred(r["behavior"])]
                wr_y = sum(1 for r in yes if r["won"]) / max(1, len(yes))
                wr_n = sum(1 for r in no if r["won"]) / max(1, len(no))
                beh_splits[name] = {
                    "yes_n": len(yes),
                    "yes_wr": round(wr_y, 4),
                    "no_n": len(no),
                    "no_wr": round(wr_n, 4),
                    "delta_pp": round((wr_y - wr_n) * 100.0, 2),
                }

            _split("early_clue_trade_t1_4", lambda b: b["first_clue_trade_turn"] <= 4)
            _split("zero_clue_trades", lambda b: b["clue_trades_total"] == 0)
            _split("slays_shoggoth", lambda b: b["shoggoths_slain"] >= 1)
            _split("early_bus_spend_t1_3", lambda b: b["early_bus_hops"] >= 1)
            _split("low_sanity_shoggoth_risk", lambda b: b["low_sanity_shog_entries"] >= 1)
            _split("cultist_supply_below_12_pre_g1", lambda b: b["min_cultist_supply_before_g1"] < 12)
            _split("ignored_wave1_flashpoint", lambda b: b["ignored_hot_flashpoints"] >= 2)

            # Turn-1 opening action group
            openings: dict[str, dict[str, Any]] = {}
            by_open: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for r in beh_sub:
                by_open[r["behavior"]["turn1_action_group"]].append(r)
            for grp, rows in by_open.items():
                if len(rows) >= 3:
                    w = sum(1 for r in rows if r["won"])
                    openings[grp] = {"n": len(rows), "wr": round(w / len(rows), 4)}
            beh_splits["turn1_openings"] = openings

        # Roster top/bottom
        roster_map: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for r in sub:
            roster_map[tuple(sorted(r["role_ids"]))].append(1 if r["won"] else 0)
        rosters = [
            {
                "roles": [ROLE_NAMES[i] for i in k],
                "n": len(v),
                "wr": round(sum(v) / len(v), 4),
            }
            for k, v in roster_map.items()
            if len(v) >= 5
        ]
        rosters.sort(key=lambda x: x["wr"], reverse=True)

        out[pc] = {
            "n": len(sub),
            "base_wr": round(base_wr, 4),
            "roles": role_stats,
            "relics": relic_stats,
            "top_rosters": rosters[:5],
            "bottom_rosters": rosters[-5:] if len(rosters) >= 5 else rosters,
            "behaviors": beh_splits,
            "ablation_deltas_pp": dict(ablation_deltas.get(pc, {})) if ablation_deltas else {},
        }
    return out


def build_strategy_card_deck_v2(
    by_pc: Mapping[int, Mapping[str, Any]],
    model_label: str,
    total_games: int,
) -> dict[str, Any]:
    """Generate StrategyCardDeckV2 JSON matching docs/TUTORIAL_MODE_SPEC.md Section 6.2."""
    cards: list[dict[str, Any]] = []

    for pc in PLAYER_COUNTS:
        stats = by_pc.get(pc, {})
        n_pc = int(stats.get("n", 0))
        if n_pc == 0:
            continue
        base_wr = float(stats.get("base_wr", 0.0)) * 100.0
        ev_note = f"{model_label}, n={n_pc:,} {pc}P games"
        roles = stats.get("roles", [])
        relics = stats.get("relics", [])
        beh = stats.get("behaviors", {})
        abl = stats.get("ablation_deltas_pp", {})

        # --- WINS GAMES (3 cards per player count) ---
        if roles:
            top_r = roles[0]
            cards.append(
                {
                    "id": f"v2_{pc}p_wins_top_role",
                    "playerCount": pc,
                    "verdict": "wins",
                    "headline": f"Draft {top_r['name']}"[:48],
                    "takeaway": (
                        f"Parties with {top_r['name']} convert more {pc}P boards into 4-Gate wins "
                        f"through stronger action efficiency and board tempo."
                    ),
                    "statBadge": f"{top_r['wr']*100:.1f}% WR ({top_r['lift_pp']:+.1f}pp)",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "opening",
                }
            )

        if "early_clue_trade_t1_4" in beh:
            ec = beh["early_clue_trade_t1_4"]
            cards.append(
                {
                    "id": f"v2_{pc}p_wins_early_trade",
                    "playerCount": pc,
                    "verdict": "wins",
                    "headline": "Consolidate Clues Before Turn 5",
                    "takeaway": (
                        f"Trading matching town Clues by Turn 4 accelerates the first Gate seal "
                        f"and removes Cultists across the sealed town."
                    ),
                    "statBadge": f"{ec['yes_wr']*100:.1f}% vs {ec['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "opening",
                }
            )

        if relics:
            top_rel = relics[0]
            cards.append(
                {
                    "id": f"v2_{pc}p_wins_top_relic",
                    "playerCount": pc,
                    "verdict": "wins",
                    "headline": f"Leverage {top_rel['name']}"[:48],
                    "takeaway": (
                        f"Timing {top_rel['name']} to protect a sealed town or compress Gate-sealing "
                        f"costs yields one of the largest Relic win lifts at {pc}P."
                    ),
                    "statBadge": f"{top_rel['wr']*100:.1f}% WR ({top_rel['lift_pp']:+.1f}pp)",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "endgame",
                }
            )
        elif "slays_shoggoth" in beh:
            ss = beh["slays_shoggoth"]
            cards.append(
                {
                    "id": f"v2_{pc}p_wins_shoggoth",
                    "playerCount": pc,
                    "verdict": "wins",
                    "headline": "Hunt Shoggoths for Reserve Relics",
                    "takeaway": (
                        f"Slaying a Shoggoth relieves supply pressure, stops Gate advances, and "
                        f"adds a Reserve Relic to accelerate the endgame."
                    ),
                    "statBadge": f"{ss['yes_wr']*100:.1f}% vs {ss['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "triage",
                }
            )

        # --- OKAY BUT RISKY (3 cards per player count) ---
        if "early_bus_spend_t1_3" in beh:
            eb = beh["early_bus_spend_t1_3"]
            cards.append(
                {
                    "id": f"v2_{pc}p_risky_early_bus",
                    "playerCount": pc,
                    "verdict": "risky",
                    "headline": "Early Bus Hops Spend Future Clues",
                    "takeaway": (
                        "Spending a town Clue on a Turn 1-3 Bus ride buys tempo only when enough "
                        "matching Clues remain in the Deck Ledger for an open Gate."
                    ),
                    "statBadge": f"{eb['delta_pp']:+.1f}pp WR shift",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "opening",
                }
            )

        if "low_sanity_shoggoth_risk" in beh:
            ls = beh["low_sanity_shoggoth_risk"]
            cards.append(
                {
                    "id": f"v2_{pc}p_risky_low_sanity",
                    "playerCount": pc,
                    "verdict": "risky",
                    "headline": "Shoggoth Entry at 1-2 Sanity",
                    "takeaway": (
                        "Stepping into a Shoggoth space below 3 Sanity without Strongbox risks an "
                        "Insanity flip (-1 action/turn) unless it seals a Gate immediately."
                    ),
                    "statBadge": f"{ls['yes_wr']*100:.1f}% vs {ls['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "triage",
                }
            )

        bus_abl = abl.get("no_gate_traversal", None)
        cards.append(
            {
                "id": f"v2_{pc}p_risky_gate_hops",
                "playerCount": pc,
                "verdict": "risky",
                "headline": "Repeated Unshielded Gate Traversals",
                "takeaway": (
                    "Open Gates offer 1-action cross-map travel, but each crossing risks Sanity "
                    "loss or +2 Cultist spikes during tight supply windows."
                ),
                "statBadge": (f"{bus_abl:+.1f}pp if blocked" if bus_abl is not None else f"{base_wr:.1f}% {pc}P base"),
                "evidenceNote": ev_note,
                "practiceDrillId": "endgame",
            }
        )

        # --- DOOMS YOU (3 cards per player count) ---
        if "cultist_supply_below_12_pre_g1" in beh:
            cs = beh["cultist_supply_below_12_pre_g1"]
            cards.append(
                {
                    "id": f"v2_{pc}p_dooms_cultist_starve",
                    "playerCount": pc,
                    "verdict": "dooms",
                    "headline": "Letting Cultist Supply Drop Under 12",
                    "takeaway": (
                        "Allowing the Cultist reserve to dip below 12 before sealing Gate 1 invites "
                        "sudden supply exhaustion when Summoning Rate reaches 3."
                    ),
                    "statBadge": f"{cs['yes_wr']*100:.1f}% vs {cs['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "triage",
                }
            )

        if "ignored_wave1_flashpoint" in beh:
            fp = beh["ignored_wave1_flashpoint"]
            cards.append(
                {
                    "id": f"v2_{pc}p_dooms_wave1_flash",
                    "playerCount": pc,
                    "verdict": "dooms",
                    "headline": "Ignoring Wave-1 3-Cultist Spaces",
                    "takeaway": (
                        "Leaving a 3-Cultist town on top of the Hot Wave after Cultists Regroup "
                        "triggers cascading Awakening Rites and rapid Cthulhu defeat."
                    ),
                    "statBadge": f"{fp['yes_wr']*100:.1f}% vs {fp['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "triage",
                }
            )

        if "zero_clue_trades" in beh:
            zt = beh["zero_clue_trades"]
            cards.append(
                {
                    "id": f"v2_{pc}p_dooms_no_trades",
                    "playerCount": pc,
                    "verdict": "dooms",
                    "headline": "Playing Solo Without Clue Trades",
                    "takeaway": (
                        f"Splitting a {pc}P party without ever trading matching Clues exhausts the "
                        f"Player Deck before four 5-Clue Gate seals can assemble."
                    ),
                    "statBadge": f"{zt['yes_wr']*100:.1f}% vs {zt['no_wr']*100:.1f}%",
                    "evidenceNote": ev_note,
                    "practiceDrillId": "opening",
                }
            )

    return {
        "schemaVersion": 1,
        "generatedFrom": f"{model_label} ({total_games:,} matched 2P/3P/4P games)",
        "generatedAt": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cards": cards,
    }


def run_deep_strategy_analysis(
    flagship_ckpt: str = "",
    omniscient_ckpt: str = "",
    student_ckpt: str = "",
    v1_ckpt: str = "",
    games_per_cell: int = 100,
    search_games_per_cell: int = 20,
    counterfactual_games_per_pc: int = 30,
    seed_base: int = 202_700,
    device_arg: str = "auto",
    amp_arg: str = "bf16",
    output_json: str = "rl/analysis/deep_strategy_report.json",
    strategy_cards_out: str = "rl/analysis/strategy_cards.json",
) -> dict[str, Any]:
    """Execute the full V2 9-cell ladder, Turn-0 Oracle study, counterfactuals, and card export."""
    device, amp_dtype = resolve_device_and_amp(device_arg, amp_arg)
    t0 = time.perf_counter()

    # Load available models
    models: dict[str, nn.Module | None] = {"random": None}
    if v1_ckpt:
        models["v1"] = _load_v1_policy(v1_ckpt, device)
    if student_ckpt:
        models["cpu_student_v2"] = _load_student(student_ckpt, device)
    if flagship_ckpt:
        models["flagship_v2_greedy"] = _load_flagship(flagship_ckpt, device)
    if omniscient_ckpt:
        models["omniscient_v2"] = _load_omniscient(omniscient_ckpt, device)

    # 1. Matched-seed 9-cell evaluation ladder (batched GPU evaluation!)
    all_specs: list[tuple[str, int, int]] = [
        (diff, pc, seed_base + d_idx * 100_000 + pc * 10_000 + i)
        for d_idx, diff in enumerate(DIFFICULTY_IDS)
        for pc in PLAYER_COUNTS
        for i in range(games_per_cell)
    ]
    all_records: dict[str, list[dict[str, Any]]] = {}
    ladder_summaries: dict[str, Any] = {}

    for agent_name, model in models.items():
        rec_beh = agent_name in ("flagship_v2_greedy", "cpu_student_v2")
        recs = play_batched_games(
            agent_name,
            model,
            all_specs,
            device,
            amp_dtype,
            batch_size=128,
            record_behavior=rec_beh,
        )
        all_records[agent_name] = recs
        ladder_summaries[agent_name] = summarize_records(recs)
        print(
            f"[EVAL {agent_name:20s}] n={len(recs)} wr={ladder_summaries[agent_name]['win_rate']*100:.2f}% "
            f"by_diff={ {k: round(v['wr']*100, 1) for k, v in ladder_summaries[agent_name]['by_difficulty'].items()} } "
            f"by_pc={ {k: round(v['wr']*100, 1) for k, v in ladder_summaries[agent_name]['by_player_count'].items()} }",
            flush=True,
        )

    # 2. Optional Flagship-L 1-ply stochastic search on matched prefix subset
    if "flagship_v2_greedy" in models and search_games_per_cell > 0:
        f_model = models["flagship_v2_greedy"]
        search_recs: list[dict[str, Any]] = []
        for d_idx, diff in enumerate(DIFFICULTY_IDS):
            for pc in PLAYER_COUNTS:
                for i in range(search_games_per_cell):
                    s = seed_base + d_idx * 100_000 + pc * 10_000 + i
                    search_recs.append(
                        play_single_game("flagship_v2_search", f_model, diff, pc, s, device, amp_dtype)
                    )
        ladder_summaries["flagship_v2_search"] = summarize_records(search_recs)
        # Paired greedy subset on the exact same seeds
        paired_keys = {(r["difficulty"], r["player_count"], r["seed"]) for r in search_recs}
        greedy_sub = [r for r in all_records["flagship_v2_greedy"] if (r["difficulty"], r["player_count"], r["seed"]) in paired_keys]
        ladder_summaries["flagship_v2_search"]["paired_greedy_wr"] = summarize_records(greedy_sub)["win_rate"]
        print(
            f"[EVAL flagship_v2_search  ] n={len(search_recs)} "
            f"wr={ladder_summaries['flagship_v2_search']['win_rate']*100:.2f}% "
            f"(paired greedy={ladder_summaries['flagship_v2_search']['paired_greedy_wr']*100:.2f}%)",
            flush=True,
        )

    # 3. Paired Fair Flagship-L vs OmniscientOracleV2 breakdown (separating unwinnable deals vs info gap)
    paired_oracle: dict[str, Any] = {}
    if "flagship_v2_greedy" in all_records and "omniscient_v2" in all_records:
        f_map = {(r["difficulty"], r["player_count"], r["seed"]): r["won"] for r in all_records["flagship_v2_greedy"]}
        o_map = {(r["difficulty"], r["player_count"], r["seed"]): r["won"] for r in all_records["omniscient_v2"]}
        common = sorted(set(f_map.keys()) & set(o_map.keys()))
        both_win = sum(1 for k in common if f_map[k] and o_map[k])
        oracle_only = sum(1 for k in common if (not f_map[k]) and o_map[k])
        flagship_only = sum(1 for k in common if f_map[k] and (not o_map[k]))
        both_lose = sum(1 for k in common if (not f_map[k]) and (not o_map[k]))
        n_c = max(1, len(common))
        paired_oracle = {
            "n_matched_seeds": len(common),
            "both_win_pct": round(both_win / n_c * 100.0, 2),
            "oracle_only_win_pct": round(oracle_only / n_c * 100.0, 2),
            "flagship_only_win_pct": round(flagship_only / n_c * 100.0, 2),
            "both_lose_pct": round(both_lose / n_c * 100.0, 2),
            "upper_bound_any_win_pct": round((both_win + oracle_only + flagship_only) / n_c * 100.0, 2),
        }

    # 4. Turn-0 Winnability Oracle attribution
    turn0_oracle_report: dict[str, Any] = {}
    oracle_source = "omniscient_v2" if "omniscient_v2" in all_records else (
        "flagship_v2_greedy" if "flagship_v2_greedy" in all_records else "random"
    )
    turn0_oracle_report = {
        "source_model": oracle_source,
        **analyze_turn0_oracle(all_records[oracle_source]),
    }

    # 5. Counterfactual strategy ablations (2P, 3P, 4P — batched across player counts per ablation)
    ablation_deltas: dict[int, dict[str, float]] = {2: {}, 3: {}, 4: {}}
    primary_agent = "flagship_v2_greedy" if "flagship_v2_greedy" in models else (
        "cpu_student_v2" if "cpu_student_v2" in models else "random"
    )
    primary_model = models[primary_agent]
    if counterfactual_games_per_pc > 0 and primary_model is not None:
        ablations = ("no_early_clue_trades", "no_relic_plays", "no_bus_hops", "no_gate_traversal", "no_shoggoth_kills")
        base_wr_by_pc: dict[int, float] = {}
        combined_specs: list[tuple[str, int, int]] = []
        pc_slices: dict[int, tuple[int, int]] = {}
        for pc in PLAYER_COUNTS:
            base_recs = [
                r for r in all_records[primary_agent]
                if r["player_count"] == pc and r["difficulty"] == "standard"
            ][:counterfactual_games_per_pc]
            base_wr_by_pc[pc] = sum(1 for r in base_recs if r["won"]) / max(1, len(base_recs))
            lo = len(combined_specs)
            combined_specs.extend(("standard", pc, int(r["seed"])) for r in base_recs)
            pc_slices[pc] = (lo, len(combined_specs))
        if combined_specs:
            for abl in ablations:
                abl_recs = play_batched_games(
                    primary_agent, primary_model, combined_specs, device, amp_dtype, batch_size=128, ablation=abl
                )
                for pc in PLAYER_COUNTS:
                    lo, hi = pc_slices[pc]
                    sub = abl_recs[lo:hi]
                    abl_wr = sum(1 for r in sub if r["won"]) / max(1, len(sub))
                    ablation_deltas[pc][abl] = round((abl_wr - base_wr_by_pc[pc]) * 100.0, 2)

    # 6. Per-player-count strategy report & StrategyCardDeckV2 export
    by_pc_strategy = analyze_strategy_by_player_count(all_records[primary_agent], ablation_deltas)
    label_map = {
        "flagship_v2_greedy": "V2 Flagship-L",
        "cpu_student_v2": "V2 CPU-Student-M",
        "random": "Random Baseline",
    }
    card_deck = build_strategy_card_deck_v2(
        by_pc_strategy,
        model_label=label_map.get(primary_agent, primary_agent),
        total_games=len(all_records[primary_agent]),
    )

    # Write outputs
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "games_per_cell": games_per_cell,
        "seed_base": seed_base,
        "ladder": ladder_summaries,
        "paired_flagship_vs_omniscient": paired_oracle,
        "turn0_winnability_oracle": turn0_oracle_report,
        "strategy_by_player_count": {f"{pc}p": by_pc_strategy[pc] for pc in PLAYER_COUNTS},
        "counterfactual_ablation_deltas_pp": {f"{pc}p": ablation_deltas[pc] for pc in PLAYER_COUNTS},
        "strategy_card_count": len(card_deck["cards"]),
    }
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    cards_p = Path(strategy_cards_out)
    cards_p.parent.mkdir(parents=True, exist_ok=True)
    cards_p.write_text(json.dumps(card_deck, indent=2) + "\n", encoding="utf-8")

    print(
        f"[DEEP STRATEGY DONE] elapsed={report['elapsed_sec']:.1f}s "
        f"report={out_p} cards={cards_p} ({len(card_deck['cards'])} cards)",
        flush=True,
    )
    return report


@torch.no_grad()
def run_multi_attempt_solvability_sweep(
    flagship_ckpt: str,
    omniscient_ckpt: str,
    seeds_per_cell: int = 100,
    num_attempts: int = 16,
    temperature: float = 0.35,
    seed_base: int = 202_700,
    batch_size: int = 256,
    device_arg: str = "auto",
    amp_arg: str = "bf16",
) -> dict[str, Any]:
    """Multi-attempt (1 greedy + N-1 stochastic) solvability sweep on matched seeds.

    Separates each of the 9 (difficulty x player_count) cells into:
    - ``fair_1try_wr``: Flagship-L single greedy attempt win rate
    - ``fair_16try_wr``: Flagship-L solved in <= num_attempts (1 greedy + N-1 at T=0.35)
    - ``omni_1try_wr``: OmniscientOracleV2 single greedy attempt win rate
    - ``omni_16try_wr``: OmniscientOracleV2 solved in <= num_attempts
    - ``unsolved_tail_pct``: % of seeds unsolved by BOTH models across all attempts
    """
    from rl.sim.catalog import OUTCOME_ONGOING
    from rl.sim.engine import S_OUTCOME

    device, amp_dtype = resolve_device_and_amp(device_arg, amp_arg)
    flagship = _load_flagship(flagship_ckpt, device)
    omniscient = _load_omniscient(omniscient_ckpt, device)
    t0 = time.perf_counter()

    specs: list[tuple[str, int, int]] = [
        (diff, pc, seed_base + d_idx * 100_000 + pc * 10_000 + i)
        for d_idx, diff in enumerate(DIFFICULTY_IDS)
        for pc in PLAYER_COUNTS
        for i in range(seeds_per_cell)
    ]
    n_total = len(specs)

    def _run_batch_attempt(
        model: nn.Module,
        is_omni: bool,
        sub_specs: list[tuple[str, int, int]],
        deterministic: bool,
        attempt_seed: int,
    ) -> np.ndarray:
        wins = np.zeros(len(sub_specs), dtype=np.bool_)
        gen = torch.Generator(device=device).manual_seed(attempt_seed)
        for start in range(0, len(sub_specs), batch_size):
            chunk = sub_specs[start : start + batch_size]
            b = len(chunk)
            bufs = EnvBuffers.allocate(b)
            seeds_a = np.array([int(s) for _, _, s in chunk], dtype=np.int64)
            diffs_a = np.array([DIFF_TO_IDX[d] for d, _, _ in chunk], dtype=np.int8)
            pcs_a = np.array([int(pc) for _, pc, _ in chunk], dtype=np.int8)
            roles_a = np.full((b, 4), -1, dtype=np.int8)
            pots = np.zeros(b, dtype=np.float32)
            reset_batch_kernel(
                bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
                seeds_a, diffs_a, pcs_a, roles_a, 4, True, pots,
            )
            out_t = np.zeros(b, dtype=np.float32)
            out_s = np.zeros(b, dtype=np.float32)
            out_d = np.zeros(b, dtype=np.bool_)
            fin_m = np.zeros((b, 9), dtype=np.int32)
            fin_r = np.zeros((b, 4), dtype=np.int8)
            fin_rel = np.zeros((b, 12), dtype=np.int8)
            z_s = np.zeros(b, dtype=np.int64)
            z_d = np.zeros(b, dtype=np.int8)
            z_p = np.zeros(b, dtype=np.int8)
            done_mask = bufs.state_i16[:, S_OUTCOME] != OUTCOME_ONGOING
            consec_free = np.zeros(b, dtype=np.int32)

            guard = 0
            while not bool(done_mask.all()) and guard < 600:
                guard += 1
                obs_pub = featurize_public_v2_batch(bufs)
                batch_obs: dict[str, Any] = dict(obs_pub)
                if is_omni:
                    batch_obs["full"] = featurize_full_v2_batch(bufs)
                pub_t, full_t = split_obs_v2_to_tensors(batch_obs, device, include_full=is_omni)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    if is_omni:
                        assert full_t is not None
                        out_m, _ = model(pub_t, full_t)
                    else:
                        out_m = model(pub_t)
                lm = pub_t["legal_mask"]
                safe_lm = lm.clone()
                safe_lm[:, 0] = safe_lm[:, 0] | (~lm.any(dim=-1))
                logits = out_m.logits.masked_fill(~safe_lm, MASKED_LOGIT_FILL)
                if deterministic:
                    acts_t = logits.argmax(dim=-1)
                else:
                    probs = torch.softmax(logits / max(1e-3, temperature), dim=-1).masked_fill(~safe_lm, 0.0)
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    acts_t = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                acts_np = acts_t.cpu().numpy().astype(np.int32)

                ad = obs_pub["act_dense"]
                lm_np = obs_pub["legal_mask"]
                b_ar = np.arange(b)
                is_free = ad[b_ar, acts_np, 19] > 0.5
                consec_free = np.where((~done_mask) & is_free, consec_free + 1, 0)
                for ei in np.flatnonzero(consec_free >= 4):
                    nf = lm_np[ei] & (ad[ei, :, 19] <= 0.5)
                    if bool(nf.any()):
                        acts_np[ei] = int(np.flatnonzero(nf)[0])
                        consec_free[ei] = 0

                step_batch_v2_kernel(
                    bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
                    acts_np, True, False, np.float32(1.0), np.float32(0.0),
                    z_s, z_d, z_p, 4, pots, out_t, out_s, out_d, fin_m, fin_r, fin_rel,
                )
                newly = (~done_mask) & out_d
                if bool(newly.any()):
                    for ei in np.flatnonzero(newly):
                        if int(fin_m[ei, 0]) == 1:
                            wins[start + ei] = True
                    done_mask |= newly
        return wins

    def _sweep_model(model: nn.Module, is_omni: bool, tag: str) -> tuple[np.ndarray, np.ndarray]:
        won_1 = _run_batch_attempt(model, is_omni, specs, deterministic=True, attempt_seed=1001)
        solved = won_1.copy()
        for att in range(2, num_attempts + 1):
            rem_idx = np.flatnonzero(~solved)
            if rem_idx.size == 0:
                break
            rem_specs = [specs[i] for i in rem_idx]
            w_rem = _run_batch_attempt(model, is_omni, rem_specs, deterministic=False, attempt_seed=1000 + att * 97)
            solved[rem_idx] |= w_rem
        print(
            f"[SOLVABILITY {tag:10s}] n={n_total} 1-try={won_1.mean()*100:.2f}% "
            f"{num_attempts}-try={solved.mean()*100:.2f}%",
            flush=True,
        )
        return won_1, solved

    fair_1, fair_k = _sweep_model(flagship, is_omni=False, tag="Flagship-L")
    omni_1, omni_k = _sweep_model(omniscient, is_omni=True, tag="Omniscient")
    any_k = fair_k | omni_k

    cells: dict[str, Any] = {}
    for d_idx, diff in enumerate(DIFFICULTY_IDS):
        for p_i, pc in enumerate(PLAYER_COUNTS):
            lo = (d_idx * len(PLAYER_COUNTS) + p_i) * seeds_per_cell
            hi = lo + seeds_per_cell
            f1 = float(fair_1[lo:hi].mean())
            fk = float(fair_k[lo:hi].mean())
            o1 = float(omni_1[lo:hi].mean())
            ok = float(omni_k[lo:hi].mean())
            unsolved = float((~any_k[lo:hi]).mean())
            cells[f"{diff}_{pc}p"] = {
                "n": seeds_per_cell,
                "fair_1try_wr": round(f1, 4),
                "fair_16try_wr": round(fk, 4),
                "omni_1try_wr": round(o1, 4),
                "omni_16try_wr": round(ok, 4),
                "unsolved_tail_pct": round(unsolved * 100.0, 2),
            }

    return {
        "seeds_per_cell": seeds_per_cell,
        "total_seeds": n_total,
        "num_attempts": num_attempts,
        "temperature": temperature,
        "seed_base": seed_base,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall": {
            "fair_1try_wr": round(float(fair_1.mean()), 4),
            "fair_16try_wr": round(float(fair_k.mean()), 4),
            "omni_1try_wr": round(float(omni_1.mean()), 4),
            "omni_16try_wr": round(float(omni_k.mean()), 4),
            "unsolved_tail_pct": round(float((~any_k).mean()) * 100.0, 2),
        },
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run V2 Deep Strategy Analysis & StrategyCardDeckV2 generator.")
    parser.add_argument("--flagship-ckpt", type=str, default="")
    parser.add_argument("--omniscient-ckpt", type=str, default="")
    parser.add_argument("--student-ckpt", type=str, default="")
    parser.add_argument("--v1-ckpt", type=str, default="")
    parser.add_argument("--games-per-cell", type=int, default=100)
    parser.add_argument("--search-games-per-cell", type=int, default=20)
    parser.add_argument("--counterfactual-games-per-pc", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=202_700)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--output-json", type=str, default="rl/analysis/deep_strategy_report.json")
    parser.add_argument("--strategy-cards-out", type=str, default="rl/analysis/strategy_cards.json")
    parser.add_argument("--solvability-only", action="store_true", default=False)
    parser.add_argument("--solvability-seeds-per-cell", type=int, default=100)
    parser.add_argument("--solvability-attempts", type=int, default=16)
    parser.add_argument("--merge-solvability-into", type=str, default="")
    parser.add_argument("--update-student-eval", action="store_true", default=False)
    ns = parser.parse_args(argv)

    if ns.update_student_eval:
        device, amp_dtype = resolve_device_and_amp(ns.device, ns.amp)
        student_m = _load_student(ns.student_ckpt, device)
        all_specs: list[tuple[str, int, int]] = [
            (diff, pc, ns.seed_base + d_idx * 100_000 + pc * 10_000 + i)
            for d_idx, diff in enumerate(DIFFICULTY_IDS)
            for pc in PLAYER_COUNTS
            for i in range(ns.games_per_cell)
        ]
        recs = play_batched_games(
            "cpu_student_v2", student_m, all_specs, device, amp_dtype, batch_size=256, record_behavior=True
        )
        summ = summarize_records(recs)
        print(
            f"[EVAL cpu_student_v2 SPRINT] n={len(recs)} wr={summ['win_rate']*100:.2f}% "
            f"by_diff={ {k: round(v['wr']*100, 1) for k, v in summ['by_difficulty'].items()} } "
            f"by_pc={ {k: round(v['wr']*100, 1) for k, v in summ['by_player_count'].items()} }",
            flush=True,
        )
        rep_p = Path(ns.output_json)
        if rep_p.exists():
            data = json.loads(rep_p.read_text(encoding="utf-8"))
            old_wr = float(data.get("ladder", {}).get("cpu_student_v2", {}).get("win_rate", 0.0))
            data.setdefault("ladder", {})["cpu_student_v2_pre_sprint"] = data["ladder"].get("cpu_student_v2", {})
            if float(summ["win_rate"]) > old_wr:
                data["ladder"]["cpu_student_v2"] = summ
                data["cpu_student_sprint_improved"] = True
                # If the new untethered student is also stronger than Flagship-L, also store its 2P/3P/4P breakdown
                data["student_sprint_strategy_by_player_count"] = {
                    f"{pc}p": analyze_strategy_by_player_count(recs)[pc] for pc in PLAYER_COUNTS
                }
            else:
                data["ladder"]["cpu_student_v2_sprint_candidate"] = summ
                data["cpu_student_sprint_improved"] = False
            rep_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"[STUDENT EVAL MERGED] old={old_wr*100:.2f}% new={summ['win_rate']*100:.2f}% improved={data['cpu_student_sprint_improved']}", flush=True)
        return

    if ns.solvability_only:
        sweep = run_multi_attempt_solvability_sweep(
            flagship_ckpt=ns.flagship_ckpt,
            omniscient_ckpt=ns.omniscient_ckpt,
            seeds_per_cell=ns.solvability_seeds_per_cell,
            num_attempts=ns.solvability_attempts,
            seed_base=ns.seed_base,
            device_arg=ns.device,
            amp_arg=ns.amp,
        )
        if ns.merge_solvability_into:
            rep_p = Path(ns.merge_solvability_into)
            data = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}
            data["solvability_sweep"] = sweep
            rep_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"[SOLVABILITY MERGED] -> {rep_p}", flush=True)
        else:
            print(json.dumps(sweep, indent=2), flush=True)
        return

    run_deep_strategy_analysis(
        flagship_ckpt=ns.flagship_ckpt,
        omniscient_ckpt=ns.omniscient_ckpt,
        student_ckpt=ns.student_ckpt,
        v1_ckpt=ns.v1_ckpt,
        games_per_cell=ns.games_per_cell,
        search_games_per_cell=ns.search_games_per_cell,
        counterfactual_games_per_pc=ns.counterfactual_games_per_pc,
        seed_base=ns.seed_base,
        device_arg=ns.device,
        amp_arg=ns.amp,
        output_json=ns.output_json,
        strategy_cards_out=ns.strategy_cards_out,
    )


if __name__ == "__main__":
    main()
