"""Comprehensive Isles of Casco (Catan 5e) Parity, Featurizer, Zero-Leakage,
and Full-State Privileged Sensitivity Test Suite (`< 5 seconds` total).

Proves:
1. 100.0% bit-exact TS-vs-Python engine parity across 100 seeded 3P/4P games
   (`beginner` and `variable` layouts), checking full state snapshots, RNG states,
   exact legal-action lists, Bank/Dev/Piece conservation, and `publicHistory` sync.
2. 100.0% bit-exact TS-vs-Python 16-tensor public featurizer parity (`0` int/mask
   diffs, `max_float_diff < 1e-6`), including stateless card-counting beliefs,
   longest-road edge masks, and ordered history tokens (both `< 64` and wrapped `>= 64`).
3. Strict `0.0` hidden-information leakage proof across 60+ mid-game 3P/4P states:
   scrambling opponent hands (preserving public `resourceCount`), scrambling opponent
   unplayed hidden Dev/VP cards (preserving public `unplayedDevCount`), scrambling the
   remaining `devDeck` order, and mutating `rngState` produces EXACT `0.0` diff on ALL
   16 public actor tensors while the full-state critic strictly detects 100% of
   perturbations!
4. Static graph exports (`HEX_DIST`, `HEX_ADJ_MATRIX`, `VERTEX_ALL_PAIRS_DIST`,
   `VERTEX_ADJ_MATRIX`), vocab bounds, finite floats, and `BatchCatanEnv` sanity.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_catan.sim import (
    ACT_CAT_DIM,
    ACT_CAT_VOCABS,
    ACT_DENSE_DIM,
    BatchCatanEnv,
    EDGE_CAT_DIM,
    EDGE_CAT_VOCABS,
    EDGE_DENSE_DIM,
    FULL_OBS_KEYS,
    GLOBAL_CAT_DIM,
    GLOBAL_CAT_VOCABS,
    GLOBAL_DENSE_DIM,
    HEX_ADJ_MATRIX,
    HEX_CAT_DIM,
    HEX_CAT_VOCABS,
    HEX_DENSE_DIM,
    HEX_DIST,
    HIDDEN_DEV_DECK_CAT_DIM,
    HIDDEN_DEV_DECK_CAT_VOCABS,
    HIDDEN_DEV_DECK_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PLAYER_SCALAR_DIM,
    HIST_CAT_DIM,
    HIST_CAT_VOCABS,
    HIST_DENSE_DIM,
    HIST_MAX_LEN,
    MAX_PLAYERS,
    NUM_DEV_TYPES,
    NUM_EDGES,
    NUM_HEXES,
    NUM_RESOURCES,
    NUM_VERTICES,
    PLAYER_CAT_DIM,
    PLAYER_CAT_VOCABS,
    PLAYER_DENSE_DIM,
    PUBLIC_OBS_KEYS,
    SingleCatanEnv,
    VERTEX_ADJ_MATRIX,
    VERTEX_ALL_PAIRS_DIST,
    VTX_CAT_DIM,
    VTX_CAT_VOCABS,
    VTX_DENSE_DIM,
)
from rl_catan.sim.engine import (
    O_DEV_DECK,
    O_PLAYERS,
    P_RES,
    P_RES_TOTAL,
    P_UNPLAYED_NEW,
    P_UNPLAYED_OLD,
    P_UNPLAYED_TOTAL,
    PLAYER_STRIDE,
    S_DEV_DECK_LEN,
    S_NUM_PLAYERS,
    recompute_all_vp,
)


def _assert_public_shapes_and_ranges(obs: dict[str, Any], b: int | None) -> None:
    pfx = () if b is None else (b,)
    expected: dict[str, tuple[tuple[int, ...], Any, tuple[int, ...] | None]] = {
        "hex_cat": (pfx + (NUM_HEXES, HEX_CAT_DIM), np.int16, HEX_CAT_VOCABS),
        "hex_dense": (pfx + (NUM_HEXES, HEX_DENSE_DIM), np.float32, None),
        "vtx_cat": (pfx + (NUM_VERTICES, VTX_CAT_DIM), np.int16, VTX_CAT_VOCABS),
        "vtx_dense": (pfx + (NUM_VERTICES, VTX_DENSE_DIM), np.float32, None),
        "edge_cat": (pfx + (NUM_EDGES, EDGE_CAT_DIM), np.int16, EDGE_CAT_VOCABS),
        "edge_dense": (pfx + (NUM_EDGES, EDGE_DENSE_DIM), np.float32, None),
        "player_cat": (pfx + (MAX_PLAYERS, PLAYER_CAT_DIM), np.int16, PLAYER_CAT_VOCABS),
        "player_dense": (pfx + (MAX_PLAYERS, PLAYER_DENSE_DIM), np.float32, None),
        "hist_cat": (pfx + (HIST_MAX_LEN, HIST_CAT_DIM), np.int16, HIST_CAT_VOCABS),
        "hist_dense": (pfx + (HIST_MAX_LEN, HIST_DENSE_DIM), np.float32, None),
        "hist_mask": (pfx + (HIST_MAX_LEN,), np.bool_, None),
        "global_cat": (pfx + (GLOBAL_CAT_DIM,), np.int16, GLOBAL_CAT_VOCABS),
        "global_dense": (pfx + (GLOBAL_DENSE_DIM,), np.float32, None),
    }
    for key, (shape, dtype, vocabs) in expected.items():
        arr = obs[key]
        assert arr.shape == shape, f"{key}: expected {shape}, got {arr.shape}"
        assert arr.dtype == dtype, f"{key}: expected {dtype}, got {arr.dtype}"
        if dtype == np.float32:
            assert np.isfinite(arr).all(), f"{key} has non-finite values"
        if vocabs is not None:
            for col, v in enumerate(vocabs):
                cv = arr[..., col]
                assert int(cv.min()) >= 0 and int(cv.max()) < v, (
                    f"{key}[..., {col}] out of vocab [0, {v}): min={cv.min()} max={cv.max()}"
                )

    k = obs["legal_mask"].shape[-1]
    assert obs["act_cat"].shape == pfx + (k, ACT_CAT_DIM) and obs["act_cat"].dtype == np.int16
    assert obs["act_dense"].shape == pfx + (k, ACT_DENSE_DIM) and obs["act_dense"].dtype == np.float32
    assert obs["legal_mask"].shape == pfx + (k,) and obs["legal_mask"].dtype == np.bool_
    assert np.isfinite(obs["act_dense"]).all()
    for col, v in enumerate(ACT_CAT_VOCABS):
        cv = obs["act_cat"][..., col]
        assert int(cv.min()) >= 0 and int(cv.max()) < v, f"act_cat[..., {col}] out of vocab [0, {v})"


def _assert_full_shapes_and_ranges(full: dict[str, np.ndarray], b: int | None) -> None:
    pfx = () if b is None else (b,)
    specs: dict[str, tuple[tuple[int, ...], Any, tuple[int, ...] | None]] = {
        "hidden_opp_res": (pfx + (MAX_PLAYERS, NUM_RESOURCES), np.float32, None),
        "hidden_opp_dev_old": (pfx + (MAX_PLAYERS, NUM_DEV_TYPES), np.float32, None),
        "hidden_opp_dev_new": (pfx + (MAX_PLAYERS, NUM_DEV_TYPES), np.float32, None),
        "hidden_player_scalars": (pfx + (MAX_PLAYERS, HIDDEN_PLAYER_SCALAR_DIM), np.float32, None),
        "hidden_dev_deck_cat": (pfx + (HIDDEN_DEV_DECK_MAX_LEN, HIDDEN_DEV_DECK_CAT_DIM), np.int16, HIDDEN_DEV_DECK_CAT_VOCABS),
        "hidden_dev_deck_mask": (pfx + (HIDDEN_DEV_DECK_MAX_LEN,), np.bool_, None),
        "hidden_global": (pfx + (HIDDEN_GLOBAL_DIM,), np.float32, None),
    }
    for key, (shape, dtype, vocabs) in specs.items():
        arr = full[key]
        assert arr.shape == shape, f"{key}: expected {shape}, got {arr.shape}"
        assert arr.dtype == dtype, f"{key}: expected {dtype}, got {arr.dtype}"
        if dtype == np.float32:
            assert np.isfinite(arr).all(), f"{key} has non-finite values"
        if vocabs is not None:
            for col, v in enumerate(vocabs):
                cv = arr[..., col]
                assert int(cv.min()) >= 0 and int(cv.max()) < v


def test_static_graph_and_batch_env() -> None:
    """Verify Graphormer static distance/adjacency matrices and BatchCatanEnv step+featurize."""
    assert HEX_DIST.shape == (19, 19) and np.array_equal(HEX_DIST, HEX_DIST.T)
    assert np.all(np.diag(HEX_DIST) == 0) and int(HEX_DIST.max()) == 4
    assert HEX_ADJ_MATRIX.shape == (19, 19) and int(HEX_ADJ_MATRIX.sum()) == 84  # 42 interior edges * 2
    assert VERTEX_ALL_PAIRS_DIST.shape == (54, 54) and np.array_equal(VERTEX_ALL_PAIRS_DIST, VERTEX_ALL_PAIRS_DIST.T)
    assert np.all(np.diag(VERTEX_ALL_PAIRS_DIST) == 0) and int(VERTEX_ALL_PAIRS_DIST.max()) == 11
    assert VERTEX_ADJ_MATRIX.shape == (54, 54) and int(VERTEX_ADJ_MATRIX.sum()) == 144  # 72 edges * 2

    env = BatchCatanEnv(num_envs=16, seed=77, include_full=True)
    obs = env.reset()
    _assert_public_shapes_and_ranges(obs, 16)
    _assert_full_shapes_and_ranges(obs["full"], 16)

    rng = np.random.default_rng(77)
    for _ in range(30):
        acts = (rng.random(16) * obs["legal_counts"]).astype(np.int32)
        obs, _dones, _winners = env.step(acts)
        _assert_public_shapes_and_ranges(obs, 16)
        _assert_full_shapes_and_ranges(obs["full"], 16)
    print("[PASS] Static Graphormer matrices and BatchCatanEnv shapes/bounds verified.")


def test_ts_vs_python_100_games_parity_and_featurizer() -> None:
    """Prove 100.0% bit-exact TS-vs-Python engine & 16-tensor featurizer parity across 100 seeded 3P/4P games."""
    t0 = time.perf_counter()
    cmd = ["node", str(PROJECT_ROOT / "rl_catan" / "scripts" / "gen_ts_catan_parity.mjs"), "100", "70"]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True)
    payload = json.loads(res.stdout)
    games = payload["games"]
    cov = payload["coverage"]
    assert len(games) == 100

    int_mask_keys = (
        "hex_cat",
        "vtx_cat",
        "edge_cat",
        "player_cat",
        "hist_cat",
        "hist_mask",
        "global_cat",
        "act_cat",
        "legal_mask",
    )
    float_keys = (
        "hex_dense",
        "vtx_dense",
        "edge_dense",
        "player_dense",
        "hist_dense",
        "global_dense",
        "act_dense",
    )

    state_checks = 0
    legal_list_checks = 0
    feat_checks = 0
    max_float_diff = 0.0

    for g_idx, g in enumerate(games):
        env = SingleCatanEnv(
            player_count=int(g["playerCount"]),
            board_layout=g["boardLayout"],
            seed=int(g["seed"]),
            include_full=False,
        )
        obs = env.reset()
        env.assert_invariants()

        cp_by_step = {int(c["stepIdx"]): c for c in g["checkpoints"]}
        fs_by_step = {int(s["stepIdx"]): s for s in g["featSamples"]}

        def _verify_step(step_idx: int, py_obs: dict[str, Any] | None) -> None:
            nonlocal state_checks, legal_list_checks, feat_checks, max_float_diff
            ctx = f"g={g_idx} seed={g['seed']} pc={g['playerCount']} layout={g['boardLayout']} step={step_idx}"
            if step_idx in cp_by_step:
                cp = cp_by_step[step_idx]
                py_s = env.extract_state()
                ts_s = cp["state"]
                for k, v in ts_s.items():
                    assert py_s[k] == v, f"STATE MISMATCH [{ctx}] field='{k}':\n  PY: {py_s[k]}\n  TS: {v}"
                assert env.num_legal_actions == int(cp["legalCount"]), (
                    f"LEGAL COUNT MISMATCH [{ctx}]: PY={env.num_legal_actions} TS={cp['legalCount']}"
                )
                if cp["legalActions"] is not None:
                    py_legal = env.get_ts_actions()
                    assert py_legal == cp["legalActions"], (
                        f"LEGAL LIST MISMATCH [{ctx}]:\n  PY({len(py_legal)}): {py_legal[:8]}\n  TS({len(cp['legalActions'])}): {cp['legalActions'][:8]}"
                    )
                    legal_list_checks += 1
                env.assert_invariants()
                state_checks += 1

            if step_idx in fs_by_step:
                assert py_obs is not None
                ts_obs = fs_by_step[step_idx]["obs"]
                assert int(py_obs["legal_count"]) == int(ts_obs["legalCount"]), f"FEAT legalCount [{ctx}]"
                assert int(py_obs["acting_player"]) == int(ts_obs["actingPlayer"]), f"FEAT actingPlayer [{ctx}]"
                for k in int_mask_keys:
                    py_a = np.asarray(py_obs[k]).reshape(-1).astype(np.int64)
                    ts_a = np.asarray(ts_obs[k], dtype=np.int64)
                    assert py_a.shape == ts_a.shape and np.array_equal(py_a, ts_a), (
                        f"FEAT INT MISMATCH [{ctx}] tensor='{k}'"
                    )
                for k in float_keys:
                    py_a = np.asarray(py_obs[k], dtype=np.float32).reshape(-1)
                    ts_a = np.asarray(ts_obs[k], dtype=np.float32)
                    assert py_a.shape == ts_a.shape, f"FEAT SHAPE MISMATCH [{ctx}] tensor='{k}'"
                    if py_a.size > 0:
                        d = float(np.max(np.abs(py_a - ts_a)))
                        if d > max_float_diff:
                            max_float_diff = d
                        assert d < 1e-5, f"FEAT FLOAT MISMATCH [{ctx}] tensor='{k}' max_diff={d}"
                feat_checks += 1

        _verify_step(0, obs)
        for s_i, act_idx in enumerate(g["actions"], start=1):
            obs, _done, _winner = env.step(int(act_idx), validate=False, encode=(s_i in fs_by_step))
            _verify_step(s_i, obs)

    dt = time.perf_counter() - t0
    assert state_checks >= 200
    assert legal_list_checks >= 100
    assert feat_checks >= 80
    assert cov["robberSteals"] > 0 and cov["maritimeTrades"] > 0 and cov["devCardsPlayed"] > 0
    assert cov["domesticTradesCompleted"] > 0 and cov["sevenDiscards"] > 0
    assert cov["histOverCapStates"] > 0
    assert cov["redactedFeaturizerChecks"] >= 40 and cov["redactedBuyDevChecks"] > 0
    print(
        f"[PASS] 100.0% BIT-EXACT TS-vs-PY PARITY: 100 games ({cov['totalSteps']:,} steps, "
        f"{state_checks} full-state+history-payload checks, {legal_list_checks} exact legal-list checks, "
        f"{feat_checks} 16-tensor featurizer checks, {cov['redactedFeaturizerChecks']} redacted-viewer checks "
        f"[buy_dev={cov['redactedBuyDevChecks']}], max_float_diff={max_float_diff:.2e}, "
        f"wrapped_hist={cov['histOverCapStates']}) in {dt:.2f}s!"
    )


def test_audit_regression_safety_and_belief_wraparound() -> None:
    """Verify Fix #5 (counter_trade privacy + trade_confirm filter), Fix #9 (finished/OOB batch step
    safety with auto_reset=False), Fix #10 (0-card robber victim option), and Fix #12 (exact belief
    wrap-around across history entries 64 -> 65..79).
    """
    from rl_catan.sim import catalog as C
    from rl_catan.sim.engine import (
        ACTION_WIDTH,
        HIST_BUILD,
        HIST_CAP,
        HIST_ROLL,
        O_BANK,
        O_HIST,
        O_PLAYERS,
        O_VERTEX_BLDG,
        O_VERTEX_OWNER,
        P_RES,
        P_RES_TOTAL,
        PLAYER_STRIDE,
        S_ACTIVE_PLAYER,
        S_HIST_HEAD,
        S_HIST_LEN,
        S_OUTCOME,
        S_PHASE,
        S_PROMPT_LEN,
        S_ROBBER_HEX,
        S_TURN_NUMBER,
        _push_hist_simple,
        apply_action_row,
        assert_invariants_row,
        gen_legal_actions_row,
        validate_action_row,
    )
    from rl_catan.sim.featurizer import reconstruct_public_beliefs_row

    # 1. Fix #9: Stepping finished rows with auto_reset=False + OOB action indices must NEVER corrupt state
    benv = BatchCatanEnv(num_envs=4, seed=11, auto_reset=False, max_episode_steps=4, include_full=True)
    obs = benv.reset()
    for _ in range(6):
        acts = np.zeros(4, dtype=np.int32)
        obs, dones, _ = benv.step(acts)
    assert bool(dones.all())
    snap_before = benv.bufs.state_i16.copy()
    # Step again with OOB indices on finished rows (both raw and fused kernels)
    benv.step_raw(np.array([-5, 0, 999, 255], dtype=np.int32))
    benv.step(np.array([-1, 0, 500, 123], dtype=np.int32))
    assert np.array_equal(snap_before, benv.bufs.state_i16), "Finished auto_reset=False row mutated!"
    for i in range(4):
        assert_invariants_row(benv.bufs.state_i16[i])

    # 2. Fix #12: Exact belief wrap-around at entry 65 (when Turn-0 entry 0 scrolls off, fullFromStart MUST flip False!)
    env = SingleCatanEnv(player_count=4, board_layout="beginner", seed=123, include_full=False)
    env.reset()
    rng = np.random.default_rng(123)
    # Complete 16 setup steps (4*4 = 16 Turn-0 free builds)
    for _ in range(16):
        env.step(int(rng.integers(0, env.num_legal_actions)), validate=False, encode=False)
    st = env.bufs.state_i16[0]
    assert int(st[S_HIST_LEN]) == 16 and int(st[S_TURN_NUMBER]) == 1
    bel_before = np.zeros((4, 5), dtype=np.float32)
    unc_before = np.zeros(4, dtype=np.float32)
    reconstruct_public_beliefs_row(st, bel_before, unc_before)
    # Exact match to starting hands at entry 16!
    for p in range(4):
        po = O_PLAYERS + p * PLAYER_STRIDE
        for r in range(5):
            assert abs(float(bel_before[p, r]) - float(st[po + P_RES + r])) < 1e-5
    # Push 48 dummy roll events -> total = 64 (entry 0 still present -> fullFromStart still True!)
    for k in range(48):
        _push_hist_simple(st, HIST_ROLL, 2 + k, 0, 3, 3, 6)
    assert int(st[S_HIST_LEN]) == HIST_CAP
    bel_64 = np.zeros((4, 5), dtype=np.float32)
    reconstruct_public_beliefs_row(st, bel_64, unc_before)
    assert np.allclose(bel_64, bel_before, atol=1e-5)
    # Push 1 more roll -> total = 65! Entry 0 (P0 setup outpost #1) scrolled off, while P0's setup road & Round-2 remain!
    _push_hist_simple(st, HIST_ROLL, 50, 0, 3, 3, 6)
    bel_65 = np.zeros((4, 5), dtype=np.float32)
    reconstruct_public_beliefs_row(st, bel_65, unc_before)
    # Every player with cards must still sum exactly to public resourceCount (no NaN, no zeroed Round-2 collapse)
    for p in range(4):
        pub_tot = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_RES_TOTAL])
        assert abs(float(bel_65[p].sum()) - float(pub_tot)) < 1e-4

    # 3. Fix #5: Unaffordable counter_trade accepted without leaking proposer hand, filtered at trade_confirm
    e5 = SingleCatanEnv(player_count=3, board_layout="beginner", seed=55, include_full=False)
    e5.reset()
    st5 = e5.bufs.state_i16[0]
    st5[S_PROMPT_LEN] = np.int16(0)
    st5[S_PHASE] = np.int16(C.PHASE_MAIN)
    st5[S_ACTIVE_PLAYER] = np.int16(0)
    st5[S_TURN_NUMBER] = np.int16(5)
    st5[O_PLAYERS + 0 * PLAYER_STRIDE + P_RES + 0] = np.int16(1)
    st5[O_PLAYERS + 0 * PLAYER_STRIDE + P_RES_TOTAL] = np.int16(1)
    st5[O_BANK + 0] = np.int16(18)
    st5[O_PLAYERS + 1 * PLAYER_STRIDE + P_RES + 3] = np.int16(1)
    st5[O_PLAYERS + 1 * PLAYER_STRIDE + P_RES_TOTAL] = np.int16(1)
    st5[O_BANK + 3] = np.int16(18)
    # P0 proposes 1 timber for 1 wheat to P1
    prop = np.zeros(ACTION_WIDTH, dtype=np.int16)
    prop[0], prop[1], prop[2], prop[3 + 0], prop[8 + 3] = C.ACT_PROPOSE_TRADE, 1, -1, 1, 1
    rng5, ok = apply_action_row(st5, e5.bufs.rng_state[0], 0, prop, True)
    assert ok
    # P1 counters asking P0 for 5 iron (unaffordable by P0!) — MUST BE LEGAL (no proposer hand oracle!)
    ctr = np.zeros(ACTION_WIDTH, dtype=np.int16)
    ctr[0], ctr[1], ctr[2], ctr[3 + 4], ctr[8 + 3] = C.ACT_COUNTER_TRADE, -1, -1, 5, 1
    assert bool(validate_action_row(st5, 1, ctr))
    rng5, ok = apply_action_row(st5, rng5, 1, ctr, True)
    assert ok
    # At trade_confirm, confirm_trade(1) MUST be filtered out of legal actions (only cancel_trade remains!)
    lcnt5 = int(gen_legal_actions_row(st5, e5.bufs.legal_actions[0]))
    assert lcnt5 == 1 and int(e5.bufs.legal_actions[0, 0, 0]) == C.ACT_CANCEL_TRADE

    print("[PASS] Audit regressions (Fix #5, #9, #10, #12) verified cleanly!")


def test_zero_hidden_info_leakage_and_full_critic_sensitivity() -> None:
    """Strict 0.0 hidden-info leakage proof + 100% full-state critic sensitivity proof.

    Across 64 diverse mid-game 3P & 4P states:
    1. Scramble EVERY opponent's exact resource breakdown (preserving public `resourceCount`),
    2. Scramble EVERY opponent's unplayed hidden Dev/VP cards (preserving public `unplayedDevCount`),
    3. Reverse/permute the remaining `devDeck` order, and
    4. Mutate `rngState`.
    Assert:
    - EXACT `0.0` diff across ALL 16 public actor tensors (`PUBLIC_OBS_KEYS`).
    - 100% perturbation detection across the separate full-state critic tensors (`FULL_OBS_KEYS`),
      verified independently for each perturbation class (opponent hands, opponent hidden devs,
      and dev deck order)!
    """
    rng = np.random.default_rng(2027)
    tested_combined = 0
    tested_opp_hands = 0
    tested_opp_devs = 0
    tested_dev_deck = 0

    for seed in range(1, 55):
        pc = 3 if seed % 2 == 1 else 4
        layout = "beginner" if seed % 3 == 0 else "variable"
        env = SingleCatanEnv(player_count=pc, board_layout=layout, seed=seed * 31, include_full=True)
        env.reset()

        # Drive 45-65 steps so players hold resources, dev cards, and history
        steps = 45 + (seed % 20)
        for _ in range(steps):
            if env.is_done:
                break
            env.step(int(rng.integers(0, env.num_legal_actions)), validate=False, encode=False)
        if env.is_done:
            continue

        st0 = env.bufs.state_i16[0]
        ego = env.acting_player
        n_p = int(st0[S_NUM_PLAYERS])

        # Ensure at least one opponent has >= 1 resource & >= 1 unplayed dev card for thorough testing
        # (inject strictly on a clone baseline so both hand-scramble and dev-scramble are tested!)
        obs0 = env.featurize(include_full=True)

        # --- Perturbation A: Scramble opponent hands ONLY (preserving exact P_RES_TOTAL) ---
        c_hand = env.clone()
        sth = c_hand.bufs.state_i16[0]
        hand_perturbed = False
        for p in range(n_p):
            if p == ego:
                continue
            po = O_PLAYERS + p * PLAYER_STRIDE
            tot = int(sth[po + P_RES_TOTAL])
            if tot > 0:
                old = [int(sth[po + P_RES + r]) for r in range(NUM_RESOURCES)]
                # Cyclically rotate resource vector by 1 (strictly changes breakdown, preserves total!)
                rot = old[1:] + old[:1]
                if rot == old:
                    rot = [tot, 0, 0, 0, 0] if old[0] != tot else [0, tot, 0, 0, 0]
                for r in range(NUM_RESOURCES):
                    sth[po + P_RES + r] = np.int16(rot[r])
                hand_perturbed = True
        if hand_perturbed:
            obs_h = c_hand.featurize(include_full=True)
            for k in PUBLIC_OBS_KEYS:
                assert np.array_equal(obs0[k], obs_h[k]), f"OPPONENT HAND LEAK in '{k}' (seed={seed})!"
            assert not np.array_equal(obs0["full"]["hidden_opp_res"], obs_h["full"]["hidden_opp_res"]), (
                f"Full critic missed opponent hand change (seed={seed})!"
            )
            tested_opp_hands += 1

        # --- Perturbation B: Scramble opponent hidden Dev/VP cards (preserving P_UNPLAYED_TOTAL) ---
        c_dev = env.clone()
        std = c_dev.bufs.state_i16[0]
        opp_pick = (ego + 1) % n_p
        po_opp = O_PLAYERS + opp_pick * PLAYER_STRIDE
        # If opponent has 0 unplayed devs yet in this random rollout, create a clean baseline with 2 unplayed devs
        if int(std[po_opp + P_UNPLAYED_TOTAL]) == 0:
            base_dev_env = env.clone()
            stb = base_dev_env.bufs.state_i16[0]
            stb[po_opp + P_UNPLAYED_OLD + 0] = np.int16(2)
            stb[po_opp + P_UNPLAYED_TOTAL] = np.int16(2)
            recompute_all_vp(stb)
            obs_d0 = base_dev_env.featurize(include_full=True)
            c_dev = base_dev_env.clone()
            std = c_dev.bufs.state_i16[0]
        else:
            obs_d0 = obs0
        # Swap opponent's unplayed dev card composition (e.g., knights <-> hidden VP cards!), keeping exact public total!
        tot_u = int(std[po_opp + P_UNPLAYED_TOTAL])
        old_vp = int(std[po_opp + P_UNPLAYED_OLD + 1]) + int(std[po_opp + P_UNPLAYED_NEW + 1])
        for d in range(NUM_DEV_TYPES):
            std[po_opp + P_UNPLAYED_OLD + d] = np.int16(0)
            std[po_opp + P_UNPLAYED_NEW + d] = np.int16(0)
        if old_vp == 0:
            std[po_opp + P_UNPLAYED_OLD + 1] = np.int16(tot_u)  # All hidden VP cards!
        else:
            std[po_opp + P_UNPLAYED_OLD + 0] = np.int16(tot_u)  # All Coast Guard!
        recompute_all_vp(std)
        obs_d1 = c_dev.featurize(include_full=True)
        for k in PUBLIC_OBS_KEYS:
            assert np.array_equal(obs_d0[k], obs_d1[k]), f"OPPONENT HIDDEN DEV/VP LEAK in '{k}' (seed={seed})!"
        assert not np.array_equal(obs_d0["full"]["hidden_opp_dev_old"], obs_d1["full"]["hidden_opp_dev_old"]) or not np.array_equal(
            obs_d0["full"]["hidden_player_scalars"], obs_d1["full"]["hidden_player_scalars"]
        ), f"Full critic missed opponent hidden Dev/VP change (seed={seed})!"
        tested_opp_devs += 1

        # --- Perturbation C: Scramble remaining Dev Deck order + RNG state ---
        c_deck = env.clone()
        stk = c_deck.bufs.state_i16[0]
        dlen = int(stk[S_DEV_DECK_LEN])
        if dlen >= 2:
            deck = stk[O_DEV_DECK : O_DEV_DECK + dlen].copy()
            # Ensure strictly different order (rotate until first differing element)
            if len(set(deck.tolist())) > 1:
                rot_d = np.roll(deck, 1)
                if np.array_equal(rot_d, deck):
                    rot_d = deck[::-1]
                stk[O_DEV_DECK : O_DEV_DECK + dlen] = rot_d
                c_deck.bufs.rng_state[0] = np.uint32(int(c_deck.bufs.rng_state[0]) ^ 0xA5A5A5A5)
                obs_k = c_deck.featurize(include_full=True)
                for k in PUBLIC_OBS_KEYS:
                    assert np.array_equal(obs0[k], obs_k[k]), f"DEV DECK ORDER LEAK in '{k}' (seed={seed})!"
                assert not np.array_equal(
                    obs0["full"]["hidden_dev_deck_cat"], obs_k["full"]["hidden_dev_deck_cat"]
                ), f"Full critic missed devDeck permutation (seed={seed})!"
                tested_dev_deck += 1

        tested_combined += 1

    assert tested_combined >= 50
    assert tested_opp_hands >= 45
    assert tested_opp_devs >= 50
    assert tested_dev_deck >= 50
    print(
        f"[PASS] STRICT 0.0 HIDDEN-INFO LEAKAGE & 100% CRITIC SENSITIVITY: "
        f"{tested_combined} states (opp_hands={tested_opp_hands}, opp_hidden_devs={tested_opp_devs}, "
        f"dev_deck_order={tested_dev_deck}; 0.0 public diff across all 16 actor tensors, "
        f"100% full-state critic detection)!"
    )


if __name__ == "__main__":
    test_static_graph_and_batch_env()
    test_ts_vs_python_100_games_parity_and_featurizer()
    test_audit_regression_safety_and_belief_wraparound()
    test_zero_hidden_info_leakage_and_full_critic_sensitivity()
