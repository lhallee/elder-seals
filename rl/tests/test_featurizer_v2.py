"""Comprehensive V2 simulator, featurizer_v2, TS parity (incl. Bowdoin Folio &
Dread Rising draw indices), strict 0.0 hidden-info non-leakage, full-state
sensitivity, and N=1024 throughput test suite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.sim import (
    ACT_CAT_V2_DIM,
    ACT_CAT_V2_VOCABS,
    ACT_DENSE_V2_DIM,
    ADJ_MATRIX,
    ALL_PAIRS_DIST,
    BatchEnv,
    BatchEnvV2,
    FOLIO_CAT_DIM,
    FOLIO_MAX_LEN,
    GLOBAL_CAT_DIM,
    GLOBAL_CAT_VOCABS,
    GLOBAL_DENSE_DIM,
    HAND_CAT_DIM,
    HAND_DENSE_DIM,
    HAND_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PDECK_CAT_DIM,
    HIDDEN_PDECK_MAX_LEN,
    HIDDEN_RELIC_META_DIM,
    HIDDEN_SDECK_CAT_DIM,
    HIDDEN_SDECK_MAX_LEN,
    INV_CAT_DIM,
    INV_CAT_VOCABS,
    INV_DENSE_DIM,
    LOC_CAT_DIM,
    LOC_CAT_VOCABS,
    LOC_DENSE_DIM,
    LOC_TOWN,
    NUM_CARD_TYPES,
    OO_CAT_DIM,
    OO_CAT_VOCABS,
    OO_DENSE_DIM,
    PDISC_CAT_DIM,
    PDISC_MAX_LEN,
    RELIC_CAT_DIM,
    RELIC_CAT_VOCABS,
    RELIC_DENSE_DIM,
    SingleEnvV2,
    card_uid,
    featurize_full_v2_batch,
    featurize_public_v2_batch,
)
from rl.sim.catalog import PROMPT_BOWDOIN_FOLIO, RELIC_CARD_BASE, REL_BOWDOIN_FOLIO
from rl.sim.engine import (
    O_DREAD_DRAW_AT,
    O_FOLIO_KNOWN,
    O_OO_ID,
    O_OO_REV,
    O_PDECK,
    O_PROMPT,
    O_RESERVE,
    O_SDECK,
    O_WAVE_DEPTH,
    S_DREAD_DRAWS_LEN,
    S_FOLIO_KNOWN_LEN,
    S_PDECK_LEN,
    S_PLAYER_DRAWS,
    S_PROMPT_LEN,
    S_RESERVE_LEN,
    S_SDECK_LEN,
)


def test_static_graph_exports() -> None:
    assert ALL_PAIRS_DIST.shape == (24, 24)
    assert ADJ_MATRIX.shape == (24, 24)
    assert LOC_TOWN.shape == (24,)
    assert np.array_equal(ALL_PAIRS_DIST, ALL_PAIRS_DIST.T)
    assert np.all(np.diag(ALL_PAIRS_DIST) == 0)
    assert np.all((ALL_PAIRS_DIST >= 0) & (ALL_PAIRS_DIST <= 10))
    assert int(ALL_PAIRS_DIST.max()) == 10
    assert np.array_equal(ADJ_MATRIX, ADJ_MATRIX.T)
    assert int(ADJ_MATRIX.sum()) == 62  # 31 undirected edges
    assert np.array_equal(LOC_TOWN, np.repeat(np.arange(4, dtype=np.int32), 6))
    print("[PASS] Static graph constants (ALL_PAIRS_DIST, ADJ_MATRIX, LOC_TOWN) verified.")


def _assert_public_v2_shapes_and_ranges(obs: dict[str, Any], b: int | None) -> None:
    pfx = () if b is None else (b,)
    expected_fixed = {
        "loc_cat": (pfx + (24, LOC_CAT_DIM), np.int16, LOC_CAT_VOCABS),
        "loc_dense": (pfx + (24, LOC_DENSE_DIM), np.float32, None),
        "inv_cat": (pfx + (4, INV_CAT_DIM), np.int16, INV_CAT_VOCABS),
        "inv_dense": (pfx + (4, INV_DENSE_DIM), np.float32, None),
        "oo_cat": (pfx + (7, OO_CAT_DIM), np.int16, OO_CAT_VOCABS),
        "oo_dense": (pfx + (7, OO_DENSE_DIM), np.float32, None),
        "relic_cat": (pfx + (12, RELIC_CAT_DIM), np.int16, RELIC_CAT_VOCABS),
        "relic_dense": (pfx + (12, RELIC_DENSE_DIM), np.float32, None),
        "folio_cat": (pfx + (FOLIO_MAX_LEN, FOLIO_CAT_DIM), np.int16, (NUM_CARD_TYPES, 4)),
        "folio_mask": (pfx + (FOLIO_MAX_LEN,), np.bool_, None),
        "hand_cat": (pfx + (HAND_MAX_LEN, HAND_CAT_DIM), np.int16, (NUM_CARD_TYPES, 5)),
        "hand_dense": (pfx + (HAND_MAX_LEN, HAND_DENSE_DIM), np.float32, None),
        "hand_mask": (pfx + (HAND_MAX_LEN,), np.bool_, None),
        "pdisc_cat": (pfx + (PDISC_MAX_LEN, PDISC_CAT_DIM), np.int16, (NUM_CARD_TYPES, 60, 5)),
        "pdisc_mask": (pfx + (PDISC_MAX_LEN,), np.bool_, None),
        "global_cat": (pfx + (GLOBAL_CAT_DIM,), np.int16, GLOBAL_CAT_VOCABS),
        "global_dense": (pfx + (GLOBAL_DENSE_DIM,), np.float32, None),
    }
    for key, (shape, dtype, vocabs) in expected_fixed.items():
        arr = obs[key]
        assert arr.shape == shape, f"{key}: expected shape {shape}, got {arr.shape}"
        assert arr.dtype == dtype, f"{key}: expected dtype {dtype}, got {arr.dtype}"
        if dtype == np.float32:
            assert np.isfinite(arr).all(), f"{key} contains non-finite values"
        if vocabs is not None:
            for col, v in enumerate(vocabs):
                col_vals = arr[..., col]
                assert int(col_vals.min()) >= 0 and int(col_vals.max()) < v, (
                    f"{key}[..., {col}] out of vocab [0, {v}): min={col_vals.min()} max={col_vals.max()}"
                )

    k = obs["legal_mask"].shape[-1]
    assert obs["act_cat"].shape == pfx + (k, ACT_CAT_V2_DIM) and obs["act_cat"].dtype == np.int16
    assert obs["act_dense"].shape == pfx + (k, ACT_DENSE_V2_DIM) and obs["act_dense"].dtype == np.float32
    assert obs["legal_mask"].shape == pfx + (k,) and obs["legal_mask"].dtype == np.bool_
    assert np.isfinite(obs["act_dense"]).all()
    for col, v in enumerate(ACT_CAT_V2_VOCABS):
        col_vals = obs["act_cat"][..., col]
        assert int(col_vals.min()) >= 0 and int(col_vals.max()) < v, (
            f"act_cat[..., {col}] out of vocab [0, {v})"
        )


def _assert_full_v2_shapes_and_ranges(full: dict[str, np.ndarray], b: int | None) -> None:
    pfx = () if b is None else (b,)
    specs = {
        "hidden_pdeck_cat": (pfx + (HIDDEN_PDECK_MAX_LEN, HIDDEN_PDECK_CAT_DIM), np.int16, (NUM_CARD_TYPES, 56)),
        "hidden_pdeck_mask": (pfx + (HIDDEN_PDECK_MAX_LEN,), np.bool_, None),
        "hidden_sdeck_cat": (pfx + (HIDDEN_SDECK_MAX_LEN, HIDDEN_SDECK_CAT_DIM), np.int16, (25, 24)),
        "hidden_sdeck_mask": (pfx + (HIDDEN_SDECK_MAX_LEN,), np.bool_, None),
        "hidden_oo_id": (pfx + (7,), np.int16, None),
        "hidden_relic_meta": (pfx + (12, HIDDEN_RELIC_META_DIM), np.float32, None),
        "hidden_global": (pfx + (HIDDEN_GLOBAL_DIM,), np.float32, None),
    }
    for key, (shape, dtype, vocabs) in specs.items():
        arr = full[key]
        assert arr.shape == shape, f"{key}: expected {shape}, got {arr.shape}"
        assert arr.dtype == dtype, f"{key}: expected {dtype}, got {arr.dtype}"
        if dtype == np.float32:
            assert np.isfinite(arr).all(), f"{key} non-finite"
        if vocabs is not None:
            for col, v in enumerate(vocabs):
                cv = arr[..., col]
                assert int(cv.min()) >= 0 and int(cv.max()) < v
    assert int(full["hidden_oo_id"].min()) >= 0 and int(full["hidden_oo_id"].max()) < 12


def test_shapes_and_v1_backcompat() -> None:
    # V1 BatchEnv still works identically
    env1 = BatchEnv(num_envs=8, seed=11)
    obs1 = env1.reset()
    assert obs1["state_cat"].shape == (8, 18) and obs1["state_dense"].shape == (8, 344)

    # V2 BatchEnvV2
    env2 = BatchEnvV2(num_envs=16, seed=22, include_full=True, loss_reward=0.0)
    obs2 = env2.reset()
    _assert_public_v2_shapes_and_ranges(obs2, 16)
    _assert_full_v2_shapes_and_ranges(obs2["full"], 16)

    rng = np.random.default_rng(33)
    for _ in range(30):
        acts = (rng.random(16) * obs2["legal_counts"]).astype(np.int32)
        obs2, tr, sh, dn, info = env2.step(acts)
        _assert_public_v2_shapes_and_ranges(obs2, 16)
        _assert_full_v2_shapes_and_ranges(obs2["full"], 16)
        assert np.all((tr == 0.0) | (tr == 1.0)), f"Non-negative reward violated: {tr}"

    # Standalone batch functions match BatchEnvV2
    pub = featurize_public_v2_batch(env2.bufs)
    full = featurize_full_v2_batch(env2.bufs)
    _assert_public_v2_shapes_and_ranges(pub, 16)
    _assert_full_v2_shapes_and_ranges(full, 16)

    # SingleEnvV2: featurize_v2, featurize_v1, clone, labels
    se = SingleEnvV2(difficulty="standard", player_count=3, seed=99, include_full=True)
    so = se.reset()
    _assert_public_v2_shapes_and_ranges(so, None)
    _assert_full_v2_shapes_and_ranges(so["full"], None)
    v1_so = se.featurize_v1()
    assert v1_so["state_cat"].shape == (18,) and v1_so["state_dense"].shape == (344,)
    se_clone = se.clone()
    assert np.array_equal(se_clone.featurize_v2(False)["loc_dense"], so["loc_dense"])
    assert len(se.get_action_labels()) == se.num_legal_actions
    print("[PASS] V2 shapes, dtypes, vocab bounds, v1 backcompat, and SingleEnvV2 verified.")


def test_zero_hidden_leakage_and_full_sensitivity() -> None:
    """Prove:
    1. Scrambling unpeeked playerDeck (preserving knownTopDeck prefix!), scrambling
       summoningDeck within identical wave buckets (preserving wave memberships!),
       scrambling unrevealed oldOneTrack slots, scrambling relicReserve, and mutating
       RNG state produces EXACT 0.0 diff across ALL public V2 tensors.
    2. `featurize_full_v2_batch` strictly detects those exact hidden permutations!
    """
    rng = np.random.default_rng(2027)
    public_keys = (
        "loc_cat", "loc_dense", "inv_cat", "inv_dense", "oo_cat", "oo_dense",
        "relic_cat", "relic_dense", "folio_cat", "folio_mask",
        "hand_cat", "hand_dense", "hand_mask", "pdisc_cat", "pdisc_mask",
        "global_cat", "global_dense", "act_cat", "act_dense", "legal_mask",
    )

    tested = 0
    folio_tested = 0
    full_diffs_detected = 0

    for seed in range(1, 90):
        env = SingleEnvV2(difficulty="standard", player_count=4, seed=seed, auto_advance_forced=False, include_full=True)
        env.reset()
        # Drive 25 steps, prioritizing bowdoin_folio plays when available so we test post-Folio prefix preservation!
        for _ in range(25):
            if env.is_done:
                break
            ts_acts = env.get_ts_actions()
            pick = None
            for i, a in enumerate(ts_acts):
                if a["type"] == "play_relic" and a["payload"]["relicId"] == "bowdoin_folio":
                    pick = i
                    break
            if pick is None:
                pick = int(rng.integers(0, len(ts_acts)))
            env.step(pick)

        if env.is_done:
            continue
        st0 = env.bufs.state_i16[0]
        if st0[S_PROMPT_LEN] > 0 and int(st0[O_PROMPT]) == PROMPT_BOWDOIN_FOLIO:
            continue

        obs0 = env.featurize_v2(include_full=True)
        fk_len = int(st0[S_FOLIO_KNOWN_LEN])
        if fk_len > 0:
            folio_tested += 1

        cloned = env.clone()
        st = cloned.bufs.state_i16[0]

        # 1. Scramble ONLY the UNPEEKED suffix of playerDeck (`fk_len .. pdl-1`)!
        pdl = int(st[S_PDECK_LEN])
        if pdl - fk_len > 1:
            st[O_PDECK + fk_len : O_PDECK + pdl] = st[O_PDECK + fk_len : O_PDECK + pdl][::-1]

        # 2. Scramble summonDeck WITHIN wave buckets (preserving wave memberships!)
        sdl = int(st[S_SDECK_LEN])
        if sdl > 1:
            sdeck = st[O_SDECK : O_SDECK + sdl].copy()
            # Reverse contiguous segments sharing identical wave_loc_depth
            i = 0
            while i < sdl:
                wd = int(st[O_WAVE_DEPTH + int(sdeck[i])])
                j = i + 1
                while j < sdl and int(st[O_WAVE_DEPTH + int(sdeck[j])]) == wd:
                    j += 1
                if j - i > 1:
                    sdeck[i:j] = sdeck[i:j][::-1]
                i = j
            st[O_SDECK : O_SDECK + sdl] = sdeck

        # 3. Scramble relicReserve
        rrl = int(st[S_RESERVE_LEN])
        if rrl > 1:
            st[O_RESERVE : O_RESERVE + rrl] = st[O_RESERVE : O_RESERVE + rrl][::-1]

        # 4. Permute unrevealed Old One slots (slots 0..5 where revealed == 0)
        unrev = [s for s in range(6) if st[O_OO_REV + s] == 0]
        if len(unrev) > 1:
            vals = [int(st[O_OO_ID + s]) for s in unrev]
            vals = vals[1:] + vals[:1]
            for s, v in zip(unrev, vals):
                st[O_OO_ID + s] = v

        # 5. Mutate RNG state
        cloned.bufs.rng_state[0] = np.uint32(int(cloned.bufs.rng_state[0]) ^ 0xA5A5A5A5)

        obs1 = cloned.featurize_v2(include_full=True)

        # Public V2 tensors MUST be 100.0% IDENTICAL (0.0 diff)!
        for k in public_keys:
            if not np.array_equal(obs0[k], obs1[k]):
                raise AssertionError(f"PUBLIC V2 HIDDEN LEAKAGE DETECTED in '{k}' (seed={seed}, fk_len={fk_len})!")

        # Full-state hidden tensors MUST detect the scrambling!
        full_changed = any(
            not np.array_equal(obs0["full"][k], obs1["full"][k])
            for k in ("hidden_pdeck_cat", "hidden_sdeck_cat", "hidden_oo_id", "hidden_relic_meta", "hidden_global")
        )
        if full_changed:
            full_diffs_detected += 1
        tested += 1

    assert tested >= 40, f"Too few states tested: {tested}"
    assert full_diffs_detected == tested, f"Full-state failed to detect hidden changes: {full_diffs_detected}/{tested}"
    print(
        f"[PASS] ZERO hidden-info leakage across {tested} mid-game V2 states "
        f"(incl. {folio_tested} active Bowdoin Folio prefix states, 0.0 public diff, "
        f"{full_diffs_detected}/{tested} full-state sensitive)."
    )


def test_ts_parity_with_table_memory() -> None:
    """Generate seeded games via live `src/engine/` (default PARITY_BATCHES=6 -> 54 games
    across all 9 cells + Bowdoin Folio; PARITY_BATCHES=40 for deep stress) and verify
    100.0% bit-exact parity including `knownTopDeck`, `totalPlayerDeckDraws`,
    `dreadRisingDrawIndices`, `actionsTakenThisTurn`, and `bonusActionsThisTurn`!
    """
    batches = max(1, int(os.environ.get("PARITY_BATCHES", "6")))
    trace_path = PROJECT_ROOT / "rl" / "traces" / "ts_parity_v2_traces.jsonl"
    cmd = ["node", str(PROJECT_ROOT / "rl" / "scripts" / "gen_ts_traces.mjs"), str(batches), str(trace_path)]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True)
    summary = json.loads(res.stdout)
    assert summary["games"] >= batches * 9
    assert summary["relicsPlayed"].get("bowdoin_folio", 0) >= 1

    from rl.scripts.verify_parity import assert_states_match, extract_py_state

    t0 = time.perf_counter()
    games_checked = 0
    steps_checked = 0
    folio_known_nonzero = 0
    dread_indices_checked = 0

    with trace_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            rec = json.loads(line)
            env = SingleEnvV2(
                difficulty=rec["difficulty"],
                player_count=int(rec["playerCount"]),
                gates_to_win=4,
                seed=int(rec["seed"]),
                roles=rec["roles"],
                auto_advance_forced=False,
            )
            env.reset()
            v1_obs = env.featurize_v1()
            assert_states_match(extract_py_state(env), rec["init"]["state"], v1_obs, f"v2 g={line_idx} init")
            _assert_table_memory_match(env, rec["init"]["state"], f"v2 g={line_idx} init")

            for s_idx, step in enumerate(rec["steps"]):
                ctx = f"v2 g={line_idx} seed={rec['seed']} step={s_idx}"
                env.step(int(step["idx"]))
                v1_obs = env.featurize_v1()
                assert_states_match(extract_py_state(env), step["state"], v1_obs, ctx)
                fk, dd = _assert_table_memory_match(env, step["state"], ctx)
                if fk > 0:
                    folio_known_nonzero += 1
                if dd > 0:
                    dread_indices_checked += 1
                if env.num_legal_actions != int(step["legalCount"]):
                    raise AssertionError(f"Legal count mismatch [{ctx}]")
                if step["legalActions"] is not None:
                    if env.get_ts_actions() != step["legalActions"]:
                        raise AssertionError(f"Legal actions mismatch [{ctx}]")
                steps_checked += 1
            games_checked += 1

    dt = time.perf_counter() - t0
    assert folio_known_nonzero > 0, "Expected non-zero knownTopDeck states across Bowdoin Folio games!"
    assert dread_indices_checked > 0, "Expected Dread Rising draw index states!"
    # Clean up temporary trace file
    trace_path.unlink(missing_ok=True)
    print(
        f"[PASS] 100.0% V2 TS PARITY: {games_checked} games, {steps_checked:,} steps, "
        f"{folio_known_nonzero:,} knownTopDeck states, {dread_indices_checked:,} dreadRisingDrawIndices states "
        f"({dt:.2f}s)."
    )


def _assert_table_memory_match(env: SingleEnvV2, ts_s: dict[str, Any], ctx: str) -> tuple[int, int]:
    st = env.bufs.state_i16[0]
    fk_len = int(st[S_FOLIO_KNOWN_LEN])
    py_known = [card_uid(int(st[O_FOLIO_KNOWN + k])) for k in range(fk_len)]
    py_draws = int(st[S_PLAYER_DRAWS])
    dd_len = int(st[S_DREAD_DRAWS_LEN])
    py_dread_idx = [int(st[O_DREAD_DRAW_AT + k]) for k in range(dd_len)]

    # Always verify internal prefix invariant: knownTopDeck is exact prefix of playerDeck
    pdl = int(st[S_PDECK_LEN])
    assert fk_len <= pdl, f"knownTopDeck longer than playerDeck [{ctx}]"
    for k in range(fk_len):
        assert st[O_FOLIO_KNOWN + k] == st[O_PDECK + k], f"knownTopDeck prefix invariant broken [{ctx}]"

    # Strictly assert 1:1 bit-exact match against live TypeScript `src/engine/` fields!
    assert "knownTopDeck" in ts_s and "totalPlayerDeckDraws" in ts_s and "dreadRisingDrawIndices" in ts_s
    assert py_known == ts_s["knownTopDeck"], f"knownTopDeck mismatch [{ctx}]: PY={py_known} TS={ts_s['knownTopDeck']}"
    assert py_draws == int(ts_s["totalPlayerDeckDraws"]), (
        f"totalPlayerDeckDraws mismatch [{ctx}]: PY={py_draws} TS={ts_s['totalPlayerDeckDraws']}"
    )
    assert py_dread_idx == ts_s["dreadRisingDrawIndices"], (
        f"dreadRisingDrawIndices mismatch [{ctx}]: PY={py_dread_idx} TS={ts_s['dreadRisingDrawIndices']}"
    )
    return fk_len, dd_len


def test_benchmark_n1024() -> None:
    for n, include_full in ((256, True), (1024, False), (1024, True)):
        env = BatchEnvV2(num_envs=n, seed=7, auto_advance_forced=True, include_full=include_full)
        rng = np.random.default_rng(7)
        obs = env.reset()
        # Warmup JIT
        for _ in range(3):
            acts = (rng.random(n) * obs["legal_counts"]).astype(np.int32)
            obs, _, _, _, _ = env.step(acts)
        steps = 40 if n == 1024 else 80
        games = 0
        t0 = time.perf_counter()
        for _ in range(steps):
            acts = (rng.random(n) * obs["legal_counts"]).astype(np.int32)
            obs, _, _, _, info = env.step(acts)
            games += len(info["finished_episodes"])
        dt = time.perf_counter() - t0
        sps = (n * steps) / dt
        gps = games / dt
        print(
            f"[BENCH] BatchEnvV2 N={n:4d} (include_full={str(include_full):5s}): "
            f"{sps:10,.1f} steps/s | {gps:7,.1f} games/s ({games:,} games in {dt:.2f}s)"
        )


def test_bowdoin_folio_edge_cases() -> None:
    """Verify Bowdoin Folio 1-card edge case (`peekCount == 1` -> immediate knownTopDeck)."""
    from rl.sim.catalog import ACT_PLAY_RELIC
    from rl.sim.engine import I_HAND, I_HAND_LEN, O_INV, gen_legal_actions_row

    env = SingleEnvV2(difficulty="standard", player_count=2, seed=42, auto_advance_forced=False)
    env.reset()
    st = env.bufs.state_i16[0]
    p0_hlen = int(st[O_INV + I_HAND_LEN])
    st[O_INV + I_HAND + p0_hlen] = RELIC_CARD_BASE + REL_BOWDOIN_FOLIO
    st[O_INV + I_HAND_LEN] = p0_hlen + 1
    top_card = int(st[O_PDECK])
    st[S_PDECK_LEN] = 1
    cnt = gen_legal_actions_row(st, env.bufs.legal_actions[0])
    env.bufs.legal_counts[0] = cnt
    folio_idx = next(
        i
        for i in range(cnt)
        if int(env.bufs.legal_actions[0, i, 0]) == ACT_PLAY_RELIC
        and int(env.bufs.legal_actions[0, i, 3]) == REL_BOWDOIN_FOLIO
    )
    obs, _, _, _, _ = env.step(folio_idx)
    assert int(st[S_FOLIO_KNOWN_LEN]) == 1 and int(st[O_FOLIO_KNOWN]) == top_card
    assert obs["folio_mask"].tolist() == [True, False, False, False]
    assert int(obs["folio_cat"][0, 0]) < NUM_CARD_TYPES - 1
    print("[PASS] Bowdoin Folio 1-card edge case verified (immediate knownTopDeck len=1).")


def test_ts_featurizer_v2_tensor_parity() -> None:
    """Verify bit-exact 20-tensor cross-language parity between TypeScript
    `src/ai/featurizerV2.ts` and Python `rl/sim/featurizer_v2.py` across 100+
    diverse seeded states covering Folio, multi-wave Summoning, Strongbox,
    between/post-summoning windows, and chronological `pdisc_cat` segments!
    """
    t0 = time.perf_counter()
    cmd = ["node", str(PROJECT_ROOT / "rl" / "scripts" / "gen_ts_v2_featurizer_samples.mjs")]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True)
    payload = json.loads(res.stdout)
    games = payload["games"]
    cov = payload["coverage"]
    assert payload["totalSampledStates"] >= 100

    int_mask_keys = (
        "loc_cat", "inv_cat", "oo_cat", "relic_cat",
        "folio_cat", "folio_mask", "hand_cat", "hand_mask",
        "pdisc_cat", "pdisc_mask", "global_cat", "act_cat", "legal_mask",
    )
    float_keys = (
        "loc_dense", "inv_dense", "oo_dense", "relic_dense",
        "hand_dense", "global_dense", "act_dense",
    )

    checked = 0
    max_float_diff = 0.0
    for g_idx, g in enumerate(games):
        env = SingleEnvV2(
            difficulty=g["difficulty"],
            player_count=int(g["playerCount"]),
            gates_to_win=4,
            seed=int(g["seed"]),
            roles=g["roles"],
            auto_advance_forced=False,
            include_full=False,
        )
        obs = env.reset()
        sample_by_step = {int(s["stepIdx"]): s for s in g["samples"]}

        def _cmp(step_idx: int, py_obs: dict[str, Any], srec: dict[str, Any]) -> None:
            nonlocal checked, max_float_diff
            checked += 1
            ctx = f"g={g_idx} seed={g['seed']} step={step_idx} ({srec['label']})"
            assert int(env.num_legal_actions) == int(srec["legalCount"]), f"{ctx}: legalCount mismatch"
            ts_obs = srec["tsObs"]
            for k in int_mask_keys:
                py_arr = np.asarray(py_obs[k]).reshape(-1).astype(np.int64)
                ts_arr = np.asarray(ts_obs[k], dtype=np.int64)
                assert py_arr.shape == ts_arr.shape and np.array_equal(py_arr, ts_arr), f"{ctx}: {k} int mismatch"
            for k in float_keys:
                py_arr = np.asarray(py_obs[k], dtype=np.float32).reshape(-1)
                ts_arr = np.asarray(ts_obs[k], dtype=np.float32)
                assert py_arr.shape == ts_arr.shape, f"{ctx}: {k} shape mismatch"
                if py_arr.size > 0:
                    d = float(np.max(np.abs(py_arr - ts_arr)))
                    if d > max_float_diff:
                        max_float_diff = d
                    assert d < 1e-6, f"{ctx}: {k} float diff {d}"

        if 0 in sample_by_step:
            _cmp(0, obs, sample_by_step[0])
        for s_i, act_idx in enumerate(g["actions"], start=1):
            obs, _, _, _, _ = env.step(int(act_idx))
            if s_i in sample_by_step:
                _cmp(s_i, obs, sample_by_step[s_i])

    assert checked == payload["totalSampledStates"]
    assert cov["folioPrompt"] > 0 and cov["folioKnownPostReorder"] > 0
    assert cov["multiWaveDepthGe2"] > 0 and cov["revThisStep"] > 0
    assert cov["playedRelic"] > 0 and cov["discardedRelic"] > 0 and cov["strongboxActive"] > 0
    assert cov["betweenSummoning"] > 0 and cov["postSummoning"] > 0
    print(
        f"[PASS] 100.0% TS-vs-PY V2 FEATURIZER PARITY: {checked} states across 36 games "
        f"(0 int/mask diffs, max_float_diff={max_float_diff:.2e}, prompts={len(cov['multiStepPrompts'])}) "
        f"in {time.perf_counter() - t0:.2f}s."
    )


if __name__ == "__main__":
    test_static_graph_exports()
    test_shapes_and_v1_backcompat()
    test_bowdoin_folio_edge_cases()
    test_zero_hidden_leakage_and_full_sensitivity()
    test_ts_parity_with_table_memory()
    test_ts_featurizer_v2_tensor_parity()
    if "--bench" in sys.argv:
        test_benchmark_n1024()
    print("\nALL V2 SIMULATOR & FEATURIZER TESTS PASSED!")
