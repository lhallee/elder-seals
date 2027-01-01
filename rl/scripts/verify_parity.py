"""100% Bit-Exact Differential Parity Verifier for Elder Seals Simulator."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.sim import (
    BatchEnv,
    LOCATION_IDS,
    LOSS_REASONS,
    OLD_ONE_IDS,
    RELIC_IDS,
    ROLE_IDS,
    SingleEnv,
    card_uid,
)
from rl.sim.catalog import (
    OUTCOME_ONGOING,
    OUTCOME_WON,
    PHASE_ACTIONS,
    PHASE_DRAW,
    PHASE_GAME_OVER,
    PHASE_SUMMON,
    PROMPT_ATLACH_NACHA,
    PROMPT_BETWEEN_DREAD_RISING,
    PROMPT_BETWEEN_SUMMONING,
    PROMPT_BOWDOIN_FOLIO,
    PROMPT_HAND_LIMIT,
    PROMPT_INSANE_ILLUSIONIST_RELIC,
    PROMPT_INSANE_SANCTUARY,
    PROMPT_POST_SUMMONING,
    PROMPT_SHOGGOTH_TIE_BREAK,
    PROMPT_SHUDDE_MELL,
    PROMPT_TSATHOGGUA,
)
from rl.sim.engine import (
    I_DEF_CULT_LOC,
    I_HAND,
    I_HAND_LEN,
    I_INSANE,
    I_LOC,
    I_PLAYED_RELIC,
    I_ROLE,
    I_SANITY,
    I_TRIG_SLAYER,
    I_USED_CORR,
    I_USED_SLAYER,
    INV_STRIDE,
    O_CULTISTS,
    O_DREAD_DRAW_AT,
    O_FOLIO_KNOWN,
    O_GATE_SEALED,
    O_GATE_WARDED,
    O_INV,
    O_OO_CANC,
    O_OO_ID,
    O_OO_REV,
    O_OO_UNUSED,
    O_PDECK,
    O_PDISC,
    O_PROMPT,
    O_REM_RELICS,
    O_RESERVE,
    O_SDECK,
    O_SDISC,
    O_SHOGGOTHS,
    O_SPROG_REV,
    O_WAVE_DEPTH,
    PROMPT_WIDTH,
    S_ACTIONS_REM,
    S_ACTIONS_TAKEN,
    S_ACTIVE_PLAYER,
    S_AZATHOTH_REM,
    S_BONUS_ACTIONS,
    S_CULTIST_SUPPLY,
    S_DREAD_DRAWS_LEN,
    S_FOLIO_KNOWN_LEN,
    S_GATE_DISCOUNT,
    S_LOSS_REASON,
    S_NUM_PLAYERS,
    S_OUTCOME,
    S_PDECK_LEN,
    S_PDISC_LEN,
    S_PLAYER_DRAWS,
    S_PROMPT_LEN,
    S_REM_RELICS_LEN,
    S_REMOVED_DREAD,
    S_RESERVE_LEN,
    S_SDECK_LEN,
    S_SDISC_LEN,
    S_SHOGGOTH_SUPPLY,
    S_SKIP_SUMMON,
    S_SPROG_ACTIVE,
    S_SPROG_RATE,
    S_SPROG_REM_DRAWS,
    S_SPROG_REV_LEN,
    S_SPROG_SHOG_MOVES,
    S_SPROG_WINDOW,
    S_STRONGBOX_ENDED,
    S_STRONGBOX_OWN_TURN,
    S_STRONGBOX_OWNER,
    S_TURN_NUMBER,
    S_TURN_PHASE,
)
from rl.sim.featurizer import GLOBAL_BLOCK_OFFSET

PHASE_MAP = {
    PHASE_ACTIONS: "actions",
    PHASE_DRAW: "draw",
    PHASE_SUMMON: "summon",
    PHASE_GAME_OVER: "game_over",
}

PROMPT_NAME_MAP = {
    PROMPT_HAND_LIMIT: "hand_limit_discard",
    PROMPT_SHOGGOTH_TIE_BREAK: "shoggoth_tie_break",
    PROMPT_INSANE_SANCTUARY: "insane_seal_sanctuary",
    PROMPT_ATLACH_NACHA: "atlach_nacha_choice",
    PROMPT_SHUDDE_MELL: "shudde_mell_loss",
    PROMPT_TSATHOGGUA: "tsathoggua_discard",
    PROMPT_BOWDOIN_FOLIO: "bowdoin_folio_order",
    PROMPT_BETWEEN_DREAD_RISING: "between_dread_rising",
    PROMPT_INSANE_ILLUSIONIST_RELIC: "insane_illusionist_must_play_relic",
    PROMPT_BETWEEN_SUMMONING: "between_summoning_cards",
    PROMPT_POST_SUMMONING: "post_summoning_window",
}


def extract_py_state(env: SingleEnv) -> dict[str, Any]:
    st = env.bufs.state_i16[0]
    np_cnt = int(st[S_NUM_PLAYERS])

    wdepths = st[O_WAVE_DEPTH : O_WAVE_DEPTH + 24]
    max_w = int(wdepths.max())
    waves = [[LOCATION_IDS[i] for i in range(24) if int(wdepths[i]) == w] for w in range(1, max_w + 1)]

    sb_idx = int(st[S_STRONGBOX_OWNER])
    strongbox = (
        None
        if sb_idx < 0
        else {
            "ownerId": ROLE_IDS[int(st[O_INV + sb_idx * INV_STRIDE + I_ROLE])],
            "playedDuringOwnerTurn": bool(st[S_STRONGBOX_OWN_TURN]),
            "ownerTurnsEndedSincePlay": int(st[S_STRONGBOX_ENDED]),
        }
    )

    if st[S_SPROG_ACTIVE] != 0:
        rlen = int(st[S_SPROG_REV_LEN])
        summon_prog = {
            "lockedRate": int(st[S_SPROG_RATE]),
            "cardsRemainingToDraw": int(st[S_SPROG_REM_DRAWS]),
            "revealedThisStep": [LOCATION_IDS[int(st[O_SPROG_REV + i])] for i in range(rlen)],
            "pendingShoggothMoves": int(st[S_SPROG_SHOG_MOVES]),
            "awaitingCardWindow": bool(st[S_SPROG_WINDOW]),
        }
    else:
        summon_prog = None

    oc = int(st[S_OUTCOME])
    if oc == OUTCOME_ONGOING:
        outcome: dict[str, Any] = {"status": "ongoing"}
    elif oc == OUTCOME_WON:
        outcome = {"status": "won", "turnNumber": int(st[S_TURN_NUMBER])}
    else:
        outcome = {
            "status": "lost",
            "reason": LOSS_REASONS[int(st[S_LOSS_REASON]) - 1],
            "turnNumber": int(st[S_TURN_NUMBER]),
        }

    invs = []
    for p in range(np_cnt):
        po = O_INV + p * INV_STRIDE
        hlen = int(st[po + I_HAND_LEN])
        dloc = int(st[po + I_DEF_CULT_LOC])
        invs.append(
            {
                "id": ROLE_IDS[int(st[po + I_ROLE])],
                "locationId": LOCATION_IDS[int(st[po + I_LOC])],
                "sanity": int(st[po + I_SANITY]),
                "isInsane": bool(st[po + I_INSANE]),
                "hand": [card_uid(int(st[po + I_HAND + k])) for k in range(hlen)],
                "usedSlayerDiscountThisTurn": bool(st[po + I_USED_SLAYER]),
                "triggeredInsaneSlayerCheckThisTurn": bool(st[po + I_TRIG_SLAYER]),
                "usedInsaneCorrespondentFreeTakeThisTurn": bool(st[po + I_USED_CORR]),
                "playedRelicThisTurn": bool(st[po + I_PLAYED_RELIC]),
                "defeatedCultistAtLocationThisTurn": None if dloc < 0 else LOCATION_IDS[dloc],
            }
        )

    pl = int(st[S_PROMPT_LEN])
    return {
        "rngState": int(env.bufs.rng_state[0]),
        "turnNumber": int(st[S_TURN_NUMBER]),
        "activePlayerIndex": int(st[S_ACTIVE_PLAYER]),
        "turnPhase": PHASE_MAP[int(st[S_TURN_PHASE])],
        "actionsRemaining": int(st[S_ACTIONS_REM]),
        "actionsTakenThisTurn": int(st[S_ACTIONS_TAKEN]),
        "bonusActionsThisTurn": int(st[S_BONUS_ACTIONS]),
        "cultistSupply": int(st[S_CULTIST_SUPPLY]),
        "azathothRemovedCultists": int(st[S_AZATHOTH_REM]),
        "shoggothSupply": int(st[S_SHOGGOTH_SUPPLY]),
        "removedDreadRisingCount": int(st[S_REMOVED_DREAD]),
        "cultists": [int(st[O_CULTISTS + i]) for i in range(24)],
        "shoggoths": [int(st[O_SHOGGOTHS + i]) for i in range(24)],
        "gates": [[int(st[O_GATE_SEALED + t]), int(st[O_GATE_WARDED + t])] for t in range(4)],
        "oldOneTrack": [
            [OLD_ONE_IDS[int(st[O_OO_ID + s])], int(st[O_OO_REV + s]), int(st[O_OO_CANC + s])]
            for s in range(7)
        ],
        "unusedOldOnes": [OLD_ONE_IDS[int(st[O_OO_UNUSED + i])] for i in range(5)],
        "investigators": invs,
        "playerDeck": [card_uid(int(st[O_PDECK + i])) for i in range(int(st[S_PDECK_LEN]))],
        "playerDiscard": [card_uid(int(st[O_PDISC + i])) for i in range(int(st[S_PDISC_LEN]))],
        "knownTopDeck": [card_uid(int(st[O_FOLIO_KNOWN + i])) for i in range(int(st[S_FOLIO_KNOWN_LEN]))],
        "totalPlayerDeckDraws": int(st[S_PLAYER_DRAWS]),
        "dreadRisingDrawIndices": [int(st[O_DREAD_DRAW_AT + i]) for i in range(int(st[S_DREAD_DRAWS_LEN]))],
        "relicReserve": [card_uid(int(st[O_RESERVE + i])) for i in range(int(st[S_RESERVE_LEN]))],
        "removedRelics": [RELIC_IDS[int(st[O_REM_RELICS + i])] for i in range(int(st[S_REM_RELICS_LEN]))],
        "summoningDeck": [LOCATION_IDS[int(st[O_SDECK + i])] for i in range(int(st[S_SDECK_LEN]))],
        "summoningDiscard": [LOCATION_IDS[int(st[O_SDISC + i])] for i in range(int(st[S_SDISC_LEN]))],
        "activeRelicEffects": {
            "skipNextSummoningStep": bool(st[S_SKIP_SUMMON]),
            "nextGateSealCostReduction": int(st[S_GATE_DISCOUNT]),
            "strongboxImmunity": strongbox,
        },
        "summoningProgress": summon_prog,
        "pendingPromptKinds": [PROMPT_NAME_MAP[int(st[O_PROMPT + i * PROMPT_WIDTH])] for i in range(pl)],
        "outcome": outcome,
        "beliefWaves": waves,
    }


def assert_states_match(
    py_s: dict[str, Any], ts_s: dict[str, Any], obs: dict[str, np.ndarray], ctx: str
) -> None:
    keys_exact = [
        "rngState", "turnNumber", "activePlayerIndex", "turnPhase", "actionsRemaining",
        "actionsTakenThisTurn", "bonusActionsThisTurn",
        "cultistSupply", "azathothRemovedCultists", "shoggothSupply", "removedDreadRisingCount",
        "cultists", "shoggoths", "gates", "oldOneTrack", "unusedOldOnes", "investigators",
        "playerDeck", "playerDiscard", "knownTopDeck", "totalPlayerDeckDraws",
        "dreadRisingDrawIndices", "relicReserve", "removedRelics", "summoningDeck",
        "summoningDiscard", "activeRelicEffects", "summoningProgress", "pendingPromptKinds",
        "outcome", "beliefWaves",
    ]
    for k in keys_exact:
        if py_s[k] != ts_s[k]:
            raise AssertionError(f"STATE MISMATCH [{ctx}] field='{k}':\n  PY: {py_s[k]}\n  TS: {ts_s[k]}")

    g = GLOBAL_BLOCK_OFFSET
    sd = obs["state_dense"]
    ts_nd = ts_s["beliefNextDraw"]
    ts_next_shog_prob = ts_nd["icons"] / ts_nd["size"] if ts_nd["size"] > 0 else 0.0
    if abs(float(sd[g + 9]) - ts_next_shog_prob) > 1e-5:
        raise AssertionError(f"BELIEF MISMATCH [{ctx}] next_summon_shoggoth_prob: PY={sd[g+9]} TS={ts_next_shog_prob}")
    if abs(float(sd[g + 10]) - float(ts_s["beliefDreadNextProb"])) > 1e-5:
        raise AssertionError(f"BELIEF MISMATCH [{ctx}] dread_next_draw_prob: PY={sd[g+10]} TS={ts_s['beliefDreadNextProb']}")
    ts_safe = min(int(ts_s["beliefDreadSafe"]), 16) / 16.0
    if abs(float(sd[g + 11]) - ts_safe) > 1e-5:
        raise AssertionError(f"BELIEF MISMATCH [{ctx}] dread_safe_cards: PY={sd[g+11]} TS={ts_safe}")


def verify_hidden_info_non_leakage() -> None:
    rng = np.random.default_rng(12345)
    tested = 0
    for seed in range(1, 50):
        env = SingleEnv(difficulty="standard", player_count=4, seed=seed, auto_advance_forced=False)
        obs0 = env.reset()
        for _ in range(15):
            if env.is_done:
                break
            obs0, _, _, _, _ = env.step(int(rng.integers(0, env.num_legal_actions)))
        if env.is_done:
            continue
        st0 = env.bufs.state_i16[0]
        if st0[S_PROMPT_LEN] > 0 and int(st0[O_PROMPT]) == PROMPT_BOWDOIN_FOLIO:
            continue

        cloned = env.clone()
        st = cloned.bufs.state_i16[0]
        pdl = int(st[S_PDECK_LEN])
        if pdl > 1:
            st[O_PDECK : O_PDECK + pdl] = st[O_PDECK : O_PDECK + pdl][::-1]
        sdl = int(st[S_SDECK_LEN])
        if sdl > 1:
            st[O_SDECK : O_SDECK + sdl] = st[O_SDECK : O_SDECK + sdl][::-1]
        rrl = int(st[S_RESERVE_LEN])
        if rrl > 1:
            st[O_RESERVE : O_RESERVE + rrl] = st[O_RESERVE : O_RESERVE + rrl][::-1]
        unrev = [s for s in range(6) if st[O_OO_REV + s] == 0]
        if len(unrev) > 1:
            vals = [int(st[O_OO_ID + s]) for s in unrev]
            vals = vals[1:] + vals[:1]
            for s, v in zip(unrev, vals):
                st[O_OO_ID + s] = v
        cloned.bufs.rng_state[0] = np.uint32(int(cloned.bufs.rng_state[0]) ^ 0xDEADBEEF)

        obs1 = cloned.featurize()
        for k in ("state_cat", "state_dense", "action_cat", "action_dense", "legal_mask"):
            if not np.array_equal(obs0[k], obs1[k]):
                raise AssertionError(f"HIDDEN INFORMATION LEAK DETECTED in '{k}' (seed={seed})!")
        tested += 1
    print(f"[PASS] Hidden-information non-leakage verified across {tested} mid-game states (0.0 diff).")


def verify_policy_integration() -> None:
    import torch
    from rl.model.policy import ElderSealsPolicy, PolicyConfig

    policy = ElderSealsPolicy(PolicyConfig()).eval()
    env = BatchEnv(num_envs=8, seed=77, auto_advance_forced=True)
    obs = env.reset()
    with torch.no_grad():
        for _ in range(10):
            sc = torch.from_numpy(obs["state_cat"])
            sd = torch.from_numpy(obs["state_dense"])
            ac = torch.from_numpy(obs["action_cat"])
            ad = torch.from_numpy(obs["action_dense"])
            lm = torch.from_numpy(obs["legal_mask"])
            actions, logp, ent, val, wp = policy.act(sc, sd, ac, ad, lm)
            assert torch.isfinite(logp).all() and torch.isfinite(val).all() and torch.isfinite(wp).all()
            obs, tr, sh, dn, inf = env.step(actions.numpy())
    print("[PASS] PyTorch ElderSealsPolicy + BatchEnv integration verified (10 batch steps, finite tensors).")


def main() -> None:
    trace_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else PROJECT_ROOT / "rl" / "traces" / "ts_parity_traces.jsonl"
    )
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")

    t0 = time.perf_counter()
    games_verified = 0
    steps_verified = 0
    full_legal_checks = 0
    max_legal_seen = 0

    with trace_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            rec = json.loads(line)
            seed = int(rec["seed"])
            diff = rec["difficulty"]
            pc = int(rec["playerCount"])
            roles = rec["roles"]

            env = SingleEnv(
                difficulty=diff,
                player_count=pc,
                gates_to_win=4,
                seed=seed,
                roles=roles,
                auto_advance_forced=False,
            )
            obs = env.reset()

            init_ts = rec["init"]
            assert_states_match(extract_py_state(env), init_ts["state"], obs, f"game={line_idx} seed={seed} init")
            py_legal = env.get_ts_actions()
            if py_legal != init_ts["legalActions"]:
                raise AssertionError(
                    f"LEGAL ACTIONS MISMATCH [game={line_idx} seed={seed} init]:\n"
                    f"  PY ({len(py_legal)}): {py_legal[:8]}\n"
                    f"  TS ({len(init_ts['legalActions'])}): {init_ts['legalActions'][:8]}"
                )
            full_legal_checks += 1
            if len(py_legal) > max_legal_seen:
                max_legal_seen = len(py_legal)

            for s_idx, step in enumerate(rec["steps"]):
                chosen_idx = int(step["idx"])
                ctx = f"game={line_idx} seed={seed} diff={diff} pc={pc} step={s_idx} act_idx={chosen_idx}"
                obs, _, _, _, _ = env.step(chosen_idx)
                assert_states_match(extract_py_state(env), step["state"], obs, ctx)

                if env.num_legal_actions != int(step["legalCount"]):
                    py_l = env.get_ts_actions()
                    raise AssertionError(
                        f"LEGAL COUNT MISMATCH [{ctx}]: PY={env.num_legal_actions} TS={step['legalCount']}\n"
                        f"  PY sample: {py_l[:5]}"
                    )
                if env.num_legal_actions > max_legal_seen:
                    max_legal_seen = env.num_legal_actions

                if step["legalActions"] is not None:
                    py_l = env.get_ts_actions()
                    if py_l != step["legalActions"]:
                        for di in range(max(len(py_l), len(step["legalActions"]))):
                            pa = py_l[di] if di < len(py_l) else None
                            ta = step["legalActions"][di] if di < len(step["legalActions"]) else None
                            if pa != ta:
                                raise AssertionError(
                                    f"LEGAL ACTION LIST MISMATCH [{ctx}] at index {di} (len={len(py_l)}):\n"
                                    f"  PY: {pa}\n  TS: {ta}"
                                )
                    full_legal_checks += 1
                steps_verified += 1

            games_verified += 1
            if games_verified % 100 == 0:
                print(
                    f"  ... verified {games_verified} games / {steps_verified:,} steps "
                    f"({full_legal_checks:,} full legal-set checks) in {time.perf_counter()-t0:.1f}s"
                )

    elapsed = time.perf_counter() - t0
    print(
        f"[PASS] 100.0% BIT-EXACT TS PARITY: {games_verified} games, "
        f"{steps_verified:,} steps, {full_legal_checks:,} exact legal-action list checks, "
        f"max_legal={max_legal_seen} ({elapsed:.2f}s)!"
    )
    verify_hidden_info_non_leakage()
    verify_policy_integration()


if __name__ == "__main__":
    main()
