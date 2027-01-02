"""Formal 2016 Pandemic: Reign of Cthulhu conformance suite for `rl/sim/`.

Consumes the exact same primary-source declarative specification
(`tests/conformance/canonical-2016.json`) used by `tests/conformance/formal-rules.test.ts`,
verifying 100% static table conformance and all declarative state-machine transition
cases directly against the Numba engine (`rl/sim/catalog.py` & `rl/sim/engine.py`)
in < 2 seconds.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.sim.catalog import (
    ADJ_DEG,
    ADJ_MATRIX,
    DIFF_CLUES_REMOVED_PER_TOWN,
    DREAD_CARD_BASE,
    GATE_LOCS,
    LOC_HAS_SHOGGOTH_ICON,
    LOC_IS_BUS_STOP,
    LOC_IS_GATE,
    LOC_IS_SANCTUARY,
    LOC_TO_IDX,
    LOC_TOWN,
    LOCATION_IDS,
    LOSS_REASONS,
    MAX_CULTISTS_PER_LOC,
    MAX_SANITY,
    OLD_ONE_IDS,
    OLD_ONE_KIND,
    OLD_ONE_TO_IDX,
    OO_AZATHOTH,
    OO_CTHULHU,
    OUTCOME_LOST,
    OUTCOME_ONGOING,
    OUTCOME_WON,
    PC_RELICS_IN_DECK,
    PC_SHUDDE_MELL_LOSS,
    PC_STARTING_HAND,
    PC_TSATHOGGUA_DISCARD,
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
    RELIC_ACTIONS_PHASE_ONLY,
    RELIC_CARD_BASE,
    RELIC_IDS,
    RELIC_REQUIRES_SANITY_ROLL,
    RELIC_TO_IDX,
    ROLE_IDS,
    ROLE_INSANE_HAND_LIMIT,
    ROLE_INSANE_MAX_ACTIONS,
    ROLE_SANE_HAND_LIMIT,
    ROLE_SANE_MAX_ACTIONS,
    ROLE_TO_IDX,
    SANITY_DIE_FACES_6,
    START_LOC,
    STARTING_SANITY,
    SUMMONING_RATE_TRACK,
    TOTAL_CULTIST_SUPPLY,
    TOTAL_SHOGGOTH_SUPPLY,
    TOWN_CONNECTED,
    TOWN_IDS,
    TOWN_TO_IDX,
    card_uid,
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
    O_PDISC_SEG,
    O_PROMPT,
    O_RESERVE,
    O_SDECK,
    O_SDISC,
    O_SHOGGOTHS,
    O_WAVE_DEPTH,
    O_WAVE_STEP,
    S_ACTIONS_REM,
    S_ACTIONS_TAKEN,
    S_ACTIVE_PLAYER,
    S_AZATHOTH_REM,
    S_BONUS_ACTIONS,
    S_CULTIST_SUPPLY,
    S_FOLIO_KNOWN_LEN,
    S_GATE_DISCOUNT,
    S_LOSS_REASON,
    S_NUM_PLAYERS,
    S_OUTCOME,
    S_PDECK_LEN,
    S_PDISC_LEN,
    S_PROMPT_LEN,
    S_REMOVED_DREAD,
    S_RESERVE_LEN,
    S_SDECK_LEN,
    S_SDISC_LEN,
    S_SHOGGOTH_SUPPLY,
    S_SKIP_SUMMON,
    S_STRONGBOX_ENDED,
    S_STRONGBOX_OWN_TURN,
    S_STRONGBOX_OWNER,
    S_TURN_NUMBER,
    S_TURN_PHASE,
    _get_shoggoth_next_steps,
    _revealed_oo_count,
    gen_legal_actions_row,
    next_int,
)
from rl.sim.vec_env import SingleEnvV2

SPEC_PATH = PROJECT_ROOT / "tests" / "conformance" / "canonical-2016.json"
SPEC: dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

PHASE_STR_TO_INT = {
    "actions": PHASE_ACTIONS,
    "draw": PHASE_DRAW,
    "summon": PHASE_SUMMON,
    "game_over": PHASE_GAME_OVER,
}
PHASE_INT_TO_STR = {v: k for k, v in PHASE_STR_TO_INT.items()}

PROMPT_INT_TO_STR = {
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

DIE_FACE_STR_TO_CODE = {
    "blank": 0,
    "lose_1_sanity": 1,
    "lose_2_sanity": 2,
    "spawn_2_cultists": 3,
}

OO_KIND_STR_TO_INT = {
    "final_boss": 0,
    "permanent": 1,
    "instant": 2,
}

_DIE_RNG_CACHE: dict[tuple[str, ...], np.uint32] = {}


def _find_rng_for_die_sequence(faces: list[str]) -> np.uint32:
    key = tuple(faces)
    cached = _DIE_RNG_CACHE.get(key)
    if cached is not None:
        return cached
    target = [DIE_FACE_STR_TO_CODE[f] for f in faces]
    for cand in range(1, 500_000):
        rng = np.uint32(cand)
        ok = True
        for exp_code in target:
            rng, d_idx = next_int(rng, np.int32(6))
            if int(SANITY_DIE_FACES_6[int(d_idx)]) != exp_code:
                ok = False
                break
        if ok:
            res = np.uint32(cand)
            _DIE_RNG_CACHE[key] = res
            return res
    raise RuntimeError(f"Could not find rngState for dieSequence={faces}")


def _card_matches_spec(cid: int, spec: str) -> bool:
    if spec == "dread_rising":
        return cid >= DREAD_CARD_BASE
    if spec.startswith("clue:"):
        t = TOWN_TO_IDX[spec[5:]]
        return 0 <= cid < RELIC_CARD_BASE and (cid // 11) == t
    if spec.startswith("relic:"):
        r = RELIC_TO_IDX[spec[6:]]
        return cid == RELIC_CARD_BASE + r
    raise ValueError(f"Unknown card spec: {spec}")


def _make_clean_env(players: list[str], difficulty: str = "standard", seed: int = 1001) -> SingleEnvV2:
    for offset in range(50):
        env = SingleEnvV2(
            difficulty=difficulty,
            player_count=len(players),
            gates_to_win=4,
            seed=seed + offset,
            roles=players,
            auto_advance_forced=False,
            include_full=False,
        )
        env.reset()
        if int(env.bufs.state_i16[0, O_SHOGGOTHS + START_LOC]) == 0:
            return env
    raise RuntimeError("Could not find clean setup seed without Union Station Shoggoth")


def _build_env_from_given(given: dict[str, Any]) -> SingleEnvV2:
    players: list[str] = list(given["players"])
    difficulty: str = given.get("difficulty", "standard")
    env = _make_clean_env(players, difficulty)
    st = env.bufs.state_i16[0]
    np_cnt = len(players)
    role_to_p = {role: idx for idx, role in enumerate(players)}

    # 1. Old Ones track
    if "oldOnes" in given:
        six = list(given["oldOnes"])
        revealed = int(given.get("revealedOldOnes", 0))
        on_track = set(six)
        unused = [oo for oo in OLD_ONE_IDS if oo != "cthulhu" and oo not in on_track]
        for s in range(6):
            st[O_OO_ID + s] = OLD_ONE_TO_IDX[six[s]]
            st[O_OO_REV + s] = 1 if s < revealed else 0
            st[O_OO_CANC + s] = 0
        st[O_OO_ID + 6] = OO_CTHULHU
        st[O_OO_REV + 6] = 1 if revealed >= 7 else 0
        st[O_OO_CANC + 6] = 0
        for i, oo in enumerate(unused[:5]):
            st[O_OO_UNUSED + i] = OLD_ONE_TO_IDX[oo]
        az_active = any(six[s] == "azathoth" and s < revealed for s in range(6))
        az_rem = 3 if az_active else 0
        delta = az_rem - int(st[S_AZATHOTH_REM])
        st[S_AZATHOTH_REM] = az_rem
        st[S_CULTIST_SUPPLY] -= delta

    # 2. Gates
    if "gates" in given:
        for town_str, patch in given["gates"].items():
            t = TOWN_TO_IDX[town_str]
            if "sealed" in patch:
                st[O_GATE_SEALED + t] = 1 if patch["sealed"] else 0
            if "warded" in patch:
                st[O_GATE_WARDED + t] = 1 if patch["warded"] else 0

    # 3. Board monsters
    if "cultists" in given or "shoggoths" in given or "azathothRemovedCultists" in given:
        c_map = given.get("cultists", {})
        s_map = given.get("shoggoths", {})
        az_rem = int(given.get("azathothRemovedCultists", int(st[S_AZATHOTH_REM])))
        tot_c = 0
        tot_s = 0
        for loc in range(24):
            lid = LOCATION_IDS[loc]
            cc = int(c_map.get(lid, 0))
            sc = int(s_map.get(lid, 0))
            st[O_CULTISTS + loc] = cc
            st[O_SHOGGOTHS + loc] = sc
            tot_c += cc
            tot_s += sc
        st[S_AZATHOTH_REM] = az_rem
        st[S_CULTIST_SUPPLY] = TOTAL_CULTIST_SUPPLY - tot_c - az_rem
        st[S_SHOGGOTH_SUPPLY] = TOTAL_SHOGGOTH_SUPPLY - tot_s

    # 4. Investigator patches
    if "investigators" in given:
        for role_id, patch in given["investigators"].items():
            p = role_to_p[role_id]
            po = O_INV + p * INV_STRIDE
            if "locationId" in patch:
                st[po + I_LOC] = LOC_TO_IDX[patch["locationId"]]
            if "sanity" in patch:
                san = int(patch["sanity"])
                st[po + I_SANITY] = san
                st[po + I_INSANE] = 1 if patch.get("isInsane", san == 0) else 0
            elif "isInsane" in patch:
                st[po + I_INSANE] = 1 if patch["isInsane"] else 0
            if "usedSlayerDiscountThisTurn" in patch:
                st[po + I_USED_SLAYER] = 1 if patch["usedSlayerDiscountThisTurn"] else 0
            if "triggeredInsaneSlayerCheckThisTurn" in patch:
                st[po + I_TRIG_SLAYER] = 1 if patch["triggeredInsaneSlayerCheckThisTurn"] else 0
            if "usedInsaneCorrespondentFreeTakeThisTurn" in patch:
                st[po + I_USED_CORR] = 1 if patch["usedInsaneCorrespondentFreeTakeThisTurn"] else 0
            if "playedRelicThisTurn" in patch:
                st[po + I_PLAYED_RELIC] = 1 if patch["playedRelicThisTurn"] else 0
            if "defeatedCultistAtLocationThisTurn" in patch:
                dloc = patch["defeatedCultistAtLocationThisTurn"]
                st[po + I_DEF_CULT_LOC] = -1 if dloc is None else LOC_TO_IDX[dloc]

    # 5. Arrange cards (conservation-preserving pool matching helpers.ts:arrangeCards)
    if "hands" in given or "playerDeckTop" in given or "playerDiscard" in given:
        pool: list[int] = []
        for i in range(int(st[S_PDECK_LEN])):
            pool.append(int(st[O_PDECK + i]))
        for i in range(int(st[S_PDISC_LEN])):
            pool.append(int(st[O_PDISC + i]))
        orig_res_len = int(st[S_RESERVE_LEN])
        for i in range(orig_res_len):
            pool.append(int(st[O_RESERVE + i]))
        for p in range(np_cnt):
            po = O_INV + p * INV_STRIDE
            for i in range(int(st[po + I_HAND_LEN])):
                pool.append(int(st[po + I_HAND + i]))

        def _take(spec: str, allow_dread: bool = True) -> int:
            for idx, cid in enumerate(pool):
                if (not allow_dread) and cid >= DREAD_CARD_BASE:
                    continue
                if _card_matches_spec(cid, spec):
                    return pool.pop(idx)
            raise RuntimeError(f"arrangeCards could not find card '{spec}' in pool")

        top_cards = [_take(sp, allow_dread=True) for sp in given.get("playerDeckTop", [])]
        hands_spec = given.get("hands", {})
        for p, role_id in enumerate(players):
            po = O_INV + p * INV_STRIDE
            specs = hands_spec.get(role_id, [])
            cards = [_take(sp, allow_dread=False) for sp in specs]
            for i, cid in enumerate(cards):
                st[po + I_HAND + i] = cid
            for i in range(len(cards), 16):
                st[po + I_HAND + i] = -1
            st[po + I_HAND_LEN] = len(cards)

        disc_cards = [_take(sp, allow_dread=False) for sp in given.get("playerDiscard", [])]
        for i, cid in enumerate(disc_cards):
            st[O_PDISC + i] = cid
            st[O_PDISC_SEG + i] = int(st[S_REMOVED_DREAD])
        st[S_PDISC_LEN] = len(disc_cards)

        next_res: list[int] = []
        i = len(pool) - 1
        while i >= 0 and len(next_res) < orig_res_len:
            if RELIC_CARD_BASE <= pool[i] < DREAD_CARD_BASE:
                next_res.append(pool.pop(i))
            i -= 1
        for i, cid in enumerate(next_res):
            st[O_RESERVE + i] = cid
        st[S_RESERVE_LEN] = len(next_res)

        deck_cards = top_cards + pool
        for i, cid in enumerate(deck_cards):
            st[O_PDECK + i] = cid
        st[S_PDECK_LEN] = len(deck_cards)
        st[S_FOLIO_KNOWN_LEN] = 0
        for k in range(4):
            st[O_FOLIO_KNOWN + k] = -1

    # 6. Exact player deck size
    if "playerDeckExactSize" in given:
        keep_n = int(given["playerDeckExactSize"])
        cur_n = int(st[S_PDECK_LEN])
        if keep_n < cur_n:
            dlen = int(st[S_PDISC_LEN])
            for i in range(keep_n, cur_n):
                cid = int(st[O_PDECK + i])
                if cid >= DREAD_CARD_BASE:
                    st[S_REMOVED_DREAD] += 1
                else:
                    st[O_PDISC + dlen] = cid
                    st[O_PDISC_SEG + dlen] = int(st[S_REMOVED_DREAD])
                    dlen += 1
                st[O_PDECK + i] = -1
            st[S_PDECK_LEN] = keep_n
            st[S_PDISC_LEN] = dlen

    # 7. Summoning deck stacking
    if "summoningDeckTop" in given or "summoningDeckBottom" in given or "summoningDeckCount" in given:
        top = [LOC_TO_IDX[x] for x in given.get("summoningDeckTop", [])]
        bottom = [LOC_TO_IDX[x] for x in given.get("summoningDeckBottom", [])]
        reserved = set(top) | set(bottom)
        rest = [i for i in range(24) if i not in reserved]
        if "summoningDeckCount" in given:
            needed = int(given["summoningDeckCount"]) - len(top) - len(bottom)
            deck = top + rest[:needed] + bottom
            disc = rest[needed:]
        else:
            deck = top + rest + bottom
            disc = []
        for i, loc in enumerate(deck):
            st[O_SDECK + i] = loc
            st[O_WAVE_DEPTH + loc] = 0
            st[O_WAVE_STEP + loc] = 0
        st[S_SDECK_LEN] = len(deck)
        for i, loc in enumerate(disc):
            st[O_SDISC + i] = loc
            st[O_WAVE_DEPTH + loc] = -1
            st[O_WAVE_STEP + loc] = 0
        st[S_SDISC_LEN] = len(disc)

    # 8. Active Relic effects
    if "activeRelicEffects" in given:
        eff = given["activeRelicEffects"]
        if "skipNextSummoningStep" in eff:
            st[S_SKIP_SUMMON] = 1 if eff["skipNextSummoningStep"] else 0
        if "nextGateSealCostReduction" in eff:
            st[S_GATE_DISCOUNT] = int(eff["nextGateSealCostReduction"])
        if "strongboxImmunity" in eff:
            sb = eff["strongboxImmunity"]
            if sb is None:
                st[S_STRONGBOX_OWNER] = -1
                st[S_STRONGBOX_OWN_TURN] = 0
                st[S_STRONGBOX_ENDED] = 0
            else:
                st[S_STRONGBOX_OWNER] = role_to_p[sb["ownerId"]]
                st[S_STRONGBOX_OWN_TURN] = 1 if sb["playedDuringOwnerTurn"] else 0
                st[S_STRONGBOX_ENDED] = int(sb["ownerTurnsEndedSincePlay"])

    # 9. Turn / phase / action counters
    if "activePlayerIndex" in given:
        st[S_ACTIVE_PLAYER] = int(given["activePlayerIndex"])
    if "turnPhase" in given:
        st[S_TURN_PHASE] = PHASE_STR_TO_INT[given["turnPhase"]]
    if "actionsRemaining" in given:
        st[S_ACTIONS_REM] = int(given["actionsRemaining"])
    if "actionsTakenThisTurn" in given:
        st[S_ACTIONS_TAKEN] = int(given["actionsTakenThisTurn"])
    if "bonusActionsThisTurn" in given:
        st[S_BONUS_ACTIONS] = int(given["bonusActionsThisTurn"])

    # 10. Deterministic Sanity Die sequence
    if "dieSequence" in given:
        env.bufs.rng_state[0] = _find_rng_for_die_sequence(list(given["dieSequence"]))

    # Refresh legal actions buffer
    cnt = gen_legal_actions_row(st, env.bufs.legal_actions[0])
    env.bufs.legal_counts[0] = cnt
    return env


def _resolve_placeholders(value: Any, st: np.ndarray, players: list[str]) -> Any:
    if isinstance(value, str):
        if value.startswith("@hand:"):
            _, inv_id, idx_str = value.split(":")
            p = players.index(inv_id)
            po = O_INV + p * INV_STRIDE
            idx = int(idx_str)
            assert idx < int(st[po + I_HAND_LEN]), f"Placeholder {value} out of range"
            return card_uid(int(st[po + I_HAND + idx]))
        if value.startswith("@discard:"):
            idx = int(value[len("@discard:") :])
            assert idx < int(st[S_PDISC_LEN]), f"Placeholder {value} out of range"
            return card_uid(int(st[O_PDISC + idx]))
        if value.startswith("@peek:"):
            idx = int(value[len("@peek:") :])
            assert int(st[S_PROMPT_LEN]) > 0 and int(st[O_PROMPT]) == PROMPT_BOWDOIN_FOLIO
            assert idx < int(st[O_PROMPT + 2]), f"Placeholder {value} out of range"
            return card_uid(int(st[O_PROMPT + 3 + idx]))
        return value
    if isinstance(value, list):
        return [_resolve_placeholders(v, st, players) for v in value]
    if isinstance(value, dict):
        return {k: _resolve_placeholders(v, st, players) for k, v in value.items()}
    return value


def _clue_town_from_uid(uid: str) -> str | None:
    if uid.startswith("clue_"):
        # e.g. clue_bar_harbor_01 -> bar_harbor
        parts = uid.split("_")
        return "_".join(parts[1:-1])
    return None


def _normalize_action_for_match(action: dict[str, Any], active_role: str) -> dict[str, Any]:
    """Normalize equivalent canonical action forms (e.g. unordered 2-cultist move pairs,
    same-town clue UID deduplication, optional default actorId/mode fields)."""
    a = dict(action)
    t = a["type"]
    if t in ("give_relic", "take_relic"):
        a.setdefault("actorId", active_role)
        a.pop("asFreeIllusionistAction", None)
    elif t == "esotericist_insane_move_cultists":
        moves = sorted((m["from"], m["to"]) for m in a["moves"])
        a["moves"] = moves
    elif t == "seal_gate":
        towns = sorted(_clue_town_from_uid(u) or u for u in a["discardCardUids"])
        a["discardCardUids"] = towns
    elif t in ("take_bus",):
        u = a["discardCardUid"]
        a["discardCardUid"] = _clue_town_from_uid(u) or u
    elif t in ("give_clue", "take_clue", "correspondent_insane_recover_clue", "resolve_hand_limit_discard"):
        u = a["cardUid"]
        a["cardUid"] = _clue_town_from_uid(u) or u
    elif t == "resolve_tsathoggua":
        items = sorted(
            (d["investigatorId"], _clue_town_from_uid(d["cardUid"]) or d["cardUid"])
            for d in a["discards"]
        )
        a["discards"] = items
    elif t == "play_relic":
        p = dict(a["payload"])
        rid = p["relicId"]
        if rid == "beacon_lamp" and p.get("mode") == "cultists":
            p["targets"] = sorted(p["targets"])
        elif rid == "mariners_sandglass" and p.get("cardUid") is not None:
            u = p["cardUid"]
            p["cardUid"] = _clue_town_from_uid(u) or u
        elif rid == "binnacle_mirror" and "myClueUid" in p:
            p["myClueUid"] = _clue_town_from_uid(p["myClueUid"]) or p["myClueUid"]
            p["theirClueUid"] = _clue_town_from_uid(p["theirClueUid"]) or p["theirClueUid"]
        a["payload"] = p
    return a


def _find_matching_legal_idx(env: SingleEnvV2, action: dict[str, Any]) -> int | None:
    st = env.bufs.state_i16[0]
    act_p = int(st[S_ACTIVE_PLAYER])
    active_role = ROLE_IDS[int(st[O_INV + act_p * INV_STRIDE + I_ROLE])]
    ts_acts = env.get_ts_actions()

    # 1. Exact match first
    for i, cand in enumerate(ts_acts):
        if cand == action:
            return i

    # 2. Canonical normalized match (unordered pairs / same-town Clue UIDs / optional actorId)
    norm_target = _normalize_action_for_match(action, active_role)
    for i, cand in enumerate(ts_acts):
        if _normalize_action_for_match(cand, active_role) == norm_target:
            return i
    return None


# ---------------------------------------------------------------------------
# 1. Static 2016 Primary-Source Catalog, Graph & Setup Conformance
# ---------------------------------------------------------------------------

def test_static_2016_spec() -> None:
    s = SPEC["setup"]
    assert TOTAL_CULTIST_SUPPLY == s["cultistSupply"]
    assert TOTAL_SHOGGOTH_SUPPLY == s["shoggothSupply"]
    assert STARTING_SANITY == s["startingSanity"]
    assert MAX_SANITY == s["maxSanity"]
    assert MAX_CULTISTS_PER_LOC == s["maxCultistsPerLocation"]
    assert list(int(x) for x in SUMMONING_RATE_TRACK) == list(s["summoningRateByRevealedCount"])

    # Sanity die 6 faces
    die_counts = Counter(int(x) for x in SANITY_DIE_FACES_6)
    for face_name, expected_cnt in s["sanityDieFaces"].items():
        assert die_counts[DIE_FACE_STR_TO_CODE[face_name]] == expected_cnt

    # Difficulties & Player counts
    for d_idx, diff_name in enumerate(("introductory", "standard", "expert")):
        cfg = s["difficulties"][diff_name]
        assert int(DIFF_CLUES_REMOVED_PER_TOWN[d_idx]) == cfg["cluesRemovedPerTown"]
        assert 4 * (11 - int(DIFF_CLUES_REMOVED_PER_TOWN[d_idx])) == cfg["totalClues"]

    for pc_str, cfg in s["playerCounts"].items():
        pc = int(pc_str)
        assert int(PC_STARTING_HAND[pc]) == cfg["startingHandSize"]
        assert int(PC_RELICS_IN_DECK[pc]) == cfg["relicsInPlayerDeck"]
        assert 12 - int(PC_RELICS_IN_DECK[pc]) == cfg["relicsInReserve"]
        assert int(PC_SHUDDE_MELL_LOSS[pc]) == cfg["shuddeMellSanityLoss"]
        assert int(PC_TSATHOGGUA_DISCARD[pc]) == cfg["tsathogguaDiscardCount"]

    # 4 Towns
    assert len(SPEC["towns"]) == 4 and len(TOWN_IDS) == 4
    for t_row in SPEC["towns"]:
        t = TOWN_TO_IDX[t_row["id"]]
        assert LOCATION_IDS[int(GATE_LOCS[t])] == t_row["gateLocationId"]
        actual_conn = sorted(TOWN_IDS[j] for j in range(4) if int(TOWN_CONNECTED[t, j]) != 0)
        assert actual_conn == sorted(t_row["connectedTowns"])

    # 24 Locations & exact 8 Shoggoth-move icons (2/town, 0 on Gates)
    assert len(SPEC["locations"]) == 24 and len(LOCATION_IDS) == 24
    icons_by_town = Counter()
    for l_row in SPEC["locations"]:
        loc = LOC_TO_IDX[l_row["id"]]
        assert TOWN_IDS[int(LOC_TOWN[loc])] == l_row["town"]
        assert bool(LOC_IS_GATE[loc]) == l_row["isGate"]
        assert bool(LOC_IS_BUS_STOP[loc]) == l_row["isBusStop"]
        assert bool(LOC_IS_SANCTUARY[loc]) == l_row["isSanctuary"]
        assert (loc == START_LOC) == l_row["isStart"]
        assert bool(LOC_HAS_SHOGGOTH_ICON[loc]) == l_row["hasShoggothMoveIcon"]
        if l_row["hasShoggothMoveIcon"]:
            assert not l_row["isGate"]
            icons_by_town[l_row["town"]] += 1
    assert sum(icons_by_town.values()) == 8
    assert dict(icons_by_town) == {"portland": 2, "bangor": 2, "eastport": 2, "bar_harbor": 2}

    # Exact 31 undirected edges & degree distribution [4x3, 3x9, 2x11, 1x1]
    spec_edges = {tuple(sorted((e["from"], e["to"]))) for e in SPEC["edges"]}
    py_edges = {
        tuple(sorted((LOCATION_IDS[u], LOCATION_IDS[v])))
        for u in range(24)
        for v in range(u + 1, 24)
        if int(ADJ_MATRIX[u, v]) != 0
    }
    assert len(spec_edges) == 31 and py_edges == spec_edges
    deg_hist = {str(k): v for k, v in Counter(int(ADJ_DEG[i]) for i in range(24)).items()}
    assert deg_hist == SPEC["expectedDegreeDistribution"]

    # 7 Investigators
    assert len(SPEC["investigators"]) == 7
    for inv_row in SPEC["investigators"]:
        r = ROLE_TO_IDX[inv_row["id"]]
        assert int(ROLE_SANE_MAX_ACTIONS[r]) == inv_row["saneMaxActions"]
        assert int(ROLE_INSANE_MAX_ACTIONS[r]) == inv_row["insaneMaxActions"]
        assert int(ROLE_SANE_HAND_LIMIT[r]) == inv_row["saneHandLimit"]
        assert int(ROLE_INSANE_HAND_LIMIT[r]) == inv_row["insaneHandLimit"]

    # 12 Old Ones
    assert len(SPEC["oldOnes"]) == 12
    for oo_row in SPEC["oldOnes"]:
        oid = OLD_ONE_TO_IDX[oo_row["id"]]
        assert int(OLD_ONE_KIND[oid]) == OO_KIND_STR_TO_INT[oo_row["kind"]]

    # 12 Relics
    assert len(SPEC["relics"]) == 12
    for rel_row in SPEC["relics"]:
        rid = RELIC_TO_IDX[rel_row["id"]]
        assert bool(RELIC_REQUIRES_SANITY_ROLL[rid]) == rel_row["requiresSanityRoll"]
        assert bool(RELIC_ACTIONS_PHASE_ONLY[rid]) == rel_row["actionsPhaseOnly"]

    # Rulebook p.10 Shoggoth pathfinding examples
    env = _make_clean_env(["investigator", "physician"])
    st = env.bufs.state_i16[0]
    cands = np.empty(6, dtype=np.int16)
    for ex in SPEC["rulebookPathExamples"]:
        for t in range(4):
            st[O_GATE_SEALED + t] = 1 if TOWN_IDS[t] in ex["sealedTowns"] else 0
        on_gate, dist, n_cands = _get_shoggoth_next_steps(st, LOC_TO_IDX[ex["from"]], cands)
        assert not on_gate
        assert int(dist) == int(ex["expectedDistance"])
        actual_steps = sorted(LOCATION_IDS[int(cands[i])] for i in range(int(n_cands)))
        assert actual_steps == sorted(ex["expectedNextSteps"])

    # Setup invariants (2P/3P/4P + Magician +1 Reserve Relic)
    for roles, diff, exp_hand, exp_res, exp_clues in (
        (["investigator", "physician"], "introductory", 4, 8, 44),
        (["investigator", "physician", "slayer"], "standard", 3, 7, 40),
        (["investigator", "physician", "slayer", "chauffeur"], "expert", 2, 6, 36),
    ):
        e = SingleEnvV2(difficulty=diff, player_count=len(roles), seed=201601, roles=roles, auto_advance_forced=False)
        e.reset()
        s0 = e.bufs.state_i16[0]
        assert int(s0[O_OO_ID + 6]) == OO_CTHULHU
        assert int(s0[S_CULTIST_SUPPLY]) == 14
        assert int(s0[S_SHOGGOTH_SUPPLY]) == 2
        assert int(s0[S_SDISC_LEN]) == 7 and int(s0[S_SDECK_LEN]) == 17
        assert int(s0[S_RESERVE_LEN]) == exp_res
        clues = sum(1 for i in range(int(s0[S_PDECK_LEN])) if int(s0[O_PDECK + i]) < RELIC_CARD_BASE)
        for p in range(len(roles)):
            po = O_INV + p * INV_STRIDE
            assert int(s0[po + I_HAND_LEN]) == exp_hand
            clues += sum(1 for i in range(exp_hand) if int(s0[po + I_HAND + i]) < RELIC_CARD_BASE)
        assert clues == exp_clues

    mag = SingleEnvV2(difficulty="standard", player_count=2, seed=201602, roles=["illusionist", "physician"], auto_advance_forced=False)
    mag.reset()
    assert int(mag.bufs.state_i16[0, O_INV + I_HAND_LEN]) == 5
    assert int(mag.bufs.state_i16[0, S_RESERVE_LEN]) == 7


# ---------------------------------------------------------------------------
# 2. All 93 Declarative State-Machine Transition Cases (`canonical-2016.json`)
# ---------------------------------------------------------------------------

def test_declarative_cases_2016() -> None:
    cases: list[dict[str, Any]] = SPEC["cases"]
    assert len(cases) >= 75

    for tc in cases:
        cid = tc["id"]
        given = tc["given"]
        players: list[str] = list(given["players"])
        role_to_p = {r: i for i, r in enumerate(players)}
        env = _build_env_from_given(given)
        st = env.bufs.state_i16[0]

        for s_idx, step in enumerate(tc["steps"]):
            resolved = _resolve_placeholders(step["action"], st, players)
            match_idx = _find_matching_legal_idx(env, resolved)
            if step.get("expectIllegal", False):
                assert match_idx is None, (
                    f"[{cid}] step {s_idx}: expected ILLEGAL action {resolved}, "
                    f"but found legal match at idx={match_idx}"
                )
            else:
                assert match_idx is not None, (
                    f"[{cid}] step {s_idx}: expected LEGAL action {resolved}, "
                    f"but not found in legal actions ({len(env.get_ts_actions())}): {env.get_ts_actions()[:8]}"
                )
                env.step(match_idx)

        exp = tc["expect"]
        if "outcomeStatus" in exp:
            oc_map = {OUTCOME_ONGOING: "ongoing", OUTCOME_WON: "won", OUTCOME_LOST: "lost"}
            assert oc_map[int(st[S_OUTCOME])] == exp["outcomeStatus"], f"[{cid}] outcomeStatus mismatch"
        if "lossReason" in exp:
            if exp["lossReason"] is None:
                assert int(st[S_OUTCOME]) != OUTCOME_LOST, f"[{cid}] expected not lost"
            else:
                assert int(st[S_OUTCOME]) == OUTCOME_LOST, f"[{cid}] expected lost"
                assert LOSS_REASONS[int(st[S_LOSS_REASON]) - 1] == exp["lossReason"], f"[{cid}] lossReason mismatch"
        if "turnPhase" in exp:
            assert PHASE_INT_TO_STR[int(st[S_TURN_PHASE])] == exp["turnPhase"], f"[{cid}] turnPhase mismatch"
        if "turnNumber" in exp:
            assert int(st[S_TURN_NUMBER]) == int(exp["turnNumber"]), f"[{cid}] turnNumber mismatch"
        if "activePlayerIndex" in exp:
            assert int(st[S_ACTIVE_PLAYER]) == int(exp["activePlayerIndex"]), f"[{cid}] activePlayerIndex mismatch"
        if "actionsRemaining" in exp:
            assert int(st[S_ACTIONS_REM]) == int(exp["actionsRemaining"]), f"[{cid}] actionsRemaining mismatch"
        if "actionsTakenThisTurn" in exp:
            assert int(st[S_ACTIONS_TAKEN]) == int(exp["actionsTakenThisTurn"]), f"[{cid}] actionsTakenThisTurn mismatch"
        if "bonusActionsThisTurn" in exp:
            assert int(st[S_BONUS_ACTIONS]) == int(exp["bonusActionsThisTurn"]), f"[{cid}] bonusActionsThisTurn mismatch"
        if "topPromptKind" in exp:
            assert int(st[S_PROMPT_LEN]) > 0, f"[{cid}] expected prompt {exp['topPromptKind']}, queue empty"
            assert PROMPT_INT_TO_STR[int(st[O_PROMPT])] == exp["topPromptKind"], f"[{cid}] topPromptKind mismatch"
        if "promptQueueLength" in exp:
            assert int(st[S_PROMPT_LEN]) == int(exp["promptQueueLength"]), f"[{cid}] promptQueueLength mismatch"
        if "cultistSupply" in exp:
            assert int(st[S_CULTIST_SUPPLY]) == int(exp["cultistSupply"]), f"[{cid}] cultistSupply mismatch"
        if "shoggothSupply" in exp:
            assert int(st[S_SHOGGOTH_SUPPLY]) == int(exp["shoggothSupply"]), f"[{cid}] shoggothSupply mismatch"
        if "azathothRemovedCultists" in exp:
            assert int(st[S_AZATHOTH_REM]) == int(exp["azathothRemovedCultists"]), f"[{cid}] azathothRemovedCultists mismatch"
        if "revealedOldOnes" in exp:
            assert int(_revealed_oo_count(st)) == int(exp["revealedOldOnes"]), f"[{cid}] revealedOldOnes mismatch"
        if "canceledOldOnes" in exp:
            actual_canc = [OLD_ONE_IDS[int(st[O_OO_ID + s])] for s in range(7) if int(st[O_OO_CANC + s]) != 0]
            assert actual_canc == list(exp["canceledOldOnes"]), f"[{cid}] canceledOldOnes mismatch"
        if "knownTopDeckLength" in exp:
            assert int(st[S_FOLIO_KNOWN_LEN]) == int(exp["knownTopDeckLength"]), f"[{cid}] knownTopDeckLength mismatch"
        if "strongboxActive" in exp:
            assert (int(st[S_STRONGBOX_OWNER]) >= 0) == bool(exp["strongboxActive"]), f"[{cid}] strongboxActive mismatch"
        if "cultists" in exp:
            for loc_str, cnt in exp["cultists"].items():
                assert int(st[O_CULTISTS + LOC_TO_IDX[loc_str]]) == int(cnt), f"[{cid}] cultists[{loc_str}] mismatch"
        if "shoggoths" in exp:
            for loc_str, cnt in exp["shoggoths"].items():
                assert int(st[O_SHOGGOTHS + LOC_TO_IDX[loc_str]]) == int(cnt), f"[{cid}] shoggoths[{loc_str}] mismatch"
        if "gates" in exp:
            for town_str, g_exp in exp["gates"].items():
                t = TOWN_TO_IDX[town_str]
                if "sealed" in g_exp:
                    assert bool(st[O_GATE_SEALED + t]) == bool(g_exp["sealed"]), f"[{cid}] gates[{town_str}].sealed"
                if "warded" in g_exp:
                    assert bool(st[O_GATE_WARDED + t]) == bool(g_exp["warded"]), f"[{cid}] gates[{town_str}].warded"
        if "investigators" in exp:
            for role_id, inv_exp in exp["investigators"].items():
                po = O_INV + role_to_p[role_id] * INV_STRIDE
                if "locationId" in inv_exp:
                    assert LOCATION_IDS[int(st[po + I_LOC])] == inv_exp["locationId"], f"[{cid}] {role_id}.locationId"
                if "sanity" in inv_exp:
                    assert int(st[po + I_SANITY]) == int(inv_exp["sanity"]), f"[{cid}] {role_id}.sanity"
                if "isInsane" in inv_exp:
                    assert bool(st[po + I_INSANE]) == bool(inv_exp["isInsane"]), f"[{cid}] {role_id}.isInsane"
                if "handSize" in inv_exp:
                    assert int(st[po + I_HAND_LEN]) == int(inv_exp["handSize"]), f"[{cid}] {role_id}.handSize"
        if "legalActionTypesExclude" in exp:
            legal_types = {a["type"] for a in env.get_ts_actions()}
            for forbidden in exp["legalActionTypesExclude"]:
                assert forbidden not in legal_types, f"[{cid}] forbidden legal action type '{forbidden}' present"


def test_fix05_and_fix10_enumerations() -> None:
    # Fix #5: Insane Occultist swap-chain touching 3-Cultist space enumerated
    env = _build_env_from_given({
        "players": ["esotericist", "physician"],
        "cultists": {"union_station": 1, "observatory_hill": 3},
        "shoggoths": {},
        "actionsRemaining": 3,
        "investigators": {"esotericist": {"sanity": 0, "isInsane": True}},
    })
    acts = env.get_ts_actions()
    assert any(
        a["type"] == "esotericist_insane_move_cultists"
        and len(a["moves"]) == 2
        and {"from": "union_station", "to": "observatory_hill"} in a["moves"]
        and {"from": "observatory_hill", "to": "portland_head_light"} in a["moves"]
        for a in acts
    ), "Fix #5: swap-chain move missing from legal actions"

    # Fix #10: Beacon Lamp spread-purge 4-hotspot bundle enumerated
    env2 = _build_env_from_given({
        "players": ["investigator", "physician"],
        "cultists": {
            "union_station": 3,
            "observatory_hill": 3,
            "old_port_precinct": 3,
            "kenduskeag_cafe": 3,
        },
        "shoggoths": {},
        "hands": {"investigator": ["relic:beacon_lamp"], "physician": ["clue:bangor"]},
    })
    acts2 = env2.get_ts_actions()
    assert any(
        a["type"] == "play_relic"
        and a["payload"]["relicId"] == "beacon_lamp"
        and a["payload"].get("mode") == "cultists"
        and len(set(a["payload"]["targets"])) == 4
        for a in acts2
    ), "Fix #10: Beacon Lamp 4-hotspot spread purge missing from legal actions"


def test_between_dread_rising_free_relic_pingpong_bounded() -> None:
    """Regression: 120 free Illusionist Relic ping-pong trades in between_dread_rising.

    Verifies:
    - Contiguous `CONT_CHECK_HAND_LIMIT` deduplication keeps `S_CONT_LEN <= 5`
      (zero `O_CONT` overflow into adjacent `state_i16[e+1]` or heap end `e=N-1`).
    - Zero OOB indices across every column of all 9 V2 categorical tensors.
    - Clean exit via `ACT_CONTINUE_AFTER_DREAD_RISING` afterward.
    - `MAX_HAND = 24` safely absorbs >= 18 temporary cards inside `between_dread_rising`
      without corrupting adjacent investigator state.
    """
    from rl.sim.catalog import (
        ACT_ADVANCE_DRAW,
        ACT_CONTINUE_AFTER_DREAD_RISING,
        ACT_GIVE_RELIC,
        ACT_TAKE_RELIC,
        OO_NYARLATHOTEP,
        OO_YIG,
        ROLE_ILLUSIONIST,
    )
    from rl.sim.engine import (
        MAX_HAND,
        S_CONT_LEN,
        S_NUM_PLAYERS,
        S_PDECK_LEN,
        S_PROMPT_LEN,
        refresh_and_advance_row,
    )
    from rl.sim.featurizer_v2 import (
        ACT_CAT_V2_VOCABS,
        FOLIO_CAT_VOCABS,
        GLOBAL_CAT_VOCABS,
        HAND_CAT_VOCABS,
        INV_CAT_VOCABS,
        LOC_CAT_VOCABS,
        OO_CAT_VOCABS,
        PDISC_CAT_VOCABS,
        RELIC_CAT_VOCABS,
    )
    from rl.sim.vec_env import BatchEnvV2

    vocabs = {
        "loc_cat": LOC_CAT_VOCABS,
        "inv_cat": INV_CAT_VOCABS,
        "oo_cat": OO_CAT_VOCABS,
        "relic_cat": RELIC_CAT_VOCABS,
        "folio_cat": FOLIO_CAT_VOCABS,
        "hand_cat": HAND_CAT_VOCABS,
        "pdisc_cat": PDISC_CAT_VOCABS,
        "global_cat": GLOBAL_CAT_VOCABS,
        "act_cat": ACT_CAT_V2_VOCABS,
    }

    # Test BOTH env 0 (adjacent to env 1) AND env 2 (last env in buffer, heap boundary!)
    env = BatchEnvV2(
        num_envs=3,
        difficulties=("standard",),
        player_counts=(4,),
        seed=2027,
        auto_advance_forced=True,
    )
    env.reset()

    for target_e in (0, 2):
        st = env.bufs.state_i16[target_e]
        st[O_CULTISTS : O_CULTISTS + 24] = 0
        st[O_SHOGGOTHS : O_SHOGGOTHS + 24] = 0
        st[O_OO_ID + 0] = OO_NYARLATHOTEP
        st[O_OO_ID + 1] = OO_YIG
        st[O_OO_REV : O_OO_REV + 7] = 0
        st[O_INV + 0 * INV_STRIDE + I_ROLE] = ROLE_ILLUSIONIST
        st[O_INV + 0 * INV_STRIDE + I_INSANE] = 0
        st[O_INV + 0 * INV_STRIDE + I_LOC] = 0
        st[O_INV + 1 * INV_STRIDE + I_LOC] = 0
        st[O_INV + 0 * INV_STRIDE + I_HAND + 0] = RELIC_CARD_BASE + 0
        st[O_INV + 0 * INV_STRIDE + I_HAND_LEN] = 1
        st[O_INV + 1 * INV_STRIDE + I_HAND_LEN] = 0
        st[O_PDECK + 0] = DREAD_CARD_BASE + 0
        st[O_PDECK + 1] = DREAD_CARD_BASE + 1
        st[S_PDECK_LEN] = max(int(st[S_PDECK_LEN]), 10)
        st[S_TURN_PHASE] = PHASE_DRAW
        st[S_ACTIONS_REM] = 0
        rng, cnt = refresh_and_advance_row(
            st, env.bufs.rng_state[target_e], env.bufs.legal_actions[target_e], False
        )
        env.bufs.rng_state[target_e] = rng
        env.bufs.legal_counts[target_e] = cnt

    # Advance draw on envs 0 and 2 to open PROMPT_BETWEEN_DREAD_RISING
    acts = np.zeros(3, dtype=np.int32)
    for target_e in (0, 2):
        la = env.bufs.legal_actions[target_e]
        cnt = int(env.bufs.legal_counts[target_e])
        adv = [i for i in range(cnt) if int(la[i, 0]) == ACT_ADVANCE_DRAW]
        assert adv, f"env {target_e} missing ACT_ADVANCE_DRAW"
        acts[target_e] = adv[0]
    obs, *_ = env.step(acts)

    for target_e in (0, 2):
        st = env.bufs.state_i16[target_e]
        assert int(st[S_PROMPT_LEN]) > 0 and int(st[O_PROMPT]) == PROMPT_BETWEEN_DREAD_RISING

    # Execute 120 consecutive free Relic ping-pong trades on BOTH env 0 and env 2!
    for step in range(120):
        acts = np.zeros(3, dtype=np.int32)
        for target_e in (0, 2):
            la = env.bufs.legal_actions[target_e]
            cnt = int(env.bufs.legal_counts[target_e])
            tr = [
                i
                for i in range(cnt)
                if int(la[i, 0]) in (ACT_GIVE_RELIC, ACT_TAKE_RELIC)
            ]
            assert tr, f"step {step}: env {target_e} lost free Relic trade"
            acts[target_e] = tr[0]
        obs, *_ = env.step(acts)

        for target_e in (0, 2):
            cl = int(env.bufs.state_i16[target_e, S_CONT_LEN])
            assert cl <= 5, f"step {step}: env {target_e} S_CONT_LEN={cl} exceeded bound 5"
        assert int(env.bufs.state_i16[1, S_NUM_PLAYERS]) == 4, "Adjacent env 1 corrupted!"

        for key, vlist in vocabs.items():
            arr = obs[key]
            for col, hi in enumerate(vlist):
                sub = arr[..., col]
                mn, mx = int(sub.min()), int(sub.max())
                assert 0 <= mn and mx < hi, (
                    f"step {step}: OOB {key}[..., {col}] min={mn} max={mx} expected=[0..{hi - 1}]"
                )

    # Cleanly exit PROMPT_BETWEEN_DREAD_RISING on envs 0 and 2
    acts = np.zeros(3, dtype=np.int32)
    for target_e in (0, 2):
        la = env.bufs.legal_actions[target_e]
        cnt = int(env.bufs.legal_counts[target_e])
        cont_idx = [i for i in range(cnt) if int(la[i, 0]) == ACT_CONTINUE_AFTER_DREAD_RISING]
        assert cont_idx, f"env {target_e} missing ACT_CONTINUE_AFTER_DREAD_RISING"
        acts[target_e] = cont_idx[0]
    env.step(acts)

    # Verify MAX_HAND = 24 can safely absorb 18+ temporary cards without corrupting next player
    assert MAX_HAND == 24
    st0 = env.bufs.state_i16[0]
    orig_p1_role = int(st0[O_INV + 1 * INV_STRIDE + I_ROLE])
    orig_p0_hlen = int(st0[O_INV + 0 * INV_STRIDE + I_HAND_LEN])
    for extra in range(18 - orig_p0_hlen):
        st0[O_INV + 0 * INV_STRIDE + I_HAND + orig_p0_hlen + extra] = extra
    st0[O_INV + 0 * INV_STRIDE + I_HAND_LEN] = 18
    assert int(st0[O_INV + 1 * INV_STRIDE + I_ROLE]) == orig_p1_role


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_static_2016_spec()
    t1 = time.perf_counter()
    test_declarative_cases_2016()
    test_fix05_and_fix10_enumerations()
    test_between_dread_rising_free_relic_pingpong_bounded()
    t2 = time.perf_counter()
    print(
        f"[PASS] Formal 2016 Conformance Spec ({len(SPEC['cases'])} declarative cases + full static spec + Fix #5/#10 + O_CONT ping-pong regression): "
        f"static={t1 - t0:.2f}s, cases={t2 - t1:.2f}s, total={t2 - t0:.2f}s!"
    )
