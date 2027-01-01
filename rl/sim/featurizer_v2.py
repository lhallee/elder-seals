"""V2 Structured Entity-Token & Hidden-Full-State Numba Featurizer for Elder Seals.

Provides two STRICTLY SEPARATED batch encoders:
1. `featurize_public_v2_batch` (`encode_public_v2_batch_kernel`):
   Strictly public table information only (Zero hidden-deck or unrevealed-Old-One
   leakage). Used by `FlagshipPublicTransformer` (Flagship-L) and `CPUStudentV2`.
2. `featurize_full_v2_batch` (`encode_full_v2_batch_kernel`):
   Full hidden deck order (`playerDeck`, `summoningDeck`), unmasked `oldOneTrack`,
   hidden Relic placement (`relicReserve` / `playerDeck`), and exact hidden lookahead
   scalars. Used ONLY by `FullStateCriticV2` (Asymmetric Actor-Critic PPO) and
   `OmniscientOracleV2` (Upper-Bound & Turn-0 Winnability Oracle).

Also exports static graph topology arrays (`ALL_PAIRS_DIST`, `ADJ_MATRIX`,
`LOC_TOWN`) for Graphormer shortest-path attention bias and Maine Graph Conv.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .catalog import (
    ACT_CORRESPONDENT_BUS_HOP,
    ACT_CORRESPONDENT_INSANE_RECOVER_CLUE,
    ACT_DEFEAT_CULTIST,
    ACT_DEFEAT_SHOGGOTH,
    ACT_END_ACTIONS,
    ACT_ESOTERICIST_INSANE_MOVE_CULTISTS,
    ACT_ESOTERICIST_MOVE_CULTIST,
    ACT_ESOTERICIST_MOVE_SHOGGOTH,
    ACT_GIVE_CLUE,
    ACT_GIVE_RELIC,
    ACT_PLAY_RELIC,
    ACT_RESOLVE_ATLACH_NACHA,
    ACT_RESOLVE_FOLIO_ORDER,
    ACT_RESOLVE_HAND_LIMIT_DISCARD,
    ACT_RESOLVE_INSANE_SANCTUARY,
    ACT_RESOLVE_SHOGGOTH_TIE_BREAK,
    ACT_RESOLVE_SHUDDE_MELL,
    ACT_RESOLVE_TSATHOGGUA,
    ACT_SEAL_GATE,
    ACT_TAKE_BUS,
    ACT_TAKE_CLUE,
    ACT_TAKE_RELIC,
    ACT_USE_GATE,
    ACT_WALK,
    ACTION_TYPE_PAD,
    ADJ_MATRIX,
    ALL_PAIRS_DIST,
    DIFF_CLUES_REMOVED_PER_TOWN,
    DREAD_CARD_BASE,
    GATE_LOCS,
    LOC_HAS_SHOGGOTH_ICON,
    LOC_IS_BUS_STOP,
    LOC_IS_GATE,
    LOC_IS_SANCTUARY,
    LOC_PAD,
    LOC_TOWN,
    MAX_SANITY,
    NUM_ACTION_TYPES,
    OLD_ONE_UNREVEALED,
    OO_ATLACH_NACHA,
    OO_AZATHOTH,
    OO_DAGON,
    OO_HASTUR,
    OO_ITHAQUA,
    OO_SHUDDE_MELL,
    OO_TSATHOGGUA,
    OO_YIG,
    OUTCOME_ONGOING,
    OUTCOME_WON,
    PHASE_ACTIONS,
    PLAYER_REL_PAD,
    PROMPT_BETWEEN_DREAD_RISING,
    PROMPT_BOWDOIN_FOLIO,
    PROMPT_HAND_LIMIT,
    PROMPT_SHUDDE_MELL,
    PROMPT_TSATHOGGUA,
    REL_BEACON_LAMP,
    REL_BINNACLE_MIRROR,
    REL_FOG_BELL_CHIME,
    REL_GRANITE_WARD_STONE,
    REL_MARINERS_SANDGLASS,
    REL_SCRIMSHAW_IDOL,
    REL_SIGIL_OF_LENG,
    REL_SILVER_HARBOR_KEY,
    RELIC_ACTIONS_PHASE_ONLY,
    RELIC_CARD_BASE,
    RELIC_PAD,
    RELIC_REQUIRES_SANITY_ROLL,
    ROLE_ILLUSIONIST,
    ROLE_INVESTIGATOR,
    ROLE_PAD,
    ROLE_SLAYER,
    START_LOC,
    TOWN_PAD,
)
from .engine import (
    EnvBuffers,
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
    O_CULTISTS,
    O_DREAD_DRAW_AT,
    O_FOLIO_KNOWN,
    O_GATE_SEALED,
    O_GATE_WARDED,
    O_OO_CANC,
    O_OO_ID,
    O_OO_REV,
    O_PDECK,
    O_PDISC,
    O_PDISC_SEG,
    O_PROMPT,
    O_REM_RELICS,
    O_RESERVE,
    O_SDECK,
    O_SDISC,
    O_SHOGGOTHS,
    O_WAVE_DEPTH,
    O_WAVE_STEP,
    S_ACTIONS_REM,
    S_ACTIVE_PLAYER,
    S_AZATHOTH_REM,
    S_CULTIST_SUPPLY,
    S_DIFF,
    S_DREAD_DRAWS_LEN,
    S_EPISODE_STEPS,
    S_FIRST_ACTION,
    S_FOLIO_DRAW_AT,
    S_FOLIO_KNOWN_LEN,
    S_GATE_DISCOUNT,
    S_GATES_TO_WIN,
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
    S_STRONGBOX_ENDED,
    S_STRONGBOX_OWN_TURN,
    S_STRONGBOX_OWNER,
    S_TURN_NUMBER,
    S_TURN_PHASE,
    _current_summon_rate,
    _dist_to_open_gate,
    _hand_limit,
    _inv_off,
    _revealed_oo_count,
    apply_action_row,
    create_game_row,
    pick_random_roles,
    refresh_and_advance_row,
)
from .featurizer import (
    _best_open_gate_for_player,
    _compute_dread_outlook,
    _eval_conc,
    _prompt_owner,
    _rel_player,
    compute_potential_row,
)

# ---------------------------------------------------------------------------
# Locked V2 Schema Constants & Vocabulary Sizes
# ---------------------------------------------------------------------------

NUM_CARD_TYPES = 18  # 0..3 town clues, 4..15 relics, 16 dread rising, 17 PAD
CARD_TYPE_DREAD = 16
CARD_TYPE_PAD = 17

LOC_CAT_DIM = 5
LOC_CAT_VOCABS: tuple[int, ...] = (24, 4, 6, 25, 2)
LOC_DENSE_DIM = 16

INV_CAT_DIM = 5
INV_CAT_VOCABS: tuple[int, ...] = (8, 25, 5, 4, 25)
INV_DENSE_DIM = 20

OO_CAT_DIM = 2
OO_CAT_VOCABS: tuple[int, ...] = (7, 13)
OO_DENSE_DIM = 3

RELIC_CAT_DIM = 2
RELIC_CAT_VOCABS: tuple[int, ...] = (12, 8)
RELIC_DENSE_DIM = 3

FOLIO_MAX_LEN = 4
FOLIO_CAT_DIM = 2
FOLIO_CAT_VOCABS: tuple[int, ...] = (NUM_CARD_TYPES, 4)

HAND_MAX_LEN = 32
HAND_CAT_DIM = 2
HAND_CAT_VOCABS: tuple[int, ...] = (NUM_CARD_TYPES, 5)
HAND_DENSE_DIM = 4

PDISC_MAX_LEN = 60
PDISC_CAT_DIM = 3
PDISC_CAT_VOCABS: tuple[int, ...] = (NUM_CARD_TYPES, 60, 5)

GLOBAL_CAT_DIM = 4
GLOBAL_CAT_VOCABS: tuple[int, ...] = (3, 3, 16, 5)
GLOBAL_DENSE_DIM = 44

ACT_CAT_V2_DIM = 8
ACT_CAT_V2_VOCABS: tuple[int, ...] = (NUM_ACTION_TYPES, 25, 5, 5, 8, 13, 13, 25)
ACT_DENSE_V2_DIM = 20

# Exact named column indices for downstream trainers & tactical shaping
ACT_DENSE_CULTISTS_REMOVED_IDX = 3
ACT_DENSE_SHOGGOTHS_REMOVED_IDX = 4
ACT_DENSE_IS_GATE_SEAL_IDX = 5
ACT_DENSE_CLUE_CONC_DELTA_IDX = 11
ACT_DENSE_IS_FREE_ACTION_IDX = 12
ACT_DENSE_IS_NOOP_OR_PASS_IDX = 13
ACT_DENSE_CARD_TYPE_NORM_IDX = 18
ACT_DENSE_IS_FREE_RELIC_TRADE_IDX = 19

GLOBAL_DENSE_CULTIST_SUPPLY_IDX = 2
GLOBAL_DENSE_TURN_NORM_IDX = 29

# Full-state hidden dims
HIDDEN_PDECK_MAX_LEN = 56
HIDDEN_PDECK_CAT_DIM = 2
HIDDEN_PDECK_CAT_VOCABS: tuple[int, ...] = (NUM_CARD_TYPES, 56)

HIDDEN_SDECK_MAX_LEN = 24
HIDDEN_SDECK_CAT_DIM = 2
HIDDEN_SDECK_CAT_VOCABS: tuple[int, ...] = (25, 24)

HIDDEN_RELIC_META_DIM = 3
HIDDEN_GLOBAL_DIM = 16

__all__ = [
    "ALL_PAIRS_DIST",
    "ADJ_MATRIX",
    "LOC_TOWN",
    "NUM_CARD_TYPES",
    "CARD_TYPE_DREAD",
    "CARD_TYPE_PAD",
    "LOC_CAT_DIM",
    "LOC_CAT_VOCABS",
    "LOC_DENSE_DIM",
    "INV_CAT_DIM",
    "INV_CAT_VOCABS",
    "INV_DENSE_DIM",
    "OO_CAT_DIM",
    "OO_CAT_VOCABS",
    "OO_DENSE_DIM",
    "RELIC_CAT_DIM",
    "RELIC_CAT_VOCABS",
    "RELIC_DENSE_DIM",
    "FOLIO_MAX_LEN",
    "FOLIO_CAT_DIM",
    "FOLIO_CAT_VOCABS",
    "HAND_MAX_LEN",
    "HAND_CAT_DIM",
    "HAND_CAT_VOCABS",
    "HAND_DENSE_DIM",
    "PDISC_MAX_LEN",
    "PDISC_CAT_DIM",
    "PDISC_CAT_VOCABS",
    "GLOBAL_CAT_DIM",
    "GLOBAL_CAT_VOCABS",
    "GLOBAL_DENSE_DIM",
    "ACT_CAT_V2_DIM",
    "ACT_CAT_V2_VOCABS",
    "ACT_DENSE_V2_DIM",
    "ACT_DENSE_CULTISTS_REMOVED_IDX",
    "ACT_DENSE_SHOGGOTHS_REMOVED_IDX",
    "ACT_DENSE_IS_GATE_SEAL_IDX",
    "ACT_DENSE_CLUE_CONC_DELTA_IDX",
    "ACT_DENSE_IS_FREE_ACTION_IDX",
    "ACT_DENSE_IS_NOOP_OR_PASS_IDX",
    "ACT_DENSE_CARD_TYPE_NORM_IDX",
    "ACT_DENSE_IS_FREE_RELIC_TRADE_IDX",
    "GLOBAL_DENSE_CULTIST_SUPPLY_IDX",
    "GLOBAL_DENSE_TURN_NORM_IDX",
    "HIDDEN_PDECK_MAX_LEN",
    "HIDDEN_PDECK_CAT_DIM",
    "HIDDEN_PDECK_CAT_VOCABS",
    "HIDDEN_SDECK_MAX_LEN",
    "HIDDEN_SDECK_CAT_DIM",
    "HIDDEN_SDECK_CAT_VOCABS",
    "HIDDEN_RELIC_META_DIM",
    "HIDDEN_GLOBAL_DIM",
    "featurize_public_v2_row",
    "featurize_actions_v2_row",
    "featurize_full_v2_row",
    "encode_public_v2_batch_kernel",
    "encode_full_v2_batch_kernel",
    "step_batch_v2_kernel",
    "featurize_public_v2_batch",
    "featurize_full_v2_batch",
    "featurize_public_v2_single",
    "featurize_full_v2_single",
]


@njit(cache=True, inline="always")
def _card_id_to_type(cid: int) -> int:
    if cid < 0:
        return CARD_TYPE_PAD
    if cid < RELIC_CARD_BASE:
        return cid // 11
    if cid < DREAD_CARD_BASE:
        return 4 + (cid - RELIC_CARD_BASE)
    return CARD_TYPE_DREAD


# ---------------------------------------------------------------------------
# Public-Info V2 Row Encoder (ZERO Hidden-Information Leakage!)
# ---------------------------------------------------------------------------

@njit(cache=True)
def featurize_public_v2_row(
    st: np.ndarray,
    loc_cat: np.ndarray,      # int16[24, 5]
    loc_dense: np.ndarray,    # float32[24, 16]
    inv_cat: np.ndarray,      # int16[4, 5]
    inv_dense: np.ndarray,    # float32[4, 20]
    oo_cat: np.ndarray,       # int16[7, 2]
    oo_dense: np.ndarray,     # float32[7, 3]
    relic_cat: np.ndarray,    # int16[12, 2]
    relic_dense: np.ndarray,  # float32[12, 3]
    folio_cat: np.ndarray,    # int16[4, 2]
    folio_mask: np.ndarray,   # bool[4]
    hand_cat: np.ndarray,     # int16[32, 2]
    hand_dense: np.ndarray,   # float32[32, 4]
    hand_mask: np.ndarray,    # bool[32]
    pdisc_cat: np.ndarray,    # int16[60, 3]
    pdisc_mask: np.ndarray,   # bool[60]
    global_cat: np.ndarray,   # int16[4]
    global_dense: np.ndarray, # float32[44]
) -> None:
    np_cnt = int(st[S_NUM_PLAYERS])
    act_p = int(st[S_ACTIVE_PLAYER])
    diff = int(st[S_DIFF])
    p_owner = _prompt_owner(st)

    # Precompute ego-rotated player locations & co-location flags
    ego_loc = np.full(4, LOC_PAD, dtype=np.int16)
    ego_p = np.full(4, -1, dtype=np.int16)
    loc_peer_cnt = np.zeros(24, dtype=np.int8)
    for r in range(np_cnt):
        p = (act_p + r) % np_cnt
        ego_p[r] = p
        pl = int(st[_inv_off(p) + I_LOC])
        ego_loc[r] = pl
        loc_peer_cnt[pl] += 1

    # Summoning discard rank map (1..sdisc_len oldest to newest, 0 if not in discard)
    sdisc_rank = np.zeros(24, dtype=np.int16)
    sdlen = int(st[S_SDISC_LEN])
    for i in range(sdlen):
        sdisc_rank[int(st[O_SDISC + i])] = i + 1

    # 1. Locations (24) + Wave summary accumulators
    w1_sz = 0
    w1_ic = 0
    w2_sz = 0
    w2_ic = 0
    w3_sz = 0
    w3_ic = 0
    deep_sz = 0
    deep_ic = 0
    disc_sz = 0
    disc_ic = 0

    for loc in range(24):
        t = int(LOC_TOWN[loc])
        wd = int(st[O_WAVE_DEPTH + loc])
        if wd < 0:
            wcat = 0
        elif wd == 0:
            wcat = 1
        elif wd == 1:
            wcat = 2
        elif wd == 2:
            wcat = 3
        elif wd == 3:
            wcat = 4
        else:
            wcat = 5

        hi = LOC_HAS_SHOGGOTH_ICON[loc] != 0
        if wd == 1:
            w1_sz += 1
            if hi:
                w1_ic += 1
        elif wd == 2:
            w2_sz += 1
            if hi:
                w2_ic += 1
        elif wd >= 3:
            w3_sz += 1
            if hi:
                w3_ic += 1
        elif wd == 0:
            deep_sz += 1
            if hi:
                deep_ic += 1
        else:
            disc_sz += 1
            if hi:
                disc_ic += 1

        loc_cat[loc, 0] = loc
        loc_cat[loc, 1] = t
        loc_cat[loc, 2] = wcat
        loc_cat[loc, 3] = sdisc_rank[loc]
        loc_cat[loc, 4] = 1 if st[O_WAVE_STEP + loc] != 0 else 0

        cult = int(st[O_CULTISTS + loc])
        shog = int(st[O_SHOGGOTHS + loc])
        is_g = LOC_IS_GATE[loc] != 0
        sealed = st[O_GATE_SEALED + t] != 0
        warded = st[O_GATE_WARDED + t] != 0
        do = _dist_to_open_gate(st, loc)
        if do > 8:
            do = 8

        loc_dense[loc, 0] = np.float32(cult / 3.0)
        loc_dense[loc, 1] = np.float32(shog / 3.0)
        loc_dense[loc, 2] = np.float32(1.0 if (is_g and not sealed) else 0.0)
        loc_dense[loc, 3] = np.float32(1.0 if (is_g and sealed) else 0.0)
        loc_dense[loc, 4] = np.float32(1.0 if warded else 0.0)
        loc_dense[loc, 5] = np.float32(do / 8.0)
        for r in range(4):
            if r < np_cnt:
                dp = int(ALL_PAIRS_DIST[loc, ego_loc[r]])
                if dp > 8:
                    dp = 8
                loc_dense[loc, 6 + r] = np.float32(dp / 8.0)
            else:
                loc_dense[loc, 6 + r] = np.float32(1.0)
        loc_dense[loc, 10] = np.float32(1.0 if hi else 0.0)
        loc_dense[loc, 11] = np.float32(1.0 if LOC_IS_BUS_STOP[loc] != 0 else 0.0)
        loc_dense[loc, 12] = np.float32(1.0 if LOC_IS_SANCTUARY[loc] != 0 else 0.0)
        loc_dense[loc, 13] = np.float32(1.0 if loc == START_LOC else 0.0)
        loc_dense[loc, 14] = np.float32(1.0 if cult >= 2 else 0.0)
        loc_dense[loc, 15] = np.float32(1.0 if cult >= 3 else 0.0)

    # 2. Investigators (4, ego-rotated) + Hand cards (32) + Relic status tracking
    relic_status = np.full(12, 7, dtype=np.int16)  # default 7 = unseen
    relic_folio_slot = np.full(12, -1, dtype=np.int16)
    relic_disc_pos = np.full(12, -1, dtype=np.int16)

    hands_clues_total = np.zeros(4, dtype=np.int32)
    h_cur = 0
    sb_owner = int(st[S_STRONGBOX_OWNER])

    for r in range(4):
        for j in range(INV_DENSE_DIM):
            inv_dense[r, j] = np.float32(0.0)
        if r >= np_cnt:
            inv_cat[r, 0] = ROLE_PAD
            inv_cat[r, 1] = LOC_PAD
            inv_cat[r, 2] = TOWN_PAD
            inv_cat[r, 3] = r
            inv_cat[r, 4] = LOC_PAD
            continue

        p = int(ego_p[r])
        po = _inv_off(p)
        role = int(st[po + I_ROLE])
        ploc = int(st[po + I_LOC])
        ptown = int(LOC_TOWN[ploc])
        dcl = int(st[po + I_DEF_CULT_LOC])
        hlen = int(st[po + I_HAND_LEN])
        insane = st[po + I_INSANE] != 0

        inv_cat[r, 0] = role
        inv_cat[r, 1] = ploc
        inv_cat[r, 2] = ptown
        inv_cat[r, 3] = r
        inv_cat[r, 4] = dcl if dcl >= 0 else LOC_PAD

        p_clues = np.zeros(4, dtype=np.int32)
        rel_cnt = 0
        for k in range(hlen):
            cid = int(st[po + I_HAND + k])
            if cid < RELIC_CARD_BASE:
                ct = cid // 11
                p_clues[ct] += 1
                hands_clues_total[ct] += 1
            elif cid < DREAD_CARD_BASE:
                rel_cnt += 1
                relic_status[cid - RELIC_CARD_BASE] = r

        max_open_clue = 0
        any_open = False
        for t in range(4):
            if st[O_GATE_SEALED + t] == 0:
                any_open = True
                if p_clues[t] > max_open_clue:
                    max_open_clue = int(p_clues[t])
        if not any_open:
            for t in range(4):
                if p_clues[t] > max_open_clue:
                    max_open_clue = int(p_clues[t])

        bg = _best_open_gate_for_player(st, p)
        if bg >= 0:
            bd = int(ALL_PAIRS_DIST[ploc, bg])
            if bd > 8:
                bd = 8
            dist_bg = float(bd) / 8.0
        else:
            dist_bg = 0.0

        owns_sb = sb_owner == p
        inv_dense[r, 0] = np.float32(st[po + I_SANITY] / 4.0)
        inv_dense[r, 1] = np.float32(1.0 if insane else 0.0)
        inv_dense[r, 2] = np.float32(st[S_ACTIONS_REM] / 5.0 if r == 0 else 0.0)
        inv_dense[r, 3] = np.float32(hlen / 8.0)
        inv_dense[r, 4] = np.float32(1.0 if p == p_owner else 0.0)
        inv_dense[r, 5] = np.float32(dist_bg)
        for t in range(4):
            inv_dense[r, 6 + t] = np.float32(p_clues[t] / 5.0)
        inv_dense[r, 10] = np.float32(max_open_clue / 5.0)
        inv_dense[r, 11] = np.float32(rel_cnt / 4.0)
        inv_dense[r, 12] = np.float32(1.0 if st[po + I_USED_SLAYER] != 0 else 0.0)
        inv_dense[r, 13] = np.float32(1.0 if st[po + I_TRIG_SLAYER] != 0 else 0.0)
        inv_dense[r, 14] = np.float32(1.0 if st[po + I_USED_CORR] != 0 else 0.0)
        inv_dense[r, 15] = np.float32(1.0 if st[po + I_PLAYED_RELIC] != 0 else 0.0)
        inv_dense[r, 16] = np.float32(1.0 if owns_sb else 0.0)
        inv_dense[r, 17] = np.float32(1.0 if (owns_sb and st[S_STRONGBOX_OWN_TURN] != 0) else 0.0)
        inv_dense[r, 18] = np.float32(float(st[S_STRONGBOX_ENDED]) if owns_sb else 0.0)
        inv_dense[r, 19] = np.float32(1.0 if LOC_IS_SANCTUARY[ploc] != 0 else 0.0)

        # Populate Hand Card tokens (32 max)
        has_peer = loc_peer_cnt[ploc] >= 2
        can_give_rel = not (role == ROLE_ILLUSIONIST and insane)
        for k in range(hlen):
            if h_cur >= HAND_MAX_LEN:
                break
            cid = int(st[po + I_HAND + k])
            ctype = _card_id_to_type(cid)
            is_rel = cid >= RELIC_CARD_BASE and cid < DREAD_CARD_BASE
            hand_cat[h_cur, 0] = ctype
            hand_cat[h_cur, 1] = r
            hand_mask[h_cur] = True
            if is_rel:
                hand_dense[h_cur, 0] = np.float32(0.0)
                hand_dense[h_cur, 1] = np.float32(1.0)
                hand_dense[h_cur, 2] = np.float32(0.0)
                hand_dense[h_cur, 3] = np.float32(1.0 if (has_peer and can_give_rel) else 0.0)
            else:
                ct = cid // 11
                matches_t = ct == ptown
                hand_dense[h_cur, 0] = np.float32(1.0 if matches_t else 0.0)
                hand_dense[h_cur, 1] = np.float32(0.0)
                hand_dense[h_cur, 2] = np.float32(
                    1.0 if (p_clues[ct] >= 4 and st[O_GATE_SEALED + ct] == 0) else 0.0
                )
                hand_dense[h_cur, 3] = np.float32(1.0 if (has_peer and matches_t) else 0.0)
            h_cur += 1

    for i in range(h_cur, HAND_MAX_LEN):
        hand_cat[i, 0] = CARD_TYPE_PAD
        hand_cat[i, 1] = PLAYER_REL_PAD
        hand_mask[i] = False
        for j in range(HAND_DENSE_DIM):
            hand_dense[i, j] = np.float32(0.0)

    # 3. Old Ones (7) — strictly masked if unrevealed!
    for s in range(7):
        rev = st[O_OO_REV + s] != 0
        canc = st[O_OO_CANC + s] != 0
        oo_cat[s, 0] = s
        oo_cat[s, 1] = int(st[O_OO_ID + s]) if rev else OLD_ONE_UNREVEALED
        oo_dense[s, 0] = np.float32(1.0 if rev else 0.0)
        oo_dense[s, 1] = np.float32(1.0 if canc else 0.0)
        oo_dense[s, 2] = np.float32(1.0 if (rev and not canc) else 0.0)

    # 4. Player Discard (60) + Discarded Relic status + Clue discard counts
    pdlen = int(st[S_PDISC_LEN])
    disc_clues = np.zeros(4, dtype=np.int32)
    disc_relic_cnt = 0
    for i in range(PDISC_MAX_LEN):
        if i < pdlen:
            cid = int(st[O_PDISC + i])
            pdisc_cat[i, 0] = _card_id_to_type(cid)
            pdisc_cat[i, 1] = i
            seg = int(st[O_PDISC_SEG + i])
            if seg < 0:
                seg = 0
            elif seg > 4:
                seg = 4
            pdisc_cat[i, 2] = seg
            pdisc_mask[i] = True
            if cid < RELIC_CARD_BASE:
                disc_clues[cid // 11] += 1
            elif cid < DREAD_CARD_BASE:
                rid = cid - RELIC_CARD_BASE
                relic_status[rid] = 5
                relic_disc_pos[rid] = i
                disc_relic_cnt += 1
        else:
            pdisc_cat[i, 0] = CARD_TYPE_PAD
            pdisc_cat[i, 1] = 0
            pdisc_cat[i, 2] = 0
            pdisc_mask[i] = False

    # Played/Removed Relics
    rem_rel_len = int(st[S_REM_RELICS_LEN])
    for i in range(rem_rel_len):
        relic_status[int(st[O_REM_RELICS + i])] = 4

    # 5. Bowdoin Folio Public Top-Deck Memory (4)
    # Uses O_FOLIO_KNOWN[0..fk_len-1], OR publicly peekedCards during an active PROMPT_BOWDOIN_FOLIO!
    fk_len = int(st[S_FOLIO_KNOWN_LEN])
    in_folio_prompt = st[S_PROMPT_LEN] > 0 and st[O_PROMPT] == PROMPT_BOWDOIN_FOLIO
    eff_fk_len = int(st[O_PROMPT + 2]) if in_folio_prompt else fk_len
    for k in range(FOLIO_MAX_LEN):
        folio_cat[k, 1] = k
        if k < eff_fk_len:
            cid = int(st[O_PROMPT + 3 + k]) if in_folio_prompt else int(st[O_FOLIO_KNOWN + k])
            folio_cat[k, 0] = _card_id_to_type(cid)
            folio_mask[k] = True
            if cid >= RELIC_CARD_BASE and cid < DREAD_CARD_BASE:
                rid = cid - RELIC_CARD_BASE
                relic_status[rid] = 6
                relic_folio_slot[rid] = k
        else:
            folio_cat[k, 0] = CARD_TYPE_PAD
            folio_mask[k] = False

    # 6. Relics (12)
    pd_denom = float(pdlen) if pdlen > 0 else 1.0
    for rid in range(12):
        relic_cat[rid, 0] = rid
        relic_cat[rid, 1] = relic_status[rid]
        relic_dense[rid, 0] = np.float32((relic_folio_slot[rid] + 1) / 4.0 if relic_folio_slot[rid] >= 0 else 0.0)
        relic_dense[rid, 1] = np.float32((relic_disc_pos[rid] + 1) / pd_denom if relic_disc_pos[rid] >= 0 else 0.0)
        relic_dense[rid, 2] = np.float32(1.0 if RELIC_ACTIONS_PHASE_ONLY[rid] != 0 else 0.0)

    # 7. Global Categorical (4) & Dense (44)
    has_prompt = st[S_PROMPT_LEN] > 0
    global_cat[0] = diff
    global_cat[1] = np_cnt - 2
    global_cat[2] = (3 + int(st[O_PROMPT])) if has_prompt else int(st[S_TURN_PHASE])
    global_cat[3] = _rel_player(p_owner, act_p, np_cnt) if has_prompt else PLAYER_REL_PAD

    scnt = 0
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            scnt += 1
    rev_oo = _revealed_oo_count(st)
    srate = _current_summon_rate(st)
    d_safe, d_next_p = _compute_dread_outlook(
        diff, np_cnt, int(st[S_PDECK_LEN]), int(st[S_REMOVED_DREAD]), int(st[S_FOLIO_DRAW_AT])
    )
    if d_safe > 16:
        d_safe = 16

    global_dense[0] = np.float32(scnt / 4.0)
    global_dense[1] = np.float32(rev_oo / 7.0)
    global_dense[2] = np.float32(st[S_CULTIST_SUPPLY] / 26.0)
    global_dense[3] = np.float32(st[S_AZATHOTH_REM] / 3.0)
    global_dense[4] = np.float32(st[S_SHOGGOTH_SUPPLY] / 3.0)
    global_dense[5] = np.float32(srate / 3.0)
    global_dense[6] = np.float32(st[S_REMOVED_DREAD] / 4.0)
    global_dense[7] = np.float32(w1_sz / 24.0)
    global_dense[8] = np.float32(w1_ic / w1_sz if w1_sz > 0 else 0.0)
    global_dense[9] = np.float32(w2_sz / 24.0)
    global_dense[10] = np.float32(w2_ic / w2_sz if w2_sz > 0 else 0.0)
    global_dense[11] = np.float32(w3_sz / 24.0)
    global_dense[12] = np.float32(w3_ic / w3_sz if w3_sz > 0 else 0.0)
    global_dense[13] = np.float32(deep_sz / 24.0)
    global_dense[14] = np.float32(deep_ic / deep_sz if deep_sz > 0 else 0.0)
    global_dense[15] = np.float32(disc_sz / 24.0)
    global_dense[16] = np.float32(disc_ic / disc_sz if disc_sz > 0 else 0.0)
    global_dense[17] = np.float32(d_next_p)
    global_dense[18] = np.float32(d_safe / 16.0)

    dd_len = int(st[S_DREAD_DRAWS_LEN])
    for k in range(4):
        if k < dd_len and st[O_DREAD_DRAW_AT + k] > 0:
            global_dense[19 + k] = np.float32(st[O_DREAD_DRAW_AT + k] / 56.0)
        else:
            global_dense[19 + k] = np.float32(0.0)

    global_dense[23] = np.float32(1.0 if st[S_SKIP_SUMMON] != 0 else 0.0)
    global_dense[24] = np.float32(st[S_GATE_DISCOUNT])
    global_dense[25] = np.float32(1.0 if st[S_FIRST_ACTION] >= 0 else 0.0)
    global_dense[26] = np.float32(st[S_RESERVE_LEN] / 8.0)
    global_dense[27] = np.float32(st[S_PDECK_LEN] / 52.0)
    global_dense[28] = np.float32(st[S_SDECK_LEN] / 24.0)
    tn = int(st[S_TURN_NUMBER])
    if tn > 60:
        tn = 60
    global_dense[29] = np.float32(tn / 30.0)
    global_dense[30] = np.float32(st[S_GATES_TO_WIN] / 4.0)

    # Exact remaining counts for active multi-step prompts
    hl_exc = 0.0
    ts_rem = 0.0
    sm_rem = 0.0
    bd_rem = 0.0
    if has_prompt:
        pk = int(st[O_PROMPT])
        if pk == PROMPT_HAND_LIMIT:
            hp = int(st[O_PROMPT + 1])
            must_red = int(st[O_PROMPT + 2])
            ex = int(st[_inv_off(hp) + I_HAND_LEN]) - must_red
            if ex > 0:
                hl_exc = float(ex) / 4.0
        elif pk == PROMPT_TSATHOGGUA:
            ts_rem = float(st[O_PROMPT + 1]) / 4.0
        elif pk == PROMPT_SHUDDE_MELL:
            sm_rem = float(st[O_PROMPT + 1]) / 5.0
        elif pk == PROMPT_BETWEEN_DREAD_RISING:
            bd_rem = float(st[O_PROMPT + 1]) / 2.0
    global_dense[31] = np.float32(hl_exc)
    global_dense[32] = np.float32(ts_rem)
    global_dense[33] = np.float32(sm_rem)
    global_dense[34] = np.float32(bd_rem)

    cpt = 11 - int(DIFF_CLUES_REMOVED_PER_TOWN[diff])
    for t in range(4):
        unseen = cpt - int(hands_clues_total[t]) - int(disc_clues[t])
        if unseen < 0:
            unseen = 0
        global_dense[35 + t] = np.float32(unseen / 11.0)

    global_dense[39] = np.float32(rem_rel_len / 12.0)
    global_dense[40] = np.float32(disc_relic_cnt / 12.0)
    global_dense[41] = np.float32(eff_fk_len / 4.0)
    global_dense[42] = np.float32(1.0 if sb_owner >= 0 else 0.0)
    tpd = int(st[S_PLAYER_DRAWS])
    if tpd > 56:
        tpd = 56
    global_dense[43] = np.float32(tpd / 56.0)


# ---------------------------------------------------------------------------
# V2 Legal Action Encoder (`act_cat[K, 8]`, `act_dense[K, 20]`, `legal_mask[K]`)
# ---------------------------------------------------------------------------

@njit(cache=True)
def featurize_actions_v2_row(
    st: np.ndarray,
    la: np.ndarray,
    n_legal: int,
    k_pad: int,
    out_cat: np.ndarray,    # int16[k_pad, 8]
    out_dense: np.ndarray,  # float32[k_pad, 20]
    out_mask: np.ndarray,   # bool[k_pad]
) -> None:
    np_cnt = int(st[S_NUM_PLAYERS])
    act_p = int(st[S_ACTIVE_PLAYER])
    apo = _inv_off(act_p)
    act_loc = int(st[apo + I_LOC])
    act_role = int(st[apo + I_ROLE])
    act_insane = int(st[apo + I_INSANE])
    immune = st[S_STRONGBOX_OWNER] >= 0

    clues_pt = np.zeros((4, 4), dtype=np.int32)
    for p in range(np_cnt):
        po = _inv_off(p)
        hlen = int(st[po + I_HAND_LEN])
        for k in range(hlen):
            cid = int(st[po + I_HAND + k])
            if cid < RELIC_CARD_BASE:
                clues_pt[p, cid // 11] += 1
    base_conc = _eval_conc(clues_pt, st, np_cnt)

    act_bg = _best_open_gate_for_player(st, act_p)
    act_bd = int(ALL_PAIRS_DIST[act_loc, act_bg]) if act_bg >= 0 else 0

    for k in range(k_pad):
        if k >= n_legal:
            out_mask[k] = False
            out_cat[k, 0] = ACTION_TYPE_PAD
            out_cat[k, 1] = LOC_PAD
            out_cat[k, 2] = TOWN_PAD
            out_cat[k, 3] = PLAYER_REL_PAD
            out_cat[k, 4] = ROLE_PAD
            out_cat[k, 5] = RELIC_PAD
            out_cat[k, 6] = OLD_ONE_UNREVEALED
            out_cat[k, 7] = LOC_PAD
            for j in range(ACT_DENSE_V2_DIM):
                out_dense[k, j] = np.float32(0.0)
            continue

        out_mask[k] = True
        atype = int(la[k, 0])
        a1 = int(la[k, 1])
        a2 = int(la[k, 2])
        a3 = int(la[k, 3])
        a4 = int(la[k, 4])
        a5 = int(la[k, 5])
        a6 = int(la[k, 6])
        a7 = int(la[k, 7])
        a8 = int(la[k, 8])
        a9 = int(la[k, 9])

        t_loc = LOC_PAD
        t_town = TOWN_PAD
        t_prel = PLAYER_REL_PAD
        t_rel = RELIC_PAD
        t_oo = OLD_ONE_UNREVEALED
        s_loc = LOC_PAD
        primary_cid = -1
        is_free_rel_trade = 0.0

        cost = 0
        sanity_risk = 0.0
        clues_spent = 0.0
        cult_rem = 0.0
        shog_rem = 0.0
        is_seal = 0.0
        red_overflow = 0.0
        closer_gate = 0.0
        conc_delta = 0.0
        is_free = 0.0
        is_noop = 0.0
        san_delta = 0.0
        causes_ins = 0.0
        aux1 = 0.0
        aux2 = 0.0

        if atype == ACT_WALK:
            cost = 1
            t_loc = a1
            t_town = int(LOC_TOWN[a1])
            s_loc = a2 if a2 >= 0 else act_loc
            moved = a1 != act_loc
            r_shog = st[O_SHOGGOTHS + a1] > 0
            r_slay = moved and act_role == ROLE_SLAYER and act_insane != 0 and st[apo + I_TRIG_SLAYER] == 0 and st[O_CULTISTS + a1] == 0
            if (not immune) and (r_shog or r_slay):
                sanity_risk = 1.0
                if r_shog and act_insane == 0 and st[apo + I_SANITY] == 1:
                    causes_ins = 1.0
            if act_bg >= 0:
                nd = int(ALL_PAIRS_DIST[a1, act_bg])
                if nd < act_bd:
                    closer_gate = 1.0
                elif nd > act_bd:
                    closer_gate = -1.0

        elif atype == ACT_TAKE_BUS:
            cost = 1
            t_loc = a1
            s_loc = act_loc
            primary_cid = a2
            ct = a2 // 11
            t_town = ct
            clues_spent = 1.0
            if st[apo + I_HAND_LEN] >= _hand_limit(act_role, act_insane):
                red_overflow = 1.0
            if (not immune) and (st[O_SHOGGOTHS + a1] > 0 or (act_role == ROLE_SLAYER and act_insane != 0 and st[apo + I_TRIG_SLAYER] == 0 and st[O_CULTISTS + a1] == 0)):
                sanity_risk = 1.0
                if st[O_SHOGGOTHS + a1] > 0 and act_insane == 0 and st[apo + I_SANITY] == 1:
                    causes_ins = 1.0
            if act_bg >= 0:
                nd = int(ALL_PAIRS_DIST[a1, act_bg])
                if nd < act_bd:
                    closer_gate = 1.0
                elif nd > act_bd:
                    closer_gate = -1.0
            clues_pt[act_p, ct] -= 1
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            clues_pt[act_p, ct] += 1

        elif atype == ACT_CORRESPONDENT_BUS_HOP:
            cost = 1
            t_loc = a1
            s_loc = act_loc
            t_town = int(LOC_TOWN[a1])
            if (not immune) and st[O_SHOGGOTHS + a1] > 0:
                sanity_risk = 1.0
                if act_insane == 0 and st[apo + I_SANITY] == 1:
                    causes_ins = 1.0
            if act_bg >= 0:
                nd = int(ALL_PAIRS_DIST[a1, act_bg])
                if nd < act_bd:
                    closer_gate = 1.0
                elif nd > act_bd:
                    closer_gate = -1.0

        elif atype == ACT_USE_GATE:
            cost = 1
            t_loc = a1
            s_loc = act_loc
            t_town = int(LOC_TOWN[a1])
            if not immune:
                sanity_risk = 1.0
                if act_insane == 0 and st[apo + I_SANITY] == 1:
                    causes_ins = 1.0
            if act_bg >= 0:
                nd = int(ALL_PAIRS_DIST[a1, act_bg])
                if nd < act_bd:
                    closer_gate = 1.0
                elif nd > act_bd:
                    closer_gate = -1.0

        elif atype == ACT_DEFEAT_CULTIST:
            cost = 1
            t_loc = act_loc
            t_town = int(LOC_TOWN[act_loc])
            cult_rem = float(st[O_CULTISTS + act_loc]) if act_role == ROLE_SLAYER else 1.0

        elif atype == ACT_DEFEAT_SHOGGOTH:
            cost = 1 if (act_role == ROLE_SLAYER and act_insane == 0 and st[apo + I_USED_SLAYER] == 0) else 3
            t_loc = act_loc
            t_town = int(LOC_TOWN[act_loc])
            shog_rem = 1.0

        elif atype == ACT_GIVE_CLUE:
            tpo = _inv_off(a1)
            primary_cid = a2
            ct = a2 // 11
            cost = 2 if ((act_role == ROLE_INVESTIGATOR and act_insane != 0) or (st[tpo + I_ROLE] == ROLE_INVESTIGATOR and st[tpo + I_INSANE] != 0)) else 1
            t_loc = act_loc
            t_town = ct
            t_prel = _rel_player(a1, act_p, np_cnt)
            if st[apo + I_HAND_LEN] >= _hand_limit(act_role, act_insane):
                red_overflow = 1.0
            clues_pt[act_p, ct] -= 1
            clues_pt[a1, ct] += 1
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            clues_pt[act_p, ct] += 1
            clues_pt[a1, ct] -= 1

        elif atype == ACT_TAKE_CLUE:
            spo = _inv_off(a1)
            primary_cid = a2
            ct = a2 // 11
            cost = 2 if ((act_role == ROLE_INVESTIGATOR and act_insane != 0) or (st[spo + I_ROLE] == ROLE_INVESTIGATOR and st[spo + I_INSANE] != 0)) else 1
            t_loc = act_loc
            t_town = ct
            t_prel = _rel_player(a1, act_p, np_cnt)
            clues_pt[a1, ct] -= 1
            clues_pt[act_p, ct] += 1
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            clues_pt[a1, ct] += 1
            clues_pt[act_p, ct] -= 1

        elif atype == ACT_GIVE_RELIC:
            po = _inv_off(a1)
            primary_cid = a3
            t_rel = a3 - RELIC_CARD_BASE
            cost = 0 if a4 != 0 else 1
            is_free = 1.0 if a4 != 0 else 0.0
            is_free_rel_trade = is_free
            t_loc = int(st[po + I_LOC])
            t_prel = _rel_player(a2, act_p, np_cnt)
            if st[po + I_HAND_LEN] >= _hand_limit(int(st[po + I_ROLE]), int(st[po + I_INSANE])):
                red_overflow = 1.0

        elif atype == ACT_TAKE_RELIC:
            po = _inv_off(a1)
            primary_cid = a3
            t_rel = a3 - RELIC_CARD_BASE
            cost = 0 if a4 != 0 else 1
            is_free = 1.0 if a4 != 0 else 0.0
            is_free_rel_trade = is_free
            t_loc = int(st[po + I_LOC])
            t_prel = _rel_player(a2, act_p, np_cnt)

        elif atype == ACT_SEAL_GATE:
            cost = 1
            t_loc = act_loc
            t_town = int(LOC_TOWN[act_loc])
            clues_spent = float(a1)
            is_seal = 1.0
            bl = t_town * 6
            cc = 0
            for l in range(bl, bl + 6):
                if st[O_CULTISTS + l] > 0:
                    cc += 1
            cult_rem = float(cc if cc <= 4 else 4)
            if st[apo + I_HAND_LEN] >= _hand_limit(act_role, act_insane):
                red_overflow = 1.0
            if act_insane != 0:
                san_delta = 4.0

        elif atype == ACT_ESOTERICIST_MOVE_CULTIST:
            cost = 1
            s_loc = a1
            t_loc = a2
            t_town = int(LOC_TOWN[a2])
            if st[O_CULTISTS + a1] >= 3:
                aux1 = 1.0
            aux2 = float(st[O_CULTISTS + a2]) / 3.0

        elif atype == ACT_ESOTERICIST_MOVE_SHOGGOTH:
            cost = 2
            s_loc = a1
            t_loc = a2
            t_town = int(LOC_TOWN[a2])
            df = _dist_to_open_gate(st, a1)
            dt = _dist_to_open_gate(st, a2)
            if dt > df:
                aux1 = 1.0
            aux2 = float(dt - df) / 2.0
            if not immune:
                for p in range(np_cnt):
                    po = _inv_off(p)
                    if st[po + I_LOC] == a2:
                        sanity_risk = 1.0
                        if st[po + I_INSANE] == 0 and st[po + I_SANITY] == 1:
                            causes_ins = 1.0

        elif atype == ACT_ESOTERICIST_INSANE_MOVE_CULTISTS:
            cost = 1
            s_loc = a2
            t_loc = a3
            t_town = int(LOC_TOWN[a3])
            if st[O_CULTISTS + a2] >= 3 or (a1 == 2 and st[O_CULTISTS + a4] >= 3):
                aux1 = 1.0
            aux2 = float(a1) / 2.0

        elif atype == ACT_CORRESPONDENT_INSANE_RECOVER_CLUE:
            is_free = 1.0
            primary_cid = a1
            ct = a1 // 11
            t_loc = act_loc
            t_town = ct
            clues_pt[act_p, ct] += 1
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            clues_pt[act_p, ct] -= 1

        elif atype == ACT_PLAY_RELIC:
            actor_p = a1
            primary_cid = a2
            rid = a3
            sub = a4
            po = _inv_off(actor_p)
            is_free = 1.0 if st[S_TURN_PHASE] == PHASE_ACTIONS else 0.0
            t_rel = rid
            t_prel = _rel_player(actor_p, act_p, np_cnt)
            exempt = st[po + I_ROLE] == ROLE_ILLUSIONIST and st[po + I_INSANE] != 0
            if (not immune) and RELIC_REQUIRES_SANITY_ROLL[rid] != 0 and (not exempt):
                sanity_risk = 1.0
                if st[po + I_INSANE] == 0 and st[po + I_SANITY] == 1:
                    causes_ins = 1.0
            if st[po + I_HAND_LEN] >= _hand_limit(int(st[po + I_ROLE]), int(st[po + I_INSANE])):
                red_overflow = 1.0
            aux1 = 1.0 if actor_p != act_p else 0.0
            aux2 = float(sub) / 2.0

            if rid == REL_BEACON_LAMP:
                if sub == 0:
                    t_loc = a5
                    t_town = int(LOC_TOWN[a5])
                    shog_rem = 1.0
                elif sub == 1:
                    t_loc = a5 if a5 >= 0 else LOC_PAD
                    s_loc = a6 if a6 >= 0 else LOC_PAD
                    if t_loc < 24:
                        t_town = int(LOC_TOWN[t_loc])
                    cc = 0
                    for tl in (a5, a6, a7, a8):
                        if tl >= 0:
                            cc += 1
                    cult_rem = float(cc)
                else:
                    is_noop = 1.0
            elif rid == REL_SCRIMSHAW_IDOL:
                if sub != 0:
                    is_noop = 1.0
            elif rid == REL_GRANITE_WARD_STONE:
                if sub == 0 and a5 >= 0:
                    t_town = a5
                    t_loc = int(GATE_LOCS[a5])
                else:
                    is_noop = 1.0
            elif rid == REL_MARINERS_SANDGLASS:
                if sub == 0 and a5 >= 0:
                    ct = a5 // 11
                    t_town = ct
                    clues_pt[act_p, ct] += 1
                    conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
                    clues_pt[act_p, ct] -= 1
                else:
                    is_noop = 1.0
            elif rid == REL_SIGIL_OF_LENG:
                if sub == 0 and a5 >= 0:
                    t_oo = a5
                else:
                    is_noop = 1.0
            elif rid == REL_SILVER_HARBOR_KEY:
                t_loc = a5
                s_loc = act_loc
                t_town = int(LOC_TOWN[a5])
                if act_bg >= 0:
                    nd = int(ALL_PAIRS_DIST[a5, act_bg])
                    if nd < act_bd:
                        closer_gate = 1.0
                    elif nd > act_bd:
                        closer_gate = -1.0
                if (not immune) and st[O_SHOGGOTHS + a5] > 0:
                    sanity_risk = 1.0
            elif rid == REL_FOG_BELL_CHIME:
                if sub == 0:
                    gain = 0.0
                    for p in range(np_cnt):
                        if st[_inv_off(p) + I_SANITY] < MAX_SANITY:
                            gain += 1.0
                    san_delta = gain
                else:
                    t_prel = _rel_player(a5, act_p, np_cnt)
                    san_delta = float(MAX_SANITY - st[_inv_off(a5) + I_SANITY])
            elif rid == REL_BINNACLE_MIRROR:
                if sub == 0:
                    mt = a5 // 11
                    tt = a7 // 11
                    t_town = tt
                    t_prel = _rel_player(a6, act_p, np_cnt)
                    clues_pt[actor_p, mt] -= 1
                    clues_pt[actor_p, tt] += 1
                    clues_pt[a6, tt] -= 1
                    clues_pt[a6, mt] += 1
                    conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
                    clues_pt[actor_p, mt] += 1
                    clues_pt[actor_p, tt] -= 1
                    clues_pt[a6, tt] += 1
                    clues_pt[a6, mt] -= 1
                else:
                    is_noop = 1.0

        elif atype == ACT_END_ACTIONS:
            is_noop = 1.0

        elif atype == ACT_RESOLVE_HAND_LIMIT_DISCARD:
            primary_cid = a2
            t_prel = _rel_player(a1, act_p, np_cnt)
            red_overflow = 1.0
            if a2 < RELIC_CARD_BASE:
                ct = a2 // 11
                t_town = ct
                clues_spent = 1.0
                clues_pt[a1, ct] -= 1
                conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
                clues_pt[a1, ct] += 1
            else:
                t_rel = a2 - RELIC_CARD_BASE

        elif atype == ACT_RESOLVE_SHOGGOTH_TIE_BREAK:
            t_loc = a1
            t_town = int(LOC_TOWN[a1])
            if st[S_PROMPT_LEN] > 0:
                s_loc = int(st[O_PROMPT + 1])
            occ = 0
            for p in range(np_cnt):
                po = _inv_off(p)
                if st[po + I_LOC] == a1:
                    occ += 1
                    if not immune:
                        sanity_risk = 1.0
                        if st[po + I_INSANE] == 0 and st[po + I_SANITY] == 1:
                            causes_ins = 1.0
            aux1 = float(occ) / float(np_cnt)

        elif atype == ACT_RESOLVE_INSANE_SANCTUARY:
            t_loc = a2
            t_town = int(LOC_TOWN[a2])
            t_prel = _rel_player(a1, act_p, np_cnt)
            san_delta = 4.0
            if (not immune) and st[O_SHOGGOTHS + a2] > 0:
                sanity_risk = 1.0

        elif atype == ACT_RESOLVE_ATLACH_NACHA:
            t_oo = OO_ATLACH_NACHA
            t_prel = _rel_player(a1, act_p, np_cnt)
            t_loc = int(st[_inv_off(a1) + I_LOC])
            t_town = int(LOC_TOWN[t_loc])
            if a2 == 0:
                san_delta = -1.0
            else:
                is_noop = 1.0

        elif atype == ACT_RESOLVE_SHUDDE_MELL:
            t_oo = OO_SHUDDE_MELL
            allocs = (a1, a2, a3, a4)
            tot_l = 0
            mx_l = 0
            mx_p = -1
            h_l = 0
            for p in range(np_cnt):
                l = allocs[p]
                po = _inv_off(p)
                tot_l += l
                if l > mx_l:
                    mx_l = l
                    mx_p = p
                if l > 0 and st[po + I_SANITY] >= 3:
                    h_l += l
                if l > 0 and st[po + I_INSANE] == 0 and st[po + I_SANITY] - l <= 0:
                    causes_ins = 1.0
            if mx_p >= 0:
                t_prel = _rel_player(mx_p, act_p, np_cnt)
            san_delta = -float(tot_l)
            aux1 = float(mx_l) / 4.0
            aux2 = float(h_l) / float(tot_l) if tot_l > 0 else 0.0

        elif atype == ACT_RESOLVE_TSATHOGGUA:
            t_oo = OO_TSATHOGGUA
            invs = (a2, a4, a6, a8)
            cards = (a3, a5, a7, a9)
            rel_c = 0
            s_c = 0
            cl_c = 0
            fp = -1
            if a1 > 0:
                primary_cid = a3
            for di in range(a1):
                p = invs[di]
                c = cards[di]
                if fp < 0:
                    fp = p
                if c < RELIC_CARD_BASE:
                    ct = c // 11
                    cl_c += 1
                    clues_pt[p, ct] -= 1
                    if st[O_GATE_SEALED + ct] != 0:
                        s_c += 1
                    if t_town == TOWN_PAD:
                        t_town = ct
                else:
                    rel_c += 1
                    if t_rel == RELIC_PAD:
                        t_rel = c - RELIC_CARD_BASE
            if fp >= 0:
                t_prel = _rel_player(fp, act_p, np_cnt)
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            for di in range(a1):
                if cards[di] < RELIC_CARD_BASE:
                    clues_pt[invs[di], cards[di] // 11] += 1
            clues_spent = float(cl_c)
            aux1 = float(rel_c) / 4.0
            aux2 = float(s_c) / float(a1) if a1 > 0 else 0.0

        elif atype == ACT_RESOLVE_FOLIO_ORDER:
            ords = (a2, a3, a4, a5)
            primary_cid = a2
            t_rel = 3
            top2 = 2 if a1 >= 2 else a1
            dr = 0
            us = 0
            for oi in range(top2):
                c = ords[oi]
                if c >= DREAD_CARD_BASE:
                    dr += 1
                elif c >= RELIC_CARD_BASE:
                    us += 1
                elif st[O_GATE_SEALED + (c // 11)] == 0:
                    us += 1
            aux1 = float(dr) / 2.0
            aux2 = float(us) / 2.0
            if a2 < RELIC_CARD_BASE:
                t_town = a2 // 11

        # Resolve role corresponding to t_prel
        if t_prel < np_cnt:
            abs_p = (act_p + t_prel) % np_cnt
            t_role = int(st[_inv_off(abs_p) + I_ROLE])
        else:
            t_role = ROLE_PAD

        out_cat[k, 0] = atype
        out_cat[k, 1] = t_loc
        out_cat[k, 2] = t_town
        out_cat[k, 3] = t_prel
        out_cat[k, 4] = t_role
        out_cat[k, 5] = t_rel
        out_cat[k, 6] = t_oo
        out_cat[k, 7] = s_loc

        tl_c = float(st[O_CULTISTS + t_loc]) / 3.0 if t_loc < 24 else 0.0
        tl_s = float(st[O_SHOGGOTHS + t_loc]) / 3.0 if t_loc < 24 else 0.0
        if t_loc < 24:
            do = _dist_to_open_gate(st, t_loc)
            if do > 8:
                do = 8
            dd = float(do) / 8.0
        else:
            dd = 0.0

        ctype_norm = float(_card_id_to_type(primary_cid)) / 17.0 if primary_cid >= 0 else 0.0

        out_dense[k, 0] = np.float32(cost / 3.0)
        out_dense[k, 1] = np.float32(sanity_risk)
        out_dense[k, 2] = np.float32(clues_spent / 6.0)
        out_dense[k, 3] = np.float32(cult_rem / 4.0)
        out_dense[k, 4] = np.float32(shog_rem)
        out_dense[k, 5] = np.float32(is_seal)
        out_dense[k, 6] = np.float32(red_overflow)
        out_dense[k, 7] = np.float32(tl_c)
        out_dense[k, 8] = np.float32(tl_s)
        out_dense[k, 9] = np.float32(dd)
        out_dense[k, 10] = np.float32(closer_gate)
        out_dense[k, 11] = np.float32(conc_delta / 5.0)
        out_dense[k, 12] = np.float32(is_free)
        out_dense[k, 13] = np.float32(is_noop)
        out_dense[k, 14] = np.float32(san_delta / 4.0)
        out_dense[k, 15] = np.float32(causes_ins)
        out_dense[k, 16] = np.float32(aux1)
        out_dense[k, 17] = np.float32(aux2)
        out_dense[k, 18] = np.float32(ctype_norm)
        out_dense[k, 19] = np.float32(is_free_rel_trade)


# ---------------------------------------------------------------------------
# Full-State Hidden Row Encoder (STRICTLY SEPARATE — Critic / Oracle ONLY!)
# ---------------------------------------------------------------------------

@njit(cache=True)
def featurize_full_v2_row(
    st: np.ndarray,
    hidden_pdeck_cat: np.ndarray,   # int16[56, 2]
    hidden_pdeck_mask: np.ndarray,  # bool[56]
    hidden_sdeck_cat: np.ndarray,   # int16[24, 2]
    hidden_sdeck_mask: np.ndarray,  # bool[24]
    hidden_oo_id: np.ndarray,       # int16[7]
    hidden_relic_meta: np.ndarray,  # float32[12, 3]
    hidden_global: np.ndarray,      # float32[16]
) -> None:
    np_cnt = int(st[S_NUM_PLAYERS])
    pdlen = int(st[S_PDECK_LEN])
    sdlen = int(st[S_SDECK_LEN])
    rlen = int(st[S_RESERVE_LEN])

    for r in range(12):
        hidden_relic_meta[r, 0] = np.float32(0.0)
        hidden_relic_meta[r, 1] = np.float32(0.0)
        hidden_relic_meta[r, 2] = np.float32(0.0)
    for i in range(rlen):
        cid = int(st[O_RESERVE + i])
        if cid >= RELIC_CARD_BASE and cid < DREAD_CARD_BASE:
            hidden_relic_meta[cid - RELIC_CARD_BASE, 0] = np.float32(1.0)

    # 1. Hidden Player Deck (56) + Dread positions + Relic positions + Town Clue positions
    dread_pos = np.full(4, 56, dtype=np.int32)
    dread_found = 0

    # Max clues currently held in a single hand per town
    max_clues_t = np.zeros(4, dtype=np.int32)
    for p in range(np_cnt):
        po = _inv_off(p)
        hlen = int(st[po + I_HAND_LEN])
        pc = np.zeros(4, dtype=np.int32)
        for k in range(hlen):
            c = int(st[po + I_HAND + k])
            if c < RELIC_CARD_BASE:
                pc[c // 11] += 1
        for t in range(4):
            if pc[t] > max_clues_t[t]:
                max_clues_t[t] = pc[t]

    need_clues = np.zeros(4, dtype=np.int32)
    seen_in_deck = np.zeros(4, dtype=np.int32)
    draws_to_5th = np.full(4, 56, dtype=np.int32)
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            need_clues[t] = 0
            draws_to_5th[t] = 0
        else:
            nd = 5 - int(max_clues_t[t])
            if nd <= 0:
                need_clues[t] = 0
                draws_to_5th[t] = 0
            else:
                need_clues[t] = nd

    for i in range(HIDDEN_PDECK_MAX_LEN):
        if i < pdlen:
            cid = int(st[O_PDECK + i])
            hidden_pdeck_cat[i, 0] = _card_id_to_type(cid)
            hidden_pdeck_cat[i, 1] = i
            hidden_pdeck_mask[i] = True
            if cid >= DREAD_CARD_BASE:
                if dread_found < 4:
                    dread_pos[dread_found] = i + 1
                    dread_found += 1
            elif cid >= RELIC_CARD_BASE:
                rid = cid - RELIC_CARD_BASE
                hidden_relic_meta[rid, 1] = np.float32(1.0)
                hidden_relic_meta[rid, 2] = np.float32((i + 1) / 56.0)
            else:
                t = cid // 11
                if need_clues[t] > 0:
                    seen_in_deck[t] += 1
                    if seen_in_deck[t] == need_clues[t]:
                        draws_to_5th[t] = i + 1
        else:
            hidden_pdeck_cat[i, 0] = CARD_TYPE_PAD
            hidden_pdeck_cat[i, 1] = 0
            hidden_pdeck_mask[i] = False

    # 2. Hidden Summoning Deck (24) + Upcoming Shoggoth icons
    shog_next3 = 0
    shog_next6 = 0
    for i in range(HIDDEN_SDECK_MAX_LEN):
        if i < sdlen:
            loc = int(st[O_SDECK + i])
            hidden_sdeck_cat[i, 0] = loc
            hidden_sdeck_cat[i, 1] = i
            hidden_sdeck_mask[i] = True
            if LOC_HAS_SHOGGOTH_ICON[loc] != 0:
                if i < 3:
                    shog_next3 += 1
                if i < 6:
                    shog_next6 += 1
        else:
            hidden_sdeck_cat[i, 0] = LOC_PAD
            hidden_sdeck_cat[i, 1] = 0
            hidden_sdeck_mask[i] = False

    # 3. Unmasked Old One Track IDs (7) + hidden unrevealed threat flags
    h_hastur = 0.0
    h_yig = 0.0
    h_dagon = 0.0
    h_azathoth = 0.0
    h_ithaqua = 0.0
    for s in range(7):
        oo = int(st[O_OO_ID + s])
        hidden_oo_id[s] = oo
        if s < 6 and st[O_OO_REV + s] == 0:
            if oo == OO_HASTUR:
                h_hastur = 1.0
            elif oo == OO_YIG:
                h_yig = 1.0
            elif oo == OO_DAGON:
                h_dagon = 1.0
            elif oo == OO_AZATHOTH:
                h_azathoth = 1.0
            elif oo == OO_ITHAQUA:
                h_ithaqua = 1.0

    # 4. Hidden Global Scalars (16)
    hidden_global[0] = np.float32(dread_pos[0] / 56.0)
    for k in range(4):
        hidden_global[1 + k] = np.float32(dread_pos[k] / 56.0)
    for t in range(4):
        hidden_global[5 + t] = np.float32(draws_to_5th[t] / 56.0)
    hidden_global[9] = np.float32(shog_next3 / 3.0)
    hidden_global[10] = np.float32(shog_next6 / 6.0)
    hidden_global[11] = np.float32(h_hastur)
    hidden_global[12] = np.float32(h_yig)
    hidden_global[13] = np.float32(h_dagon)
    hidden_global[14] = np.float32(h_azathoth)
    hidden_global[15] = np.float32(h_ithaqua)


# ---------------------------------------------------------------------------
# Parallel Multi-Core Batch Kernels (`prange(N)`)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def encode_public_v2_batch_kernel(
    state_i16: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    k_pad: int,
    loc_cat: np.ndarray,
    loc_dense: np.ndarray,
    inv_cat: np.ndarray,
    inv_dense: np.ndarray,
    oo_cat: np.ndarray,
    oo_dense: np.ndarray,
    relic_cat: np.ndarray,
    relic_dense: np.ndarray,
    folio_cat: np.ndarray,
    folio_mask: np.ndarray,
    hand_cat: np.ndarray,
    hand_dense: np.ndarray,
    hand_mask: np.ndarray,
    pdisc_cat: np.ndarray,
    pdisc_mask: np.ndarray,
    global_cat: np.ndarray,
    global_dense: np.ndarray,
    act_cat: np.ndarray,
    act_dense: np.ndarray,
    legal_mask: np.ndarray,
) -> None:
    n = state_i16.shape[0]
    for e in prange(n):
        featurize_public_v2_row(
            state_i16[e],
            loc_cat[e], loc_dense[e],
            inv_cat[e], inv_dense[e],
            oo_cat[e], oo_dense[e],
            relic_cat[e], relic_dense[e],
            folio_cat[e], folio_mask[e],
            hand_cat[e], hand_dense[e], hand_mask[e],
            pdisc_cat[e], pdisc_mask[e],
            global_cat[e], global_dense[e],
        )
        featurize_actions_v2_row(
            state_i16[e],
            legal_actions[e],
            int(legal_counts[e]),
            k_pad,
            act_cat[e],
            act_dense[e],
            legal_mask[e],
        )


@njit(parallel=True, cache=True)
def encode_full_v2_batch_kernel(
    state_i16: np.ndarray,
    hidden_pdeck_cat: np.ndarray,
    hidden_pdeck_mask: np.ndarray,
    hidden_sdeck_cat: np.ndarray,
    hidden_sdeck_mask: np.ndarray,
    hidden_oo_id: np.ndarray,
    hidden_relic_meta: np.ndarray,
    hidden_global: np.ndarray,
) -> None:
    n = state_i16.shape[0]
    for e in prange(n):
        featurize_full_v2_row(
            state_i16[e],
            hidden_pdeck_cat[e],
            hidden_pdeck_mask[e],
            hidden_sdeck_cat[e],
            hidden_sdeck_mask[e],
            hidden_oo_id[e],
            hidden_relic_meta[e],
            hidden_global[e],
        )


@njit(parallel=True, cache=True)
def step_batch_v2_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    seed_arr: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    action_indices: np.ndarray,
    auto_advance_forced: bool,
    auto_reset: bool,
    shaping_gamma: np.float32,
    loss_reward: np.float32,
    reset_seeds: np.ndarray,
    reset_diffs: np.ndarray,
    reset_pcs: np.ndarray,
    gates_to_win_val: int,
    potentials: np.ndarray,
    out_term_reward: np.ndarray,
    out_shaping: np.ndarray,
    out_done: np.ndarray,
    fin_meta: np.ndarray,
    fin_roles: np.ndarray,
    fin_relics: np.ndarray,
) -> None:
    n = action_indices.shape[0]
    for e in prange(n):
        st = state_i16[e]
        la = legal_actions[e]
        rng = rng_state[e]
        prev_phi = potentials[e]
        a_idx = int(action_indices[e])

        if st[S_OUTCOME] == OUTCOME_ONGOING and a_idx >= 0 and a_idx < legal_counts[e]:
            rng = apply_action_row(st, rng, la, a_idx)
            rng, cnt = refresh_and_advance_row(st, rng, la, auto_advance_forced)
            rng_state[e] = rng
            legal_counts[e] = cnt

        oc = int(st[S_OUTCOME])
        if oc != OUTCOME_ONGOING:
            out_done[e] = True
            out_term_reward[e] = np.float32(1.0) if oc == OUTCOME_WON else loss_reward
            out_shaping[e] = np.float32(-prev_phi)

            gs = 0
            for t in range(4):
                if st[O_GATE_SEALED + t] != 0:
                    gs += 1
            rl = int(st[S_REM_RELICS_LEN])
            fin_meta[e, 0] = 1 if oc == OUTCOME_WON else 0
            fin_meta[e, 1] = int(st[S_LOSS_REASON])
            fin_meta[e, 2] = int(st[S_DIFF])
            fin_meta[e, 3] = int(st[S_NUM_PLAYERS])
            fin_meta[e, 4] = gs
            fin_meta[e, 5] = int(st[S_TURN_NUMBER])
            fin_meta[e, 6] = int(st[S_EPISODE_STEPS])
            fin_meta[e, 7] = int(st[S_FIRST_ACTION])
            fin_meta[e, 8] = rl
            for j in range(4):
                fin_roles[e, j] = st[_inv_off(j) + I_ROLE]
            for j in range(rl):
                fin_relics[e, j] = st[O_REM_RELICS + j]

            if auto_reset:
                r_arr = np.empty(4, dtype=np.int16)
                pick_random_roles(np.int32(reset_pcs[e]), reset_seeds[e] ^ np.int64(0x517CC1B7), r_arr)
                seed_arr[e] = reset_seeds[e]
                rng = create_game_row(st, reset_seeds[e], int(reset_diffs[e]), int(reset_pcs[e]), r_arr, gates_to_win_val)
                rng, cnt = refresh_and_advance_row(st, rng, la, auto_advance_forced)
                rng_state[e] = rng
                legal_counts[e] = cnt
                potentials[e] = compute_potential_row(st)
            else:
                potentials[e] = np.float32(0.0)
        else:
            out_done[e] = False
            out_term_reward[e] = np.float32(0.0)
            new_phi = compute_potential_row(st)
            out_shaping[e] = np.float32(shaping_gamma * new_phi - prev_phi)
            potentials[e] = new_phi


# ---------------------------------------------------------------------------
# Python Batch & Single-Env Wrappers
# ---------------------------------------------------------------------------

def featurize_public_v2_batch(
    bufs: EnvBuffers, k_pad: int | None = None
) -> dict[str, np.ndarray]:
    n = bufs.num_envs
    max_k = int(bufs.legal_counts.max()) if n > 0 else 1
    kp = max(1, max_k if k_pad is None else max(int(k_pad), max_k))

    loc_cat = np.empty((n, 24, LOC_CAT_DIM), dtype=np.int16)
    loc_dense = np.empty((n, 24, LOC_DENSE_DIM), dtype=np.float32)
    inv_cat = np.empty((n, 4, INV_CAT_DIM), dtype=np.int16)
    inv_dense = np.empty((n, 4, INV_DENSE_DIM), dtype=np.float32)
    oo_cat = np.empty((n, 7, OO_CAT_DIM), dtype=np.int16)
    oo_dense = np.empty((n, 7, OO_DENSE_DIM), dtype=np.float32)
    relic_cat = np.empty((n, 12, RELIC_CAT_DIM), dtype=np.int16)
    relic_dense = np.empty((n, 12, RELIC_DENSE_DIM), dtype=np.float32)
    folio_cat = np.empty((n, FOLIO_MAX_LEN, FOLIO_CAT_DIM), dtype=np.int16)
    folio_mask = np.empty((n, FOLIO_MAX_LEN), dtype=np.bool_)
    hand_cat = np.empty((n, HAND_MAX_LEN, HAND_CAT_DIM), dtype=np.int16)
    hand_dense = np.empty((n, HAND_MAX_LEN, HAND_DENSE_DIM), dtype=np.float32)
    hand_mask = np.empty((n, HAND_MAX_LEN), dtype=np.bool_)
    pdisc_cat = np.empty((n, PDISC_MAX_LEN, PDISC_CAT_DIM), dtype=np.int16)
    pdisc_mask = np.empty((n, PDISC_MAX_LEN), dtype=np.bool_)
    global_cat = np.empty((n, GLOBAL_CAT_DIM), dtype=np.int16)
    global_dense = np.empty((n, GLOBAL_DENSE_DIM), dtype=np.float32)
    act_cat = np.empty((n, kp, ACT_CAT_V2_DIM), dtype=np.int16)
    act_dense = np.empty((n, kp, ACT_DENSE_V2_DIM), dtype=np.float32)
    legal_mask = np.empty((n, kp), dtype=np.bool_)

    encode_public_v2_batch_kernel(
        bufs.state_i16, bufs.legal_actions, bufs.legal_counts, kp,
        loc_cat, loc_dense, inv_cat, inv_dense, oo_cat, oo_dense,
        relic_cat, relic_dense, folio_cat, folio_mask,
        hand_cat, hand_dense, hand_mask, pdisc_cat, pdisc_mask,
        global_cat, global_dense, act_cat, act_dense, legal_mask,
    )
    return {
        "loc_cat": loc_cat,
        "loc_dense": loc_dense,
        "inv_cat": inv_cat,
        "inv_dense": inv_dense,
        "oo_cat": oo_cat,
        "oo_dense": oo_dense,
        "relic_cat": relic_cat,
        "relic_dense": relic_dense,
        "folio_cat": folio_cat,
        "folio_mask": folio_mask,
        "hand_cat": hand_cat,
        "hand_dense": hand_dense,
        "hand_mask": hand_mask,
        "pdisc_cat": pdisc_cat,
        "pdisc_mask": pdisc_mask,
        "global_cat": global_cat,
        "global_dense": global_dense,
        "act_cat": act_cat,
        "act_dense": act_dense,
        "legal_mask": legal_mask,
        "legal_counts": bufs.legal_counts.copy(),
    }


def featurize_full_v2_batch(bufs: EnvBuffers) -> dict[str, np.ndarray]:
    n = bufs.num_envs
    hidden_pdeck_cat = np.empty((n, HIDDEN_PDECK_MAX_LEN, HIDDEN_PDECK_CAT_DIM), dtype=np.int16)
    hidden_pdeck_mask = np.empty((n, HIDDEN_PDECK_MAX_LEN), dtype=np.bool_)
    hidden_sdeck_cat = np.empty((n, HIDDEN_SDECK_MAX_LEN, HIDDEN_SDECK_CAT_DIM), dtype=np.int16)
    hidden_sdeck_mask = np.empty((n, HIDDEN_SDECK_MAX_LEN), dtype=np.bool_)
    hidden_oo_id = np.empty((n, 7), dtype=np.int16)
    hidden_relic_meta = np.empty((n, 12, HIDDEN_RELIC_META_DIM), dtype=np.float32)
    hidden_global = np.empty((n, HIDDEN_GLOBAL_DIM), dtype=np.float32)

    encode_full_v2_batch_kernel(
        bufs.state_i16,
        hidden_pdeck_cat, hidden_pdeck_mask,
        hidden_sdeck_cat, hidden_sdeck_mask,
        hidden_oo_id, hidden_relic_meta, hidden_global,
    )
    return {
        "hidden_pdeck_cat": hidden_pdeck_cat,
        "hidden_pdeck_mask": hidden_pdeck_mask,
        "hidden_sdeck_cat": hidden_sdeck_cat,
        "hidden_sdeck_mask": hidden_sdeck_mask,
        "hidden_oo_id": hidden_oo_id,
        "hidden_relic_meta": hidden_relic_meta,
        "hidden_global": hidden_global,
    }


def featurize_public_v2_single(
    bufs: EnvBuffers, env_idx: int = 0, pad_to: int | None = None
) -> dict[str, np.ndarray]:
    k = int(bufs.legal_counts[env_idx])
    kp = max(1, k if pad_to is None else max(int(pad_to), k))

    loc_cat = np.empty((24, LOC_CAT_DIM), dtype=np.int16)
    loc_dense = np.empty((24, LOC_DENSE_DIM), dtype=np.float32)
    inv_cat = np.empty((4, INV_CAT_DIM), dtype=np.int16)
    inv_dense = np.empty((4, INV_DENSE_DIM), dtype=np.float32)
    oo_cat = np.empty((7, OO_CAT_DIM), dtype=np.int16)
    oo_dense = np.empty((7, OO_DENSE_DIM), dtype=np.float32)
    relic_cat = np.empty((12, RELIC_CAT_DIM), dtype=np.int16)
    relic_dense = np.empty((12, RELIC_DENSE_DIM), dtype=np.float32)
    folio_cat = np.empty((FOLIO_MAX_LEN, FOLIO_CAT_DIM), dtype=np.int16)
    folio_mask = np.empty(FOLIO_MAX_LEN, dtype=np.bool_)
    hand_cat = np.empty((HAND_MAX_LEN, HAND_CAT_DIM), dtype=np.int16)
    hand_dense = np.empty((HAND_MAX_LEN, HAND_DENSE_DIM), dtype=np.float32)
    hand_mask = np.empty(HAND_MAX_LEN, dtype=np.bool_)
    pdisc_cat = np.empty((PDISC_MAX_LEN, PDISC_CAT_DIM), dtype=np.int16)
    pdisc_mask = np.empty(PDISC_MAX_LEN, dtype=np.bool_)
    global_cat = np.empty(GLOBAL_CAT_DIM, dtype=np.int16)
    global_dense = np.empty(GLOBAL_DENSE_DIM, dtype=np.float32)
    act_cat = np.empty((kp, ACT_CAT_V2_DIM), dtype=np.int16)
    act_dense = np.empty((kp, ACT_DENSE_V2_DIM), dtype=np.float32)
    legal_mask = np.empty(kp, dtype=np.bool_)

    featurize_public_v2_row(
        bufs.state_i16[env_idx],
        loc_cat, loc_dense, inv_cat, inv_dense, oo_cat, oo_dense,
        relic_cat, relic_dense, folio_cat, folio_mask,
        hand_cat, hand_dense, hand_mask, pdisc_cat, pdisc_mask,
        global_cat, global_dense,
    )
    featurize_actions_v2_row(
        bufs.state_i16[env_idx], bufs.legal_actions[env_idx], k, kp,
        act_cat, act_dense, legal_mask,
    )
    return {
        "loc_cat": loc_cat,
        "loc_dense": loc_dense,
        "inv_cat": inv_cat,
        "inv_dense": inv_dense,
        "oo_cat": oo_cat,
        "oo_dense": oo_dense,
        "relic_cat": relic_cat,
        "relic_dense": relic_dense,
        "folio_cat": folio_cat,
        "folio_mask": folio_mask,
        "hand_cat": hand_cat,
        "hand_dense": hand_dense,
        "hand_mask": hand_mask,
        "pdisc_cat": pdisc_cat,
        "pdisc_mask": pdisc_mask,
        "global_cat": global_cat,
        "global_dense": global_dense,
        "act_cat": act_cat,
        "act_dense": act_dense,
        "legal_mask": legal_mask,
        "legal_counts": np.int32(k),
    }


def featurize_full_v2_single(bufs: EnvBuffers, env_idx: int = 0) -> dict[str, np.ndarray]:
    hidden_pdeck_cat = np.empty((HIDDEN_PDECK_MAX_LEN, HIDDEN_PDECK_CAT_DIM), dtype=np.int16)
    hidden_pdeck_mask = np.empty(HIDDEN_PDECK_MAX_LEN, dtype=np.bool_)
    hidden_sdeck_cat = np.empty((HIDDEN_SDECK_MAX_LEN, HIDDEN_SDECK_CAT_DIM), dtype=np.int16)
    hidden_sdeck_mask = np.empty(HIDDEN_SDECK_MAX_LEN, dtype=np.bool_)
    hidden_oo_id = np.empty(7, dtype=np.int16)
    hidden_relic_meta = np.empty((12, HIDDEN_RELIC_META_DIM), dtype=np.float32)
    hidden_global = np.empty(HIDDEN_GLOBAL_DIM, dtype=np.float32)

    featurize_full_v2_row(
        bufs.state_i16[env_idx],
        hidden_pdeck_cat, hidden_pdeck_mask,
        hidden_sdeck_cat, hidden_sdeck_mask,
        hidden_oo_id, hidden_relic_meta, hidden_global,
    )
    return {
        "hidden_pdeck_cat": hidden_pdeck_cat,
        "hidden_pdeck_mask": hidden_pdeck_mask,
        "hidden_sdeck_cat": hidden_sdeck_cat,
        "hidden_sdeck_mask": hidden_sdeck_mask,
        "hidden_oo_id": hidden_oo_id,
        "hidden_relic_meta": hidden_relic_meta,
        "hidden_global": hidden_global,
    }
