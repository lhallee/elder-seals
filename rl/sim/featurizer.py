"""Canonical shared-weights state & legal-action featurizer, PBRS potential,
and parallel Numba rollout kernels for Elder Seals (L1-cache packed row layout).

Every constant, index, and normalization is documented 1:1 in
`rl/FEATURIZATION_SPEC.md` so a zero-dependency TypeScript browser module
(`src/ai/`) reproduces identical float32/int32 tensors.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .catalog import (
    ACT_ADVANCE_DRAW,
    ACT_ADVANCE_SUMMON,
    ACT_CONTINUE_AFTER_DREAD_RISING,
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
    ACTION_TYPE_IDS,
    ACTION_TYPE_PAD,
    ALL_PAIRS_DIST,
    DIFF_CLUES_REMOVED_PER_TOWN,
    DIFFICULTY_IDS,
    DREAD_CARD_BASE,
    DREAD_PILE_ENDS,
    DREAD_PILE_SIZES,
    GATE_LOCS,
    LOC_HAS_SHOGGOTH_ICON,
    LOC_IS_GATE,
    LOC_PAD,
    LOC_TOWN,
    LOCATION_IDS,
    LOSS_REASONS,
    MAX_SANITY,
    NUM_ACTION_TYPES,
    OLD_ONE_IDS,
    OLD_ONE_UNREVEALED,
    OO_ATLACH_NACHA,
    OO_SHUDDE_MELL,
    OO_TSATHOGGUA,
    OUTCOME_ONGOING,
    OUTCOME_WON,
    PHASE_ACTIONS,
    PHASE_PROMPT_IDS,
    PLAYER_REL_PAD,
    PROMPT_ATLACH_NACHA,
    PROMPT_BOWDOIN_FOLIO,
    PROMPT_HAND_LIMIT,
    PROMPT_INSANE_ILLUSIONIST_RELIC,
    PROMPT_INSANE_SANCTUARY,
    REL_BEACON_LAMP,
    REL_BINNACLE_MIRROR,
    REL_FOG_BELL_CHIME,
    REL_GRANITE_WARD_STONE,
    REL_MARINERS_SANDGLASS,
    REL_SCRIMSHAW_IDOL,
    REL_SIGIL_OF_LENG,
    REL_SILVER_HARBOR_KEY,
    RELIC_CARD_BASE,
    RELIC_IDS,
    RELIC_PAD,
    RELIC_REQUIRES_SANITY_ROLL,
    ROLE_IDS,
    ROLE_ILLUSIONIST,
    ROLE_INVESTIGATOR,
    ROLE_PAD,
    ROLE_SLAYER,
    TOWN_IDS,
    TOWN_PAD,
)
from .engine import (
    EnvBuffers,
    I_HAND,
    I_HAND_LEN,
    I_INSANE,
    I_LOC,
    I_ROLE,
    I_SANITY,
    I_TRIG_SLAYER,
    I_USED_SLAYER,
    O_CULTISTS,
    O_GATE_SEALED,
    O_GATE_WARDED,
    O_OO_CANC,
    O_OO_ID,
    O_OO_REV,
    O_PDISC,
    O_PROMPT,
    O_REM_RELICS,
    O_SHOGGOTHS,
    O_WAVE_DEPTH,
    S_ACTIONS_REM,
    S_ACTIVE_PLAYER,
    S_CULTIST_SUPPLY,
    S_DIFF,
    S_EPISODE_STEPS,
    S_FIRST_ACTION,
    S_FOLIO_DRAW_AT,
    S_GATE_DISCOUNT,
    S_GATES_TO_WIN,
    S_LOSS_REASON,
    S_NUM_PLAYERS,
    S_OUTCOME,
    S_PDECK_LEN,
    S_PDISC_LEN,
    S_PROMPT_LEN,
    S_REM_RELICS_LEN,
    S_REMOVED_DREAD,
    S_RESERVE_LEN,
    S_SDECK_LEN,
    S_SHOGGOTH_SUPPLY,
    S_SKIP_SUMMON,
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

# ---------------------------------------------------------------------------
# Exported Canonical Schema Constants (Shared Contract with rl/model & src/ai)
# ---------------------------------------------------------------------------

STATE_CAT_DIM = 18
STATE_CAT_VOCABS: tuple[int, ...] = (
    8, 8, 8, 8,
    25, 25, 25, 25,
    13, 13, 13, 13, 13, 13, 13,
    3, 3, 16,
)

ACTION_CAT_DIM = 7
ACTION_CAT_VOCABS: tuple[int, ...] = (NUM_ACTION_TYPES, 25, 5, 5, 13, 13, 25)

LOC_BLOCK_OFFSET = 0
LOC_BLOCK_STRIDE = 9
PLAYER_BLOCK_OFFSET = 216
PLAYER_BLOCK_STRIDE = 22
PLAYER_RELIC_MASK_LOCAL_OFFSET = 8
PLAYER_RELIC_MASK_LEN = 12
GLOBAL_BLOCK_OFFSET = 304
GLOBAL_BLOCK_LEN = 40
STATE_DENSE_DIM = 344

ACTION_DENSE_DIM = 18

__all__ = [
    "STATE_CAT_DIM",
    "STATE_CAT_VOCABS",
    "ACTION_CAT_DIM",
    "ACTION_CAT_VOCABS",
    "NUM_ACTION_TYPES",
    "LOC_BLOCK_OFFSET",
    "LOC_BLOCK_STRIDE",
    "PLAYER_BLOCK_OFFSET",
    "PLAYER_BLOCK_STRIDE",
    "PLAYER_RELIC_MASK_LOCAL_OFFSET",
    "PLAYER_RELIC_MASK_LEN",
    "GLOBAL_BLOCK_OFFSET",
    "GLOBAL_BLOCK_LEN",
    "STATE_DENSE_DIM",
    "ACTION_DENSE_DIM",
    "ROLE_IDS",
    "LOCATION_IDS",
    "TOWN_IDS",
    "OLD_ONE_IDS",
    "RELIC_IDS",
    "DIFFICULTY_IDS",
    "ACTION_TYPE_IDS",
    "LOSS_REASONS",
    "PHASE_PROMPT_IDS",
    "compute_potential_row",
    "featurize_state_row",
    "featurize_actions_row",
    "compute_potential",
    "featurize_state",
    "featurize_legal_actions",
    "encode_legal_actions",
    "reset_batch_kernel",
    "step_batch_kernel",
    "encode_batch_kernel",
]


# ---------------------------------------------------------------------------
# Public Belief Helper: Exact `dreadOutlook` from `tacticalCues.ts`
# ---------------------------------------------------------------------------

@njit(cache=True)
def _compute_dread_outlook(diff: int, np_cnt: int, deck_count: int, drawn: int, folio_at: int):
    pc_idx = np_cnt - 2
    whole = int(DREAD_PILE_ENDS[diff, pc_idx, 3])
    taken = whole - deck_count
    if taken < 0:
        taken = 0
    elif taken > whole:
        taken = whole
    if drawn >= 4 or taken >= whole:
        return deck_count, 0.0

    reach = -1
    if folio_at >= 0:
        r = folio_at + 4
        if r > whole:
            r = whole
        reach = r - 1

    card_pos = reach if (folio_at >= 0 and taken <= reach) else taken
    here = 3
    for p in range(4):
        if card_pos < int(DREAD_PILE_ENDS[diff, pc_idx, p]):
            here = p
            break

    due = here if here > drawn else drawn
    if due > 3:
        due = 3
    start_due = int(DREAD_PILE_ENDS[diff, pc_idx, due]) - int(DREAD_PILE_SIZES[diff, pc_idx, due])
    safe = (start_due - taken) if due > here else 0
    if safe < 0:
        safe = 0
    window = int(DREAD_PILE_ENDS[diff, pc_idx, due]) - taken - safe
    cnt = due + 1 - drawn
    if window <= 0 or cnt <= 0:
        return safe, 0.0

    none_prob = 1.0
    lim = 2 - safe
    if lim > window:
        lim = window
    for i in range(lim):
        num = window - cnt - i
        if num < 0:
            num = 0
        none_prob *= float(num) / float(window - i)
    return safe, 1.0 - none_prob


# ---------------------------------------------------------------------------
# PBRS Potential (`compute_potential_row`)
# ---------------------------------------------------------------------------

@njit(cache=True)
def compute_potential_row(st: np.ndarray) -> np.float32:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return np.float32(0.0)

    np_cnt = int(st[S_NUM_PLAYERS])
    sealed_cnt = 0
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            sealed_cnt += 1
    phi = float(sealed_cnt) / float(st[S_GATES_TO_WIN])

    clue_score = 0.0
    prox_score = 0.0
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            continue
        best_ratio = 0.0
        best_p = -1
        best_raw = 0
        for p in range(np_cnt):
            po = _inv_off(p)
            hlen = int(st[po + I_HAND_LEN])
            cc = 0
            for k in range(hlen):
                cid = int(st[po + I_HAND + k])
                if cid < RELIC_CARD_BASE and (cid // 11) == t:
                    cc += 1
            req = 4.0 if st[po + I_ROLE] == ROLE_INVESTIGATOR else 5.0
            ratio = float(cc) / req
            if ratio > 1.0:
                ratio = 1.0
            if ratio > best_ratio:
                best_ratio = ratio
                best_p = p
                best_raw = cc
        clue_score += best_ratio
        if best_p >= 0 and best_raw >= 3:
            d_gate = int(ALL_PAIRS_DIST[st[_inv_off(best_p) + I_LOC], GATE_LOCS[t]])
            if d_gate > 8:
                d_gate = 8
            prox_score += 0.02 * (1.0 - float(d_gate) / 8.0)
    phi += 0.18 * (clue_score / 4.0) + prox_score

    shog_pen = 0.0
    flash_pen = 0.0
    tot_cult = 0
    for loc in range(24):
        c = int(st[O_CULTISTS + loc])
        tot_cult += c
        if c >= 3:
            flash_pen += 0.03
            if st[O_WAVE_DEPTH + loc] == 1:
                flash_pen += 0.02
        s = int(st[O_SHOGGOTHS + loc])
        if s > 0:
            do = _dist_to_open_gate(st, loc)
            if do == 0:
                shog_pen += 0.08 * float(s)
            elif do < 6:
                shog_pen += 0.05 * (1.0 - float(do) / 6.0) * float(s)
    phi -= shog_pen + flash_pen + 0.005 * float(tot_cult)

    phi -= 0.08 * (float(_revealed_oo_count(st)) / 7.0)
    tot_san = 0
    tot_ins = 0
    for p in range(np_cnt):
        po = _inv_off(p)
        tot_san += int(st[po + I_SANITY])
        tot_ins += int(st[po + I_INSANE])
    phi += 0.04 * (float(tot_san) / float(4 * np_cnt)) - 0.03 * (float(tot_ins) / float(np_cnt))
    return np.float32(phi)


# ---------------------------------------------------------------------------
# State & Action Encoders (`featurize_state_row`, `featurize_actions_row`)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _best_open_gate_for_player(st: np.ndarray, p: int) -> int:
    po = _inv_off(p)
    hlen = int(st[po + I_HAND_LEN])
    counts = np.zeros(4, dtype=np.int32)
    for k in range(hlen):
        cid = int(st[po + I_HAND + k])
        if cid < RELIC_CARD_BASE:
            counts[cid // 11] += 1
    ploc = int(st[po + I_LOC])
    best_g = -1
    best_c = -1
    best_d = 999
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            continue
        gl = int(GATE_LOCS[t])
        d = int(ALL_PAIRS_DIST[ploc, gl])
        c = int(counts[t])
        if c > best_c or (c == best_c and d < best_d):
            best_c = c
            best_d = d
            best_g = gl
    return best_g


@njit(cache=True, inline="always")
def _prompt_owner(st: np.ndarray) -> int:
    if st[S_PROMPT_LEN] > 0:
        pk = int(st[O_PROMPT])
        if pk == PROMPT_HAND_LIMIT or pk == PROMPT_INSANE_SANCTUARY or pk == PROMPT_BOWDOIN_FOLIO or pk == PROMPT_INSANE_ILLUSIONIST_RELIC:
            return int(st[O_PROMPT + 1])
        if pk == PROMPT_ATLACH_NACHA:
            return int(st[O_PROMPT + 2])
    return int(st[S_ACTIVE_PLAYER])


@njit(cache=True, inline="always")
def _rel_player(p: int, act_p: int, np_cnt: int) -> int:
    if p < 0 or p >= np_cnt:
        return PLAYER_REL_PAD
    r = p - act_p
    if r < 0:
        r += np_cnt
    return r


@njit(cache=True)
def featurize_state_row(st: np.ndarray, out_cat: np.ndarray, out_dense: np.ndarray) -> None:
    np_cnt = int(st[S_NUM_PLAYERS])
    act_p = int(st[S_ACTIVE_PLAYER])
    diff = int(st[S_DIFF])

    for r in range(4):
        if r < np_cnt:
            p = (act_p + r) % np_cnt
            po = _inv_off(p)
            out_cat[r] = int(st[po + I_ROLE])
            out_cat[4 + r] = int(st[po + I_LOC])
        else:
            out_cat[r] = ROLE_PAD
            out_cat[4 + r] = LOC_PAD

    for s in range(7):
        out_cat[8 + s] = int(st[O_OO_ID + s]) if st[O_OO_REV + s] != 0 else OLD_ONE_UNREVEALED

    out_cat[15] = diff
    out_cat[16] = np_cnt - 2
    out_cat[17] = (3 + int(st[O_PROMPT])) if st[S_PROMPT_LEN] > 0 else int(st[S_TURN_PHASE])

    for i in range(STATE_DENSE_DIM):
        out_dense[i] = np.float32(0.0)

    # Block 0: 24 x 9 locations
    hot_sz = 0
    hot_icons = 0
    any_hot = 0
    deep_sz = 0
    deep_icons = 0
    disc_sz = 0
    disc_icons = 0
    for loc in range(24):
        off = loc * 9
        t = int(LOC_TOWN[loc])
        is_g = LOC_IS_GATE[loc] != 0
        sealed = st[O_GATE_SEALED + t] != 0
        warded = st[O_GATE_WARDED + t] != 0
        do = _dist_to_open_gate(st, loc)
        if do > 8:
            do = 8
        wd = int(st[O_WAVE_DEPTH + loc])
        hi = LOC_HAS_SHOGGOTH_ICON[loc] != 0

        if wd == 1:
            hot_sz += 1
            if hi:
                hot_icons += 1
        if wd >= 1:
            any_hot += 1
        elif wd == 0:
            deep_sz += 1
            if hi:
                deep_icons += 1
        else:
            disc_sz += 1
            if hi:
                disc_icons += 1

        out_dense[off + 0] = np.float32(st[O_CULTISTS + loc] / 3.0)
        out_dense[off + 1] = np.float32(st[O_SHOGGOTHS + loc] / 3.0)
        out_dense[off + 2] = np.float32(1.0 if (is_g and not sealed) else 0.0)
        out_dense[off + 3] = np.float32(1.0 if (is_g and sealed) else 0.0)
        out_dense[off + 4] = np.float32(1.0 if warded else 0.0)
        out_dense[off + 5] = np.float32(do / 8.0)
        out_dense[off + 6] = np.float32(1.0 if wd == 1 else 0.0)
        out_dense[off + 7] = np.float32(1.0 if wd == -1 else 0.0)
        out_dense[off + 8] = np.float32(1.0 if hi else 0.0)

    # Block 1: 4 x 22 players rotated active-first
    p_owner = _prompt_owner(st)
    hands_clues = np.zeros(4, dtype=np.int32)
    for r in range(np_cnt):
        p = (act_p + r) % np_cnt
        po = _inv_off(p)
        off = PLAYER_BLOCK_OFFSET + r * PLAYER_BLOCK_STRIDE
        hlen = int(st[po + I_HAND_LEN])
        out_dense[off + 0] = np.float32(st[po + I_SANITY] / 4.0)
        out_dense[off + 1] = np.float32(1.0 if st[po + I_INSANE] != 0 else 0.0)
        out_dense[off + 2] = np.float32(st[S_ACTIONS_REM] / 5.0 if r == 0 else 0.0)
        out_dense[off + 3] = np.float32(hlen / 8.0)

        pc_arr = np.zeros(4, dtype=np.int32)
        for k in range(hlen):
            cid = int(st[po + I_HAND + k])
            if cid < RELIC_CARD_BASE:
                ct = cid // 11
                pc_arr[ct] += 1
                hands_clues[ct] += 1
            elif cid < DREAD_CARD_BASE:
                out_dense[off + PLAYER_RELIC_MASK_LOCAL_OFFSET + (cid - RELIC_CARD_BASE)] = np.float32(1.0)
        for t in range(4):
            out_dense[off + 4 + t] = np.float32(pc_arr[t] / 5.0)
        out_dense[off + 20] = np.float32(1.0 if p == p_owner else 0.0)

        bg = _best_open_gate_for_player(st, p)
        if bg >= 0:
            bd = int(ALL_PAIRS_DIST[st[po + I_LOC], bg])
            if bd > 8:
                bd = 8
            out_dense[off + 21] = np.float32(bd / 8.0)

    # Block 2: 40 global scalars
    g = GLOBAL_BLOCK_OFFSET
    scnt = 0
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            scnt += 1
    rev_oo = _revealed_oo_count(st)
    srate = _current_summon_rate(st)
    hot_frac = float(hot_icons) / float(hot_sz) if hot_sz > 0 else 0.0
    if hot_sz > 0:
        next_shog_p = hot_frac
    elif deep_sz > 0:
        next_shog_p = float(deep_icons) / float(deep_sz)
    elif disc_sz > 0:
        next_shog_p = float(disc_icons) / float(disc_sz)
    else:
        next_shog_p = 0.0

    d_safe, d_next_p = _compute_dread_outlook(
        diff, np_cnt, int(st[S_PDECK_LEN]), int(st[S_REMOVED_DREAD]), int(st[S_FOLIO_DRAW_AT])
    )
    if d_safe > 16:
        d_safe = 16

    out_dense[g + 0] = np.float32(scnt / 4.0)
    out_dense[g + 1] = np.float32(rev_oo / 7.0)
    out_dense[g + 2] = np.float32(st[S_CULTIST_SUPPLY] / 26.0)
    out_dense[g + 3] = np.float32(st[S_SHOGGOTH_SUPPLY] / 3.0)
    out_dense[g + 4] = np.float32(st[S_PDECK_LEN] / 52.0)
    out_dense[g + 5] = np.float32(srate / 3.0)
    out_dense[g + 6] = np.float32(st[S_REMOVED_DREAD] / 4.0)
    out_dense[g + 7] = np.float32(hot_sz / 24.0)
    out_dense[g + 8] = np.float32(hot_frac)
    out_dense[g + 9] = np.float32(next_shog_p)
    out_dense[g + 10] = np.float32(d_next_p)
    out_dense[g + 11] = np.float32(d_safe / 16.0)

    disc_c = np.zeros(4, dtype=np.int32)
    pdlen = int(st[S_PDISC_LEN])
    for i in range(pdlen):
        dc = int(st[O_PDISC + i])
        if dc < RELIC_CARD_BASE:
            disc_c[dc // 11] += 1
    for t in range(4):
        out_dense[g + 12 + t] = np.float32(disc_c[t] / 11.0)

    for s in range(7):
        if st[O_OO_REV + s] != 0 and st[O_OO_CANC + s] == 0:
            out_dense[g + 16 + int(st[O_OO_ID + s])] = np.float32(1.0)

    out_dense[g + 28] = np.float32(1.0 if st[S_SKIP_SUMMON] != 0 else 0.0)
    out_dense[g + 29] = np.float32(st[S_GATE_DISCOUNT])
    out_dense[g + 30] = np.float32(1.0 if st[S_STRONGBOX_OWNER] >= 0 else 0.0)
    out_dense[g + 31] = np.float32(st[S_RESERVE_LEN] / 8.0)
    out_dense[g + 32] = np.float32(st[S_SDECK_LEN] / 24.0)
    tn = int(st[S_TURN_NUMBER])
    if tn > 60:
        tn = 60
    out_dense[g + 33] = np.float32(tn / 30.0)
    out_dense[g + 34] = np.float32(any_hot / 24.0)
    out_dense[g + 35] = np.float32(st[S_GATES_TO_WIN] / 4.0)

    cpt = 11 - int(DIFF_CLUES_REMOVED_PER_TOWN[diff])
    for t in range(4):
        unseen = cpt - int(hands_clues[t]) - int(disc_c[t])
        if unseen < 0:
            unseen = 0
        out_dense[g + 36 + t] = np.float32(unseen / 11.0)


@njit(cache=True)
def _eval_conc(clues_pt: np.ndarray, st: np.ndarray, np_cnt: int) -> int:
    tot = 0
    for t in range(4):
        if st[O_GATE_SEALED + t] != 0:
            continue
        mx = 0
        for p in range(np_cnt):
            v = int(clues_pt[p, t])
            if v > mx:
                mx = v
        tot += mx
    return tot


@njit(cache=True)
def featurize_actions_row(
    st: np.ndarray,
    la: np.ndarray,
    n_legal: int,
    k_pad: int,
    out_cat: np.ndarray,
    out_dense: np.ndarray,
    out_mask: np.ndarray,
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
            out_cat[k, 4] = RELIC_PAD
            out_cat[k, 5] = OLD_ONE_UNREVEALED
            out_cat[k, 6] = LOC_PAD
            for j in range(ACTION_DENSE_DIM):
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
            s_loc = a2 if a2 >= 0 else LOC_PAD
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
            t_rel = a3 - RELIC_CARD_BASE
            cost = 0 if a4 != 0 else 1
            is_free = 1.0 if a4 != 0 else 0.0
            t_loc = int(st[po + I_LOC])
            t_prel = _rel_player(a2, act_p, np_cnt)
            if st[po + I_HAND_LEN] >= _hand_limit(int(st[po + I_ROLE]), int(st[po + I_INSANE])):
                red_overflow = 1.0

        elif atype == ACT_TAKE_RELIC:
            po = _inv_off(a1)
            t_rel = a3 - RELIC_CARD_BASE
            cost = 0 if a4 != 0 else 1
            is_free = 1.0 if a4 != 0 else 0.0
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
            ct = a1 // 11
            t_loc = act_loc
            t_town = ct
            clues_pt[act_p, ct] += 1
            conc_delta = float(_eval_conc(clues_pt, st, np_cnt) - base_conc)
            clues_pt[act_p, ct] -= 1

        elif atype == ACT_PLAY_RELIC:
            actor_p = a1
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

        out_cat[k, 0] = atype
        out_cat[k, 1] = t_loc
        out_cat[k, 2] = t_town
        out_cat[k, 3] = t_prel
        out_cat[k, 4] = t_rel
        out_cat[k, 5] = t_oo
        out_cat[k, 6] = s_loc

        tl_c = float(st[O_CULTISTS + t_loc]) / 3.0 if t_loc < 24 else 0.0
        tl_s = float(st[O_SHOGGOTHS + t_loc]) / 3.0 if t_loc < 24 else 0.0
        if t_loc < 24:
            do = _dist_to_open_gate(st, t_loc)
            if do > 8:
                do = 8
            dd = float(do) / 8.0
        else:
            dd = 0.0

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


# ---------------------------------------------------------------------------
# Ultra-Fast Multi-Core Parallel Batch Kernels (Only 8-14 Arguments!)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def reset_batch_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    seed_arr: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    seeds: np.ndarray,
    diffs: np.ndarray,
    pcs: np.ndarray,
    roles_batch: np.ndarray,
    gates_to_win_val: int,
    auto_advance_forced: bool,
    out_potentials: np.ndarray,
) -> None:
    n = seeds.shape[0]
    for e in prange(n):
        r_arr = np.empty(4, dtype=np.int16)
        if roles_batch[e, 0] < 0:
            pick_random_roles(np.int32(pcs[e]), seeds[e] ^ np.int64(0x517CC1B7), r_arr)
        else:
            for j in range(4):
                r_arr[j] = roles_batch[e, j]
        seed_arr[e] = seeds[e]
        rng = create_game_row(state_i16[e], seeds[e], int(diffs[e]), int(pcs[e]), r_arr, gates_to_win_val)
        rng, cnt = refresh_and_advance_row(state_i16[e], rng, legal_actions[e], auto_advance_forced)
        rng_state[e] = rng
        legal_counts[e] = cnt
        out_potentials[e] = compute_potential_row(state_i16[e])


@njit(parallel=True, cache=True)
def step_batch_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    seed_arr: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    action_indices: np.ndarray,
    auto_advance_forced: bool,
    auto_reset: bool,
    shaping_gamma: np.float32,
    reset_seeds: np.ndarray,
    reset_diffs: np.ndarray,
    reset_pcs: np.ndarray,
    gates_to_win_val: int,
    potentials: np.ndarray,
    out_term_reward: np.ndarray,
    out_shaping: np.ndarray,
    out_done: np.ndarray,
    fin_meta: np.ndarray,     # int32[N, 9]: won, loss, diff, pc, gates, turns, steps, first_act, rel_len
    fin_roles: np.ndarray,    # int8[N, 4]
    fin_relics: np.ndarray,   # int8[N, 12]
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
            out_term_reward[e] = np.float32(1.0 if oc == OUTCOME_WON else -1.0)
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


@njit(parallel=True, cache=True)
def encode_batch_kernel(
    state_i16: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    k_pad: int,
    out_state_cat: np.ndarray,
    out_state_dense: np.ndarray,
    out_act_cat: np.ndarray,
    out_act_dense: np.ndarray,
    out_legal_mask: np.ndarray,
) -> None:
    n = state_i16.shape[0]
    for e in prange(n):
        featurize_state_row(state_i16[e], out_state_cat[e], out_state_dense[e])
        featurize_actions_row(
            state_i16[e],
            legal_actions[e],
            int(legal_counts[e]),
            k_pad,
            out_act_cat[e],
            out_act_dense[e],
            out_legal_mask[e],
        )


# ---------------------------------------------------------------------------
# Python Convenience Wrappers
# ---------------------------------------------------------------------------

def compute_potential(bufs: EnvBuffers, env_idx: int = 0) -> float:
    return float(compute_potential_row(bufs.state_i16[env_idx]))


def featurize_state(bufs: EnvBuffers, env_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
    sc = np.empty(STATE_CAT_DIM, dtype=np.int32)
    sd = np.empty(STATE_DENSE_DIM, dtype=np.float32)
    featurize_state_row(bufs.state_i16[env_idx], sc, sd)
    return sc, sd


def featurize_legal_actions(
    bufs: EnvBuffers, env_idx: int = 0, pad_to: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = int(bufs.legal_counts[env_idx])
    k_pad = max(1, k if pad_to is None else max(pad_to, k))
    ac = np.empty((k_pad, ACTION_CAT_DIM), dtype=np.int32)
    ad = np.empty((k_pad, ACTION_DENSE_DIM), dtype=np.float32)
    lm = np.empty(k_pad, dtype=np.bool_)
    featurize_actions_row(bufs.state_i16[env_idx], bufs.legal_actions[env_idx], k, k_pad, ac, ad, lm)
    return ac, ad, lm


encode_legal_actions = featurize_legal_actions
