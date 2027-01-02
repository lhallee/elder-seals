"""100% mechanically exact Numba-accelerated L1-cache-packed simulator
for Elder Seals — The Four Thresholds of Maine.

Each parallel environment lives in a single contiguous `int16[STATE_STRIDE]`
row (2,720 bytes, fitting inside L1 CPU cache) plus a `uint32` Mulberry32 RNG
state and a `int16[MAX_LEGAL_ACTIONS, ACTION_WIDTH]` legal-action buffer.

Mirrors `src/engine/` (`rng.ts`, `board.ts`, `catalog.ts`, `investigators.ts`,
`oldOnes.ts`, `relics.ts`, `actions.ts`, `resolver.ts`) and `src/ui/tacticalCues.ts`
bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit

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
    ADJ_DEG,
    ADJ_LIST,
    ALL_PAIRS_DIST,
    BUS_STOP_LOCS,
    CONT_CHECK_HAND_LIMIT,
    CONT_DAGON_GATES,
    CONT_DREAD_RISING_STEP,
    CONT_FINISH_TURN,
    CONT_PLACE_CULTISTS,
    CONT_POST_DRAW_FINALIZE,
    CONT_POST_SANCTUARY_ARRIVAL,
    CONT_RESUME_ATLACH_NACHA,
    CONT_RESUME_SUMMONING_STEP,
    CONT_SANITY_ROLLS,
    CONT_SHOGGOTH_MOVE_WAVE,
    CONT_SHUB_NIGGURATH_DRAWS,
    DIFF_CLUES_REMOVED_PER_TOWN,
    DREAD_CARD_BASE,
    GATE_LOCS,
    LOC_HAS_SHOGGOTH_ICON,
    LOC_IS_BUS_STOP,
    LOC_IS_GATE,
    LOC_PAD,
    LOC_TOWN,
    LOSS_ALL_INSANE,
    LOSS_CTHULHU,
    LOSS_DECK_EXHAUSTED,
    LOSS_NO_CULTISTS,
    LOSS_NO_SHOGGOTHS,
    LOSS_NONE,
    MAX_CULTISTS_PER_LOC,
    MAX_SANITY,
    OLD_ONE_KIND,
    OO_ATLACH_NACHA,
    OO_AZATHOTH,
    OO_CTHULHU,
    OO_DAGON,
    OO_HASTUR,
    OO_ITHAQUA,
    OO_NYARLATHOTEP,
    OO_SHUB_NIGGURATH,
    OO_SHUDDE_MELL,
    OO_TSATHOGGUA,
    OO_YIG,
    OO_YOG_SOTHOTH,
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
    RANDOMIZABLE_OLD_ONES,
    REL_BEACON_LAMP,
    REL_BINNACLE_MIRROR,
    REL_BOWDOIN_FOLIO,
    REL_CAULKED_IRON_BOX,
    REL_FOG_BELL_CHIME,
    REL_FRESNEL_LENS,
    REL_GRANITE_FETISH,
    REL_GRANITE_WARD_STONE,
    REL_MARINERS_SANDGLASS,
    REL_SCRIMSHAW_IDOL,
    REL_SIGIL_OF_LENG,
    REL_SILVER_HARBOR_KEY,
    RELIC_ACTIONS_PHASE_ONLY,
    RELIC_CARD_BASE,
    RELIC_REQUIRES_SANITY_ROLL,
    ROLE_CHAUFFEUR,
    ROLE_CORRESPONDENT,
    ROLE_ESOTERICIST,
    ROLE_ILLUSIONIST,
    ROLE_INSANE_HAND_LIMIT,
    ROLE_INSANE_MAX_ACTIONS,
    ROLE_INVESTIGATOR,
    ROLE_PAD,
    ROLE_SANE_HAND_LIMIT,
    ROLE_SANE_MAX_ACTIONS,
    ROLE_SLAYER,
    SANCTUARY_LOCS,
    SANITY_DIE_FACES_6,
    SANITY_DREAD_RISING,
    SANITY_ENTERED_SHOGGOTH,
    SANITY_INSANE_SLAYER_EMPTY,
    SANITY_RELIC_PLAY,
    SANITY_SHOGGOTH_ENTERED,
    SANITY_USE_GATE,
    START_LOC,
    STARTING_SANITY,
    SUMMONING_RATE_TRACK,
    TOTAL_CULTIST_SUPPLY,
    TOTAL_SHOGGOTH_SUPPLY,
    TOWN_CONNECTED,
    WALK_OPT_COUNT,
    WALK_OPT_TO,
    WALK_OPT_VIA,
)

# ---------------------------------------------------------------------------
# Packed `int16[STATE_STRIDE]` Layout Offsets (2,912 bytes per environment)
# ---------------------------------------------------------------------------

S_DIFF = 0
S_NUM_PLAYERS = 1
S_GATES_TO_WIN = 2
S_TURN_NUMBER = 3
S_ACTIVE_PLAYER = 4
S_TURN_PHASE = 5
S_ACTIONS_REM = 6
S_CULTIST_SUPPLY = 7
S_AZATHOTH_REM = 8
S_SHOGGOTH_SUPPLY = 9
S_REMOVED_DREAD = 10
S_OUTCOME = 11
S_LOSS_REASON = 12
S_SKIP_SUMMON = 13
S_GATE_DISCOUNT = 14
S_STRONGBOX_OWNER = 15
S_STRONGBOX_OWN_TURN = 16
S_STRONGBOX_ENDED = 17
S_SPROG_ACTIVE = 18
S_SPROG_RATE = 19
S_SPROG_REM_DRAWS = 20
S_SPROG_SHOG_MOVES = 21
S_SPROG_REV_LEN = 22
S_PLAYER_DRAWS = 23
S_FOLIO_DRAW_AT = 24
S_EPISODE_STEPS = 25
S_FIRST_ACTION = 26
S_PDECK_LEN = 27
S_PDISC_LEN = 28
S_RESERVE_LEN = 29
S_REM_RELICS_LEN = 30
S_SDECK_LEN = 31
S_SDISC_LEN = 32
S_PROMPT_LEN = 33
S_CONT_LEN = 34
S_FOLIO_KNOWN_LEN = 35
S_DREAD_DRAWS_LEN = 36
S_ACTIONS_TAKEN = 37
S_BONUS_ACTIONS = 38
S_SPROG_WINDOW = 39

O_CULTISTS = 40          # 24 (40..63)
O_SHOGGOTHS = 64         # 24 (64..87)
O_GATE_SEALED = 88       # 4  (88..91)
O_GATE_WARDED = 92       # 4  (92..95)
O_OO_ID = 96             # 7  (96..102)
O_OO_REV = 103           # 7  (103..109)
O_OO_CANC = 110          # 7  (110..116)
O_OO_UNUSED = 117        # 5  (117..121)

O_INV = 128              # 4 * 36 = 144 (128..271)
INV_STRIDE = 36
I_ROLE = 0
I_LOC = 1
I_SANITY = 2
I_INSANE = 3
I_HAND_LEN = 4
I_USED_SLAYER = 5
I_TRIG_SLAYER = 6
I_USED_CORR = 7
I_PLAYED_RELIC = 8
I_DEF_CULT_LOC = 9
I_HAND = 10              # 24 (10..33; 34..35 pad)
MAX_HAND = 24

O_PDECK = 272            # 56 (272..327)
O_PDISC = 328            # 60 (328..387)
O_RESERVE = 388          # 12 (388..399)
O_REM_RELICS = 400       # 12 (400..411)
O_SDECK = 412            # 24 (412..435)
O_SDISC = 436            # 24 (436..459)
O_SPROG_REV = 460        # 8  (460..467)

O_WAVE_DEPTH = 472       # 24 (472..495)
O_WAVE_STEP = 496        # 24 (496..519)
O_FOLIO_KNOWN = 520      # 4  (520..523): exact known top playerDeck card IDs (-1 empty)
O_DREAD_DRAW_AT = 524    # 4  (524..527): public draw indices when each Dread Rising was drawn (-1 undrawn)

O_PROMPT = 528           # 16 * 14 = 224 (528..751)
MAX_PROMPT_QUEUE = 16
PROMPT_WIDTH = 14

O_CONT = 752             # 64 * 10 = 640 (752..1391)
MAX_CONT_STACK = 64
CONT_WIDTH = 10

O_PDISC_SEG = 1392       # 60 (1392..1451): removed_dread_count when each card entered playerDiscard

STATE_STRIDE = 1456

MAX_LEGAL_ACTIONS = 512
ACTION_WIDTH = 10


# ---------------------------------------------------------------------------
# Compact Container (`EnvBuffers`) — Only 5 Contiguous NumPy Arrays!
# ---------------------------------------------------------------------------

@dataclass
class EnvBuffers:
    """Contiguous L1-cache-packed buffers for `num_envs` parallel Elder Seals games."""

    num_envs: int
    state_i16: np.ndarray      # int16[N, STATE_STRIDE]
    rng_state: np.ndarray      # uint32[N]
    seed: np.ndarray           # int64[N]
    legal_actions: np.ndarray  # int16[N, MAX_LEGAL_ACTIONS, ACTION_WIDTH]
    legal_counts: np.ndarray   # int32[N]

    @classmethod
    def allocate(cls, num_envs: int) -> "EnvBuffers":
        n = int(num_envs)
        return cls(
            num_envs=n,
            state_i16=np.zeros((n, STATE_STRIDE), dtype=np.int16),
            rng_state=np.zeros(n, dtype=np.uint32),
            seed=np.zeros(n, dtype=np.int64),
            legal_actions=np.zeros((n, MAX_LEGAL_ACTIONS, ACTION_WIDTH), dtype=np.int16),
            legal_counts=np.zeros(n, dtype=np.int32),
        )

    def clone(self) -> "EnvBuffers":
        return EnvBuffers(
            num_envs=self.num_envs,
            state_i16=self.state_i16.copy(),
            rng_state=self.rng_state.copy(),
            seed=self.seed.copy(),
            legal_actions=self.legal_actions.copy(),
            legal_counts=self.legal_counts.copy(),
        )


# ---------------------------------------------------------------------------
# Bit-Exact Mulberry32 PRNG (Matches `src/engine/rng.ts` Verbatim)
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def normalize_seed(seed: np.int64) -> np.uint32:
    x = np.uint32(seed & np.int64(0xFFFFFFFF))
    x = np.uint32(x + np.uint32(0x9E3779B9))
    x = np.uint32((x ^ (x >> np.uint32(16))) * np.uint32(0x85EBCA6B))
    x = np.uint32((x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35))
    return np.uint32(x ^ (x >> np.uint32(16)))


@njit(cache=True, inline="always")
def next_uint32(rng_state: np.uint32):
    next_state = np.uint32(rng_state + np.uint32(0x6D2B79F5))
    t = np.uint32((next_state ^ (next_state >> np.uint32(15))) * (np.uint32(1) | next_state))
    t = np.uint32(np.uint32(t + np.uint32((t ^ (t >> np.uint32(7))) * (np.uint32(61) | t))) ^ t)
    val = np.uint32(t ^ (t >> np.uint32(14)))
    return next_state, val


@njit(cache=True, inline="always")
def next_int(rng_state: np.uint32, max_exclusive: np.int32):
    if max_exclusive == 1:
        return rng_state, np.int32(0)
    m = np.uint64(max_exclusive)
    limit = (np.uint64(0x100000000) // m) * m
    state = rng_state
    while True:
        state, val = next_uint32(state)
        if np.uint64(val) < limit:
            return state, np.int32(np.uint64(val) % m)


@njit(cache=True)
def shuffle_inplace_i16(arr: np.ndarray, length: np.int32, rng_state: np.uint32) -> np.uint32:
    state = rng_state
    for i in range(length - 1, 0, -1):
        state, j = next_int(state, np.int32(i + 1))
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp
    return state


@njit(cache=True)
def pick_random_roles(num_players: np.int32, seed: np.int64, out_roles: np.ndarray) -> None:
    arr = np.empty(7, dtype=np.int16)
    for i in range(7):
        arr[i] = i
    rng = normalize_seed(seed)
    shuffle_inplace_i16(arr, np.int32(7), rng)
    for i in range(4):
        out_roles[i] = arr[i] if i < num_players else ROLE_PAD


# ---------------------------------------------------------------------------
# Fast Single-Row State Helpers (All Take `st: int16[STATE_STRIDE]`)
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _inv_off(p: int) -> int:
    return O_INV + p * INV_STRIDE


@njit(cache=True, inline="always")
def _is_oo_active(st: np.ndarray, target_oo: int) -> bool:
    for s in range(7):
        if st[O_OO_ID + s] == target_oo and st[O_OO_REV + s] != 0 and st[O_OO_CANC + s] == 0:
            return True
    return False


@njit(cache=True, inline="always")
def _revealed_oo_count(st: np.ndarray) -> int:
    c = 0
    for s in range(7):
        if st[O_OO_REV + s] != 0:
            c += 1
    return c


@njit(cache=True, inline="always")
def _current_summon_rate(st: np.ndarray) -> int:
    rev = _revealed_oo_count(st)
    if rev > 6:
        rev = 6
    return int(SUMMONING_RATE_TRACK[rev])


@njit(cache=True, inline="always")
def _max_actions(role: int, is_insane: int) -> int:
    return int(ROLE_INSANE_MAX_ACTIONS[role]) if is_insane != 0 else int(ROLE_SANE_MAX_ACTIONS[role])


@njit(cache=True, inline="always")
def _hand_limit(role: int, is_insane: int) -> int:
    return int(ROLE_INSANE_HAND_LIMIT[role]) if is_insane != 0 else int(ROLE_SANE_HAND_LIMIT[role])


@njit(cache=True, inline="always")
def _is_open_gate(st: np.ndarray, loc: int) -> bool:
    return LOC_IS_GATE[loc] != 0 and st[O_GATE_SEALED + LOC_TOWN[loc]] == 0


@njit(cache=True, inline="always")
def _dist_to_open_gate(st: np.ndarray, loc: int) -> int:
    best = 99
    for t in range(4):
        if st[O_GATE_SEALED + t] == 0:
            d = int(ALL_PAIRS_DIST[loc, GATE_LOCS[t]])
            if d < best:
                best = d
    return best


@njit(cache=True, inline="always")
def _is_ithaqua_blocking(st: np.ndarray, p: int) -> bool:
    if not _is_oo_active(st, OO_ITHAQUA):
        return False
    po = _inv_off(p)
    if st[po + I_ROLE] == ROLE_CHAUFFEUR:
        return False
    loc = int(st[po + I_LOC])
    return st[O_CULTISTS + loc] >= 2 and st[po + I_DEF_CULT_LOC] != loc


@njit(cache=True, inline="always")
def _has_dread_cont(st: np.ndarray) -> bool:
    cl = int(st[S_CONT_LEN])
    for i in range(cl):
        if st[O_CONT + i * CONT_WIDTH] == CONT_DREAD_RISING_STEP:
            return True
    return False


@njit(cache=True, inline="always")
def _remove_hand_card(st: np.ndarray, p: int, card_id: int) -> None:
    po = _inv_off(p)
    hlen = int(st[po + I_HAND_LEN])
    ho = po + I_HAND
    for i in range(hlen):
        if st[ho + i] == card_id:
            for j in range(i, hlen - 1):
                st[ho + j] = st[ho + j + 1]
            st[ho + hlen - 1] = -1
            st[po + I_HAND_LEN] = hlen - 1
            return


@njit(cache=True, inline="always")
def _append_hand_card(st: np.ndarray, p: int, card_id: int) -> None:
    po = _inv_off(p)
    hlen = int(st[po + I_HAND_LEN])
    assert hlen < MAX_HAND, "MAX_HAND overflow"
    st[po + I_HAND + hlen] = card_id
    st[po + I_HAND_LEN] = hlen + 1


@njit(cache=True, inline="always")
def _append_pdisc(st: np.ndarray, card_id: int) -> None:
    dlen = int(st[S_PDISC_LEN])
    assert dlen < 60, "O_PDISC overflow"
    st[O_PDISC + dlen] = card_id
    st[O_PDISC_SEG + dlen] = st[S_REMOVED_DREAD]
    st[S_PDISC_LEN] = dlen + 1


@njit(cache=True, inline="always")
def _remove_pdisc(st: np.ndarray, card_id: int) -> None:
    dlen = int(st[S_PDISC_LEN])
    for i in range(dlen):
        if st[O_PDISC + i] == card_id:
            for j in range(i, dlen - 1):
                st[O_PDISC + j] = st[O_PDISC + j + 1]
                st[O_PDISC_SEG + j] = st[O_PDISC_SEG + j + 1]
            st[O_PDISC + dlen - 1] = -1
            st[O_PDISC_SEG + dlen - 1] = 0
            st[S_PDISC_LEN] = dlen - 1
            return


# ---------------------------------------------------------------------------
# Public Summoning Wave Tracker (`tacticalCues.ts` Isomorphic)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _wave_on_draw(st: np.ndarray, loc: int, is_top_summon_draw: bool) -> None:
    old_w = int(st[O_WAVE_DEPTH + loc])
    st[O_WAVE_DEPTH + loc] = -1
    if is_top_summon_draw:
        st[O_WAVE_STEP + loc] = 1
    if old_w >= 1:
        still_has = False
        for i in range(24):
            if st[O_WAVE_DEPTH + i] == old_w:
                still_has = True
                break
        if not still_has:
            for i in range(24):
                if st[O_WAVE_DEPTH + i] > old_w:
                    st[O_WAVE_DEPTH + i] -= 1


@njit(cache=True)
def _wave_on_reshuffle(st: np.ndarray) -> None:
    ran_dry = True
    for i in range(24):
        if st[O_WAVE_DEPTH + i] >= 0:
            ran_dry = False
            break
    fresh_cnt = 0
    for i in range(24):
        if st[O_WAVE_DEPTH + i] == -1 and ((not ran_dry) or st[O_WAVE_STEP + i] == 0):
            fresh_cnt += 1
    use_filter = fresh_cnt > 0
    if not use_filter:
        for i in range(24):
            if st[O_WAVE_DEPTH + i] == -1:
                fresh_cnt += 1
    if fresh_cnt == 0:
        return
    for i in range(24):
        if st[O_WAVE_DEPTH + i] >= 1:
            st[O_WAVE_DEPTH + i] += 1
    for i in range(24):
        if st[O_WAVE_DEPTH + i] == -1:
            if (not use_filter) or (not ran_dry) or (st[O_WAVE_STEP + i] == 0):
                st[O_WAVE_DEPTH + i] = 1


# ---------------------------------------------------------------------------
# Prompt Queue & Continuation Stack Manipulation
# ---------------------------------------------------------------------------

@njit(cache=True)
def _push_prompt_front(
    st: np.ndarray,
    kind: int,
    a1: int = 0, a2: int = 0, a3: int = 0, a4: int = 0, a5: int = 0, a6: int = 0,
    a7: int = 0, a8: int = 0, a9: int = 0, a10: int = 0, a11: int = 0, a12: int = 0, a13: int = 0,
) -> None:
    pl = int(st[S_PROMPT_LEN])
    assert pl < MAX_PROMPT_QUEUE, "MAX_PROMPT_QUEUE overflow"
    for i in range(pl, 0, -1):
        dst = O_PROMPT + i * PROMPT_WIDTH
        src = dst - PROMPT_WIDTH
        for k in range(PROMPT_WIDTH):
            st[dst + k] = st[src + k]
    p0 = O_PROMPT
    st[p0 + 0] = kind
    st[p0 + 1] = a1
    st[p0 + 2] = a2
    st[p0 + 3] = a3
    st[p0 + 4] = a4
    st[p0 + 5] = a5
    st[p0 + 6] = a6
    st[p0 + 7] = a7
    st[p0 + 8] = a8
    st[p0 + 9] = a9
    st[p0 + 10] = a10
    st[p0 + 11] = a11
    st[p0 + 12] = a12
    st[p0 + 13] = a13
    st[S_PROMPT_LEN] = pl + 1


@njit(cache=True)
def _pop_prompt_front(st: np.ndarray) -> None:
    pl = int(st[S_PROMPT_LEN])
    assert pl > 0, "PROMPT_QUEUE underflow"
    for i in range(pl - 1):
        dst = O_PROMPT + i * PROMPT_WIDTH
        src = dst + PROMPT_WIDTH
        for k in range(PROMPT_WIDTH):
            st[dst + k] = st[src + k]
    st[S_PROMPT_LEN] = pl - 1


@njit(cache=True)
def _push_cont(
    st: np.ndarray,
    kind: int,
    a1: int = 0, a2: int = 0, a3: int = 0, a4: int = 0, a5: int = 0,
    a6: int = 0, a7: int = 0, a8: int = 0, a9: int = 0,
) -> None:
    cl = int(st[S_CONT_LEN])
    assert cl < MAX_CONT_STACK, "MAX_CONT_STACK overflow"
    co = O_CONT + cl * CONT_WIDTH
    st[co + 0] = kind
    st[co + 1] = a1
    st[co + 2] = a2
    st[co + 3] = a3
    st[co + 4] = a4
    st[co + 5] = a5
    st[co + 6] = a6
    st[co + 7] = a7
    st[co + 8] = a8
    st[co + 9] = a9
    st[S_CONT_LEN] = cl + 1


@njit(cache=True)
def _push_check_hand_limit(st: np.ndarray, p: int) -> None:
    """Push `CONT_CHECK_HAND_LIMIT(p)`, deduplicating within the contiguous top block.

    Prevents unbounded duplicate `CONT_CHECK_HAND_LIMIT` accumulation when Sane
    Antiquarian Illusionist performs repeated free Relic trades during
    `PROMPT_BETWEEN_DREAD_RISING` (where hand-limit checks remain deferred until
    after Dread Rising #2). Moving an existing duplicate for `p` to the top
    preserves exact LIFO first-resolution order while bounding deferred frames
    to at most 4 (one per investigator).
    """
    cl = int(st[S_CONT_LEN])
    dup_idx = -1
    for i in range(cl - 1, -1, -1):
        co = O_CONT + i * CONT_WIDTH
        if st[co] != CONT_CHECK_HAND_LIMIT:
            break
        if st[co + 1] == p:
            dup_idx = i
            break
    if dup_idx >= 0:
        for j in range(dup_idx, cl - 1):
            dst = O_CONT + j * CONT_WIDTH
            src = dst + CONT_WIDTH
            for m in range(CONT_WIDTH):
                st[dst + m] = st[src + m]
        top = O_CONT + (cl - 1) * CONT_WIDTH
        st[top + 0] = CONT_CHECK_HAND_LIMIT
        st[top + 1] = p
        for m in range(2, CONT_WIDTH):
            st[top + m] = 0
        return
    _push_cont(st, CONT_CHECK_HAND_LIMIT, p)


@njit(cache=True, inline="always")
def _trigger_defeat(st: np.ndarray, reason: int) -> None:
    st[S_TURN_PHASE] = PHASE_GAME_OVER
    st[S_OUTCOME] = OUTCOME_LOST
    st[S_LOSS_REASON] = reason
    st[S_PROMPT_LEN] = 0
    st[S_CONT_LEN] = 0
    st[S_SPROG_ACTIVE] = 0
    st[S_SPROG_WINDOW] = 0
    for i in range(24):
        st[O_WAVE_STEP + i] = 0


@njit(cache=True, inline="always")
def _recompute_actions_rem(st: np.ndarray) -> None:
    if st[S_TURN_PHASE] != PHASE_ACTIONS:
        return
    apo = _inv_off(int(st[S_ACTIVE_PLAYER]))
    rem = (
        _max_actions(int(st[apo + I_ROLE]), int(st[apo + I_INSANE]))
        + int(st[S_BONUS_ACTIONS])
        - int(st[S_ACTIONS_TAKEN])
    )
    st[S_ACTIONS_REM] = rem if rem > 0 else 0


@njit(cache=True, inline="always")
def _has_prompt_kind(st: np.ndarray, target_pk: int) -> bool:
    pl = int(st[S_PROMPT_LEN])
    for i in range(pl):
        if int(st[O_PROMPT + i * PROMPT_WIDTH]) == target_pk:
            return True
    return False


@njit(cache=True)
def _has_voluntary_relic_or_free_trade(st: np.ndarray) -> bool:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return False
    np_cnt = int(st[S_NUM_PLAYERS])
    act_p = int(st[S_ACTIVE_PLAYER])
    yog = _is_oo_active(st, OO_YOG_SOTHOTH)

    for p in range(np_cnt):
        po = _inv_off(p)
        hlen = int(st[po + I_HAND_LEN])

        # 1. Check voluntary non-actionsPhaseOnly Relic play (allowNoop=False)
        if (not yog) or (p == act_p):
            for hi in range(hlen):
                cid = int(st[po + I_HAND + hi])
                if cid < RELIC_CARD_BASE or cid >= DREAD_CARD_BASE:
                    continue
                rid = cid - RELIC_CARD_BASE
                if RELIC_ACTIONS_PHASE_ONLY[rid] != 0:
                    continue
                if (
                    rid == REL_GRANITE_FETISH
                    or rid == REL_BOWDOIN_FOLIO
                    or rid == REL_FRESNEL_LENS
                    or rid == REL_SILVER_HARBOR_KEY
                    or rid == REL_FOG_BELL_CHIME
                    or rid == REL_CAULKED_IRON_BOX
                ):
                    return True
                if rid == REL_BEACON_LAMP:
                    for loc in range(24):
                        if st[O_CULTISTS + loc] > 0 or st[O_SHOGGOTHS + loc] > 0:
                            return True
                elif rid == REL_GRANITE_WARD_STONE:
                    for t in range(4):
                        if st[O_GATE_SEALED + t] != 0 and st[O_GATE_WARDED + t] == 0:
                            return True
                elif rid == REL_MARINERS_SANDGLASS:
                    dlen = int(st[S_PDISC_LEN])
                    for di in range(dlen):
                        if int(st[O_PDISC + di]) < RELIC_CARD_BASE:
                            return True
                elif rid == REL_SIGIL_OF_LENG:
                    for s in range(7):
                        if st[O_OO_REV + s] != 0 and st[O_OO_CANC + s] == 0:
                            if OLD_ONE_KIND[int(st[O_OO_ID + s])] == 1:
                                return True
                elif rid == REL_BINNACLE_MIRROR:
                    has_my_clue = False
                    for k in range(hlen):
                        if int(st[po + I_HAND + k]) < RELIC_CARD_BASE:
                            has_my_clue = True
                            break
                    if has_my_clue:
                        for other in range(np_cnt):
                            if other == p:
                                continue
                            opo = _inv_off(other)
                            ohlen = int(st[opo + I_HAND_LEN])
                            for k in range(ohlen):
                                if int(st[opo + I_HAND + k]) < RELIC_CARD_BASE:
                                    return True

        # 2. Check Sane Illusionist co-located free Relic trade (not blocked by Yog-Sothoth)
        if st[po + I_ROLE] == ROLE_ILLUSIONIST and st[po + I_INSANE] == 0:
            iloc = int(st[po + I_LOC])
            ill_has_rel = False
            for k in range(hlen):
                c = int(st[po + I_HAND + k])
                if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                    ill_has_rel = True
                    break
            for peer in range(np_cnt):
                if peer == p:
                    continue
                ppo = _inv_off(peer)
                if st[ppo + I_LOC] != iloc:
                    continue
                if ill_has_rel:
                    return True
                phlen = int(st[ppo + I_HAND_LEN])
                for k in range(phlen):
                    c = int(st[ppo + I_HAND + k])
                    if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                        return True
    return False


# ---------------------------------------------------------------------------
# Shoggoth & Occupant Helpers
# ---------------------------------------------------------------------------

@njit(cache=True)
def _get_shoggoth_next_steps(st: np.ndarray, from_loc: int, out_cands: np.ndarray):
    d_from = _dist_to_open_gate(st, from_loc)
    if d_from == 0:
        return True, 0, 0
    if d_from >= 99:
        return False, 99, 0
    cnt = 0
    deg = int(ADJ_DEG[from_loc])
    for k in range(deg):
        nb = int(ADJ_LIST[from_loc, k])
        if _dist_to_open_gate(st, nb) == d_from - 1:
            out_cands[cnt] = nb
            cnt += 1
    for i in range(1, cnt):
        key = out_cands[i]
        j = i - 1
        while j >= 0 and out_cands[j] > key:
            out_cands[j + 1] = out_cands[j]
            j -= 1
        out_cands[j + 1] = key
    return False, d_from, cnt


@njit(cache=True)
def _sync_outer_shoggoth_waves(st: np.ndarray, from_loc: int, to_loc: int) -> None:
    cl = int(st[S_CONT_LEN])
    for i in range(cl):
        co = O_CONT + i * CONT_WIDTH
        if st[co] == CONT_SHOGGOTH_MOVE_WAVE:
            cnt = int(st[co + 2])
            for k in range(cnt):
                if st[co + 3 + k] == from_loc:
                    if to_loc < 0:
                        for m in range(k, cnt - 1):
                            st[co + 3 + m] = st[co + 4 + m]
                        st[co + 2] = cnt - 1
                    else:
                        st[co + 3 + k] = to_loc
                    break


@njit(cache=True)
def _push_shoggoth_wave_if_any(st: np.ndarray, ctx: int) -> None:
    locs = np.full(3, -1, dtype=np.int16)
    cnt = 0
    for loc in range(24):
        c = int(st[O_SHOGGOTHS + loc])
        for _ in range(c):
            locs[cnt] = loc
            cnt += 1
    if cnt > 0:
        _push_cont(st, CONT_SHOGGOTH_MOVE_WAVE, ctx, cnt, int(locs[0]), int(locs[1]), int(locs[2]))


@njit(cache=True)
def _push_occupant_rolls(st: np.ndarray, loc: int, reason: int) -> None:
    np_cnt = int(st[S_NUM_PLAYERS])
    invs = np.zeros(4, dtype=np.int16)
    cnt = 0
    for p in range(np_cnt):
        if st[_inv_off(p) + I_LOC] == loc:
            invs[cnt] = p
            cnt += 1
    if cnt > 0:
        _push_cont(
            st, CONT_SANITY_ROLLS, cnt,
            int(invs[0]), reason, int(invs[1]), reason,
            int(invs[2]), reason, int(invs[3]), reason,
        )


@njit(cache=True)
def _draw_bottom_summon(st: np.ndarray, rng: np.uint32):
    if st[S_SDECK_LEN] == 0:
        excl = np.zeros(24, dtype=np.int8)
        if st[S_SPROG_ACTIVE] != 0:
            rlen = int(st[S_SPROG_REV_LEN])
            for i in range(rlen):
                excl[st[O_SPROG_REV + i]] = 1
        pool = np.empty(24, dtype=np.int16)
        kept = np.empty(24, dtype=np.int16)
        plen = 0
        klen = 0
        dlen = int(st[S_SDISC_LEN])
        for i in range(dlen):
            c = st[O_SDISC + i]
            if excl[c] == 0:
                pool[plen] = c
                plen += 1
            else:
                kept[klen] = c
                klen += 1
        if plen == 0:
            for i in range(dlen):
                pool[i] = st[O_SDISC + i]
            plen = dlen
            klen = 0
        rng = shuffle_inplace_i16(pool, np.int32(plen), rng)
        for i in range(plen):
            st[O_SDECK + i] = pool[i]
        st[S_SDECK_LEN] = plen
        for i in range(klen):
            st[O_SDISC + i] = kept[i]
        st[S_SDISC_LEN] = klen
        _wave_on_reshuffle(st)

    slen = int(st[S_SDECK_LEN])
    bottom_loc = int(st[O_SDECK + slen - 1])
    st[O_SDECK + slen - 1] = -1
    st[S_SDECK_LEN] = slen - 1
    dlen = int(st[S_SDISC_LEN])
    st[O_SDISC + dlen] = bottom_loc
    st[S_SDISC_LEN] = dlen + 1
    _wave_on_draw(st, bottom_loc, False)
    return rng, bottom_loc


# ---------------------------------------------------------------------------
# Core Primitives: Sanity Loss, Rite of Awakening, Cultist Placement, Sanity Roll
# ---------------------------------------------------------------------------

@njit(cache=True)
def _apply_sanity_loss(st: np.ndarray, p: int, amount: int) -> None:
    if st[S_OUTCOME] != OUTCOME_ONGOING or amount <= 0:
        return
    po = _inv_off(p)
    san = int(st[po + I_SANITY])
    if san <= 0:
        return
    new_san = san - amount
    if new_san < 0:
        new_san = 0
    became_insane = (st[po + I_INSANE] == 0) and (new_san == 0)
    st[po + I_SANITY] = new_san
    if became_insane:
        st[po + I_INSANE] = 1
        if p == st[S_ACTIVE_PLAYER] and st[S_TURN_PHASE] == PHASE_ACTIONS:
            _recompute_actions_rem(st)
        np_cnt = int(st[S_NUM_PLAYERS])
        all_ins = True
        for i in range(np_cnt):
            if st[_inv_off(i) + I_INSANE] == 0:
                all_ins = False
                break
        if all_ins:
            _trigger_defeat(st, LOSS_ALL_INSANE)
            return
        lim = _hand_limit(int(st[po + I_ROLE]), 1)
        if st[po + I_HAND_LEN] > lim:
            cl = int(st[S_CONT_LEN])
            ins = cl
            for idx in range(cl):
                k = st[O_CONT + idx * CONT_WIDTH]
                if k == CONT_DREAD_RISING_STEP or k == CONT_RESUME_SUMMONING_STEP:
                    ins = idx
                    break
            if ins == cl:
                _push_check_hand_limit(st, p)
            else:
                if ins > 0 and st[O_CONT + (ins - 1) * CONT_WIDTH] == CONT_CHECK_HAND_LIMIT and st[O_CONT + (ins - 1) * CONT_WIDTH + 1] == p:
                    return
                assert cl < MAX_CONT_STACK, "MAX_CONT_STACK overflow"
                for j in range(cl, ins, -1):
                    dst = O_CONT + j * CONT_WIDTH
                    src = dst - CONT_WIDTH
                    for m in range(CONT_WIDTH):
                        st[dst + m] = st[src + m]
                co = O_CONT + ins * CONT_WIDTH
                st[co] = CONT_CHECK_HAND_LIMIT
                st[co + 1] = p
                for m in range(2, CONT_WIDTH):
                    st[co + m] = 0
                st[S_CONT_LEN] = cl + 1


@njit(cache=True)
def _resolve_rite(st: np.ndarray, rng: np.uint32) -> np.uint32:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return rng
    slot_idx = -1
    for s in range(7):
        if st[O_OO_REV + s] == 0:
            slot_idx = s
            break
    if slot_idx < 0:
        return rng

    st[O_OO_REV + slot_idx] = 1
    oo = int(st[O_OO_ID + slot_idx])
    np_cnt = int(st[S_NUM_PLAYERS])

    if oo == OO_CTHULHU:
        _trigger_defeat(st, LOSS_CTHULHU)
        return rng
    if oo == OO_AZATHOTH:
        if st[S_CULTIST_SUPPLY] < 3:
            _trigger_defeat(st, LOSS_NO_CULTISTS)
            return rng
        st[S_CULTIST_SUPPLY] -= 3
        st[S_AZATHOTH_REM] += 3
        return rng
    if oo == OO_ATLACH_NACHA:
        _push_prompt_front(
            st, PROMPT_ATLACH_NACHA, np_cnt,
            0, 1 if np_cnt > 1 else -1, 2 if np_cnt > 2 else -1, 3 if np_cnt > 3 else -1,
        )
        return rng
    if oo == OO_DAGON:
        _push_cont(st, CONT_DAGON_GATES, 0)
        return rng
    if oo == OO_HASTUR:
        rng, loc = _draw_bottom_summon(st, rng)
        town = int(LOC_TOWN[loc])
        spawned = False
        if st[O_GATE_WARDED + town] == 0:
            if st[S_SHOGGOTH_SUPPLY] <= 0:
                _trigger_defeat(st, LOSS_NO_SHOGGOTHS)
                return rng
            st[S_SHOGGOTH_SUPPLY] -= 1
            st[O_SHOGGOTHS + loc] += 1
            spawned = True
        _push_shoggoth_wave_if_any(st, 1)
        if spawned:
            _push_occupant_rolls(st, loc, SANITY_SHOGGOTH_ENTERED)
        return rng
    if oo == OO_SHUB_NIGGURATH:
        _push_cont(st, CONT_SHUB_NIGGURATH_DRAWS, 4)
        return rng
    if oo == OO_SHUDDE_MELL:
        req = int(PC_SHUDDE_MELL_LOSS[np_cnt])
        tot_san = 0
        for p in range(np_cnt):
            tot_san += int(st[_inv_off(p) + I_SANITY])
        if tot_san <= req:
            for p in range(np_cnt):
                san = int(st[_inv_off(p) + I_SANITY])
                if san > 0 and st[S_OUTCOME] == OUTCOME_ONGOING:
                    _apply_sanity_loss(st, p, san)
            return rng
        _push_prompt_front(st, PROMPT_SHUDDE_MELL, req)
        return rng
    if oo == OO_TSATHOGGUA:
        req = int(PC_TSATHOGGUA_DISCARD[np_cnt])
        tot_cards = 0
        for p in range(np_cnt):
            tot_cards += int(st[_inv_off(p) + I_HAND_LEN])
        if tot_cards <= req:
            for p in range(np_cnt):
                po = _inv_off(p)
                hlen = int(st[po + I_HAND_LEN])
                for i in range(hlen):
                    _append_pdisc(st, int(st[po + I_HAND + i]))
                    st[po + I_HAND + i] = -1
                st[po + I_HAND_LEN] = 0
            return rng
        _push_prompt_front(st, PROMPT_TSATHOGGUA, req)
        return rng
    return rng


@njit(cache=True)
def _place_cultist(st: np.ndarray, loc: int, rng: np.uint32) -> np.uint32:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return rng
    if st[O_GATE_WARDED + LOC_TOWN[loc]] != 0:
        return rng
    if st[O_CULTISTS + loc] >= MAX_CULTISTS_PER_LOC:
        return _resolve_rite(st, rng)
    if st[S_CULTIST_SUPPLY] <= 0:
        _trigger_defeat(st, LOSS_NO_CULTISTS)
        return rng
    st[S_CULTIST_SUPPLY] -= 1
    st[O_CULTISTS + loc] += 1
    return rng


@njit(cache=True)
def _resolve_sanity_roll(st: np.ndarray, p: int, reason: int, rng: np.uint32) -> np.uint32:
    if st[S_OUTCOME] != OUTCOME_ONGOING or st[S_STRONGBOX_OWNER] >= 0:
        return rng
    rng, die_idx = next_int(rng, np.int32(6))
    face = int(SANITY_DIE_FACES_6[die_idx])
    if reason == SANITY_INSANE_SLAYER_EMPTY:
        if face == 1 or face == 2:
            _push_cont(st, CONT_PLACE_CULTISTS, int(st[_inv_off(p) + I_LOC]), 1)
        return rng
    if face == 1:
        _apply_sanity_loss(st, p, 1)
    elif face == 2:
        _apply_sanity_loss(st, p, 2)
    elif face == 3:
        loc = int(st[_inv_off(p) + I_LOC])
        cnt = 1 if st[O_CULTISTS + loc] >= MAX_CULTISTS_PER_LOC else 2
        _push_cont(st, CONT_PLACE_CULTISTS, loc, cnt)
    return rng


# ---------------------------------------------------------------------------
# Universal LIFO Continuation Machine (`_drain_continuations`)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _drain_continuations(st: np.ndarray, rng: np.uint32, stop_at_len: int) -> np.uint32:
    cands = np.empty(6, dtype=np.int16)

    while st[S_OUTCOME] == OUTCOME_ONGOING and st[S_CONT_LEN] > stop_at_len:
        top_idx = int(st[S_CONT_LEN]) - 1
        co = O_CONT + top_idx * CONT_WIDTH
        top_kind = int(st[co])

        if st[S_PROMPT_LEN] > 0:
            pk = int(st[O_PROMPT])
            can_drain_between = (
                (
                    pk == PROMPT_BETWEEN_DREAD_RISING
                    and top_kind != CONT_POST_DRAW_FINALIZE
                    and top_kind != CONT_DREAD_RISING_STEP
                    and top_kind != CONT_CHECK_HAND_LIMIT
                )
                or (
                    pk == PROMPT_BETWEEN_SUMMONING
                    and top_kind != CONT_RESUME_SUMMONING_STEP
                    and top_kind != CONT_FINISH_TURN
                )
                or (
                    pk == PROMPT_POST_SUMMONING
                    and top_kind != CONT_FINISH_TURN
                )
            )
            if not can_drain_between:
                break

        f1 = int(st[co + 1])
        f2 = int(st[co + 2])
        f3 = int(st[co + 3])
        f4 = int(st[co + 4])
        f5 = int(st[co + 5])
        f6 = int(st[co + 6])
        f7 = int(st[co + 7])
        f8 = int(st[co + 8])
        f9 = int(st[co + 9])
        st[S_CONT_LEN] = top_idx

        if top_kind == CONT_SANITY_ROLLS:
            if f1 <= 0:
                continue
            if f1 > 1:
                _push_cont(st, CONT_SANITY_ROLLS, f1 - 1, f4, f5, f6, f7, f8, f9, 0, 0)
            rng = _resolve_sanity_roll(st, f2, f3, rng)

        elif top_kind == CONT_PLACE_CULTISTS:
            if f2 <= 0:
                continue
            if f2 > 1:
                _push_cont(st, CONT_PLACE_CULTISTS, f1, f2 - 1)
            rng = _place_cultist(st, f1, rng)

        elif top_kind == CONT_DREAD_RISING_STEP:
            if f1 == 2:
                _push_cont(st, CONT_DREAD_RISING_STEP, 3, f2, f3)
                rng = _resolve_rite(st, rng)
            elif f1 == 3:
                _push_cont(st, CONT_DREAD_RISING_STEP, 4, f2, f3)
                rng, loc = _draw_bottom_summon(st, rng)
                if st[O_GATE_WARDED + LOC_TOWN[loc]] == 0:
                    if st[S_SHOGGOTH_SUPPLY] <= 0:
                        _trigger_defeat(st, LOSS_NO_SHOGGOTHS)
                    else:
                        st[S_SHOGGOTH_SUPPLY] -= 1
                        st[O_SHOGGOTHS + loc] += 1
                        _push_occupant_rolls(st, loc, SANITY_SHOGGOTH_ENTERED)
            else:
                dlen = int(st[S_SDISC_LEN])
                slen = int(st[S_SDECK_LEN])
                buf = np.empty(24, dtype=np.int16)
                for i in range(dlen):
                    buf[i] = st[O_SDISC + i]
                rng = shuffle_inplace_i16(buf, np.int32(dlen), rng)
                for i in range(slen - 1, -1, -1):
                    st[O_SDECK + i + dlen] = st[O_SDECK + i]
                for i in range(dlen):
                    st[O_SDECK + i] = buf[i]
                st[S_SDECK_LEN] = slen + dlen
                st[S_SDISC_LEN] = 0
                _wave_on_reshuffle(st)
                if f2 > 0:
                    _push_prompt_front(st, PROMPT_BETWEEN_DREAD_RISING, f2)

        elif top_kind == CONT_DAGON_GATES:
            if f1 >= 4:
                continue
            if f1 + 1 < 4:
                _push_cont(st, CONT_DAGON_GATES, f1 + 1)
            _push_cont(st, CONT_PLACE_CULTISTS, int(GATE_LOCS[f1]), 1)

        elif top_kind == CONT_SHUB_NIGGURATH_DRAWS:
            if f1 <= 0:
                continue
            rng, loc = _draw_bottom_summon(st, rng)
            if f1 > 1:
                _push_cont(st, CONT_SHUB_NIGGURATH_DRAWS, f1 - 1)
            _push_cont(st, CONT_PLACE_CULTISTS, loc, 1)

        elif top_kind == CONT_SHOGGOTH_MOVE_WAVE:
            ctx = f1
            cnt = f2
            if cnt <= 0:
                continue
            from_loc = f3
            rem0 = f4
            rem1 = f5
            rem_cnt = cnt - 1
            if st[O_SHOGGOTHS + from_loc] <= 0:
                if rem_cnt > 0:
                    _push_cont(st, CONT_SHOGGOTH_MOVE_WAVE, ctx, rem_cnt, rem0, rem1, -1)
                continue
            on_gate, _dist, n_cands = _get_shoggoth_next_steps(st, from_loc, cands)
            if on_gate:
                st[O_SHOGGOTHS + from_loc] -= 1
                st[S_SHOGGOTH_SUPPLY] += 1
                if ctx == 1:
                    _sync_outer_shoggoth_waves(st, from_loc, -1)
                if rem_cnt > 0:
                    _push_cont(st, CONT_SHOGGOTH_MOVE_WAVE, ctx, rem_cnt, rem0, rem1, -1)
                rng = _resolve_rite(st, rng)
            elif n_cands == 1:
                dest = int(cands[0])
                st[O_SHOGGOTHS + from_loc] -= 1
                st[O_SHOGGOTHS + dest] += 1
                if ctx == 1:
                    _sync_outer_shoggoth_waves(st, from_loc, dest)
                if rem_cnt > 0:
                    _push_cont(st, CONT_SHOGGOTH_MOVE_WAVE, ctx, rem_cnt, rem0, rem1, -1)
                _push_occupant_rolls(st, dest, SANITY_SHOGGOTH_ENTERED)
            elif n_cands >= 2:
                _push_prompt_front(
                    st, PROMPT_SHOGGOTH_TIE_BREAK, from_loc, n_cands,
                    int(cands[0]) if n_cands > 0 else -1,
                    int(cands[1]) if n_cands > 1 else -1,
                    int(cands[2]) if n_cands > 2 else -1,
                    int(cands[3]) if n_cands > 3 else -1,
                    rem_cnt,
                    rem0 if rem_cnt > 0 else -1,
                    rem1 if rem_cnt > 1 else -1,
                    -1,
                    ctx,
                )

        elif top_kind == CONT_POST_DRAW_FINALIZE:
            po = _inv_off(f1)
            lim = _hand_limit(int(st[po + I_ROLE]), int(st[po + I_INSANE]))
            if st[po + I_HAND_LEN] > lim:
                _push_cont(st, CONT_POST_DRAW_FINALIZE, f1)
                _push_prompt_front(st, PROMPT_HAND_LIMIT, f1, lim)
            else:
                st[S_TURN_PHASE] = PHASE_SUMMON

        elif top_kind == CONT_RESUME_SUMMONING_STEP:
            if st[S_SPROG_ACTIVE] == 0:
                continue
            if st[S_SPROG_SHOG_MOVES] > 0:
                st[S_SPROG_SHOG_MOVES] -= 1
                _push_cont(st, CONT_RESUME_SUMMONING_STEP)
                _push_shoggoth_wave_if_any(st, 0)
            elif st[S_SPROG_WINDOW] != 0:
                st[S_SPROG_WINDOW] = 0
                if st[S_SPROG_REM_DRAWS] > 0:
                    if _has_voluntary_relic_or_free_trade(st):
                        _push_cont(st, CONT_RESUME_SUMMONING_STEP)
                        _push_prompt_front(st, PROMPT_BETWEEN_SUMMONING, int(st[S_SPROG_REM_DRAWS]))
                        continue
                    # No voluntary Relic or free Magician trade available: draw next card immediately
                    _push_cont(st, CONT_RESUME_SUMMONING_STEP)
                else:
                    st[S_SPROG_ACTIVE] = 0
                    st[S_SPROG_REV_LEN] = 0
                    for i in range(24):
                        st[O_WAVE_STEP + i] = 0
                    if _has_voluntary_relic_or_free_trade(st):
                        _push_prompt_front(st, PROMPT_POST_SUMMONING)
            elif st[S_SPROG_REM_DRAWS] > 0:
                if st[S_SDECK_LEN] == 0:
                    excl = np.zeros(24, dtype=np.int8)
                    rlen = int(st[S_SPROG_REV_LEN])
                    for i in range(rlen):
                        excl[st[O_SPROG_REV + i]] = 1
                    pool = np.empty(24, dtype=np.int16)
                    kept = np.empty(24, dtype=np.int16)
                    plen = 0
                    klen = 0
                    dlen = int(st[S_SDISC_LEN])
                    for i in range(dlen):
                        c = st[O_SDISC + i]
                        if excl[c] == 0:
                            pool[plen] = c
                            plen += 1
                        else:
                            kept[klen] = c
                            klen += 1
                    rng = shuffle_inplace_i16(pool, np.int32(plen), rng)
                    for i in range(plen):
                        st[O_SDECK + i] = pool[i]
                    st[S_SDECK_LEN] = plen
                    for i in range(klen):
                        st[O_SDISC + i] = kept[i]
                    st[S_SDISC_LEN] = klen
                    _wave_on_reshuffle(st)

                loc = int(st[O_SDECK])
                slen = int(st[S_SDECK_LEN])
                for i in range(slen - 1):
                    st[O_SDECK + i] = st[O_SDECK + i + 1]
                st[O_SDECK + slen - 1] = -1
                st[S_SDECK_LEN] = slen - 1

                dlen = int(st[S_SDISC_LEN])
                st[O_SDISC + dlen] = loc
                st[S_SDISC_LEN] = dlen + 1

                rlen = int(st[S_SPROG_REV_LEN])
                st[O_SPROG_REV + rlen] = loc
                st[S_SPROG_REV_LEN] = rlen + 1
                st[S_SPROG_REM_DRAWS] -= 1
                st[S_SPROG_WINDOW] = 1
                if LOC_HAS_SHOGGOTH_ICON[loc] != 0:
                    st[S_SPROG_SHOG_MOVES] += 1

                _wave_on_draw(st, loc, True)
                _push_cont(st, CONT_RESUME_SUMMONING_STEP)
                _push_cont(st, CONT_PLACE_CULTISTS, loc, 1)
            else:
                st[S_SPROG_ACTIVE] = 0
                st[S_SPROG_REV_LEN] = 0
                st[S_SPROG_WINDOW] = 0
                for i in range(24):
                    st[O_WAVE_STEP + i] = 0

        elif top_kind == CONT_FINISH_TURN:
            act_p = int(st[S_ACTIVE_PLAYER])
            apo = _inv_off(act_p)
            must_play = False
            if (
                st[apo + I_ROLE] == ROLE_ILLUSIONIST
                and st[apo + I_INSANE] != 0
                and st[apo + I_PLAYED_RELIC] == 0
            ):
                hlen = int(st[apo + I_HAND_LEN])
                for i in range(hlen):
                    if st[apo + I_HAND + i] >= RELIC_CARD_BASE:
                        must_play = True
                        break
            if must_play:
                _push_cont(st, CONT_FINISH_TURN)
                _push_prompt_front(st, PROMPT_INSANE_ILLUSIONIST_RELIC, act_p)
                continue

            if st[S_STRONGBOX_OWNER] == act_p:
                next_ended = int(st[S_STRONGBOX_ENDED]) + 1
                thresh = 2 if st[S_STRONGBOX_OWN_TURN] != 0 else 1
                if next_ended >= thresh:
                    st[S_STRONGBOX_OWNER] = -1
                    st[S_STRONGBOX_OWN_TURN] = 0
                    st[S_STRONGBOX_ENDED] = 0
                else:
                    st[S_STRONGBOX_ENDED] = next_ended

            np_cnt = int(st[S_NUM_PLAYERS])
            next_p = (act_p + 1) % np_cnt
            for p in range(np_cnt):
                po = _inv_off(p)
                st[po + I_USED_SLAYER] = 0
                st[po + I_TRIG_SLAYER] = 0
                st[po + I_USED_CORR] = 0
                st[po + I_PLAYED_RELIC] = 0
                st[po + I_DEF_CULT_LOC] = -1
            st[S_TURN_NUMBER] += 1
            st[S_ACTIVE_PLAYER] = next_p
            st[S_TURN_PHASE] = PHASE_ACTIONS
            st[S_ACTIONS_TAKEN] = 0
            st[S_BONUS_ACTIONS] = 0
            npo = _inv_off(next_p)
            st[S_ACTIONS_REM] = _max_actions(int(st[npo + I_ROLE]), int(st[npo + I_INSANE]))
            for i in range(24):
                st[O_WAVE_STEP + i] = 0

        elif top_kind == CONT_CHECK_HAND_LIMIT:
            po = _inv_off(f1)
            lim = _hand_limit(int(st[po + I_ROLE]), int(st[po + I_INSANE]))
            if st[po + I_HAND_LEN] > lim:
                _push_prompt_front(st, PROMPT_HAND_LIMIT, f1, lim)

        elif top_kind == CONT_POST_SANCTUARY_ARRIVAL:
            if st[O_SHOGGOTHS + f2] > 0:
                _push_cont(st, CONT_SANITY_ROLLS, 1, f1, SANITY_ENTERED_SHOGGOTH)

        elif top_kind == CONT_RESUME_ATLACH_NACHA:
            if f1 > 0:
                _push_prompt_front(st, PROMPT_ATLACH_NACHA, f1, f2, f3, f4, f5)

    return rng


# ---------------------------------------------------------------------------
# Movement Arrival Helper
# ---------------------------------------------------------------------------

@njit(cache=True)
def _apply_arrival_rolls(st: np.ndarray, p: int, dest: int, moved: bool, extra_reason: int) -> None:
    reasons = np.zeros(4, dtype=np.int16)
    cnt = 0
    if extra_reason >= 0:
        reasons[cnt] = extra_reason
        cnt += 1
    if st[O_SHOGGOTHS + dest] > 0:
        reasons[cnt] = SANITY_ENTERED_SHOGGOTH
        cnt += 1
    po = _inv_off(p)
    if (
        moved
        and st[po + I_ROLE] == ROLE_SLAYER
        and st[po + I_INSANE] != 0
        and st[po + I_TRIG_SLAYER] == 0
        and st[O_CULTISTS + dest] == 0
    ):
        st[po + I_TRIG_SLAYER] = 1
        reasons[cnt] = SANITY_INSANE_SLAYER_EMPTY
        cnt += 1
    if cnt > 0:
        _push_cont(
            st, CONT_SANITY_ROLLS, cnt,
            p, int(reasons[0]), p, int(reasons[1]), p, int(reasons[2]), p, int(reasons[3]),
        )


# ---------------------------------------------------------------------------
# Game Initialization (`create_game_row` — Exact Official Setup Steps 1-8)
# ---------------------------------------------------------------------------

@njit(cache=True)
def create_game_row(
    st: np.ndarray,
    seed_val: np.int64,
    diff_val: int,
    np_cnt: int,
    roles_arr: np.ndarray,
    gates_to_win_val: int,
) -> np.uint32:
    for i in range(STATE_STRIDE):
        st[i] = 0

    st[S_DIFF] = diff_val
    st[S_NUM_PLAYERS] = np_cnt
    st[S_GATES_TO_WIN] = gates_to_win_val
    rng = normalize_seed(seed_val)

    # 1. Old Ones Track
    oo_pool = np.empty(11, dtype=np.int16)
    for i in range(11):
        oo_pool[i] = RANDOMIZABLE_OLD_ONES[i]
    rng = shuffle_inplace_i16(oo_pool, np.int32(11), rng)
    for i in range(6):
        st[O_OO_ID + i] = oo_pool[i]
    st[O_OO_ID + 6] = OO_CTHULHU
    for i in range(5):
        st[O_OO_UNUSED + i] = oo_pool[6 + i]

    # 2 & 3. Summoning Deck & Board Seeding
    s_pool = np.empty(24, dtype=np.int16)
    for i in range(24):
        s_pool[i] = i
    rng = shuffle_inplace_i16(s_pool, np.int32(24), rng)
    for i in range(7):
        st[O_SDISC + i] = s_pool[i]
        st[O_WAVE_DEPTH + s_pool[i]] = -1
    st[S_SDISC_LEN] = 7
    for i in range(17):
        st[O_SDECK + i] = s_pool[7 + i]
    st[S_SDECK_LEN] = 17

    st[O_CULTISTS + s_pool[0]] = 3
    st[O_CULTISTS + s_pool[1]] = 3
    st[O_CULTISTS + s_pool[2]] = 2
    st[O_CULTISTS + s_pool[3]] = 2
    st[O_CULTISTS + s_pool[4]] = 1
    st[O_CULTISTS + s_pool[5]] = 1
    init_shog_loc = int(s_pool[6])
    st[O_SHOGGOTHS + init_shog_loc] = 1

    st[S_CULTIST_SUPPLY] = TOTAL_CULTIST_SUPPLY - 12
    st[S_SHOGGOTH_SUPPLY] = TOTAL_SHOGGOTH_SUPPLY - 1

    # 4. Clues & Relics
    clues_per_town = 11 - int(DIFF_CLUES_REMOVED_PER_TOWN[diff_val])
    pre_crisis = np.empty(56, dtype=np.int16)
    pre_len = 0
    for t in range(4):
        for k in range(clues_per_town):
            pre_crisis[pre_len] = t * 11 + k
            pre_len += 1

    rel_pool = np.empty(12, dtype=np.int16)
    for i in range(12):
        rel_pool[i] = RELIC_CARD_BASE + i
    rng = shuffle_inplace_i16(rel_pool, np.int32(12), rng)
    rel_in_deck = int(PC_RELICS_IN_DECK[np_cnt])
    for i in range(rel_in_deck):
        pre_crisis[pre_len] = rel_pool[i]
        pre_len += 1
    res_len = 12 - rel_in_deck
    for i in range(res_len):
        st[O_RESERVE + i] = rel_pool[rel_in_deck + i]
    st[S_RESERVE_LEN] = res_len

    # 5. Shuffle pre-crisis deck & deal hands
    rng = shuffle_inplace_i16(pre_crisis, np.int32(pre_len), rng)
    start_hand_sz = int(PC_STARTING_HAND[np_cnt])
    deal_cur = 0
    for p in range(4):
        po = _inv_off(p)
        st[po + I_DEF_CULT_LOC] = -1
        for k in range(MAX_HAND):
            st[po + I_HAND + k] = -1
        if p < np_cnt:
            role = int(roles_arr[p])
            st[po + I_ROLE] = role
            st[po + I_LOC] = START_LOC
            st[po + I_SANITY] = STARTING_SANITY
            for k in range(start_hand_sz):
                st[po + I_HAND + k] = pre_crisis[deal_cur]
                deal_cur += 1
            hlen = start_hand_sz
            if role == ROLE_ILLUSIONIST and st[S_RESERVE_LEN] > 0:
                st[po + I_HAND + hlen] = st[O_RESERVE]
                hlen += 1
                rlen = int(st[S_RESERVE_LEN])
                for j in range(rlen - 1):
                    st[O_RESERVE + j] = st[O_RESERVE + j + 1]
                st[O_RESERVE + rlen - 1] = -1
                st[S_RESERVE_LEN] = rlen - 1
            st[po + I_HAND_LEN] = hlen
        else:
            st[po + I_ROLE] = ROLE_PAD
            st[po + I_LOC] = LOC_PAD

    # 6. Divide into 4 Dread Rising piles
    rem_len = pre_len - deal_cur
    base_sz = rem_len // 4
    extra = rem_len % 4
    pdeck_cur = 0
    pile_buf = np.empty(20, dtype=np.int16)
    pile_off = deal_cur
    for p_idx in range(4):
        psz = base_sz + (1 if p_idx < extra else 0)
        for k in range(psz):
            pile_buf[k] = pre_crisis[pile_off + k]
        pile_off += psz
        pile_buf[psz] = DREAD_CARD_BASE + p_idx
        rng = shuffle_inplace_i16(pile_buf, np.int32(psz + 1), rng)
        for k in range(psz + 1):
            st[O_PDECK + pdeck_cur] = pile_buf[k]
            pdeck_cur += 1
    st[S_PDECK_LEN] = pdeck_cur

    st[S_TURN_NUMBER] = 1
    st[S_ACTIVE_PLAYER] = 0
    st[S_TURN_PHASE] = PHASE_ACTIONS
    st[S_ACTIONS_TAKEN] = 0
    st[S_BONUS_ACTIONS] = 0
    st[S_SPROG_WINDOW] = 0
    st[S_ACTIONS_REM] = _max_actions(int(st[O_INV + I_ROLE]), 0)
    st[S_STRONGBOX_OWNER] = -1
    st[S_FOLIO_DRAW_AT] = -1
    st[S_FIRST_ACTION] = -1
    st[S_FOLIO_KNOWN_LEN] = 0
    st[S_DREAD_DRAWS_LEN] = 0
    for k in range(4):
        st[O_FOLIO_KNOWN + k] = -1
        st[O_DREAD_DRAW_AT + k] = -1

    if init_shog_loc == START_LOC:
        _push_occupant_rolls(st, START_LOC, SANITY_SHOGGOTH_ENTERED)
        rng = _drain_continuations(st, rng, 0)

    return rng


# ---------------------------------------------------------------------------
# Legal Action Generation (`gen_legal_actions_row` — Exact Match to `actions.ts`)
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _emit(
    la: np.ndarray, count: int,
    a0: int, a1: int = -1, a2: int = -1, a3: int = -1, a4: int = -1,
    a5: int = -1, a6: int = -1, a7: int = -1, a8: int = -1, a9: int = -1,
) -> int:
    assert count < MAX_LEGAL_ACTIONS, "MAX_LEGAL_ACTIONS overflow"
    la[count, 0] = a0
    la[count, 1] = a1
    la[count, 2] = a2
    la[count, 3] = a3
    la[count, 4] = a4
    la[count, 5] = a5
    la[count, 6] = a6
    la[count, 7] = a7
    la[count, 8] = a8
    la[count, 9] = a9
    return count + 1


@njit(cache=True)
def _check_relic_timing(st: np.ndarray, actor_p: int, rid: int) -> bool:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return False
    act_p = int(st[S_ACTIVE_PLAYER])
    yog = _is_oo_active(st, OO_YOG_SOTHOTH)
    if st[S_PROMPT_LEN] > 0:
        pk = int(st[O_PROMPT])
        if pk == PROMPT_INSANE_ILLUSIONIST_RELIC:
            if actor_p != int(st[O_PROMPT + 1]):
                return False
            if RELIC_ACTIONS_PHASE_ONLY[rid] != 0 and st[S_TURN_PHASE] != PHASE_ACTIONS:
                # Allow Scrimshaw Idol no-op escape ONLY if no other Relic is held in hand
                po = _inv_off(actor_p)
                hlen = int(st[po + I_HAND_LEN])
                for k in range(hlen):
                    c = int(st[po + I_HAND + k])
                    if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                        if RELIC_ACTIONS_PHASE_ONLY[c - RELIC_CARD_BASE] == 0:
                            return False
            return True
        if pk == PROMPT_HAND_LIMIT:
            if actor_p != int(st[O_PROMPT + 1]):
                return False
            if (st[S_SPROG_ACTIVE] != 0 and (not _has_prompt_kind(st, PROMPT_BETWEEN_SUMMONING))) or _has_dread_cont(st):
                return False
            if RELIC_ACTIONS_PHASE_ONLY[rid] != 0 and st[S_TURN_PHASE] != PHASE_ACTIONS:
                return False
            if yog and actor_p != act_p:
                return False
            return True
        if (
            pk == PROMPT_BETWEEN_DREAD_RISING
            or pk == PROMPT_BETWEEN_SUMMONING
            or pk == PROMPT_POST_SUMMONING
        ):
            if RELIC_ACTIONS_PHASE_ONLY[rid] != 0:
                return False
            if yog and actor_p != act_p:
                return False
            return True
        return False
    if st[S_SPROG_ACTIVE] != 0 or st[S_CONT_LEN] > 0:
        return False
    if RELIC_ACTIONS_PHASE_ONLY[rid] != 0 and st[S_TURN_PHASE] != PHASE_ACTIONS:
        return False
    if yog and actor_p != act_p:
        return False
    return True


@njit(cache=True)
def _allow_forced_noop(st: np.ndarray, actor_p: int) -> bool:
    if st[S_PROMPT_LEN] > 0:
        if st[O_PROMPT] == PROMPT_INSANE_ILLUSIONIST_RELIC and st[O_PROMPT + 1] == actor_p:
            return True
    act_p = int(st[S_ACTIVE_PLAYER])
    apo = _inv_off(act_p)
    return (
        actor_p == act_p
        and st[apo + I_ROLE] == ROLE_ILLUSIONIST
        and st[apo + I_INSANE] != 0
        and st[apo + I_PLAYED_RELIC] == 0
    )


@njit(cache=True)
def _append_relics_for_player(st: np.ndarray, actor_p: int, la: np.ndarray, count: int) -> int:
    po = _inv_off(actor_p)
    hlen = int(st[po + I_HAND_LEN])
    act_p = int(st[S_ACTIVE_PLAYER])
    np_cnt = int(st[S_NUM_PLAYERS])

    for hi in range(hlen):
        cid = int(st[po + I_HAND + hi])
        if cid < RELIC_CARD_BASE or cid >= DREAD_CARD_BASE:
            continue
        rid = cid - RELIC_CARD_BASE
        if not _check_relic_timing(st, actor_p, rid):
            continue
        allow_noop = _allow_forced_noop(st, actor_p)

        if rid == REL_BEACON_LAMP:
            start_cnt = count
            for loc in range(24):
                if st[O_SHOGGOTHS + loc] > 0:
                    count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, loc)
            c_locs = np.empty(24, dtype=np.int16)
            c_len = 0
            for lvl in range(3, 0, -1):
                for loc in range(24):
                    if st[O_CULTISTS + loc] == lvl:
                        c_locs[c_len] = loc
                        c_len += 1
            if c_len > 0:
                g = np.full(4, -1, dtype=np.int16)
                glen = 0
                for ci in range(c_len):
                    loc = int(c_locs[ci])
                    cc = int(st[O_CULTISTS + loc])
                    for _ in range(cc):
                        if glen < 4:
                            g[glen] = loc
                            glen += 1
                count = _emit(
                    la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1,
                    int(g[0]), int(g[1]), int(g[2]), int(g[3]),
                )
                # Spread bundle: 1 Cultist off each of top min(4, c_len) distinct hotspots
                if c_len >= 2:
                    sp = np.full(4, -1, dtype=np.int16)
                    sp_len = c_len if c_len < 4 else 4
                    for k in range(sp_len):
                        sp[k] = c_locs[k]
                    same_sp = sp_len == glen
                    if same_sp:
                        for k in range(sp_len):
                            if g[k] != sp[k]:
                                same_sp = False
                                break
                    if not same_sp:
                        count = _emit(
                            la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1,
                            int(sp[0]), int(sp[1]), int(sp[2]), int(sp[3]),
                        )
                for ci in range(c_len):
                    loc = int(c_locs[ci])
                    cc = int(st[O_CULTISTS + loc])
                    if cc > 4:
                        cc = 4
                    same = cc == glen
                    if same:
                        for k in range(cc):
                            if g[k] != loc:
                                same = False
                                break
                    if not same:
                        count = _emit(
                            la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1,
                            loc if cc > 0 else -1, loc if cc > 1 else -1,
                            loc if cc > 2 else -1, loc if cc > 3 else -1,
                        )
            if count == start_cnt and allow_noop:
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 2)

        elif rid == REL_SCRIMSHAW_IDOL:
            count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0 if st[S_TURN_PHASE] == PHASE_ACTIONS else 1)

        elif rid == REL_GRANITE_FETISH or rid == REL_BOWDOIN_FOLIO or rid == REL_FRESNEL_LENS or rid == REL_CAULKED_IRON_BOX:
            count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0)

        elif rid == REL_GRANITE_WARD_STONE:
            found = False
            for t in range(4):
                if st[O_GATE_SEALED + t] != 0 and st[O_GATE_WARDED + t] == 0:
                    found = True
                    count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, t)
            if (not found) and allow_noop:
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1, -1)

        elif rid == REL_MARINERS_SANDGLASS:
            seen_t = np.zeros(4, dtype=np.int8)
            found = False
            dlen = int(st[S_PDISC_LEN])
            for di in range(dlen):
                dc = int(st[O_PDISC + di])
                if dc < RELIC_CARD_BASE:
                    t = dc // 11
                    if seen_t[t] == 0:
                        seen_t[t] = 1
                        found = True
                        count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, dc)
            if (not found) and allow_noop:
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1, -1)

        elif rid == REL_SIGIL_OF_LENG:
            found = False
            for s in range(7):
                if st[O_OO_REV + s] != 0 and st[O_OO_CANC + s] == 0:
                    oo = int(st[O_OO_ID + s])
                    if OLD_ONE_KIND[oo] == 1:
                        found = True
                        count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, oo)
            if (not found) and allow_noop:
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1, -1)

        elif rid == REL_SILVER_HARBOR_KEY:
            act_loc = int(st[_inv_off(act_p) + I_LOC])
            for loc in range(24):
                if loc != act_loc:
                    count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, loc)

        elif rid == REL_FOG_BELL_CHIME:
            count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, -1)
            for p in range(np_cnt):
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1, p)

        elif rid == REL_BINNACLE_MIRROR:
            my_c = np.full(4, -1, dtype=np.int16)
            my_ord = np.full(4, -1, dtype=np.int8)
            my_n = 0
            for k in range(hlen):
                c = int(st[po + I_HAND + k])
                if c < RELIC_CARD_BASE:
                    t = c // 11
                    if my_c[t] < 0:
                        my_c[t] = c
                        my_ord[my_n] = t
                        my_n += 1
            start_cnt = count
            for other in range(np_cnt):
                if other == actor_p:
                    continue
                opo = _inv_off(other)
                ohlen = int(st[opo + I_HAND_LEN])
                th_c = np.full(4, -1, dtype=np.int16)
                th_ord = np.full(4, -1, dtype=np.int8)
                th_n = 0
                for k in range(ohlen):
                    c = int(st[opo + I_HAND + k])
                    if c < RELIC_CARD_BASE:
                        t = c // 11
                        if th_c[t] < 0:
                            th_c[t] = c
                            th_ord[th_n] = t
                            th_n += 1
                for mi in range(my_n):
                    mc = int(my_c[my_ord[mi]])
                    for ti in range(th_n):
                        tc = int(th_c[th_ord[ti]])
                        count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 0, mc, other, tc)
            if count == start_cnt and allow_noop:
                count = _emit(la, count, ACT_PLAY_RELIC, actor_p, cid, rid, 1)

    return count


@njit(cache=True)
def _append_free_illusionist_trades(st: np.ndarray, ill_p: int, la: np.ndarray, count: int) -> int:
    ipo = _inv_off(ill_p)
    if st[ipo + I_ROLE] != ROLE_ILLUSIONIST or st[ipo + I_INSANE] != 0:
        return count
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return count
    if st[S_PROMPT_LEN] == 0:
        if st[S_SPROG_ACTIVE] != 0 or st[S_CONT_LEN] > 0:
            return count
    elif st[O_PROMPT] == PROMPT_BETWEEN_DREAD_RISING:
        if st[S_SPROG_ACTIVE] != 0 or _has_dread_cont(st):
            return count
    elif st[O_PROMPT] == PROMPT_BETWEEN_SUMMONING or st[O_PROMPT] == PROMPT_POST_SUMMONING:
        pass
    else:
        return count

    np_cnt = int(st[S_NUM_PLAYERS])
    iloc = int(st[ipo + I_LOC])
    ihlen = int(st[ipo + I_HAND_LEN])
    for peer in range(np_cnt):
        if peer == ill_p:
            continue
        ppo = _inv_off(peer)
        if st[ppo + I_LOC] != iloc:
            continue
        for k in range(ihlen):
            c = int(st[ipo + I_HAND + k])
            if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                count = _emit(la, count, ACT_GIVE_RELIC, ill_p, peer, c, 1)
        phlen = int(st[ppo + I_HAND_LEN])
        for k in range(phlen):
            c = int(st[ppo + I_HAND + k])
            if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                count = _emit(la, count, ACT_TAKE_RELIC, ill_p, peer, c, 1)
    return count


@njit(cache=True, inline="always")
def _is_legal_cultist_dest(st: np.ndarray, frm: int, to: int, cur_to_cnt: int) -> bool:
    return frm != to and cur_to_cnt < MAX_CULTISTS_PER_LOC


@njit(cache=True)
def gen_legal_actions_row(st: np.ndarray, la: np.ndarray) -> int:
    if st[S_OUTCOME] != OUTCOME_ONGOING:
        return 0
    count = 0
    act_p = int(st[S_ACTIVE_PLAYER])
    np_cnt = int(st[S_NUM_PLAYERS])

    # Case 1: Active Prompt
    if st[S_PROMPT_LEN] > 0:
        pk = int(st[O_PROMPT])
        if pk == PROMPT_HAND_LIMIT:
            p = int(st[O_PROMPT + 1])
            po = _inv_off(p)
            seen_t = np.zeros(4, dtype=np.int8)
            hlen = int(st[po + I_HAND_LEN])
            for k in range(hlen):
                c = int(st[po + I_HAND + k])
                if c < RELIC_CARD_BASE:
                    t = c // 11
                    if seen_t[t] != 0:
                        continue
                    seen_t[t] = 1
                count = _emit(la, count, ACT_RESOLVE_HAND_LIMIT_DISCARD, p, c)
            count = _append_relics_for_player(st, p, la, count)
            return count

        if pk == PROMPT_SHOGGOTH_TIE_BREAK:
            nc = int(st[O_PROMPT + 2])
            for k in range(nc):
                count = _emit(la, count, ACT_RESOLVE_SHOGGOTH_TIE_BREAK, int(st[O_PROMPT + 3 + k]))
            return count

        if pk == PROMPT_INSANE_SANCTUARY:
            p = int(st[O_PROMPT + 1])
            count = _emit(la, count, ACT_RESOLVE_INSANE_SANCTUARY, p, int(SANCTUARY_LOCS[0]))
            count = _emit(la, count, ACT_RESOLVE_INSANE_SANCTUARY, p, int(SANCTUARY_LOCS[1]))
            return count

        if pk == PROMPT_ATLACH_NACHA:
            p = int(st[O_PROMPT + 2])
            po = _inv_off(p)
            can_lose = st[po + I_INSANE] == 0 and st[po + I_SANITY] >= 2
            warded = st[O_GATE_WARDED + int(LOC_TOWN[int(st[po + I_LOC])])] != 0
            if can_lose:
                count = _emit(la, count, ACT_RESOLVE_ATLACH_NACHA, p, 0)
            if not (warded and can_lose):
                count = _emit(la, count, ACT_RESOLVE_ATLACH_NACHA, p, 1)
            return count

        if pk == PROMPT_SHUDDE_MELL:
            tot_req = int(st[O_PROMPT + 1])
            s0 = int(st[_inv_off(0) + I_SANITY])
            s1 = int(st[_inv_off(1) + I_SANITY]) if np_cnt > 1 else 0
            s2 = int(st[_inv_off(2) + I_SANITY]) if np_cnt > 2 else 0
            s3 = int(st[_inv_off(3) + I_SANITY]) if np_cnt > 3 else 0
            tot_san = s0 + s1 + s2 + s3
            req = tot_req if tot_req < tot_san else tot_san
            rest0 = s1 + s2 + s3
            min0 = req - rest0 if req > rest0 else 0
            max0 = s0 if s0 < req else req
            for a0 in range(min0, max0 + 1):
                r1 = req - a0
                rest1 = s2 + s3
                min1 = r1 - rest1 if r1 > rest1 else 0
                max1 = s1 if s1 < r1 else r1
                for a1 in range(min1, max1 + 1):
                    r2 = r1 - a1
                    if np_cnt == 2:
                        if r2 == 0:
                            count = _emit(la, count, ACT_RESOLVE_SHUDDE_MELL, a0, a1, 0, 0)
                        continue
                    min2 = r2 - s3 if r2 > s3 else 0
                    max2 = s2 if s2 < r2 else r2
                    for a2 in range(min2, max2 + 1):
                        r3 = r2 - a2
                        if np_cnt == 3:
                            if r3 == 0:
                                count = _emit(la, count, ACT_RESOLVE_SHUDDE_MELL, a0, a1, a2, 0)
                            continue
                        if 0 <= r3 <= s3:
                            count = _emit(la, count, ACT_RESOLVE_SHUDDE_MELL, a0, a1, a2, r3)
            return count

        if pk == PROMPT_TSATHOGGUA:
            tot_req = int(st[O_PROMPT + 1])
            tot_cards = 0
            for p in range(np_cnt):
                tot_cards += int(st[_inv_off(p) + I_HAND_LEN])
            req = tot_req if tot_req < tot_cards else tot_cards
            if req == 0:
                return _emit(la, count, ACT_RESOLVE_TSATHOGGUA, 0)
            b_inv = np.empty(64, dtype=np.int16)
            b_cards = np.full((64, MAX_HAND), -1, dtype=np.int16)
            b_len = np.zeros(64, dtype=np.int16)
            nb = 0
            for p in range(np_cnt):
                po = _inv_off(p)
                c_b = np.full(4, -1, dtype=np.int16)
                hlen = int(st[po + I_HAND_LEN])
                for k in range(hlen):
                    c = int(st[po + I_HAND + k])
                    if c < RELIC_CARD_BASE:
                        t = c // 11
                        bi = int(c_b[t])
                        if bi < 0:
                            bi = nb
                            c_b[t] = bi
                            b_inv[bi] = p
                            b_len[bi] = 0
                            nb += 1
                        bl = int(b_len[bi])
                        b_cards[bi, bl] = c
                        b_len[bi] = bl + 1
                    else:
                        bi = nb
                        b_inv[bi] = p
                        b_cards[bi, 0] = c
                        b_len[bi] = 1
                        nb += 1
            suffix_cap = np.zeros(nb + 1, dtype=np.int16)
            for i in range(nb - 1, -1, -1):
                suffix_cap[i] = suffix_cap[i + 1] + b_len[i]
            stk_idx = np.zeros(68, dtype=np.int16)
            stk_rem = np.zeros(68, dtype=np.int16)
            stk_nt = np.zeros(68, dtype=np.int16)
            stk_mt = np.zeros(68, dtype=np.int16)
            stk_pc = np.zeros(68, dtype=np.int16)
            ch_inv = np.full(4, -1, dtype=np.int16)
            ch_crd = np.full(4, -1, dtype=np.int16)
            stk_idx[0] = 0
            stk_rem[0] = req
            stk_nt[0] = int(b_len[0]) if int(b_len[0]) < req else req
            stk_mt[0] = req - int(suffix_cap[1]) if req > int(suffix_cap[1]) else 0
            stk_pc[0] = 0
            sp = 1
            emitted = 0
            while sp > 0 and emitted < 128:
                top = sp - 1
                idx = int(stk_idx[top])
                rem = int(stk_rem[top])
                take = int(stk_nt[top])
                min_t = int(stk_mt[top])
                clen = int(stk_pc[top])
                if take < min_t:
                    sp -= 1
                    continue
                stk_nt[top] = take - 1
                for k in range(take):
                    ch_inv[clen] = b_inv[idx]
                    ch_crd[clen] = b_cards[idx, k]
                    clen += 1
                nrem = rem - take
                if nrem == 0:
                    count = _emit(
                        la, count, ACT_RESOLVE_TSATHOGGUA, req,
                        int(ch_inv[0]) if req > 0 else -1, int(ch_crd[0]) if req > 0 else -1,
                        int(ch_inv[1]) if req > 1 else -1, int(ch_crd[1]) if req > 1 else -1,
                        int(ch_inv[2]) if req > 2 else -1, int(ch_crd[2]) if req > 2 else -1,
                        int(ch_inv[3]) if req > 3 else -1, int(ch_crd[3]) if req > 3 else -1,
                    )
                    emitted += 1
                elif idx + 1 < nb and int(suffix_cap[idx + 1]) >= nrem:
                    ni = idx + 1
                    stk_idx[sp] = ni
                    stk_rem[sp] = nrem
                    stk_nt[sp] = int(b_len[ni]) if int(b_len[ni]) < nrem else nrem
                    stk_mt[sp] = nrem - int(suffix_cap[ni + 1]) if nrem > int(suffix_cap[ni + 1]) else 0
                    stk_pc[sp] = clen
                    sp += 1
            return count

        if pk == PROMPT_BOWDOIN_FOLIO:
            npk = int(st[O_PROMPT + 2])
            c0 = int(st[O_PROMPT + 3])
            c1 = int(st[O_PROMPT + 4])
            c2 = int(st[O_PROMPT + 5])
            c3 = int(st[O_PROMPT + 6])
            arr = (c0, c1, c2, c3)
            if npk == 2:
                count = _emit(la, count, ACT_RESOLVE_FOLIO_ORDER, 2, c0, c1)
                count = _emit(la, count, ACT_RESOLVE_FOLIO_ORDER, 2, c1, c0)
            elif npk == 3:
                for i in range(3):
                    for j in range(3):
                        if j == i:
                            continue
                        for k in range(3):
                            if k == i or k == j:
                                continue
                            count = _emit(la, count, ACT_RESOLVE_FOLIO_ORDER, 3, arr[i], arr[j], arr[k])
            elif npk == 4:
                for i in range(4):
                    for j in range(4):
                        if j == i:
                            continue
                        for k in range(4):
                            if k == i or k == j:
                                continue
                            for m in range(4):
                                if m == i or m == j or m == k:
                                    continue
                                count = _emit(la, count, ACT_RESOLVE_FOLIO_ORDER, 4, arr[i], arr[j], arr[k], arr[m])
            return count

        if pk == PROMPT_BETWEEN_DREAD_RISING:
            count = _emit(la, count, ACT_CONTINUE_AFTER_DREAD_RISING)
            for p in range(np_cnt):
                count = _append_relics_for_player(st, p, la, count)
                if st[_inv_off(p) + I_ROLE] == ROLE_ILLUSIONIST:
                    count = _append_free_illusionist_trades(st, p, la, count)
            return count

        if pk == PROMPT_BETWEEN_SUMMONING or pk == PROMPT_POST_SUMMONING:
            count = _emit(la, count, ACT_ADVANCE_SUMMON)
            for p in range(np_cnt):
                count = _append_relics_for_player(st, p, la, count)
                if st[_inv_off(p) + I_ROLE] == ROLE_ILLUSIONIST:
                    count = _append_free_illusionist_trades(st, p, la, count)
            return count

        if pk == PROMPT_INSANE_ILLUSIONIST_RELIC:
            return _append_relics_for_player(st, int(st[O_PROMPT + 1]), la, count)

    if st[S_CONT_LEN] > 0:
        return 0

    # Case 2: Open Window Relics & Free Illusionist Trades
    for p in range(np_cnt):
        count = _append_relics_for_player(st, p, la, count)
        if st[_inv_off(p) + I_ROLE] == ROLE_ILLUSIONIST:
            count = _append_free_illusionist_trades(st, p, la, count)

    # Case 3: Phase-Specific Active Player Actions
    phase = int(st[S_TURN_PHASE])
    if phase == PHASE_DRAW:
        return _emit(la, count, ACT_ADVANCE_DRAW)
    if phase == PHASE_SUMMON:
        if st[S_SPROG_ACTIVE] == 0:
            count = _emit(la, count, ACT_ADVANCE_SUMMON)
        return count
    if phase != PHASE_ACTIONS:
        return count

    count = _emit(la, count, ACT_END_ACTIONS)

    apo = _inv_off(act_p)
    act_role = int(st[apo + I_ROLE])
    act_insane = int(st[apo + I_INSANE])
    act_loc = int(st[apo + I_LOC])
    cur_town = int(LOC_TOWN[act_loc])

    if act_role == ROLE_CORRESPONDENT and act_insane != 0 and st[apo + I_USED_CORR] == 0:
        dlen = int(st[S_PDISC_LEN])
        for di in range(dlen):
            dc = int(st[O_PDISC + di])
            if dc < RELIC_CARD_BASE and (dc // 11) == cur_town:
                count = _emit(la, count, ACT_CORRESPONDENT_INSANE_RECOVER_CLUE, dc)
                break

    if st[S_ACTIONS_REM] < 1:
        return count

    # 1. Walk
    if not _is_ithaqua_blocking(st, act_p):
        wmode = 0
        if act_role == ROLE_CHAUFFEUR:
            wmode = 2 if act_insane != 0 else 1
        wcnt = int(WALK_OPT_COUNT[wmode, act_loc])
        for wi in range(wcnt):
            count = _emit(la, count, ACT_WALK, int(WALK_OPT_TO[wmode, act_loc, wi]), int(WALK_OPT_VIA[wmode, act_loc, wi]))

    # 2. Take the Bus
    can_bus = not (act_role == ROLE_CORRESPONDENT and act_insane != 0)
    ahlen = int(st[apo + I_HAND_LEN])
    if can_bus and LOC_IS_BUS_STOP[act_loc] != 0:
        cbt = np.full(4, -1, dtype=np.int16)
        t_ord = np.full(4, -1, dtype=np.int8)
        t_cnt = 0
        for k in range(ahlen):
            c = int(st[apo + I_HAND + k])
            if c < RELIC_CARD_BASE:
                t = c // 11
                if cbt[t] < 0:
                    cbt[t] = c
                    t_ord[t_cnt] = t
                    t_cnt += 1
        bus_any = act_role == ROLE_CORRESPONDENT and act_insane == 0
        for ti in range(t_cnt):
            ct = int(t_ord[ti])
            cc = int(cbt[ct])
            if bus_any or ct == cur_town:
                for dest in range(24):
                    if dest != act_loc:
                        count = _emit(la, count, ACT_TAKE_BUS, dest, cc)
            else:
                bl = ct * 6
                for dest in range(bl, bl + 6):
                    if dest != act_loc:
                        count = _emit(la, count, ACT_TAKE_BUS, dest, cc)

    # 2b. Correspondent Bus Hop
    if act_role == ROLE_CORRESPONDENT and act_insane == 0 and LOC_IS_BUS_STOP[act_loc] != 0:
        for bi in range(5):
            bs = int(BUS_STOP_LOCS[bi])
            if bs != act_loc:
                count = _emit(la, count, ACT_CORRESPONDENT_BUS_HOP, bs)

    # 3. Traverse Gate
    if (not _is_oo_active(st, OO_NYARLATHOTEP)) and _is_open_gate(st, act_loc):
        for t in range(4):
            if st[O_GATE_SEALED + t] == 0:
                gl = int(GATE_LOCS[t])
                if gl != act_loc:
                    count = _emit(la, count, ACT_USE_GATE, gl)

    # 4. Defeat Cultist
    if st[O_CULTISTS + act_loc] > 0:
        count = _emit(la, count, ACT_DEFEAT_CULTIST)

    # 5. Defeat Shoggoth
    if st[O_SHOGGOTHS + act_loc] > 0:
        scost = 1 if (act_role == ROLE_SLAYER and act_insane == 0 and st[apo + I_USED_SLAYER] == 0) else 3
        if st[S_ACTIONS_REM] >= scost:
            count = _emit(la, count, ACT_DEFEAT_SHOGGOTH)

    # 6 & 7. Share Clue & Paid Share Relic
    act_match_c = -1
    for k in range(ahlen):
        c = int(st[apo + I_HAND + k])
        if c < RELIC_CARD_BASE and (c // 11) == cur_town:
            act_match_c = c
            break
    act_free_rel = act_role == ROLE_ILLUSIONIST and act_insane == 0
    act_can_give = not (act_role == ROLE_ILLUSIONIST and act_insane != 0)

    for peer in range(np_cnt):
        if peer == act_p:
            continue
        ppo = _inv_off(peer)
        if st[ppo + I_LOC] != act_loc:
            continue
        pr = int(st[ppo + I_ROLE])
        pi = int(st[ppo + I_INSANE])
        ccost = 2 if ((act_role == ROLE_INVESTIGATOR and act_insane != 0) or (pr == ROLE_INVESTIGATOR and pi != 0)) else 1
        phlen = int(st[ppo + I_HAND_LEN])
        if st[S_ACTIONS_REM] >= ccost:
            if act_match_c >= 0:
                count = _emit(la, count, ACT_GIVE_CLUE, peer, act_match_c)
            for k in range(phlen):
                c = int(st[ppo + I_HAND + k])
                if c < RELIC_CARD_BASE and (c // 11) == cur_town:
                    count = _emit(la, count, ACT_TAKE_CLUE, peer, c)
                    break
        if not act_free_rel:
            if act_can_give:
                for k in range(ahlen):
                    c = int(st[apo + I_HAND + k])
                    if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                        count = _emit(la, count, ACT_GIVE_RELIC, act_p, peer, c, 0)
            if not (pr == ROLE_ILLUSIONIST and pi != 0):
                for k in range(phlen):
                    c = int(st[ppo + I_HAND + k])
                    if c >= RELIC_CARD_BASE and c < DREAD_CARD_BASE:
                        count = _emit(la, count, ACT_TAKE_RELIC, act_p, peer, c, 0)

    # 8. Seal Gate
    if _is_open_gate(st, act_loc):
        mc = np.full(8, -1, dtype=np.int16)
        m_cnt = 0
        cc = np.full(4, -1, dtype=np.int16)
        c_ord = np.full(4, -1, dtype=np.int8)
        c_cnt = 0
        for k in range(ahlen):
            c = int(st[apo + I_HAND + k])
            if c < RELIC_CARD_BASE:
                t = c // 11
                if t == cur_town:
                    if m_cnt < 8:
                        mc[m_cnt] = c
                        m_cnt += 1
                elif TOWN_CONNECTED[cur_town, t] != 0:
                    if cc[t] < 0:
                        cc[t] = c
                        c_ord[c_cnt] = t
                        c_cnt += 1
        base_m = 4 if act_role == ROLE_INVESTIGATOR else 5
        yig = _is_oo_active(st, OO_YIG)
        disc = int(st[S_GATE_DISCOUNT])
        if not yig:
            req = base_m - disc
            if req < 0:
                req = 0
            if m_cnt >= req:
                count = _emit(
                    la, count, ACT_SEAL_GATE, req,
                    int(mc[0]) if req > 0 else -1, int(mc[1]) if req > 1 else -1,
                    int(mc[2]) if req > 2 else -1, int(mc[3]) if req > 3 else -1,
                    int(mc[4]) if req > 4 else -1, int(mc[5]) if req > 5 else -1,
                )
        else:
            if disc > 0:
                rw = base_m - (disc - 1)
                if rw < 0:
                    rw = 0
                if m_cnt >= rw:
                    count = _emit(
                        la, count, ACT_SEAL_GATE, rw,
                        int(mc[0]) if rw > 0 else -1, int(mc[1]) if rw > 1 else -1,
                        int(mc[2]) if rw > 2 else -1, int(mc[3]) if rw > 3 else -1,
                        int(mc[4]) if rw > 4 else -1, int(mc[5]) if rw > 5 else -1,
                    )
            rc = base_m - disc
            if rc < 0:
                rc = 0
            if m_cnt >= rc and c_cnt > 0:
                for ci in range(c_cnt):
                    ca = np.full(6, -1, dtype=np.int16)
                    for k in range(rc):
                        ca[k] = mc[k]
                    ca[rc] = cc[c_ord[ci]]
                    count = _emit(
                        la, count, ACT_SEAL_GATE, rc + 1,
                        int(ca[0]), int(ca[1]), int(ca[2]), int(ca[3]), int(ca[4]), int(ca[5]),
                    )

    # 9. Lighthouse Keeper (Esotericist)
    if act_role == ROLE_ESOTERICIST and act_insane == 0:
        for frm in range(24):
            if st[O_CULTISTS + frm] < 1:
                continue
            wcnt = int(WALK_OPT_COUNT[1, frm])
            for wi in range(wcnt):
                to = int(WALK_OPT_TO[1, frm, wi])
                via = int(WALK_OPT_VIA[1, frm, wi])
                if _is_legal_cultist_dest(st, frm, to, int(st[O_CULTISTS + to])):
                    count = _emit(la, count, ACT_ESOTERICIST_MOVE_CULTIST, frm, to, via)
        if st[S_ACTIONS_REM] >= 2:
            for frm in range(24):
                if st[O_SHOGGOTHS + frm] < 1:
                    continue
                deg = int(ADJ_DEG[frm])
                for k in range(deg):
                    count = _emit(la, count, ACT_ESOTERICIST_MOVE_SHOGGOTH, frm, int(ADJ_LIST[frm, k]))

    elif act_role == ROLE_ESOTERICIST and act_insane != 0:
        sf = np.empty(96, dtype=np.int16)
        st_arr = np.empty(96, dtype=np.int16)
        slen = 0
        for frm in range(24):
            if st[O_CULTISTS + frm] < 1:
                continue
            deg = int(ADJ_DEG[frm])
            for k in range(deg):
                to = int(ADJ_LIST[frm, k])
                sf[slen] = frm
                st_arr[slen] = to
                slen += 1
                if int(st[O_CULTISTS + to]) < MAX_CULTISTS_PER_LOC:
                    count = _emit(la, count, ACT_ESOTERICIST_INSANE_MOVE_CULTISTS, 1, frm, to, -1, -1)
        pcnt = 0
        for i in range(slen):
            if pcnt >= 160:
                break
            f1 = int(sf[i])
            t1 = int(st_arr[i])
            for j in range(i, slen):
                if pcnt >= 160:
                    break
                f2 = int(sf[j])
                t2 = int(st_arr[j])
                if f1 == f2 and st[O_CULTISTS + f1] < 2:
                    continue
                fin_t1 = int(st[O_CULTISTS + t1]) + 1 + (1 if t2 == t1 else 0) - (1 if f2 == t1 else 0)
                if fin_t1 > MAX_CULTISTS_PER_LOC:
                    continue
                fin_t2 = int(st[O_CULTISTS + t2]) + 1 + (1 if t1 == t2 else 0) - (1 if f1 == t2 else 0)
                if fin_t2 > MAX_CULTISTS_PER_LOC:
                    continue
                count = _emit(la, count, ACT_ESOTERICIST_INSANE_MOVE_CULTISTS, 2, f1, t1, f2, t2)
                pcnt += 1

    return count


# ---------------------------------------------------------------------------
# Action Application (`apply_action_row` — Exact Match to `resolver.ts`)
# ---------------------------------------------------------------------------

@njit(cache=True)
def apply_action_row(st: np.ndarray, rng: np.uint32, la: np.ndarray, action_idx: int) -> np.uint32:
    atype = int(la[action_idx, 0])
    a1 = int(la[action_idx, 1])
    a2 = int(la[action_idx, 2])
    a3 = int(la[action_idx, 3])
    a4 = int(la[action_idx, 4])
    a5 = int(la[action_idx, 5])
    a6 = int(la[action_idx, 6])
    a7 = int(la[action_idx, 7])
    a8 = int(la[action_idx, 8])
    a9 = int(la[action_idx, 9])

    if st[S_FIRST_ACTION] < 0:
        st[S_FIRST_ACTION] = atype
    st[S_EPISODE_STEPS] += 1

    act_p = int(st[S_ACTIVE_PLAYER])
    apo = _inv_off(act_p)
    np_cnt = int(st[S_NUM_PLAYERS])
    need_drain = False

    if atype == ACT_WALK:
        prev = int(st[apo + I_LOC])
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[apo + I_LOC] = a1
        st[apo + I_DEF_CULT_LOC] = -1
        _apply_arrival_rolls(st, act_p, a1, a1 != prev, -1)
        need_drain = True

    elif atype == ACT_TAKE_BUS:
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        _remove_hand_card(st, act_p, a2)
        _append_pdisc(st, a2)
        st[apo + I_LOC] = a1
        st[apo + I_DEF_CULT_LOC] = -1
        _apply_arrival_rolls(st, act_p, a1, True, -1)
        need_drain = True

    elif atype == ACT_CORRESPONDENT_BUS_HOP:
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[apo + I_LOC] = a1
        st[apo + I_DEF_CULT_LOC] = -1
        _apply_arrival_rolls(st, act_p, a1, True, -1)
        need_drain = True

    elif atype == ACT_USE_GATE:
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[apo + I_LOC] = a1
        st[apo + I_DEF_CULT_LOC] = -1
        _apply_arrival_rolls(st, act_p, a1, True, SANITY_USE_GATE)
        need_drain = True

    elif atype == ACT_DEFEAT_CULTIST:
        loc = int(st[apo + I_LOC])
        pres = int(st[O_CULTISTS + loc])
        rem = pres if st[apo + I_ROLE] == ROLE_SLAYER else 1
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[O_CULTISTS + loc] = pres - rem
        st[S_CULTIST_SUPPLY] += rem
        st[apo + I_DEF_CULT_LOC] = loc

    elif atype == ACT_DEFEAT_SHOGGOTH:
        loc = int(st[apo + I_LOC])
        used_d = st[apo + I_ROLE] == ROLE_SLAYER and st[apo + I_INSANE] == 0 and st[apo + I_USED_SLAYER] == 0
        st[S_ACTIONS_TAKEN] += 1 if used_d else 3
        _recompute_actions_rem(st)
        st[O_SHOGGOTHS + loc] -= 1
        st[S_SHOGGOTH_SUPPLY] += 1
        if used_d:
            st[apo + I_USED_SLAYER] = 1
        if st[S_RESERVE_LEN] > 0:
            gained = int(st[O_RESERVE])
            rlen = int(st[S_RESERVE_LEN])
            for i in range(rlen - 1):
                st[O_RESERVE + i] = st[O_RESERVE + i + 1]
            st[O_RESERVE + rlen - 1] = -1
            st[S_RESERVE_LEN] = rlen - 1
            _append_hand_card(st, act_p, gained)
            _push_check_hand_limit(st, act_p)
            need_drain = True

    elif atype == ACT_GIVE_CLUE:
        tpo = _inv_off(a1)
        cost = 2 if ((st[apo + I_ROLE] == ROLE_INVESTIGATOR and st[apo + I_INSANE] != 0) or (st[tpo + I_ROLE] == ROLE_INVESTIGATOR and st[tpo + I_INSANE] != 0)) else 1
        st[S_ACTIONS_TAKEN] += cost
        _recompute_actions_rem(st)
        _remove_hand_card(st, act_p, a2)
        _append_hand_card(st, a1, a2)
        _push_check_hand_limit(st, a1)
        need_drain = True

    elif atype == ACT_TAKE_CLUE:
        spo = _inv_off(a1)
        cost = 2 if ((st[apo + I_ROLE] == ROLE_INVESTIGATOR and st[apo + I_INSANE] != 0) or (st[spo + I_ROLE] == ROLE_INVESTIGATOR and st[spo + I_INSANE] != 0)) else 1
        st[S_ACTIONS_TAKEN] += cost
        _recompute_actions_rem(st)
        _remove_hand_card(st, a1, a2)
        _append_hand_card(st, act_p, a2)
        _push_check_hand_limit(st, act_p)
        need_drain = True

    elif atype == ACT_GIVE_RELIC:
        po = _inv_off(a1)
        is_free = st[po + I_ROLE] == ROLE_ILLUSIONIST and st[po + I_INSANE] == 0
        if not is_free:
            st[S_ACTIONS_TAKEN] += 1
            _recompute_actions_rem(st)
        _remove_hand_card(st, a1, a3)
        _append_hand_card(st, a2, a3)
        _push_check_hand_limit(st, a2)
        need_drain = True

    elif atype == ACT_TAKE_RELIC:
        po = _inv_off(a1)
        is_free = st[po + I_ROLE] == ROLE_ILLUSIONIST and st[po + I_INSANE] == 0
        if not is_free:
            st[S_ACTIONS_TAKEN] += 1
            _recompute_actions_rem(st)
        _remove_hand_card(st, a2, a3)
        _append_hand_card(st, a1, a3)
        _push_check_hand_limit(st, a1)
        need_drain = True

    elif atype == ACT_SEAL_GATE:
        gloc = int(st[apo + I_LOC])
        town = int(LOC_TOWN[gloc])
        disc_mask = np.zeros(60, dtype=np.int8)
        for k in range(a1):
            cid = int(la[action_idx, 2 + k])
            if cid >= 0:
                disc_mask[cid] = 1
        hlen = int(st[apo + I_HAND_LEN])
        wi = 0
        for k in range(hlen):
            c = int(st[apo + I_HAND + k])
            if disc_mask[c] != 0:
                _append_pdisc(st, c)
            else:
                st[apo + I_HAND + wi] = c
                wi += 1
        for k in range(wi, hlen):
            st[apo + I_HAND + k] = -1
        st[apo + I_HAND_LEN] = wi
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[O_GATE_SEALED + town] = 1
        st[S_GATE_DISCOUNT] = 0

        scnt = 0
        for t in range(4):
            if st[O_GATE_SEALED + t] != 0:
                scnt += 1
        if scnt >= st[S_GATES_TO_WIN]:
            st[S_TURN_PHASE] = PHASE_GAME_OVER
            st[S_OUTCOME] = OUTCOME_WON
            st[S_LOSS_REASON] = LOSS_NONE
            st[S_PROMPT_LEN] = 0
            st[S_CONT_LEN] = 0
            st[S_SPROG_ACTIVE] = 0
            st[S_SPROG_WINDOW] = 0
            for i in range(24):
                st[O_WAVE_STEP + i] = 0
            return rng

        bl = town * 6
        ret = 0
        for loc in range(bl, bl + 6):
            if st[O_CULTISTS + loc] > 0:
                st[O_CULTISTS + loc] -= 1
                ret += 1
        st[S_CULTIST_SUPPLY] += ret
        if st[apo + I_INSANE] != 0:
            _push_prompt_front(st, PROMPT_INSANE_SANCTUARY, act_p)

    elif atype == ACT_ESOTERICIST_MOVE_CULTIST:
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[O_CULTISTS + a1] -= 1
        st[O_CULTISTS + a2] += 1

    elif atype == ACT_ESOTERICIST_MOVE_SHOGGOTH:
        st[S_ACTIONS_TAKEN] += 2
        _recompute_actions_rem(st)
        st[O_SHOGGOTHS + a1] -= 1
        st[O_SHOGGOTHS + a2] += 1
        _push_occupant_rolls(st, a2, SANITY_SHOGGOTH_ENTERED)
        need_drain = True

    elif atype == ACT_ESOTERICIST_INSANE_MOVE_CULTISTS:
        st[S_ACTIONS_TAKEN] += 1
        _recompute_actions_rem(st)
        st[O_CULTISTS + a2] -= 1
        st[O_CULTISTS + a3] += 1
        if a1 == 2:
            st[O_CULTISTS + a4] -= 1
            st[O_CULTISTS + a5] += 1

    elif atype == ACT_CORRESPONDENT_INSANE_RECOVER_CLUE:
        _remove_pdisc(st, a1)
        _append_hand_card(st, act_p, a1)
        st[apo + I_USED_CORR] = 1
        _push_check_hand_limit(st, act_p)
        need_drain = True

    elif atype == ACT_PLAY_RELIC:
        actor_p = a1
        cid = a2
        rid = a3
        sub = a4
        po = _inv_off(actor_p)
        if st[S_PROMPT_LEN] > 0:
            pk = int(st[O_PROMPT])
            if pk == PROMPT_HAND_LIMIT and st[O_PROMPT + 1] == actor_p:
                _pop_prompt_front(st)
                _push_check_hand_limit(st, actor_p)
            elif pk == PROMPT_INSANE_ILLUSIONIST_RELIC and st[O_PROMPT + 1] == actor_p:
                _pop_prompt_front(st)

        if rid == REL_SCRIMSHAW_IDOL and st[S_TURN_PHASE] == PHASE_ACTIONS and sub == 0:
            st[S_BONUS_ACTIONS] += 3
            _recompute_actions_rem(st)
        _remove_hand_card(st, actor_p, cid)
        rlen = int(st[S_REM_RELICS_LEN])
        st[O_REM_RELICS + rlen] = rid
        st[S_REM_RELICS_LEN] = rlen + 1
        if actor_p == act_p:
            st[po + I_PLAYED_RELIC] = 1

        exempt = st[po + I_ROLE] == ROLE_ILLUSIONIST and st[po + I_INSANE] != 0
        needs_san = (RELIC_REQUIRES_SANITY_ROLL[rid] != 0) and (not exempt)
        defer_san = False

        if rid == REL_BEACON_LAMP:
            if sub == 0:
                st[O_SHOGGOTHS + a5] -= 1
                st[S_SHOGGOTH_SUPPLY] += 1
            elif sub == 1:
                for tl in (a5, a6, a7, a8):
                    if tl >= 0:
                        st[O_CULTISTS + tl] -= 1
                        st[S_CULTIST_SUPPLY] += 1
        elif rid == REL_GRANITE_FETISH:
            st[S_SKIP_SUMMON] = 1
        elif rid == REL_BOWDOIN_FOLIO:
            st[S_FOLIO_DRAW_AT] = st[S_PLAYER_DRAWS]
            pcnt = int(st[S_PDECK_LEN])
            if pcnt > 4:
                pcnt = 4
            if pcnt >= 2:
                defer_san = True
                _push_prompt_front(
                    st, PROMPT_BOWDOIN_FOLIO, actor_p, pcnt,
                    int(st[O_PDECK + 0]) if pcnt > 0 else -1,
                    int(st[O_PDECK + 1]) if pcnt > 1 else -1,
                    int(st[O_PDECK + 2]) if pcnt > 2 else -1,
                    int(st[O_PDECK + 3]) if pcnt > 3 else -1,
                    1 if needs_san else 0,
                )
            elif pcnt == 1:
                st[O_FOLIO_KNOWN + 0] = st[O_PDECK + 0]
                st[O_FOLIO_KNOWN + 1] = -1
                st[O_FOLIO_KNOWN + 2] = -1
                st[O_FOLIO_KNOWN + 3] = -1
                st[S_FOLIO_KNOWN_LEN] = 1
            else:
                for fk_i in range(4):
                    st[O_FOLIO_KNOWN + fk_i] = -1
                st[S_FOLIO_KNOWN_LEN] = 0
        elif rid == REL_GRANITE_WARD_STONE:
            if sub == 0 and a5 >= 0:
                st[O_GATE_WARDED + a5] = 1
        elif rid == REL_MARINERS_SANDGLASS:
            if sub == 0 and a5 >= 0:
                _remove_pdisc(st, a5)
                _append_hand_card(st, act_p, a5)
                _push_check_hand_limit(st, act_p)
        elif rid == REL_FRESNEL_LENS:
            st[S_GATE_DISCOUNT] += 1
        elif rid == REL_SIGIL_OF_LENG:
            if sub == 0 and a5 >= 0:
                for s in range(7):
                    if st[O_OO_ID + s] == a5:
                        st[O_OO_CANC + s] = 1
                if a5 == OO_AZATHOTH and st[S_AZATHOTH_REM] > 0:
                    st[S_CULTIST_SUPPLY] += st[S_AZATHOTH_REM]
                    st[S_AZATHOTH_REM] = 0
        elif rid == REL_SILVER_HARBOR_KEY:
            prev = int(st[apo + I_LOC])
            st[apo + I_LOC] = a5
            if a5 != prev:
                st[apo + I_DEF_CULT_LOC] = -1
            if needs_san:
                _push_cont(st, CONT_SANITY_ROLLS, 1, actor_p, SANITY_RELIC_PLAY)
            if a5 != prev:
                _apply_arrival_rolls(st, act_p, a5, True, -1)
            defer_san = True
        elif rid == REL_FOG_BELL_CHIME:
            if sub == 0:
                for p in range(np_cnt):
                    tpo = _inv_off(p)
                    old_s = int(st[tpo + I_SANITY])
                    was_i = st[tpo + I_INSANE] != 0
                    ns = old_s + 1 if old_s < MAX_SANITY else MAX_SANITY
                    if ns == old_s and (not was_i):
                        continue
                    st[tpo + I_SANITY] = ns
                    st[tpo + I_INSANE] = 0
                    if was_i and p == act_p and st[S_TURN_PHASE] == PHASE_ACTIONS:
                        _recompute_actions_rem(st)
            else:
                tpo = _inv_off(a5)
                old_s = int(st[tpo + I_SANITY])
                was_i = st[tpo + I_INSANE] != 0
                if MAX_SANITY != old_s or was_i:
                    st[tpo + I_SANITY] = MAX_SANITY
                    st[tpo + I_INSANE] = 0
                    if was_i and a5 == act_p and st[S_TURN_PHASE] == PHASE_ACTIONS:
                        _recompute_actions_rem(st)
        elif rid == REL_CAULKED_IRON_BOX:
            st[S_STRONGBOX_OWNER] = actor_p
            st[S_STRONGBOX_OWN_TURN] = 1 if actor_p == act_p else 0
            st[S_STRONGBOX_ENDED] = 0
        elif rid == REL_BINNACLE_MIRROR:
            if sub == 0:
                _remove_hand_card(st, actor_p, a5)
                _append_hand_card(st, actor_p, a7)
                _remove_hand_card(st, a6, a7)
                _append_hand_card(st, a6, a5)

        if needs_san and (not defer_san):
            _push_cont(st, CONT_SANITY_ROLLS, 1, actor_p, SANITY_RELIC_PLAY)
        need_drain = True

    elif atype == ACT_END_ACTIONS:
        st[S_TURN_PHASE] = PHASE_DRAW
        st[S_ACTIONS_REM] = 0

    elif atype == ACT_ADVANCE_DRAW:
        if st[S_PDECK_LEN] < 2:
            _trigger_defeat(st, LOSS_DECK_EXHAUSTED)
            return rng
        c0 = int(st[O_PDECK])
        c1 = int(st[O_PDECK + 1])
        dlen = int(st[S_PDECK_LEN])
        for i in range(dlen - 2):
            st[O_PDECK + i] = st[O_PDECK + i + 2]
        st[O_PDECK + dlen - 2] = -1
        st[O_PDECK + dlen - 1] = -1
        st[S_PDECK_LEN] = dlen - 2

        # Pop up to 2 cards from publicly known Bowdoin Folio top-of-deck memory
        fk_len = int(st[S_FOLIO_KNOWN_LEN])
        if fk_len > 2:
            rem_fk = fk_len - 2
            for i in range(rem_fk):
                st[O_FOLIO_KNOWN + i] = st[O_FOLIO_KNOWN + i + 2]
            for i in range(rem_fk, 4):
                st[O_FOLIO_KNOWN + i] = -1
            st[S_FOLIO_KNOWN_LEN] = rem_fk
        elif fk_len > 0:
            for i in range(4):
                st[O_FOLIO_KNOWN + i] = -1
            st[S_FOLIO_KNOWN_LEN] = 0

        dread_cnt = 0
        # Card 0 draw
        st[S_PLAYER_DRAWS] += 1
        if c0 >= DREAD_CARD_BASE:
            dread_cnt += 1
            dd_i = int(st[S_DREAD_DRAWS_LEN])
            if dd_i < 4:
                st[O_DREAD_DRAW_AT + dd_i] = st[S_PLAYER_DRAWS]
                st[S_DREAD_DRAWS_LEN] = dd_i + 1
        else:
            _append_hand_card(st, act_p, c0)
        # Card 1 draw
        st[S_PLAYER_DRAWS] += 1
        if c1 >= DREAD_CARD_BASE:
            dread_cnt += 1
            dd_i = int(st[S_DREAD_DRAWS_LEN])
            if dd_i < 4:
                st[O_DREAD_DRAW_AT + dd_i] = st[S_PLAYER_DRAWS]
                st[S_DREAD_DRAWS_LEN] = dd_i + 1
        else:
            _append_hand_card(st, act_p, c1)
        st[S_REMOVED_DREAD] += dread_cnt

        _push_cont(st, CONT_POST_DRAW_FINALIZE, act_p)
        if dread_cnt > 0:
            _push_cont(st, CONT_DREAD_RISING_STEP, 2, dread_cnt - 1, act_p)
            _push_cont(st, CONT_SANITY_ROLLS, 1, act_p, SANITY_DREAD_RISING)
        need_drain = True

    elif atype == ACT_CONTINUE_AFTER_DREAD_RISING:
        rem_d = int(st[O_PROMPT + 1])
        _pop_prompt_front(st)
        _push_cont(st, CONT_DREAD_RISING_STEP, 2, rem_d - 1, act_p)
        _push_cont(st, CONT_SANITY_ROLLS, 1, act_p, SANITY_DREAD_RISING)
        need_drain = True

    elif atype == ACT_ADVANCE_SUMMON:
        if st[S_PROMPT_LEN] > 0 and (
            st[O_PROMPT] == PROMPT_BETWEEN_SUMMONING or st[O_PROMPT] == PROMPT_POST_SUMMONING
        ):
            _pop_prompt_front(st)
        elif st[S_SKIP_SUMMON] != 0:
            st[S_SKIP_SUMMON] = 0
            _push_cont(st, CONT_FINISH_TURN)
        else:
            rate = _current_summon_rate(st)
            st[S_SPROG_ACTIVE] = 1
            st[S_SPROG_RATE] = rate
            st[S_SPROG_REM_DRAWS] = rate
            st[S_SPROG_SHOG_MOVES] = 0
            st[S_SPROG_REV_LEN] = 0
            st[S_SPROG_WINDOW] = 0
            _push_cont(st, CONT_FINISH_TURN)
            _push_cont(st, CONT_RESUME_SUMMONING_STEP)
        need_drain = True

    elif atype == ACT_RESOLVE_HAND_LIMIT_DISCARD:
        must_red = int(st[O_PROMPT + 2])
        _pop_prompt_front(st)
        _remove_hand_card(st, a1, a2)
        _append_pdisc(st, a2)
        if st[_inv_off(a1) + I_HAND_LEN] > must_red:
            _push_prompt_front(st, PROMPT_HAND_LIMIT, a1, must_red)
        need_drain = True

    elif atype == ACT_RESOLVE_SHOGGOTH_TIE_BREAK:
        frm = int(st[O_PROMPT + 1])
        rcnt = int(st[O_PROMPT + 7])
        r0 = int(st[O_PROMPT + 8])
        r1 = int(st[O_PROMPT + 9])
        r2 = int(st[O_PROMPT + 10])
        ctx = int(st[O_PROMPT + 11])
        _pop_prompt_front(st)
        st[O_SHOGGOTHS + frm] -= 1
        st[O_SHOGGOTHS + a1] += 1
        if ctx == 1:
            _sync_outer_shoggoth_waves(st, frm, a1)
        if rcnt > 0:
            _push_cont(st, CONT_SHOGGOTH_MOVE_WAVE, ctx, rcnt, r0, r1, r2)
        _push_occupant_rolls(st, a1, SANITY_SHOGGOTH_ENTERED)
        need_drain = True

    elif atype == ACT_RESOLVE_INSANE_SANCTUARY:
        po = _inv_off(a1)
        prev = int(st[po + I_LOC])
        _pop_prompt_front(st)
        st[po + I_LOC] = a2
        st[po + I_SANITY] = MAX_SANITY
        st[po + I_INSANE] = 0
        st[po + I_DEF_CULT_LOC] = -1
        if a1 == act_p and st[S_TURN_PHASE] == PHASE_ACTIONS:
            _recompute_actions_rem(st)
        if prev != a2:
            _push_cont(st, CONT_POST_SANCTUARY_ARRIVAL, a1, a2)
        need_drain = True

    elif atype == ACT_RESOLVE_ATLACH_NACHA:
        pcnt = int(st[O_PROMPT + 1])
        r0 = int(st[O_PROMPT + 3])
        r1 = int(st[O_PROMPT + 4])
        r2 = int(st[O_PROMPT + 5])
        _pop_prompt_front(st)
        if pcnt > 1:
            _push_cont(st, CONT_RESUME_ATLACH_NACHA, pcnt - 1, r0, r1, r2, -1)
        if a2 == 0:
            _apply_sanity_loss(st, a1, 1)
        else:
            _push_cont(st, CONT_PLACE_CULTISTS, int(st[_inv_off(a1) + I_LOC]), 1)
        need_drain = True

    elif atype == ACT_RESOLVE_SHUDDE_MELL:
        _pop_prompt_front(st)
        allocs = (a1, a2, a3, a4)
        for p in range(np_cnt):
            if allocs[p] > 0 and st[S_OUTCOME] == OUTCOME_ONGOING:
                _apply_sanity_loss(st, p, allocs[p])
        need_drain = True

    elif atype == ACT_RESOLVE_TSATHOGGUA:
        _pop_prompt_front(st)
        invs = (a2, a4, a6, a8)
        cards = (a3, a5, a7, a9)
        for k in range(a1):
            _remove_hand_card(st, invs[k], cards[k])
            _append_pdisc(st, cards[k])
        need_drain = True

    elif atype == ACT_RESOLVE_FOLIO_ORDER:
        actor_p = int(st[O_PROMPT + 1])
        req_san = int(st[O_PROMPT + 7])
        _pop_prompt_front(st)
        ords = (a2, a3, a4, a5)
        for k in range(a1):
            st[O_PDECK + k] = ords[k]
            st[O_FOLIO_KNOWN + k] = ords[k]
        for k in range(a1, 4):
            st[O_FOLIO_KNOWN + k] = -1
        st[S_FOLIO_KNOWN_LEN] = a1
        if req_san != 0:
            _push_cont(st, CONT_SANITY_ROLLS, 1, actor_p, SANITY_RELIC_PLAY)
        need_drain = True

    if need_drain:
        rng = _drain_continuations(st, rng, 0)

    return rng


@njit(cache=True)
def refresh_and_advance_row(
    st: np.ndarray, rng: np.uint32, la: np.ndarray, auto_advance_forced: bool
):
    while True:
        cnt = gen_legal_actions_row(st, la)
        if (not auto_advance_forced) or st[S_OUTCOME] != OUTCOME_ONGOING or cnt != 1:
            return rng, cnt
        rng = apply_action_row(st, rng, la, 0)
