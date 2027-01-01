"""100% mechanically exact, L1-cache-packed Numba simulator for Isles of Casco
(100.0% Base 3-4 Player 5th Edition Catan-isomorphic).

Each parallel environment occupies a single contiguous `int16[STATE_STRIDE]` row
(~4.2 KB including the exact 64-entry circular `publicHistory` ring buffer, fitting
multiple environments inside L1 CPU cache) plus a `uint32` Mulberry32 PRNG state
and a `int16[MAX_LEGAL_ACTIONS, ACTION_WIDTH]` legal-action buffer.

100.0% bit-exact with `src/catan/engine/` (`rng.ts`, `board.ts`, `catalog.ts`,
`invariants.ts`, `actions.ts`, `resolver.ts`) and `tests/catan/canonical-catan-5e.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit, prange

from .catalog import (
    ACT_ACCEPT_TRADE,
    ACT_BUILD_CITY,
    ACT_BUILD_OUTPOST,
    ACT_BUILD_ROAD,
    ACT_BUY_DEV_CARD,
    ACT_CANCEL_TRADE,
    ACT_CONFIRM_TRADE,
    ACT_COUNTER_TRADE,
    ACT_DECLINE_TRADE,
    ACT_DISCARD_RESOURCE,
    ACT_END_TURN,
    ACT_MARITIME_TRADE,
    ACT_MOVE_ROBBER,
    ACT_PLACE_ROAD_BUILDING_ROAD,
    ACT_PLACE_SETUP_OUTPOST,
    ACT_PLACE_SETUP_ROAD,
    ACT_PLAY_BOUNTIFUL_CATCH,
    ACT_PLAY_COAST_GUARD,
    ACT_PLAY_HARBOR_MONOPOLY,
    ACT_PLAY_ROAD_WORKS,
    ACT_PROPOSE_TRADE,
    ACT_ROLL_DICE,
    ACT_STEAL_RESOURCE,
    ACT_TAKE_YEAR_OF_PLENTY_RESOURCE,
    BANK_SUPPLY_PER_RESOURCE,
    BEGINNER_HARBOR_TYPE,
    BEGINNER_HEX_TERRAIN,
    BEGINNER_HEX_TOKEN,
    BEGINNER_ROBBER_HEX,
    BLDG_CITY,
    BLDG_NONE,
    BLDG_OUTPOST,
    COST_CITY,
    COST_DEV,
    COST_OUTPOST,
    COST_ROAD,
    DEFAULT_VP_TO_WIN,
    DEV_BOUNTIFUL_CATCH,
    DEV_COAST_GUARD,
    DEV_DECK_SIZE,
    DEV_HARBOR_MONOPOLY,
    DEV_MARITIME_CHARTER,
    DEV_ROAD_WORKS,
    EDGE_VERTICES,
    HARBOR_GENERIC,
    HEX_VERTICES,
    INITIAL_DEV_DECK_POOL,
    INITIAL_HARBOR_POOL,
    INITIAL_TERRAIN_POOL,
    LARGEST_ARMY_MIN_KNIGHTS,
    LARGEST_ARMY_VP,
    LAYOUT_BEGINNER,
    LONGEST_ROAD_MIN_LENGTH,
    LONGEST_ROAD_VP,
    MAX_CITIES_PER_PLAYER,
    MAX_DOMESTIC_TRADE_OFFERS_PER_TURN,
    MAX_OUTPOSTS_PER_PLAYER,
    MAX_PLAYERS,
    MAX_ROADS_PER_PLAYER,
    NUM_DEV_TYPES,
    NUM_EDGES,
    NUM_HARBORS,
    NUM_HEXES,
    NUM_RESOURCES,
    NUM_VERTICES,
    OUTCOME_ONGOING,
    OUTCOME_TRUNCATED,
    OUTCOME_WON,
    PHASE_FINISHED,
    PHASE_MAIN,
    PHASE_PRE_ROLL,
    PHASE_SETUP_1,
    PHASE_SETUP_2,
    PROMPT_DISCARD_SEVEN,
    PROMPT_MOVE_ROBBER,
    PROMPT_ROAD_BUILDING,
    PROMPT_SETUP_OUTPOST,
    PROMPT_SETUP_ROAD,
    PROMPT_STEAL_RESOURCE,
    PROMPT_TRADE_CONFIRM,
    PROMPT_TRADE_RESPONSE,
    PROMPT_YEAR_OF_PLENTY,
    SEVEN_DISCARD_THRESHOLD,
    SPIRAL_ALPHA_TOKENS,
    SPIRAL_ORDERS,
    TERRAIN_BARREN,
    VERTEX_ADJ_H,
    VERTEX_ADJ_H_DEG,
    VERTEX_ADJ_V,
    VERTEX_ADJ_V_DEG,
    VERTEX_HARBOR_IDX,
    VERTEX_INC_E,
    VERTEX_INC_E_DEG,
)

# ---------------------------------------------------------------------------
# Contiguous int16 State Row Layout
# ---------------------------------------------------------------------------

# Scalars (0..31)
S_NUM_PLAYERS: int = 0
S_VP_TO_WIN: int = 1
S_BOARD_LAYOUT: int = 2
S_PHASE: int = 3
S_ACTIVE_PLAYER: int = 4
S_TURN_NUMBER: int = 5
S_ROBBER_HEX: int = 6
S_LAST_DIE1: int = 7
S_LAST_DIE2: int = 8
S_DEV_PLAYED_THIS_TURN: int = 9
S_DOMESTIC_OFFERS_THIS_TURN: int = 10
S_LONGEST_ROAD_OWNER: int = 11   # -1 or 0..3
S_LONGEST_ROAD_LEN: int = 12     # 0 or 5..15
S_LARGEST_ARMY_OWNER: int = 13   # -1 or 0..3
S_LARGEST_ARMY_SIZE: int = 14    # 0 or 3..14
S_DEV_DECK_LEN: int = 15
S_OUTCOME: int = 16              # 0=ongoing, 1=won, 2=truncated
S_WINNER: int = 17               # -1 or 0..3
S_PROMPT_LEN: int = 18
S_TRADE_ACTIVE: int = 19
S_TRADE_PROPOSER: int = 20
S_TRADE_TARGET: int = 21         # -1=broadcast or 0..3
S_TRADE_RESP_LEN: int = 22
S_TRADE_RESP_CURSOR: int = 23
S_HIST_HEAD: int = 24            # Circular ring write cursor (0..HIST_CAP-1)
S_HIST_LEN: int = 25             # Number of valid entries in ring (0..HIST_CAP)
S_EPISODE_STEPS: int = 26
S_SETUP_CORNER: int = 27
SCALAR_BLOCK_SIZE: int = 32

# Board arrays
O_HEX_TERRAIN: int = SCALAR_BLOCK_SIZE                  # 19
O_HEX_TOKEN: int = O_HEX_TERRAIN + NUM_HEXES            # 19
O_HARBOR_TYPE: int = O_HEX_TOKEN + NUM_HEXES            # 9
O_VERTEX_OWNER: int = O_HARBOR_TYPE + NUM_HARBORS       # 54 (-1 or 0..3)
O_VERTEX_BLDG: int = O_VERTEX_OWNER + NUM_VERTICES      # 54 (0/1/2)
O_EDGE_OWNER: int = O_VERTEX_BLDG + NUM_VERTICES        # 72 (-1 or 0..3)
O_EDGE_ON_LR: int = O_EDGE_OWNER + NUM_EDGES            # 72 (0/1)

# Bank & Dev Deck
O_BANK: int = O_EDGE_ON_LR + NUM_EDGES                  # 5
O_DEV_DECK: int = O_BANK + NUM_RESOURCES                # 25

# Per-player block (4 players * PLAYER_STRIDE)
P_RES: int = 0                  # 5 (PRIVATE)
P_RES_TOTAL: int = 5            # 1 (PUBLIC)
P_ROADS_BUILT: int = 6          # 1 (PUBLIC)
P_OUTPOSTS_BUILT: int = 7       # 1 (PUBLIC)
P_CITIES_BUILT: int = 8         # 1 (PUBLIC)
P_PLAYED_KNIGHTS: int = 9       # 1 (PUBLIC)
P_PLAYED_DEV: int = 10          # 5 (PUBLIC)
P_UNPLAYED_OLD: int = 15        # 5 (PRIVATE; boughtTurn < turnNumber)
P_UNPLAYED_NEW: int = 20        # 5 (PRIVATE; boughtTurn == turnNumber)
P_UNPLAYED_TOTAL: int = 25      # 1 (PUBLIC)
P_LONGEST_ROAD: int = 26        # 1 (PUBLIC)
P_PUBLIC_VP: int = 27           # 1 (PUBLIC)
P_TOTAL_VP: int = 28            # 1 (PRIVATE until win)
P_HARBOR_MASK: int = 29         # 1 (PUBLIC; bit 0=generic, bits 1..5=res 0..4)
PLAYER_STRIDE: int = 32

O_PLAYERS: int = O_DEV_DECK + DEV_DECK_SIZE             # 4 * 32 = 128

# Prompt queue (PROMPT_MAX * PROMPT_WIDTH)
PROMPT_MAX: int = 6
PROMPT_WIDTH: int = 6
# Prompt row: [kind, playerIndex, arg0, arg1, arg2, arg3]
O_PROMPTS: int = O_PLAYERS + MAX_PLAYERS * PLAYER_STRIDE  # 36

# Active domestic trade workspace
O_TRADE_GIVE: int = O_PROMPTS + PROMPT_MAX * PROMPT_WIDTH                   # 5
O_TRADE_WANT: int = O_TRADE_GIVE + NUM_RESOURCES                            # 5
O_TRADE_RESPONDERS: int = O_TRADE_WANT + NUM_RESOURCES                      # 3
O_TRADE_STATUS: int = O_TRADE_RESPONDERS + 3                                # 4
O_TRADE_OFFER_GIVE: int = O_TRADE_STATUS + MAX_PLAYERS                      # 4 * 5 = 20
O_TRADE_OFFER_WANT: int = O_TRADE_OFFER_GIVE + MAX_PLAYERS * NUM_RESOURCES  # 4 * 5 = 20

# Strictly-Public Circular History Ring Buffer (exact 1:1 mirror of TS `publicHistory`!)
# `MAX_PUBLIC_HISTORY_ENTRIES = 64` in `src/catan/engine/catalog.ts`.
HIST_CAP: int = 64
HIST_WIDTH: int = 24
# Row layout: [kind, turnNumber, actorIndex, arg0, ...payload up to 20 slots...]
HIST_NONE: int = 0
HIST_ROLL: int = 1             # [1, turn, actor, die1, die2, sum]
HIST_PRODUCTION: int = 2       # [2, turn, actor, sum, gained[0..3][0..4] (20 slots)]
HIST_DISCARD: int = 3          # [3, turn, actor, resource]
HIST_ROBBER_MOVE: int = 4      # [4, turn, actor, toHexIndex]
HIST_ROBBER_STEAL: int = 5     # [5, turn, actor(thief), victimIndex]
HIST_MARITIME_TRADE: int = 6   # [6, turn, actor, giveResource, giveAmount, receiveResource]
HIST_DOMESTIC_TRADE: int = 7   # [7, turn, actor(proposer), partnerIndex, give[0..4], want[0..4]]
HIST_BUILD: int = 8            # [8, turn, actor, structure(0=road,1=outpost,2=port_city), targetIndex, free(0/1)]
HIST_BUY_DEV_CARD: int = 9     # [9, turn, actor]
HIST_PLAY_DEV_CARD: int = 10   # [10, turn, actor, cardType(0..4)]
HIST_YEAR_OF_PLENTY: int = 11  # [11, turn, actor, resource]
HIST_HARBOR_MONOPOLY: int = 12 # [12, turn, actor, resource, totalStolen]
HIST_VICTORY: int = 13         # [13, turn, actor, totalVictoryPoints]
NUM_HIST_KINDS: int = 14       # 0=pad, 1..13=events

O_HIST: int = O_TRADE_OFFER_WANT + MAX_PLAYERS * NUM_RESOURCES
STATE_STRIDE: int = O_HIST + HIST_CAP * HIST_WIDTH  # 2141 int16 (~4.28 KB!)

# Legal action buffer dimensions
MAX_LEGAL_ACTIONS: int = 256
ACTION_WIDTH: int = 13
# Action row: [act_type, arg0, arg1, give0..give4, want0..want4]

# Trade response status codes
TRADE_STATUS_PENDING: int = 0
TRADE_STATUS_ACCEPTED: int = 1
TRADE_STATUS_DECLINED: int = 2
TRADE_STATUS_COUNTERED: int = 3

# Default step truncation cap (prevents infinite stalled random episodes)
DEFAULT_MAX_EPISODE_STEPS: int = 1500


@dataclass
class EnvBuffers:
    """Contiguous SoA buffers for N parallel Isles of Casco environments."""

    state_i16: np.ndarray        # (N, STATE_STRIDE) int16
    rng_state: np.ndarray        # (N,) uint32
    legal_actions: np.ndarray    # (N, MAX_LEGAL_ACTIONS, ACTION_WIDTH) int16
    legal_counts: np.ndarray     # (N,) int16

    @staticmethod
    def allocate(num_envs: int) -> "EnvBuffers":
        return EnvBuffers(
            state_i16=np.zeros((num_envs, STATE_STRIDE), dtype=np.int16),
            rng_state=np.zeros(num_envs, dtype=np.uint32),
            legal_actions=np.zeros((num_envs, MAX_LEGAL_ACTIONS, ACTION_WIDTH), dtype=np.int16),
            legal_counts=np.zeros(num_envs, dtype=np.int16),
        )

    def copy(self) -> "EnvBuffers":
        return EnvBuffers(
            state_i16=self.state_i16.copy(),
            rng_state=self.rng_state.copy(),
            legal_actions=self.legal_actions.copy(),
            legal_counts=self.legal_counts.copy(),
        )


# ---------------------------------------------------------------------------
# Bit-Exact Mulberry32 PRNG (1:1 with src/catan/engine/rng.ts)
# ---------------------------------------------------------------------------


@njit(cache=True)
def normalize_seed(seed: np.int64) -> np.uint32:
    x = np.uint32(seed & np.int64(0xFFFFFFFF))
    x = np.uint32(x + np.uint32(0x9E3779B9))
    x = np.uint32((x ^ (x >> np.uint32(16))) * np.uint32(0x85EBCA6B))
    x = np.uint32((x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35))
    return np.uint32(x ^ (x >> np.uint32(16)))


@njit(cache=True)
def next_uint32(rng_state: np.uint32) -> tuple[np.uint32, np.uint32]:
    next_state = np.uint32(rng_state + np.uint32(0x6D2B79F5))
    t = np.uint32((next_state ^ (next_state >> np.uint32(15))) * (np.uint32(1) | next_state))
    t = np.uint32((t + np.uint32((t ^ (t >> np.uint32(7))) * (np.uint32(61) | t))) ^ t)
    val = np.uint32(t ^ (t >> np.uint32(14)))
    return next_state, val


@njit(cache=True)
def next_int(rng_state: np.uint32, max_exclusive: np.int32) -> tuple[np.uint32, np.int32]:
    if max_exclusive <= 1:
        return rng_state, np.int32(0)
    m = np.uint64(max_exclusive)
    limit = (np.uint64(0x100000000) // m) * m
    s = rng_state
    while True:
        s, v = next_uint32(s)
        if np.uint64(v) < limit:
            return s, np.int32(np.uint64(v) % m)


@njit(cache=True)
def shuffle_slice_i16(arr: np.ndarray, start: int, length: int, rng_state: np.uint32) -> np.uint32:
    s = rng_state
    for i in range(length - 1, 0, -1):
        s, j = next_int(s, np.int32(i + 1))
        tmp = arr[start + i]
        arr[start + i] = arr[start + j]
        arr[start + j] = tmp
    return s


@njit(cache=True)
def roll_2d6(rng_state: np.uint32) -> tuple[np.uint32, np.int16, np.int16]:
    s, d1 = next_int(rng_state, np.int32(6))
    s, d2 = next_int(s, np.int32(6))
    return s, np.int16(d1 + 1), np.int16(d2 + 1)


# ---------------------------------------------------------------------------
# O(1) Circular Strictly-Public History Ring Buffer (1:1 with resolver.ts)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _hist_alloc_slot(st: np.ndarray, kind: int, turn: int, actor: int) -> int:
    head = int(st[S_HIST_HEAD])
    hlen = int(st[S_HIST_LEN])
    base = O_HIST + head * HIST_WIDTH
    for k in range(HIST_WIDTH):
        st[base + k] = np.int16(0)
    st[base + 0] = np.int16(kind)
    st[base + 1] = np.int16(turn)
    st[base + 2] = np.int16(actor)
    st[S_HIST_HEAD] = np.int16((head + 1) % HIST_CAP)
    if hlen < HIST_CAP:
        st[S_HIST_LEN] = np.int16(hlen + 1)
    return base


@njit(cache=True)
def _push_hist_simple(
    st: np.ndarray, kind: int, turn: int, actor: int, a0: int, a1: int, a2: int
) -> None:
    base = _hist_alloc_slot(st, kind, turn, actor)
    st[base + 3] = np.int16(a0)
    st[base + 4] = np.int16(a1)
    st[base + 5] = np.int16(a2)


@njit(cache=True)
def _push_hist_production(
    st: np.ndarray, turn: int, actor: int, roll_sum: int, granted: np.ndarray
) -> None:
    base = _hist_alloc_slot(st, HIST_PRODUCTION, turn, actor)
    st[base + 3] = np.int16(roll_sum)
    for p in range(MAX_PLAYERS):
        for r in range(NUM_RESOURCES):
            st[base + 4 + p * NUM_RESOURCES + r] = granted[p, r]


@njit(cache=True)
def _push_hist_domestic_trade(
    st: np.ndarray, turn: int, proposer: int, partner: int, og: int, ow: int
) -> None:
    base = _hist_alloc_slot(st, HIST_DOMESTIC_TRADE, turn, proposer)
    st[base + 3] = np.int16(partner)
    for r in range(NUM_RESOURCES):
        st[base + 4 + r] = st[og + r]
        st[base + 9 + r] = st[ow + r]


# ---------------------------------------------------------------------------
# Prompt Queue Helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _prompt_push_back(
    st: np.ndarray, kind: int, player: int, a0: int, a1: int, a2: int, a3: int
) -> None:
    plen = int(st[S_PROMPT_LEN])
    base = O_PROMPTS + plen * PROMPT_WIDTH
    st[base + 0] = np.int16(kind)
    st[base + 1] = np.int16(player)
    st[base + 2] = np.int16(a0)
    st[base + 3] = np.int16(a1)
    st[base + 4] = np.int16(a2)
    st[base + 5] = np.int16(a3)
    st[S_PROMPT_LEN] = np.int16(plen + 1)


@njit(cache=True)
def _prompt_pop_front(st: np.ndarray) -> None:
    plen = int(st[S_PROMPT_LEN])
    if plen <= 0:
        return
    for i in range(plen - 1):
        src = O_PROMPTS + (i + 1) * PROMPT_WIDTH
        dst = O_PROMPTS + i * PROMPT_WIDTH
        for k in range(PROMPT_WIDTH):
            st[dst + k] = st[src + k]
    last = O_PROMPTS + (plen - 1) * PROMPT_WIDTH
    for k in range(PROMPT_WIDTH):
        st[last + k] = np.int16(0)
    st[S_PROMPT_LEN] = np.int16(plen - 1)


@njit(cache=True)
def _prompt_replace_front(
    st: np.ndarray, kind: int, player: int, a0: int, a1: int, a2: int, a3: int
) -> None:
    base = O_PROMPTS
    st[base + 0] = np.int16(kind)
    st[base + 1] = np.int16(player)
    st[base + 2] = np.int16(a0)
    st[base + 3] = np.int16(a1)
    st[base + 4] = np.int16(a2)
    st[base + 5] = np.int16(a3)


# ---------------------------------------------------------------------------
# VP, Harbors, Road Connectivity & Exact Longest Trade Route DFS
# ---------------------------------------------------------------------------


@njit(cache=True)
def recompute_player_vp(st: np.ndarray, p: int) -> None:
    po = O_PLAYERS + p * PLAYER_STRIDE
    pub = int(st[po + P_OUTPOSTS_BUILT]) + 2 * int(st[po + P_CITIES_BUILT])
    if int(st[S_LONGEST_ROAD_OWNER]) == p:
        pub += LONGEST_ROAD_VP
    if int(st[S_LARGEST_ARMY_OWNER]) == p:
        pub += LARGEST_ARMY_VP
    hidden_vp = int(st[po + P_UNPLAYED_OLD + DEV_MARITIME_CHARTER]) + int(
        st[po + P_UNPLAYED_NEW + DEV_MARITIME_CHARTER]
    )
    st[po + P_PUBLIC_VP] = np.int16(pub)
    st[po + P_TOTAL_VP] = np.int16(pub + hidden_vp)


@njit(cache=True)
def recompute_all_vp(st: np.ndarray) -> None:
    n = int(st[S_NUM_PLAYERS])
    for p in range(n):
        recompute_player_vp(st, p)


@njit(cache=True)
def recompute_player_harbor_mask(st: np.ndarray, p: int) -> None:
    mask = 0
    for v in range(NUM_VERTICES):
        if int(st[O_VERTEX_OWNER + v]) == p:
            h_idx = int(VERTEX_HARBOR_IDX[v])
            if h_idx >= 0:
                htype = int(st[O_HARBOR_TYPE + h_idx])
                mask |= 1 << htype
    st[O_PLAYERS + p * PLAYER_STRIDE + P_HARBOR_MASK] = np.int16(mask)


@njit(cache=True)
def get_maritime_rate(st: np.ndarray, p: int, res: int) -> int:
    mask = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_HARBOR_MASK])
    if (mask & (1 << (res + 1))) != 0:
        return 2
    if (mask & (1 << HARBOR_GENERIC)) != 0:
        return 3
    return 4


@njit(cache=True)
def can_build_road_at(st: np.ndarray, p: int, e_idx: int) -> bool:
    if int(st[O_EDGE_OWNER + e_idx]) >= 0:
        return False
    for end_k in range(2):
        v = int(EDGE_VERTICES[e_idx, end_k])
        vo = int(st[O_VERTEX_OWNER + v])
        if vo == p:
            return True
        if vo >= 0 and vo != p:
            continue
        deg = int(VERTEX_INC_E_DEG[v])
        for i in range(deg):
            ie = int(VERTEX_INC_E[v, i])
            if ie != e_idx and int(st[O_EDGE_OWNER + ie]) == p:
                return True
    return False


@njit(cache=True)
def has_any_legal_road(st: np.ndarray, p: int) -> bool:
    for e in range(NUM_EDGES):
        if can_build_road_at(st, p, e):
            return True
    return False


@njit(cache=True)
def can_build_outpost_at(st: np.ndarray, p: int, v_idx: int, require_road: bool) -> bool:
    if int(st[O_VERTEX_OWNER + v_idx]) >= 0:
        return False
    vdeg = int(VERTEX_ADJ_V_DEG[v_idx])
    for i in range(vdeg):
        nb = int(VERTEX_ADJ_V[v_idx, i])
        if int(st[O_VERTEX_OWNER + nb]) >= 0:
            return False
    if not require_road:
        return True
    edeg = int(VERTEX_INC_E_DEG[v_idx])
    for i in range(edeg):
        ie = int(VERTEX_INC_E[v_idx, i])
        if int(st[O_EDGE_OWNER + ie]) == p:
            return True
    return False


@njit(cache=True)
def compute_player_longest_road(st: np.ndarray, p: int) -> tuple[int, int, np.ndarray, int]:
    """Exact simple-edge trail DFS for player `p` (<= 15 roads)."""
    p_edges = np.empty(MAX_ROADS_PER_PLAYER, dtype=np.int16)
    num_roads = 0
    for e in range(NUM_EDGES):
        if int(st[O_EDGE_OWNER + e]) == p:
            p_edges[num_roads] = np.int16(e)
            num_roads += 1

    if num_roads == 0:
        return 0, 0, p_edges, 0
    if num_roads == 1:
        return 1, 1, p_edges, 1

    v_deg = np.zeros(NUM_VERTICES, dtype=np.int8)
    v_e_local = np.zeros((NUM_VERTICES, 3), dtype=np.int8)
    v_other = np.zeros((NUM_VERTICES, 3), dtype=np.int8)

    for li in range(num_roads):
        e = int(p_edges[li])
        u = int(EDGE_VERTICES[e, 0])
        w = int(EDGE_VERTICES[e, 1])
        du = int(v_deg[u])
        v_e_local[u, du] = np.int8(li)
        v_other[u, du] = np.int8(w)
        v_deg[u] = np.int8(du + 1)
        dw = int(v_deg[w])
        v_e_local[w, dw] = np.int8(li)
        v_other[w, dw] = np.int8(u)
        v_deg[w] = np.int8(dw + 1)

    stack_v = np.empty(MAX_ROADS_PER_PLAYER + 2, dtype=np.int16)
    stack_mask = np.empty(MAX_ROADS_PER_PLAYER + 2, dtype=np.int32)
    stack_idx = np.empty(MAX_ROADS_PER_PLAYER + 2, dtype=np.int8)

    best_len = 1
    union_best_mask = 0

    for v_start in range(NUM_VERTICES):
        if int(v_deg[v_start]) == 0:
            continue
        top = 0
        stack_v[0] = np.int16(v_start)
        stack_mask[0] = np.int32(0)
        stack_idx[0] = np.int8(0)

        while top >= 0:
            cur_v = int(stack_v[top])
            cur_mask = int(stack_mask[top])
            cur_len = top
            if cur_len > best_len:
                best_len = cur_len
                union_best_mask = cur_mask
            elif cur_len == best_len:
                union_best_mask |= cur_mask

            if top > 0:
                vo = int(st[O_VERTEX_OWNER + cur_v])
                if vo >= 0 and vo != p:
                    top -= 1
                    continue

            idx = int(stack_idx[top])
            deg = int(v_deg[cur_v])
            pushed = False
            while idx < deg:
                li = int(v_e_local[cur_v, idx])
                idx += 1
                bit = 1 << li
                if (cur_mask & bit) == 0:
                    stack_idx[top] = np.int8(idx)
                    nxt_v = int(v_other[cur_v, idx - 1])
                    top += 1
                    stack_v[top] = np.int16(nxt_v)
                    stack_mask[top] = np.int32(cur_mask | bit)
                    stack_idx[top] = np.int8(0)
                    pushed = True
                    break
            if not pushed:
                top -= 1

    return best_len, union_best_mask, p_edges, num_roads


@njit(cache=True)
def update_longest_road(st: np.ndarray) -> None:
    """Recompute exact Longest Trade Route for all players (Section 6.2 Almanac rules)."""
    n = int(st[S_NUM_PLAYERS])
    for e in range(NUM_EDGES):
        st[O_EDGE_ON_LR + e] = np.int16(0)

    prev_owner = int(st[S_LONGEST_ROAD_OWNER])
    max_len = 0
    lengths = np.zeros(MAX_PLAYERS, dtype=np.int16)

    for p in range(n):
        blen, umask, p_edges, nroads = compute_player_longest_road(st, p)
        lengths[p] = np.int16(blen)
        st[O_PLAYERS + p * PLAYER_STRIDE + P_LONGEST_ROAD] = np.int16(blen)
        if blen > max_len:
            max_len = blen
        if blen >= 1:
            for li in range(nroads):
                if (umask & (1 << li)) != 0:
                    st[O_EDGE_ON_LR + int(p_edges[li])] = np.int16(1)

    new_owner = -1
    new_len = 0
    if max_len >= LONGEST_ROAD_MIN_LENGTH:
        leader_count = 0
        sole_leader = -1
        for p in range(n):
            if int(lengths[p]) == max_len:
                leader_count += 1
                sole_leader = p
        if leader_count == 1:
            new_owner = sole_leader
            new_len = max_len
        else:
            if prev_owner >= 0 and int(lengths[prev_owner]) == max_len:
                new_owner = prev_owner
                new_len = max_len
            else:
                new_owner = -1
                new_len = 0

    st[S_LONGEST_ROAD_OWNER] = np.int16(new_owner)
    st[S_LONGEST_ROAD_LEN] = np.int16(new_len)
    recompute_all_vp(st)


@njit(cache=True)
def update_largest_army(st: np.ndarray, p: int) -> None:
    prev_owner = int(st[S_LARGEST_ARMY_OWNER])
    prev_size = int(st[S_LARGEST_ARMY_SIZE])
    knights = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_PLAYED_KNIGHTS])
    new_owner = prev_owner
    new_size = prev_size
    if prev_owner < 0:
        if knights >= LARGEST_ARMY_MIN_KNIGHTS:
            new_owner = p
            new_size = knights
    elif prev_owner == p:
        new_size = knights
    else:
        if knights > prev_size:
            new_owner = p
            new_size = knights
    st[S_LARGEST_ARMY_OWNER] = np.int16(new_owner)
    st[S_LARGEST_ARMY_SIZE] = np.int16(new_size)
    recompute_all_vp(st)


@njit(cache=True)
def _check_active_victory(st: np.ndarray) -> bool:
    """Own-turn-only victory check (Section 7)."""
    if int(st[S_PHASE]) == PHASE_FINISHED:
        return True
    ap = int(st[S_ACTIVE_PLAYER])
    po = O_PLAYERS + ap * PLAYER_STRIDE
    recompute_player_vp(st, ap)
    tot_vp = int(st[po + P_TOTAL_VP])
    if tot_vp >= int(st[S_VP_TO_WIN]):
        _push_hist_simple(st, HIST_VICTORY, int(st[S_TURN_NUMBER]), ap, tot_vp, 0, 0)
        st[S_PHASE] = np.int16(PHASE_FINISHED)
        st[S_OUTCOME] = np.int16(OUTCOME_WON)
        st[S_WINNER] = np.int16(ap)
        st[S_PROMPT_LEN] = np.int16(0)
        st[S_TRADE_ACTIVE] = np.int16(0)
        return True
    return False


# ---------------------------------------------------------------------------
# Environment Initialization (Exact Section 4.2 / 4.3)
# ---------------------------------------------------------------------------


@njit(cache=True)
def init_env_row(
    st: np.ndarray,
    seed: np.int64,
    num_players: int,
    board_layout: int,
    vp_to_win: int = DEFAULT_VP_TO_WIN,
) -> np.uint32:
    """Reset one environment row deterministically from `(seed, num_players, board_layout)`."""
    for i in range(STATE_STRIDE):
        st[i] = np.int16(0)

    rng = normalize_seed(seed)

    st[S_NUM_PLAYERS] = np.int16(num_players)
    st[S_VP_TO_WIN] = np.int16(vp_to_win)
    st[S_BOARD_LAYOUT] = np.int16(board_layout)
    st[S_PHASE] = np.int16(PHASE_SETUP_1)
    st[S_ACTIVE_PLAYER] = np.int16(0)
    st[S_TURN_NUMBER] = np.int16(0)
    st[S_LONGEST_ROAD_OWNER] = np.int16(-1)
    st[S_LARGEST_ARMY_OWNER] = np.int16(-1)
    st[S_WINNER] = np.int16(-1)
    st[S_TRADE_PROPOSER] = np.int16(-1)
    st[S_TRADE_TARGET] = np.int16(-1)
    st[S_SETUP_CORNER] = np.int16(-1)

    for v in range(NUM_VERTICES):
        st[O_VERTEX_OWNER + v] = np.int16(-1)
    for e in range(NUM_EDGES):
        st[O_EDGE_OWNER + e] = np.int16(-1)
    for r in range(NUM_RESOURCES):
        st[O_BANK + r] = np.int16(BANK_SUPPLY_PER_RESOURCE)

    if board_layout == LAYOUT_BEGINNER:
        for h in range(NUM_HEXES):
            st[O_HEX_TERRAIN + h] = BEGINNER_HEX_TERRAIN[h]
            st[O_HEX_TOKEN + h] = BEGINNER_HEX_TOKEN[h]
        for p_idx in range(NUM_HARBORS):
            st[O_HARBOR_TYPE + p_idx] = BEGINNER_HARBOR_TYPE[p_idx]
        st[S_ROBBER_HEX] = np.int16(BEGINNER_ROBBER_HEX)
    else:
        for h in range(NUM_HEXES):
            st[O_HEX_TERRAIN + h] = INITIAL_TERRAIN_POOL[h]
        rng = shuffle_slice_i16(st, O_HEX_TERRAIN, NUM_HEXES, rng)

        for p_idx in range(NUM_HARBORS):
            st[O_HARBOR_TYPE + p_idx] = INITIAL_HARBOR_POOL[p_idx]
        rng = shuffle_slice_i16(st, O_HARBOR_TYPE, NUM_HARBORS, rng)

        rng, corner_idx = next_int(rng, np.int32(6))
        st[S_SETUP_CORNER] = np.int16(corner_idx)
        tok_pos = 0
        for step_k in range(NUM_HEXES):
            h = int(SPIRAL_ORDERS[corner_idx, step_k])
            if int(st[O_HEX_TERRAIN + h]) == TERRAIN_BARREN:
                st[O_HEX_TOKEN + h] = np.int16(0)
                st[S_ROBBER_HEX] = np.int16(h)
            else:
                st[O_HEX_TOKEN + h] = SPIRAL_ALPHA_TOKENS[tok_pos]
                tok_pos += 1

    # Shuffle 25-card Development Deck
    for k in range(DEV_DECK_SIZE):
        st[O_DEV_DECK + k] = INITIAL_DEV_DECK_POOL[k]
    rng = shuffle_slice_i16(st, O_DEV_DECK, DEV_DECK_SIZE, rng)
    st[S_DEV_DECK_LEN] = np.int16(DEV_DECK_SIZE)

    # Initial prompt: setup_outpost for seat 0
    _prompt_push_back(st, PROMPT_SETUP_OUTPOST, 0, 0, 0, 0, 0)
    return rng


# ---------------------------------------------------------------------------
# Resource Transfer Helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def _can_afford_cost(st: np.ndarray, p: int, cost: np.ndarray) -> bool:
    po = O_PLAYERS + p * PLAYER_STRIDE
    for r in range(NUM_RESOURCES):
        if int(st[po + P_RES + r]) < int(cost[r]):
            return False
    return True


@njit(cache=True)
def _pay_bank_cost(st: np.ndarray, p: int, cost: np.ndarray) -> None:
    po = O_PLAYERS + p * PLAYER_STRIDE
    spent = 0
    for r in range(NUM_RESOURCES):
        c = int(cost[r])
        if c > 0:
            st[po + P_RES + r] = np.int16(int(st[po + P_RES + r]) - c)
            st[O_BANK + r] = np.int16(int(st[O_BANK + r]) + c)
            spent += c
    st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) - spent)


@njit(cache=True)
def _validate_trade_bundle(give_arr: np.ndarray, want_arr: np.ndarray) -> bool:
    g_sum = 0
    w_sum = 0
    for r in range(NUM_RESOURCES):
        g = int(give_arr[r])
        w = int(want_arr[r])
        if g < 0 or w < 0:
            return False
        if g > 0 and w > 0:
            return False
        g_sum += g
        w_sum += w
    return g_sum >= 1 and w_sum >= 1


@njit(cache=True)
def _player_can_afford_bundle(st: np.ndarray, p: int, bundle: np.ndarray) -> bool:
    po = O_PLAYERS + p * PLAYER_STRIDE
    for r in range(NUM_RESOURCES):
        if int(st[po + P_RES + r]) < int(bundle[r]):
            return False
    return True


# ---------------------------------------------------------------------------
# Robber Steal Execution (Bit-Exact Canonical RES0..RES4 Walk)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _execute_steal(
    st: np.ndarray, rng: np.uint32, thief: int, victim: int
) -> np.uint32:
    po_v = O_PLAYERS + victim * PLAYER_STRIDE
    po_t = O_PLAYERS + thief * PLAYER_STRIDE
    total = int(st[po_v + P_RES_TOTAL])
    rng, pick = next_int(rng, np.int32(total))
    rem = int(pick)
    stolen_res = 0
    for r in range(NUM_RESOURCES):
        cnt = int(st[po_v + P_RES + r])
        if rem < cnt:
            stolen_res = r
            break
        rem -= cnt
    st[po_v + P_RES + stolen_res] = np.int16(int(st[po_v + P_RES + stolen_res]) - 1)
    st[po_v + P_RES_TOTAL] = np.int16(total - 1)
    st[po_t + P_RES + stolen_res] = np.int16(int(st[po_t + P_RES + stolen_res]) + 1)
    st[po_t + P_RES_TOTAL] = np.int16(int(st[po_t + P_RES_TOTAL]) + 1)
    _push_hist_simple(st, HIST_ROBBER_STEAL, int(st[S_TURN_NUMBER]), thief, victim, 0, 0)
    return rng


# ---------------------------------------------------------------------------
# Strict Action Validation (All 24 Canonical Actions)
# ---------------------------------------------------------------------------


@njit(cache=True)
def get_current_actor(st: np.ndarray) -> int:
    if int(st[S_PHASE]) == PHASE_FINISHED or int(st[S_OUTCOME]) != OUTCOME_ONGOING:
        return -1
    if int(st[S_PROMPT_LEN]) > 0:
        return int(st[O_PROMPTS + 1])
    return int(st[S_ACTIVE_PLAYER])


@njit(cache=True)
def validate_action_row(st: np.ndarray, actor: int, act: np.ndarray) -> bool:
    """Strict rule validation for any of the 24 canonical actions."""
    if int(st[S_PHASE]) == PHASE_FINISHED or int(st[S_OUTCOME]) != OUTCOME_ONGOING:
        return False

    expected_actor = get_current_actor(st)
    if actor != expected_actor:
        return False

    atype = int(act[0])
    arg0 = int(act[1])
    arg1 = int(act[2])
    n_players = int(st[S_NUM_PLAYERS])
    po = O_PLAYERS + actor * PLAYER_STRIDE

    plen = int(st[S_PROMPT_LEN])
    if plen > 0:
        pkind = int(st[O_PROMPTS + 0])
        pa0 = int(st[O_PROMPTS + 2])
        pa1 = int(st[O_PROMPTS + 3])

        if pkind == PROMPT_SETUP_OUTPOST:
            if atype != ACT_PLACE_SETUP_OUTPOST or arg0 < 0 or arg0 >= NUM_VERTICES:
                return False
            return can_build_outpost_at(st, actor, arg0, False)

        if pkind == PROMPT_SETUP_ROAD:
            if atype != ACT_PLACE_SETUP_ROAD or arg0 < 0 or arg0 >= NUM_EDGES:
                return False
            if int(st[O_EDGE_OWNER + arg0]) >= 0:
                return False
            u = int(EDGE_VERTICES[arg0, 0])
            w = int(EDGE_VERTICES[arg0, 1])
            return u == pa0 or w == pa0

        if pkind == PROMPT_DISCARD_SEVEN:
            if atype != ACT_DISCARD_RESOURCE or arg0 < 0 or arg0 >= NUM_RESOURCES:
                return False
            return int(st[po + P_RES + arg0]) >= 1

        if pkind == PROMPT_MOVE_ROBBER:
            if atype != ACT_MOVE_ROBBER or arg0 < 0 or arg0 >= NUM_HEXES:
                return False
            return arg0 != int(st[S_ROBBER_HEX])

        if pkind == PROMPT_STEAL_RESOURCE:
            if atype != ACT_STEAL_RESOURCE or arg0 < 0 or arg0 >= n_players:
                return False
            return (pa1 & (1 << arg0)) != 0

        if pkind == PROMPT_ROAD_BUILDING:
            if atype != ACT_PLACE_ROAD_BUILDING_ROAD or arg0 < 0 or arg0 >= NUM_EDGES:
                return False
            if int(st[po + P_ROADS_BUILT]) >= MAX_ROADS_PER_PLAYER:
                return False
            return can_build_road_at(st, actor, arg0)

        if pkind == PROMPT_YEAR_OF_PLENTY:
            if atype != ACT_TAKE_YEAR_OF_PLENTY_RESOURCE or arg0 < 0 or arg0 >= NUM_RESOURCES:
                return False
            return int(st[O_BANK + arg0]) >= 1

        if pkind == PROMPT_TRADE_RESPONSE:
            if atype == ACT_DECLINE_TRADE:
                return True
            if atype == ACT_ACCEPT_TRADE:
                for r in range(NUM_RESOURCES):
                    if int(st[po + P_RES + r]) < int(st[O_TRADE_WANT + r]):
                        return False
                return True
            if atype == ACT_COUNTER_TRADE:
                give_b = act[3:8]
                want_b = act[8:13]
                if not _validate_trade_bundle(give_b, want_b):
                    return False
                # Fix #5: Do NOT inspect proposer's private hand during counter_trade
                # (prevents private-hand oracle; proposer affordability checked at confirm_trade).
                if not _player_can_afford_bundle(st, actor, want_b):
                    return False
                return True
            return False

        if pkind == PROMPT_TRADE_CONFIRM:
            if atype == ACT_CANCEL_TRADE:
                return True
            if atype == ACT_CONFIRM_TRADE:
                if arg0 < 0 or arg0 >= n_players or arg0 == actor:
                    return False
                status = int(st[O_TRADE_STATUS + arg0])
                if status != TRADE_STATUS_ACCEPTED and status != TRADE_STATUS_COUNTERED:
                    return False
                og = O_TRADE_OFFER_GIVE + arg0 * NUM_RESOURCES
                ow = O_TRADE_OFFER_WANT + arg0 * NUM_RESOURCES
                po_part = O_PLAYERS + arg0 * PLAYER_STRIDE
                for r in range(NUM_RESOURCES):
                    if int(st[po + P_RES + r]) < int(st[og + r]):
                        return False
                    if int(st[po_part + P_RES + r]) < int(st[ow + r]):
                        return False
                return True
            return False

        return False

    phase = int(st[S_PHASE])

    if (
        atype == ACT_PLAY_COAST_GUARD
        or atype == ACT_PLAY_ROAD_WORKS
        or atype == ACT_PLAY_BOUNTIFUL_CATCH
        or atype == ACT_PLAY_HARBOR_MONOPOLY
    ):
        if phase != PHASE_PRE_ROLL and phase != PHASE_MAIN:
            return False
        if int(st[S_DEV_PLAYED_THIS_TURN]) != 0:
            return False
        if atype == ACT_PLAY_COAST_GUARD:
            return int(st[po + P_UNPLAYED_OLD + DEV_COAST_GUARD]) >= 1
        if atype == ACT_PLAY_ROAD_WORKS:
            return int(st[po + P_UNPLAYED_OLD + DEV_ROAD_WORKS]) >= 1
        if atype == ACT_PLAY_BOUNTIFUL_CATCH:
            return int(st[po + P_UNPLAYED_OLD + DEV_BOUNTIFUL_CATCH]) >= 1
        if atype == ACT_PLAY_HARBOR_MONOPOLY:
            if arg0 < 0 or arg0 >= NUM_RESOURCES:
                return False
            return int(st[po + P_UNPLAYED_OLD + DEV_HARBOR_MONOPOLY]) >= 1

    if phase == PHASE_PRE_ROLL:
        return atype == ACT_ROLL_DICE

    if phase == PHASE_MAIN:
        if atype == ACT_END_TURN:
            return True
        if atype == ACT_BUILD_ROAD:
            if arg0 < 0 or arg0 >= NUM_EDGES:
                return False
            if int(st[po + P_ROADS_BUILT]) >= MAX_ROADS_PER_PLAYER:
                return False
            if not _can_afford_cost(st, actor, COST_ROAD):
                return False
            return can_build_road_at(st, actor, arg0)
        if atype == ACT_BUILD_OUTPOST:
            if arg0 < 0 or arg0 >= NUM_VERTICES:
                return False
            if int(st[po + P_OUTPOSTS_BUILT]) >= MAX_OUTPOSTS_PER_PLAYER:
                return False
            if not _can_afford_cost(st, actor, COST_OUTPOST):
                return False
            return can_build_outpost_at(st, actor, arg0, True)
        if atype == ACT_BUILD_CITY:
            if arg0 < 0 or arg0 >= NUM_VERTICES:
                return False
            if int(st[po + P_CITIES_BUILT]) >= MAX_CITIES_PER_PLAYER:
                return False
            if not _can_afford_cost(st, actor, COST_CITY):
                return False
            return int(st[O_VERTEX_OWNER + arg0]) == actor and int(st[O_VERTEX_BLDG + arg0]) == BLDG_OUTPOST
        if atype == ACT_BUY_DEV_CARD:
            if int(st[S_DEV_DECK_LEN]) <= 0:
                return False
            return _can_afford_cost(st, actor, COST_DEV)
        if atype == ACT_MARITIME_TRADE:
            if arg0 < 0 or arg0 >= NUM_RESOURCES or arg1 < 0 or arg1 >= NUM_RESOURCES or arg0 == arg1:
                return False
            if int(st[O_BANK + arg1]) < 1:
                return False
            rate = get_maritime_rate(st, actor, arg0)
            return int(st[po + P_RES + arg0]) >= rate
        if atype == ACT_PROPOSE_TRADE:
            # Fix #11: Humans may propose unlimited domestic trades per Almanac p. 7
            # (compact RL action enumeration remains capped at MAX_DOMESTIC_TRADE_OFFERS_PER_TURN).
            if arg0 != -1 and (arg0 < 0 or arg0 >= n_players or arg0 == actor):
                return False
            give_b = act[3:8]
            want_b = act[8:13]
            if not _validate_trade_bundle(give_b, want_b):
                return False
            return _player_can_afford_bundle(st, actor, give_b)

    return False


# ---------------------------------------------------------------------------
# Compact Canonical Legal Action Generator (Exact 1:1 Order with actions.ts)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _write_action(out: np.ndarray, idx: int, atype: int, a0: int, a1: int) -> int:
    out[idx, 0] = np.int16(atype)
    out[idx, 1] = np.int16(a0)
    out[idx, 2] = np.int16(a1)
    for k in range(3, ACTION_WIDTH):
        out[idx, k] = np.int16(0)
    return idx + 1


@njit(cache=True)
def _write_trade_action(
    out: np.ndarray, idx: int, atype: int, target: int, gr: int, ga: int, wr: int, wa: int
) -> int:
    out[idx, 0] = np.int16(atype)
    out[idx, 1] = np.int16(target)
    out[idx, 2] = np.int16(-1)
    for k in range(3, ACTION_WIDTH):
        out[idx, k] = np.int16(0)
    out[idx, 3 + gr] = np.int16(ga)
    out[idx, 8 + wr] = np.int16(wa)
    return idx + 1


@njit(cache=True)
def gen_legal_actions_row(st: np.ndarray, out: np.ndarray) -> int:
    """Populate `out[0:cnt]` in exact 1:1 canonical order matching `src/catan/engine/actions.ts`."""
    if int(st[S_PHASE]) == PHASE_FINISHED or int(st[S_OUTCOME]) != OUTCOME_ONGOING:
        return 0

    cnt = 0
    n_players = int(st[S_NUM_PLAYERS])
    plen = int(st[S_PROMPT_LEN])

    if plen > 0:
        pkind = int(st[O_PROMPTS + 0])
        actor = int(st[O_PROMPTS + 1])
        pa0 = int(st[O_PROMPTS + 2])
        pa1 = int(st[O_PROMPTS + 3])
        po = O_PLAYERS + actor * PLAYER_STRIDE

        if pkind == PROMPT_SETUP_OUTPOST:
            for v in range(NUM_VERTICES):
                if can_build_outpost_at(st, actor, v, False):
                    cnt = _write_action(out, cnt, ACT_PLACE_SETUP_OUTPOST, v, -1)
            return cnt

        if pkind == PROMPT_SETUP_ROAD:
            deg = int(VERTEX_INC_E_DEG[pa0])
            for i in range(deg):
                e = int(VERTEX_INC_E[pa0, i])
                if int(st[O_EDGE_OWNER + e]) < 0:
                    cnt = _write_action(out, cnt, ACT_PLACE_SETUP_ROAD, e, -1)
            return cnt

        if pkind == PROMPT_DISCARD_SEVEN:
            for r in range(NUM_RESOURCES):
                if int(st[po + P_RES + r]) >= 1:
                    cnt = _write_action(out, cnt, ACT_DISCARD_RESOURCE, r, -1)
            return cnt

        if pkind == PROMPT_MOVE_ROBBER:
            cur_rob = int(st[S_ROBBER_HEX])
            for h in range(NUM_HEXES):
                if h != cur_rob:
                    cnt = _write_action(out, cnt, ACT_MOVE_ROBBER, h, -1)
            return cnt

        if pkind == PROMPT_STEAL_RESOURCE:
            for p in range(n_players):
                if (pa1 & (1 << p)) != 0:
                    cnt = _write_action(out, cnt, ACT_STEAL_RESOURCE, p, -1)
            return cnt

        if pkind == PROMPT_ROAD_BUILDING:
            if int(st[po + P_ROADS_BUILT]) < MAX_ROADS_PER_PLAYER:
                for e in range(NUM_EDGES):
                    if can_build_road_at(st, actor, e):
                        cnt = _write_action(out, cnt, ACT_PLACE_ROAD_BUILDING_ROAD, e, -1)
            return cnt

        if pkind == PROMPT_YEAR_OF_PLENTY:
            for r in range(NUM_RESOURCES):
                if int(st[O_BANK + r]) >= 1:
                    cnt = _write_action(out, cnt, ACT_TAKE_YEAR_OF_PLENTY_RESOURCE, r, -1)
            return cnt

        if pkind == PROMPT_TRADE_RESPONSE:
            can_acc = True
            for r in range(NUM_RESOURCES):
                if int(st[po + P_RES + r]) < int(st[O_TRADE_WANT + r]):
                    can_acc = False
                    break
            if can_acc:
                cnt = _write_action(out, cnt, ACT_ACCEPT_TRADE, -1, -1)
            cnt = _write_action(out, cnt, ACT_DECLINE_TRADE, -1, -1)
            return cnt

        if pkind == PROMPT_TRADE_CONFIRM:
            # Exact responder order (clockwise from proposer), filtering counter-offers
            # unaffordable by proposer (`ego`) ONLY — partner affordability was already
            # validated during trade_response and partner.resources is redacted on clients!
            rlen = int(st[S_TRADE_RESP_LEN])
            for ri in range(rlen):
                p = int(st[O_TRADE_RESPONDERS + ri])
                status = int(st[O_TRADE_STATUS + p])
                if status == TRADE_STATUS_ACCEPTED or status == TRADE_STATUS_COUNTERED:
                    og = O_TRADE_OFFER_GIVE + p * NUM_RESOURCES
                    ok = True
                    for r in range(NUM_RESOURCES):
                        if int(st[po + P_RES + r]) < int(st[og + r]):
                            ok = False
                            break
                    if ok:
                        cnt = _write_action(out, cnt, ACT_CONFIRM_TRADE, p, -1)
            cnt = _write_action(out, cnt, ACT_CANCEL_TRADE, -1, -1)
            return cnt

        return 0

    phase = int(st[S_PHASE])
    ap = int(st[S_ACTIVE_PLAYER])
    po = O_PLAYERS + ap * PLAYER_STRIDE

    if phase == PHASE_PRE_ROLL:
        cnt = _write_action(out, cnt, ACT_ROLL_DICE, -1, -1)
        if int(st[S_DEV_PLAYED_THIS_TURN]) == 0:
            if int(st[po + P_UNPLAYED_OLD + DEV_COAST_GUARD]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_COAST_GUARD, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_ROAD_WORKS]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_ROAD_WORKS, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_BOUNTIFUL_CATCH]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_BOUNTIFUL_CATCH, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_HARBOR_MONOPOLY]) >= 1:
                for r in range(NUM_RESOURCES):
                    cnt = _write_action(out, cnt, ACT_PLAY_HARBOR_MONOPOLY, r, -1)
        return cnt

    if phase == PHASE_MAIN:
        # 1. Build road, outpost, city
        if int(st[po + P_ROADS_BUILT]) < MAX_ROADS_PER_PLAYER and _can_afford_cost(st, ap, COST_ROAD):
            for e in range(NUM_EDGES):
                if can_build_road_at(st, ap, e):
                    cnt = _write_action(out, cnt, ACT_BUILD_ROAD, e, -1)

        if int(st[po + P_OUTPOSTS_BUILT]) < MAX_OUTPOSTS_PER_PLAYER and _can_afford_cost(st, ap, COST_OUTPOST):
            for v in range(NUM_VERTICES):
                if can_build_outpost_at(st, ap, v, True):
                    cnt = _write_action(out, cnt, ACT_BUILD_OUTPOST, v, -1)

        if int(st[po + P_CITIES_BUILT]) < MAX_CITIES_PER_PLAYER and _can_afford_cost(st, ap, COST_CITY):
            for v in range(NUM_VERTICES):
                if int(st[O_VERTEX_OWNER + v]) == ap and int(st[O_VERTEX_BLDG + v]) == BLDG_OUTPOST:
                    cnt = _write_action(out, cnt, ACT_BUILD_CITY, v, -1)

        # 2. Buy Dev card
        if int(st[S_DEV_DECK_LEN]) > 0 and _can_afford_cost(st, ap, COST_DEV):
            cnt = _write_action(out, cnt, ACT_BUY_DEV_CARD, -1, -1)

        # 3. Play Dev cards
        if int(st[S_DEV_PLAYED_THIS_TURN]) == 0:
            if int(st[po + P_UNPLAYED_OLD + DEV_COAST_GUARD]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_COAST_GUARD, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_ROAD_WORKS]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_ROAD_WORKS, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_BOUNTIFUL_CATCH]) >= 1:
                cnt = _write_action(out, cnt, ACT_PLAY_BOUNTIFUL_CATCH, -1, -1)
            if int(st[po + P_UNPLAYED_OLD + DEV_HARBOR_MONOPOLY]) >= 1:
                for r in range(NUM_RESOURCES):
                    cnt = _write_action(out, cnt, ACT_PLAY_HARBOR_MONOPOLY, r, -1)

        # 4. Maritime Trade
        for gr in range(NUM_RESOURCES):
            rate = get_maritime_rate(st, ap, gr)
            if int(st[po + P_RES + gr]) >= rate:
                for wr in range(NUM_RESOURCES):
                    if wr != gr and int(st[O_BANK + wr]) >= 1:
                        cnt = _write_action(out, cnt, ACT_MARITIME_TRADE, gr, wr)

        # 5. Canonical Broadcast Domestic Trade Offers (exact actions.ts order: give -> want -> 1:1, 2:1, 1:2)
        if int(st[S_DOMESTIC_OFFERS_THIS_TURN]) < MAX_DOMESTIC_TRADE_OFFERS_PER_TURN:
            for gr in range(NUM_RESOURCES):
                held = int(st[po + P_RES + gr])
                if held < 1:
                    continue
                for wr in range(NUM_RESOURCES):
                    if wr == gr:
                        continue
                    cnt = _write_trade_action(out, cnt, ACT_PROPOSE_TRADE, -1, gr, 1, wr, 1)
                    if held >= 2:
                        cnt = _write_trade_action(out, cnt, ACT_PROPOSE_TRADE, -1, gr, 2, wr, 1)
                    cnt = _write_trade_action(out, cnt, ACT_PROPOSE_TRADE, -1, gr, 1, wr, 2)

        # 6. End Turn
        cnt = _write_action(out, cnt, ACT_END_TURN, -1, -1)
        return cnt

    return 0


# ---------------------------------------------------------------------------
# Action Resolution (100.0% Exact Transition Parity with src/catan/engine/resolver.ts)
# ---------------------------------------------------------------------------


@njit(cache=True)
def apply_action_row(
    st: np.ndarray,
    rng: np.uint32,
    actor: int,
    act: np.ndarray,
    validate: bool = True,
) -> tuple[np.uint32, bool]:
    """Execute one action on `(st, rng)`. Returns `(new_rng, ok)`."""
    if validate and not validate_action_row(st, actor, act):
        return rng, False

    atype = int(act[0])
    arg0 = int(act[1])
    arg1 = int(act[2])
    n_players = int(st[S_NUM_PLAYERS])
    turn = int(st[S_TURN_NUMBER])
    po = O_PLAYERS + actor * PLAYER_STRIDE

    steps = int(st[S_EPISODE_STEPS]) + 1
    if steps > 32000:
        steps = 32000
    st[S_EPISODE_STEPS] = np.int16(steps)

    # 1. Setup Outpost
    if atype == ACT_PLACE_SETUP_OUTPOST:
        v = arg0
        st[O_VERTEX_OWNER + v] = np.int16(actor)
        st[O_VERTEX_BLDG + v] = np.int16(BLDG_OUTPOST)
        st[po + P_OUTPOSTS_BUILT] = np.int16(int(st[po + P_OUTPOSTS_BUILT]) + 1)
        recompute_player_harbor_mask(st, actor)
        recompute_player_vp(st, actor)
        if int(st[S_PHASE]) == PHASE_SETUP_2:
            hdeg = int(VERTEX_ADJ_H_DEG[v])
            for i in range(hdeg):
                h = int(VERTEX_ADJ_H[v, i])
                terr = int(st[O_HEX_TERRAIN + h])
                if terr != TERRAIN_BARREN and int(st[O_BANK + terr]) >= 1:
                    st[O_BANK + terr] = np.int16(int(st[O_BANK + terr]) - 1)
                    st[po + P_RES + terr] = np.int16(int(st[po + P_RES + terr]) + 1)
                    st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) + 1)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 1, v, 1)
        _prompt_replace_front(st, PROMPT_SETUP_ROAD, actor, v, 0, 0, 0)
        return rng, True

    # 2. Setup Road
    if atype == ACT_PLACE_SETUP_ROAD:
        e = arg0
        st[O_EDGE_OWNER + e] = np.int16(actor)
        st[po + P_ROADS_BUILT] = np.int16(int(st[po + P_ROADS_BUILT]) + 1)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 0, e, 1)
        update_longest_road(st)
        _prompt_pop_front(st)
        phase = int(st[S_PHASE])
        if phase == PHASE_SETUP_1:
            if actor < n_players - 1:
                nxt = actor + 1
                st[S_ACTIVE_PLAYER] = np.int16(nxt)
                _prompt_push_back(st, PROMPT_SETUP_OUTPOST, nxt, 0, 0, 0, 0)
            else:
                st[S_PHASE] = np.int16(PHASE_SETUP_2)
                st[S_ACTIVE_PLAYER] = np.int16(actor)
                _prompt_push_back(st, PROMPT_SETUP_OUTPOST, actor, 0, 0, 0, 0)
        else:
            if actor > 0:
                nxt = actor - 1
                st[S_ACTIVE_PLAYER] = np.int16(nxt)
                _prompt_push_back(st, PROMPT_SETUP_OUTPOST, nxt, 0, 0, 0, 0)
            else:
                st[S_PHASE] = np.int16(PHASE_PRE_ROLL)
                st[S_ACTIVE_PLAYER] = np.int16(0)
                st[S_TURN_NUMBER] = np.int16(1)
                st[S_DEV_PLAYED_THIS_TURN] = np.int16(0)
                st[S_DOMESTIC_OFFERS_THIS_TURN] = np.int16(0)
                _check_active_victory(st)
        return rng, True

    # 3. Roll Dice (2d6)
    if atype == ACT_ROLL_DICE:
        rng, d1, d2 = roll_2d6(rng)
        st[S_LAST_DIE1] = d1
        st[S_LAST_DIE2] = d2
        roll_sum = int(d1) + int(d2)
        rob_hex = int(st[S_ROBBER_HEX])

        _push_hist_simple(st, HIST_ROLL, turn, actor, int(d1), int(d2), roll_sum)

        if roll_sum != 7:
            owed = np.zeros((MAX_PLAYERS, NUM_RESOURCES), dtype=np.int16)
            granted = np.zeros((MAX_PLAYERS, NUM_RESOURCES), dtype=np.int16)
            for h in range(NUM_HEXES):
                if h == rob_hex:
                    continue
                if int(st[O_HEX_TOKEN + h]) != roll_sum:
                    continue
                terr = int(st[O_HEX_TERRAIN + h])
                if terr == TERRAIN_BARREN:
                    continue
                for c in range(6):
                    v = int(HEX_VERTICES[h, c])
                    vo = int(st[O_VERTEX_OWNER + v])
                    if vo >= 0:
                        b = int(st[O_VERTEX_BLDG + v])
                        if b == BLDG_OUTPOST:
                            owed[vo, terr] = np.int16(int(owed[vo, terr]) + 1)
                        elif b == BLDG_CITY:
                            owed[vo, terr] = np.int16(int(owed[vo, terr]) + 2)

            for r in range(NUM_RESOURCES):
                tot_owed = 0
                recip_cnt = 0
                sole_p = -1
                for p in range(n_players):
                    ov = int(owed[p, r])
                    if ov > 0:
                        tot_owed += ov
                        recip_cnt += 1
                        sole_p = p
                if tot_owed == 0:
                    continue
                avail = int(st[O_BANK + r])
                if avail >= tot_owed:
                    st[O_BANK + r] = np.int16(avail - tot_owed)
                    for p in range(n_players):
                        ov = int(owed[p, r])
                        if ov > 0:
                            pp = O_PLAYERS + p * PLAYER_STRIDE
                            st[pp + P_RES + r] = np.int16(int(st[pp + P_RES + r]) + ov)
                            st[pp + P_RES_TOTAL] = np.int16(int(st[pp + P_RES_TOTAL]) + ov)
                            granted[p, r] = np.int16(ov)
                elif recip_cnt == 1:
                    if avail > 0:
                        st[O_BANK + r] = np.int16(0)
                        pp = O_PLAYERS + sole_p * PLAYER_STRIDE
                        st[pp + P_RES + r] = np.int16(int(st[pp + P_RES + r]) + avail)
                        st[pp + P_RES_TOTAL] = np.int16(int(st[pp + P_RES_TOTAL]) + avail)
                        granted[sole_p, r] = np.int16(avail)

            _push_hist_production(st, turn, actor, roll_sum, granted)
            st[S_PHASE] = np.int16(PHASE_MAIN)
            return rng, True
        else:
            st[S_PHASE] = np.int16(PHASE_MAIN)
            for k in range(n_players):
                p = (actor + k) % n_players
                tot = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_RES_TOTAL])
                if tot > SEVEN_DISCARD_THRESHOLD:
                    _prompt_push_back(st, PROMPT_DISCARD_SEVEN, p, tot // 2, tot // 2, 0, 0)
            _prompt_push_back(st, PROMPT_MOVE_ROBBER, actor, PHASE_MAIN, 0, 0, 0)
            return rng, True

    # 4. Discard Resource (on 7)
    if atype == ACT_DISCARD_RESOURCE:
        r = arg0
        st[po + P_RES + r] = np.int16(int(st[po + P_RES + r]) - 1)
        st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) - 1)
        st[O_BANK + r] = np.int16(int(st[O_BANK + r]) + 1)
        _push_hist_simple(st, HIST_DISCARD, turn, actor, r, 0, 0)
        rem = int(st[O_PROMPTS + 2]) - 1
        if rem > 0:
            st[O_PROMPTS + 2] = np.int16(rem)
        else:
            _prompt_pop_front(st)
        return rng, True

    # 5. Move Robber (Fix #10: Almanac p. 8 includes 0-card adj opponent when >=1 adj opp has cards)
    if atype == ACT_MOVE_ROBBER:
        hex_idx = arg0
        ret_phase = int(st[O_PROMPTS + 2])
        st[S_ROBBER_HEX] = np.int16(hex_idx)
        _push_hist_simple(st, HIST_ROBBER_MOVE, turn, actor, hex_idx, 0, 0)

        all_opp_mask = 0
        all_opp_cnt = 0
        sole_opp = -1
        any_has_cards = False
        for c in range(6):
            v = int(HEX_VERTICES[hex_idx, c])
            vo = int(st[O_VERTEX_OWNER + v])
            if vo >= 0 and vo != actor:
                if (all_opp_mask & (1 << vo)) == 0:
                    all_opp_mask |= 1 << vo
                    all_opp_cnt += 1
                    sole_opp = vo
                    if int(st[O_PLAYERS + vo * PLAYER_STRIDE + P_RES_TOTAL]) >= 1:
                        any_has_cards = True

        if not any_has_cards or all_opp_cnt == 0:
            _prompt_pop_front(st)
            st[S_PHASE] = np.int16(ret_phase)
        elif all_opp_cnt == 1:
            _prompt_pop_front(st)
            rng = _execute_steal(st, rng, actor, sole_opp)
            st[S_PHASE] = np.int16(ret_phase)
        else:
            _prompt_replace_front(st, PROMPT_STEAL_RESOURCE, actor, ret_phase, all_opp_mask, hex_idx, 0)
        return rng, True

    # 6. Steal Resource (if chosen victim has 0 cards, Almanac p. 8: steal nothing cleanly!)
    if atype == ACT_STEAL_RESOURCE:
        victim = arg0
        ret_phase = int(st[O_PROMPTS + 2])
        _prompt_pop_front(st)
        if int(st[O_PLAYERS + victim * PLAYER_STRIDE + P_RES_TOTAL]) >= 1:
            rng = _execute_steal(st, rng, actor, victim)
        st[S_PHASE] = np.int16(ret_phase)
        return rng, True

    # 7. Maritime Trade
    if atype == ACT_MARITIME_TRADE:
        gr = arg0
        wr = arg1
        rate = get_maritime_rate(st, actor, gr)
        st[po + P_RES + gr] = np.int16(int(st[po + P_RES + gr]) - rate)
        st[O_BANK + gr] = np.int16(int(st[O_BANK + gr]) + rate)
        st[O_BANK + wr] = np.int16(int(st[O_BANK + wr]) - 1)
        st[po + P_RES + wr] = np.int16(int(st[po + P_RES + wr]) + 1)
        st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) - rate + 1)
        _push_hist_simple(st, HIST_MARITIME_TRADE, turn, actor, gr, rate, wr)
        return rng, True

    # 8. Domestic Trade: Propose
    if atype == ACT_PROPOSE_TRADE:
        target = arg0
        st[S_DOMESTIC_OFFERS_THIS_TURN] = np.int16(int(st[S_DOMESTIC_OFFERS_THIS_TURN]) + 1)
        st[S_TRADE_ACTIVE] = np.int16(1)
        st[S_TRADE_PROPOSER] = np.int16(actor)
        st[S_TRADE_TARGET] = np.int16(target)

        for r in range(NUM_RESOURCES):
            st[O_TRADE_GIVE + r] = act[3 + r]
            st[O_TRADE_WANT + r] = act[8 + r]

        for p in range(MAX_PLAYERS):
            st[O_TRADE_STATUS + p] = np.int16(TRADE_STATUS_PENDING)
            for r in range(NUM_RESOURCES):
                st[O_TRADE_OFFER_GIVE + p * NUM_RESOURCES + r] = np.int16(0)
                st[O_TRADE_OFFER_WANT + p * NUM_RESOURCES + r] = np.int16(0)

        if target >= 0:
            st[O_TRADE_RESPONDERS + 0] = np.int16(target)
            st[S_TRADE_RESP_LEN] = np.int16(1)
        else:
            rlen = 0
            for k in range(1, n_players):
                opp = (actor + k) % n_players
                st[O_TRADE_RESPONDERS + rlen] = np.int16(opp)
                rlen += 1
            st[S_TRADE_RESP_LEN] = np.int16(rlen)
        st[S_TRADE_RESP_CURSOR] = np.int16(0)

        first_resp = int(st[O_TRADE_RESPONDERS + 0])
        _prompt_push_back(st, PROMPT_TRADE_RESPONSE, first_resp, 0, 0, 0, 0)
        return rng, True

    # 9-11. Domestic Trade: Accept / Decline / Counter
    if atype == ACT_ACCEPT_TRADE or atype == ACT_DECLINE_TRADE or atype == ACT_COUNTER_TRADE:
        if atype == ACT_ACCEPT_TRADE:
            st[O_TRADE_STATUS + actor] = np.int16(TRADE_STATUS_ACCEPTED)
            for r in range(NUM_RESOURCES):
                st[O_TRADE_OFFER_GIVE + actor * NUM_RESOURCES + r] = st[O_TRADE_GIVE + r]
                st[O_TRADE_OFFER_WANT + actor * NUM_RESOURCES + r] = st[O_TRADE_WANT + r]
        elif atype == ACT_DECLINE_TRADE:
            st[O_TRADE_STATUS + actor] = np.int16(TRADE_STATUS_DECLINED)
        else:
            st[O_TRADE_STATUS + actor] = np.int16(TRADE_STATUS_COUNTERED)
            for r in range(NUM_RESOURCES):
                st[O_TRADE_OFFER_GIVE + actor * NUM_RESOURCES + r] = act[3 + r]
                st[O_TRADE_OFFER_WANT + actor * NUM_RESOURCES + r] = act[8 + r]

        cursor = int(st[S_TRADE_RESP_CURSOR]) + 1
        st[S_TRADE_RESP_CURSOR] = np.int16(cursor)
        rlen = int(st[S_TRADE_RESP_LEN])
        if cursor < rlen:
            nxt_resp = int(st[O_TRADE_RESPONDERS + cursor])
            _prompt_replace_front(st, PROMPT_TRADE_RESPONSE, nxt_resp, cursor, 0, 0, 0)
        else:
            acc_mask = 0
            for p in range(n_players):
                s_p = int(st[O_TRADE_STATUS + p])
                if s_p == TRADE_STATUS_ACCEPTED or s_p == TRADE_STATUS_COUNTERED:
                    acc_mask |= 1 << p
            if acc_mask == 0:
                st[S_TRADE_ACTIVE] = np.int16(0)
                _prompt_pop_front(st)
            else:
                proposer = int(st[S_TRADE_PROPOSER])
                _prompt_replace_front(st, PROMPT_TRADE_CONFIRM, proposer, acc_mask, 0, 0, 0)
        return rng, True

    # 12. Domestic Trade: Confirm
    if atype == ACT_CONFIRM_TRADE:
        partner = arg0
        po_part = O_PLAYERS + partner * PLAYER_STRIDE
        og = O_TRADE_OFFER_GIVE + partner * NUM_RESOURCES
        ow = O_TRADE_OFFER_WANT + partner * NUM_RESOURCES
        g_sum = 0
        w_sum = 0
        for r in range(NUM_RESOURCES):
            gv = int(st[og + r])
            wv = int(st[ow + r])
            g_sum += gv
            w_sum += wv
            if gv != 0 or wv != 0:
                st[po + P_RES + r] = np.int16(int(st[po + P_RES + r]) - gv + wv)
                st[po_part + P_RES + r] = np.int16(int(st[po_part + P_RES + r]) + gv - wv)
        st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) - g_sum + w_sum)
        st[po_part + P_RES_TOTAL] = np.int16(int(st[po_part + P_RES_TOTAL]) + g_sum - w_sum)
        _push_hist_domestic_trade(st, turn, actor, partner, og, ow)
        st[S_TRADE_ACTIVE] = np.int16(0)
        _prompt_pop_front(st)
        return rng, True

    # 13. Domestic Trade: Cancel
    if atype == ACT_CANCEL_TRADE:
        st[S_TRADE_ACTIVE] = np.int16(0)
        _prompt_pop_front(st)
        return rng, True

    # 14. Build Road
    if atype == ACT_BUILD_ROAD:
        e = arg0
        _pay_bank_cost(st, actor, COST_ROAD)
        st[O_EDGE_OWNER + e] = np.int16(actor)
        st[po + P_ROADS_BUILT] = np.int16(int(st[po + P_ROADS_BUILT]) + 1)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 0, e, 0)
        update_longest_road(st)
        _check_active_victory(st)
        return rng, True

    # 15. Build Outpost
    if atype == ACT_BUILD_OUTPOST:
        v = arg0
        _pay_bank_cost(st, actor, COST_OUTPOST)
        st[O_VERTEX_OWNER + v] = np.int16(actor)
        st[O_VERTEX_BLDG + v] = np.int16(BLDG_OUTPOST)
        st[po + P_OUTPOSTS_BUILT] = np.int16(int(st[po + P_OUTPOSTS_BUILT]) + 1)
        recompute_player_harbor_mask(st, actor)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 1, v, 0)
        update_longest_road(st)
        _check_active_victory(st)
        return rng, True

    # 16. Build City
    if atype == ACT_BUILD_CITY:
        v = arg0
        _pay_bank_cost(st, actor, COST_CITY)
        st[O_VERTEX_BLDG + v] = np.int16(BLDG_CITY)
        st[po + P_OUTPOSTS_BUILT] = np.int16(int(st[po + P_OUTPOSTS_BUILT]) - 1)
        st[po + P_CITIES_BUILT] = np.int16(int(st[po + P_CITIES_BUILT]) + 1)
        recompute_player_vp(st, actor)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 2, v, 0)
        _check_active_victory(st)
        return rng, True

    # 17. Buy Dev Card
    if atype == ACT_BUY_DEV_CARD:
        _pay_bank_cost(st, actor, COST_DEV)
        dlen = int(st[S_DEV_DECK_LEN])
        card_type = int(st[O_DEV_DECK + 0])
        for k in range(dlen - 1):
            st[O_DEV_DECK + k] = st[O_DEV_DECK + k + 1]
        st[O_DEV_DECK + dlen - 1] = np.int16(0)
        st[S_DEV_DECK_LEN] = np.int16(dlen - 1)

        st[po + P_UNPLAYED_NEW + card_type] = np.int16(int(st[po + P_UNPLAYED_NEW + card_type]) + 1)
        st[po + P_UNPLAYED_TOTAL] = np.int16(int(st[po + P_UNPLAYED_TOTAL]) + 1)
        _push_hist_simple(st, HIST_BUY_DEV_CARD, turn, actor, 0, 0, 0)
        recompute_player_vp(st, actor)
        _check_active_victory(st)
        return rng, True

    # 18. Play Coast Guard (Knight)
    if atype == ACT_PLAY_COAST_GUARD:
        cur_phase = int(st[S_PHASE])
        st[S_DEV_PLAYED_THIS_TURN] = np.int16(1)
        st[po + P_UNPLAYED_OLD + DEV_COAST_GUARD] = np.int16(int(st[po + P_UNPLAYED_OLD + DEV_COAST_GUARD]) - 1)
        st[po + P_UNPLAYED_TOTAL] = np.int16(int(st[po + P_UNPLAYED_TOTAL]) - 1)
        st[po + P_PLAYED_DEV + DEV_COAST_GUARD] = np.int16(int(st[po + P_PLAYED_DEV + DEV_COAST_GUARD]) + 1)
        st[po + P_PLAYED_KNIGHTS] = np.int16(int(st[po + P_PLAYED_KNIGHTS]) + 1)
        _push_hist_simple(st, HIST_PLAY_DEV_CARD, turn, actor, DEV_COAST_GUARD, 0, 0)
        update_largest_army(st, actor)
        if _check_active_victory(st):
            return rng, True
        _prompt_push_back(st, PROMPT_MOVE_ROBBER, actor, cur_phase, 1, 0, 0)
        return rng, True

    # 19. Play Road Works (Road Building)
    if atype == ACT_PLAY_ROAD_WORKS:
        cur_phase = int(st[S_PHASE])
        st[S_DEV_PLAYED_THIS_TURN] = np.int16(1)
        st[po + P_UNPLAYED_OLD + DEV_ROAD_WORKS] = np.int16(int(st[po + P_UNPLAYED_OLD + DEV_ROAD_WORKS]) - 1)
        st[po + P_UNPLAYED_TOTAL] = np.int16(int(st[po + P_UNPLAYED_TOTAL]) - 1)
        st[po + P_PLAYED_DEV + DEV_ROAD_WORKS] = np.int16(int(st[po + P_PLAYED_DEV + DEV_ROAD_WORKS]) + 1)
        _push_hist_simple(st, HIST_PLAY_DEV_CARD, turn, actor, DEV_ROAD_WORKS, 0, 0)
        if int(st[po + P_ROADS_BUILT]) < MAX_ROADS_PER_PLAYER and has_any_legal_road(st, actor):
            _prompt_push_back(st, PROMPT_ROAD_BUILDING, actor, 2, cur_phase, 0, 0)
        return rng, True

    # 20. Place Road Building Free Road
    if atype == ACT_PLACE_ROAD_BUILDING_ROAD:
        e = arg0
        rem = int(st[O_PROMPTS + 2]) - 1
        ret_phase = int(st[O_PROMPTS + 3])
        st[O_EDGE_OWNER + e] = np.int16(actor)
        st[po + P_ROADS_BUILT] = np.int16(int(st[po + P_ROADS_BUILT]) + 1)
        _push_hist_simple(st, HIST_BUILD, turn, actor, 0, e, 1)
        update_longest_road(st)
        if _check_active_victory(st):
            return rng, True
        if rem > 0 and int(st[po + P_ROADS_BUILT]) < MAX_ROADS_PER_PLAYER and has_any_legal_road(st, actor):
            st[O_PROMPTS + 2] = np.int16(rem)
        else:
            _prompt_pop_front(st)
            st[S_PHASE] = np.int16(ret_phase)
        return rng, True

    # 21. Play Bountiful Catch (Year of Plenty)
    if atype == ACT_PLAY_BOUNTIFUL_CATCH:
        cur_phase = int(st[S_PHASE])
        st[S_DEV_PLAYED_THIS_TURN] = np.int16(1)
        st[po + P_UNPLAYED_OLD + DEV_BOUNTIFUL_CATCH] = np.int16(
            int(st[po + P_UNPLAYED_OLD + DEV_BOUNTIFUL_CATCH]) - 1
        )
        st[po + P_UNPLAYED_TOTAL] = np.int16(int(st[po + P_UNPLAYED_TOTAL]) - 1)
        st[po + P_PLAYED_DEV + DEV_BOUNTIFUL_CATCH] = np.int16(
            int(st[po + P_PLAYED_DEV + DEV_BOUNTIFUL_CATCH]) + 1
        )
        _push_hist_simple(st, HIST_PLAY_DEV_CARD, turn, actor, DEV_BOUNTIFUL_CATCH, 0, 0)
        bank_sum = 0
        for r in range(NUM_RESOURCES):
            bank_sum += int(st[O_BANK + r])
        if bank_sum > 0:
            _prompt_push_back(st, PROMPT_YEAR_OF_PLENTY, actor, 2, cur_phase, 0, 0)
        return rng, True

    # 22. Take Year of Plenty Resource
    if atype == ACT_TAKE_YEAR_OF_PLENTY_RESOURCE:
        r = arg0
        rem = int(st[O_PROMPTS + 2]) - 1
        ret_phase = int(st[O_PROMPTS + 3])
        st[O_BANK + r] = np.int16(int(st[O_BANK + r]) - 1)
        st[po + P_RES + r] = np.int16(int(st[po + P_RES + r]) + 1)
        st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) + 1)
        _push_hist_simple(st, HIST_YEAR_OF_PLENTY, turn, actor, r, 0, 0)
        bank_sum = 0
        for rr in range(NUM_RESOURCES):
            bank_sum += int(st[O_BANK + rr])
        if rem > 0 and bank_sum > 0:
            st[O_PROMPTS + 2] = np.int16(rem)
        else:
            _prompt_pop_front(st)
            st[S_PHASE] = np.int16(ret_phase)
        return rng, True

    # 23. Play Harbor Monopoly
    if atype == ACT_PLAY_HARBOR_MONOPOLY:
        r = arg0
        st[S_DEV_PLAYED_THIS_TURN] = np.int16(1)
        st[po + P_UNPLAYED_OLD + DEV_HARBOR_MONOPOLY] = np.int16(
            int(st[po + P_UNPLAYED_OLD + DEV_HARBOR_MONOPOLY]) - 1
        )
        st[po + P_UNPLAYED_TOTAL] = np.int16(int(st[po + P_UNPLAYED_TOTAL]) - 1)
        st[po + P_PLAYED_DEV + DEV_HARBOR_MONOPOLY] = np.int16(
            int(st[po + P_PLAYED_DEV + DEV_HARBOR_MONOPOLY]) + 1
        )
        _push_hist_simple(st, HIST_PLAY_DEV_CARD, turn, actor, DEV_HARBOR_MONOPOLY, 0, 0)
        total_stolen = 0
        for p in range(n_players):
            if p == actor:
                continue
            pp = O_PLAYERS + p * PLAYER_STRIDE
            amt = int(st[pp + P_RES + r])
            if amt > 0:
                st[pp + P_RES + r] = np.int16(0)
                st[pp + P_RES_TOTAL] = np.int16(int(st[pp + P_RES_TOTAL]) - amt)
                total_stolen += amt
        if total_stolen > 0:
            st[po + P_RES + r] = np.int16(int(st[po + P_RES + r]) + total_stolen)
            st[po + P_RES_TOTAL] = np.int16(int(st[po + P_RES_TOTAL]) + total_stolen)
        _push_hist_simple(st, HIST_HARBOR_MONOPOLY, turn, actor, r, total_stolen, 0)
        return rng, True

    # 24. End Turn
    if atype == ACT_END_TURN:
        for d in range(NUM_DEV_TYPES):
            nv = int(st[po + P_UNPLAYED_NEW + d])
            if nv > 0:
                st[po + P_UNPLAYED_OLD + d] = np.int16(int(st[po + P_UNPLAYED_OLD + d]) + nv)
                st[po + P_UNPLAYED_NEW + d] = np.int16(0)
        st[S_DEV_PLAYED_THIS_TURN] = np.int16(0)
        st[S_DOMESTIC_OFFERS_THIS_TURN] = np.int16(0)
        nxt = (actor + 1) % n_players
        st[S_ACTIVE_PLAYER] = np.int16(nxt)
        st[S_TURN_NUMBER] = np.int16(turn + 1)
        st[S_PHASE] = np.int16(PHASE_PRE_ROLL)
        st[S_PROMPT_LEN] = np.int16(0)
        _check_active_victory(st)
        return rng, True

    return rng, False


# ---------------------------------------------------------------------------
# Parallel Batch Step & Reset Kernels (`@njit(parallel=True)`)
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def reset_batch_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    seeds: np.ndarray,
    num_players_arr: np.ndarray,
    board_layouts_arr: np.ndarray,
    vp_to_win: int,
) -> None:
    n = state_i16.shape[0]
    for i in prange(n):
        rng = init_env_row(
            state_i16[i],
            np.int64(seeds[i]),
            int(num_players_arr[i]),
            int(board_layouts_arr[i]),
            vp_to_win,
        )
        rng_state[i] = rng
        legal_counts[i] = np.int16(gen_legal_actions_row(state_i16[i], legal_actions[i]))


@njit(parallel=True, cache=True)
def step_batch_raw_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    action_indices: np.ndarray,
    dones: np.ndarray,
    winners: np.ndarray,
    auto_reset: bool,
    reset_seeds: np.ndarray,
    num_players_arr: np.ndarray,
    board_layouts_arr: np.ndarray,
    vp_to_win: int,
    max_episode_steps: int,
) -> None:
    """High-throughput parallel batch step kernel without observation encoding."""
    n = state_i16.shape[0]
    for i in prange(n):
        st = state_i16[i]
        # Fix #9: Guard finished rows (auto_reset=False) and action-index bounds against OOB corruption!
        if int(st[S_OUTCOME]) != OUTCOME_ONGOING or int(st[S_PHASE]) == PHASE_FINISHED:
            dones[i] = True
            winners[i] = st[S_WINNER]
            if auto_reset:
                rng = init_env_row(
                    st,
                    np.int64(reset_seeds[i]),
                    int(num_players_arr[i]),
                    int(board_layouts_arr[i]),
                    vp_to_win,
                )
                rng_state[i] = rng
                legal_counts[i] = np.int16(gen_legal_actions_row(st, legal_actions[i]))
            else:
                legal_counts[i] = np.int16(0)
            continue

        lc = int(legal_counts[i])
        a_idx = int(action_indices[i])
        if lc <= 0 or a_idx < 0 or a_idx >= lc:
            dones[i] = False
            winners[i] = np.int16(-1)
            continue

        actor = get_current_actor(st)
        rng, _ok = apply_action_row(st, rng_state[i], actor, legal_actions[i, a_idx], False)

        if int(st[S_OUTCOME]) == OUTCOME_ONGOING and int(st[S_EPISODE_STEPS]) >= max_episode_steps:
            st[S_OUTCOME] = np.int16(OUTCOME_TRUNCATED)
            st[S_PHASE] = np.int16(PHASE_FINISHED)

        if int(st[S_OUTCOME]) != OUTCOME_ONGOING:
            dones[i] = True
            winners[i] = st[S_WINNER]
            if auto_reset:
                rng = init_env_row(
                    st,
                    np.int64(reset_seeds[i]),
                    int(num_players_arr[i]),
                    int(board_layouts_arr[i]),
                    vp_to_win,
                )
                rng_state[i] = rng
                legal_counts[i] = np.int16(gen_legal_actions_row(st, legal_actions[i]))
            else:
                rng_state[i] = rng
                legal_counts[i] = np.int16(0)
        else:
            dones[i] = False
            winners[i] = np.int16(-1)
            rng_state[i] = rng
            legal_counts[i] = np.int16(gen_legal_actions_row(st, legal_actions[i]))


# ---------------------------------------------------------------------------
# Strict Section 9.2 State Invariant Checker
# ---------------------------------------------------------------------------


def assert_invariants_row(st: np.ndarray) -> None:
    """Verify all 7 mandatory Isles of Casco invariants from CATAN_RULES_SPEC.md Section 9.2."""
    n = int(st[S_NUM_PLAYERS])
    assert n in (2, 3, 4), f"Invalid player count: {n}"

    # 1. Exact resource conservation (19 per resource)
    for r in range(NUM_RESOURCES):
        b = int(st[O_BANK + r])
        assert b >= 0, f"Negative bank for res {r}: {b}"
        tot = b
        for p in range(n):
            v = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_RES + r])
            assert v >= 0, f"Negative hand p={p} res={r}: {v}"
            tot += v
        assert tot == BANK_SUPPLY_PER_RESOURCE, f"Resource {r} conservation violated: {tot} != 19"

    for p in range(n):
        po = O_PLAYERS + p * PLAYER_STRIDE
        hand_sum = sum(int(st[po + P_RES + r]) for r in range(NUM_RESOURCES))
        assert int(st[po + P_RES_TOTAL]) == hand_sum, f"P_RES_TOTAL mismatch p={p}"

    # 2. Exact development card conservation (25 total: 14, 5, 2, 2, 2)
    dev_counts = [0] * NUM_DEV_TYPES
    dlen = int(st[S_DEV_DECK_LEN])
    assert 0 <= dlen <= DEV_DECK_SIZE
    for k in range(dlen):
        dt = int(st[O_DEV_DECK + k])
        assert 0 <= dt < NUM_DEV_TYPES
        dev_counts[dt] += 1
    for p in range(n):
        po = O_PLAYERS + p * PLAYER_STRIDE
        unp_sum = 0
        for d in range(NUM_DEV_TYPES):
            o_cnt = int(st[po + P_UNPLAYED_OLD + d])
            n_cnt = int(st[po + P_UNPLAYED_NEW + d])
            pl_cnt = int(st[po + P_PLAYED_DEV + d])
            assert o_cnt >= 0 and n_cnt >= 0 and pl_cnt >= 0
            dev_counts[d] += o_cnt + n_cnt + pl_cnt
            unp_sum += o_cnt + n_cnt
        assert int(st[po + P_UNPLAYED_TOTAL]) == unp_sum
        assert int(st[po + P_PLAYED_KNIGHTS]) == int(st[po + P_PLAYED_DEV + DEV_COAST_GUARD])
    assert dev_counts == [14, 5, 2, 2, 2], f"Dev card conservation violated: {dev_counts}"

    # 3. Exact piece limits & board sync + 4. Distance rule
    board_outposts = [0] * n
    board_cities = [0] * n
    board_roads = [0] * n
    for v in range(NUM_VERTICES):
        vo = int(st[O_VERTEX_OWNER + v])
        vb = int(st[O_VERTEX_BLDG + v])
        if vo < 0:
            assert vb == BLDG_NONE
        else:
            assert 0 <= vo < n and vb in (BLDG_OUTPOST, BLDG_CITY)
            if vb == BLDG_OUTPOST:
                board_outposts[vo] += 1
            else:
                board_cities[vo] += 1
            for i in range(int(VERTEX_ADJ_V_DEG[v])):
                nb = int(VERTEX_ADJ_V[v, i])
                assert int(st[O_VERTEX_OWNER + nb]) < 0, f"Distance rule violated at V{v:02d}-V{nb:02d}"
    for e in range(NUM_EDGES):
        eo = int(st[O_EDGE_OWNER + e])
        if eo >= 0:
            assert 0 <= eo < n
            board_roads[eo] += 1

    for p in range(n):
        po = O_PLAYERS + p * PLAYER_STRIDE
        assert 0 <= board_outposts[p] <= MAX_OUTPOSTS_PER_PLAYER
        assert 0 <= board_cities[p] <= MAX_CITIES_PER_PLAYER
        assert 0 <= board_roads[p] <= MAX_ROADS_PER_PLAYER
        assert int(st[po + P_OUTPOSTS_BUILT]) == board_outposts[p]
        assert int(st[po + P_CITIES_BUILT]) == board_cities[p]
        assert int(st[po + P_ROADS_BUILT]) == board_roads[p]

    # 5. Robber validity
    assert 0 <= int(st[S_ROBBER_HEX]) < NUM_HEXES

    # 6. Non-adjacent red tokens (6/8)
    from .catalog import HEX_NEIGHBOR_DEG, HEX_NEIGHBORS

    for h in range(NUM_HEXES):
        tok = int(st[O_HEX_TOKEN + h])
        if tok in (6, 8):
            for k in range(int(HEX_NEIGHBOR_DEG[h])):
                nb = int(HEX_NEIGHBORS[h, k])
                assert int(st[O_HEX_TOKEN + nb]) not in (6, 8), f"Adjacent 6/8 at H{h:02d}-H{nb:02d}"

    # 7. Independent Longest Road & Largest Army recomputation + VP consistency (Fix #9 / P1)
    recomputed_lr: list[int] = []
    max_lr = 0
    for p in range(n):
        blen, _umask, _pe, _nr = compute_player_longest_road(st, p)
        recomputed_lr.append(blen)
        po = O_PLAYERS + p * PLAYER_STRIDE
        assert int(st[po + P_LONGEST_ROAD]) == blen, (
            f"Longest road mismatch p={p}: stored={int(st[po + P_LONGEST_ROAD])} recomputed={blen}"
        )
        if blen > max_lr:
            max_lr = blen

    lr_owner = int(st[S_LONGEST_ROAD_OWNER])
    lr_len = int(st[S_LONGEST_ROAD_LEN])
    if max_lr < LONGEST_ROAD_MIN_LENGTH:
        assert lr_owner == -1 and lr_len == 0, f"Longest road should be unowned: owner={lr_owner} len={lr_len}"
    else:
        leaders = [p for p in range(n) if recomputed_lr[p] == max_lr]
        if len(leaders) == 1:
            assert lr_owner == leaders[0] and lr_len == max_lr, (
                f"Longest road unique leader mismatch: owner={lr_owner} len={lr_len} exp=({leaders[0]}, {max_lr})"
            )
        else:
            # Tie at max_lr >= 5: either unowned (-1, 0) or retained by a tied leader
            assert (lr_owner == -1 and lr_len == 0) or (lr_owner in leaders and lr_len == max_lr), (
                f"Longest road tie mismatch: owner={lr_owner} len={lr_len} leaders={leaders}"
            )

    knights = [int(st[O_PLAYERS + p * PLAYER_STRIDE + P_PLAYED_KNIGHTS]) for p in range(n)]
    max_k = max(knights)
    la_owner = int(st[S_LARGEST_ARMY_OWNER])
    la_size = int(st[S_LARGEST_ARMY_SIZE])
    if max_k < LARGEST_ARMY_MIN_KNIGHTS:
        assert la_owner == -1 and la_size == 0, f"Largest army should be unowned: owner={la_owner} size={la_size}"
    else:
        assert 0 <= la_owner < n and la_size == knights[la_owner] and la_size == max_k, (
            f"Largest army mismatch: owner={la_owner} size={la_size} knights={knights}"
        )

    for p in range(n):
        po = O_PLAYERS + p * PLAYER_STRIDE
        exp_pub = (
            board_outposts[p]
            + 2 * board_cities[p]
            + (LONGEST_ROAD_VP if lr_owner == p else 0)
            + (LARGEST_ARMY_VP if la_owner == p else 0)
        )
        exp_vp = exp_pub + int(st[po + P_UNPLAYED_OLD + DEV_MARITIME_CHARTER]) + int(
            st[po + P_UNPLAYED_NEW + DEV_MARITIME_CHARTER]
        )
        assert int(st[po + P_PUBLIC_VP]) == exp_pub
        assert int(st[po + P_TOTAL_VP]) == exp_vp
