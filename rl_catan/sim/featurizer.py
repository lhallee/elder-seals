"""Complete Public-Info + Full-State Privileged Numba Featurizer for Isles of Casco.

Provides two STRICTLY SEPARATED batch encoders:
1. `featurize_public_batch` (`encode_public_batch_kernel`):
   100% ZERO hidden-information leakage. Encodes:
   - 19 Hex tokens (`hex_cat`, `hex_dense`) + static `HEX_DIST` / `HEX_ADJ_MATRIX`
   - 54 Vertex tokens (`vtx_cat`, `vtx_dense`) + static `VERTEX_ALL_PAIRS_DIST` / `VERTEX_ADJ_MATRIX`
   - 72 Edge tokens (`edge_cat`, `edge_dense`)
   - 4 Ego-rotated Player tokens (`player_cat`, `player_dense`) including stateless
     strictly-public card-counting belief estimates reconstructed purely from
     `publicHistory`, `bank`, and `resourceCount`
   - 32 Ordered Public History tokens (`hist_cat`, `hist_dense`, `hist_mask`)
   - Global state (`global_cat`, `global_dense`) including ego's own exact hand/devs
   - Rich Legal Action pointer tensors (`act_cat`, `act_dense`, `legal_mask`)
2. `featurize_full_batch` (`encode_full_batch_kernel`):
   STRICTLY SEPARATE privileged full-state extension for Asymmetric Self-Play Critic
   `V(s_full)` during GH200 training: exact opponent hands, exact opponent hidden
   VP/Dev cards, and exact remaining Dev deck order.

Mirrored 1:1 bit-exact in TypeScript (`src/catan/ai/featurizer.ts`).
"""

from __future__ import annotations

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
    ACT_STEAL_RESOURCE,
    ACT_TAKE_YEAR_OF_PLENTY_RESOURCE,
    ACTION_TYPE_PAD,
    BANK_SUPPLY_PER_RESOURCE,
    BLDG_CITY,
    BLDG_OUTPOST,
    COST_CITY,
    COST_DEV,
    COST_OUTPOST,
    COST_ROAD,
    DEV_BOUNTIFUL_CATCH,
    DEV_COAST_GUARD,
    DEV_DECK_SIZE,
    DEV_HARBOR_MONOPOLY,
    DEV_MARITIME_CHARTER,
    DEV_PAD,
    DEV_ROAD_WORKS,
    EDGE_ADJ_E,
    EDGE_ADJ_E_DEG,
    EDGE_HARBOR_IDX,
    EDGE_IS_COASTAL,
    EDGE_PAD,
    EDGE_VERTICES,
    HARBOR_NONE,
    HEX_ADJ_MATRIX,
    HEX_DIST,
    HEX_PAD,
    HEX_VERTICES,
    MAX_PLAYERS,
    NUM_ACTION_TYPES,
    NUM_DEV_TYPES,
    NUM_EDGES,
    NUM_HEXES,
    NUM_PROMPT_KINDS,
    NUM_RESOURCES,
    NUM_TERRAINS,
    NUM_VERTICES,
    NUMBER_PIPS,
    OUTCOME_ONGOING,
    OUTCOME_TRUNCATED,
    PHASE_FINISHED,
    PHASE_PRE_ROLL,
    PHASE_SETUP_1,
    PHASE_SETUP_2,
    PLAYER_REL_PAD,
    PROMPT_DISCARD_SEVEN,
    PROMPT_MOVE_ROBBER,
    PROMPT_ROAD_BUILDING,
    PROMPT_SETUP_ROAD,
    PROMPT_STEAL_RESOURCE,
    PROMPT_TRADE_CONFIRM,
    PROMPT_TRADE_RESPONSE,
    PROMPT_YEAR_OF_PLENTY,
    RES_PAD,
    TERRAIN_BARREN,
    VERTEX_ADJ_H,
    VERTEX_ADJ_H_DEG,
    VERTEX_ADJ_MATRIX,
    VERTEX_ADJ_V,
    VERTEX_ADJ_V_DEG,
    VERTEX_ALL_PAIRS_DIST,
    VERTEX_HARBOR_IDX,
    VERTEX_INC_E,
    VERTEX_INC_E_DEG,
    VERTEX_PAD,
)
from .engine import (
    EnvBuffers,
    HIST_BUILD,
    HIST_BUY_DEV_CARD,
    HIST_CAP,
    HIST_DISCARD,
    HIST_DOMESTIC_TRADE,
    HIST_HARBOR_MONOPOLY,
    HIST_MARITIME_TRADE,
    HIST_NONE,
    HIST_PLAY_DEV_CARD,
    HIST_PRODUCTION,
    HIST_ROBBER_MOVE,
    HIST_ROBBER_STEAL,
    HIST_ROLL,
    HIST_VICTORY,
    HIST_WIDTH,
    HIST_YEAR_OF_PLENTY,
    NUM_HIST_KINDS,
    O_BANK,
    O_DEV_DECK,
    O_EDGE_ON_LR,
    O_EDGE_OWNER,
    O_HARBOR_TYPE,
    O_HEX_TERRAIN,
    O_HEX_TOKEN,
    O_HIST,
    O_PLAYERS,
    O_PROMPTS,
    O_TRADE_GIVE,
    O_TRADE_OFFER_GIVE,
    O_TRADE_OFFER_WANT,
    O_TRADE_STATUS,
    O_TRADE_WANT,
    O_VERTEX_BLDG,
    O_VERTEX_OWNER,
    P_CITIES_BUILT,
    P_HARBOR_MASK,
    P_LONGEST_ROAD,
    P_OUTPOSTS_BUILT,
    P_PLAYED_DEV,
    P_PLAYED_KNIGHTS,
    P_PUBLIC_VP,
    P_RES,
    P_RES_TOTAL,
    P_ROADS_BUILT,
    P_TOTAL_VP,
    P_UNPLAYED_NEW,
    P_UNPLAYED_OLD,
    P_UNPLAYED_TOTAL,
    PLAYER_STRIDE,
    S_ACTIVE_PLAYER,
    S_BOARD_LAYOUT,
    S_DEV_DECK_LEN,
    S_DEV_PLAYED_THIS_TURN,
    S_DOMESTIC_OFFERS_THIS_TURN,
    S_EPISODE_STEPS,
    S_HIST_HEAD,
    S_HIST_LEN,
    S_LARGEST_ARMY_OWNER,
    S_LARGEST_ARMY_SIZE,
    S_LAST_DIE1,
    S_LAST_DIE2,
    S_LONGEST_ROAD_LEN,
    S_LONGEST_ROAD_OWNER,
    S_NUM_PLAYERS,
    S_OUTCOME,
    S_PHASE,
    S_PROMPT_LEN,
    S_ROBBER_HEX,
    S_TRADE_ACTIVE,
    S_TRADE_PROPOSER,
    S_TURN_NUMBER,
    S_WINNER,
    TRADE_STATUS_ACCEPTED,
    TRADE_STATUS_COUNTERED,
    TRADE_STATUS_DECLINED,
    _can_afford_cost,
    apply_action_row,
    can_build_outpost_at,
    can_build_road_at,
    gen_legal_actions_row,
    get_current_actor,
    get_maritime_rate,
    init_env_row,
)

# ---------------------------------------------------------------------------
# Locked Public & Full-State Tensor Schema Dimensions & Vocabularies
# (Shared 1:1 with `src/catan/ai/featurizer.ts`)
# ---------------------------------------------------------------------------

HEX_CAT_DIM: int = 4
HEX_CAT_VOCABS: tuple[int, ...] = (NUM_HEXES, NUM_TERRAINS, 13, 2)
HEX_DENSE_DIM: int = 14

VTX_CAT_DIM: int = 5
VTX_CAT_VOCABS: tuple[int, ...] = (NUM_VERTICES, MAX_PLAYERS + 1, 3, HARBOR_NONE + 1, 2)
VTX_DENSE_DIM: int = 16

EDGE_CAT_DIM: int = 4
EDGE_CAT_VOCABS: tuple[int, ...] = (NUM_EDGES, MAX_PLAYERS + 1, 2, 2)
EDGE_DENSE_DIM: int = 8

PLAYER_CAT_DIM: int = 4
PLAYER_CAT_VOCABS: tuple[int, ...] = (MAX_PLAYERS + 1, 2, 2, 2)
PLAYER_DENSE_DIM: int = 34

HIST_MAX_LEN: int = 32
HIST_CAT_DIM: int = 4
HIST_CAT_VOCABS: tuple[int, ...] = (NUM_HIST_KINDS, MAX_PLAYERS + 1, 6, EDGE_PAD + 1)
HIST_DENSE_DIM: int = 8

GLOBAL_CAT_DIM: int = 5
GLOBAL_CAT_VOCABS: tuple[int, ...] = (2, 2, 5, NUM_PROMPT_KINDS, MAX_PLAYERS + 1)
GLOBAL_DENSE_DIM: int = 52

ACT_CAT_DIM: int = 7
ACT_CAT_VOCABS: tuple[int, ...] = (
    NUM_ACTION_TYPES + 1,  # 25 (0..23 + pad 24)
    HEX_PAD + 1,           # 20 (0..18 + pad 19)
    VERTEX_PAD + 1,        # 55 (0..53 + pad 54)
    EDGE_PAD + 1,          # 73 (0..71 + pad 72)
    RES_PAD + 1,           # 6  (0..4  + pad 5)
    RES_PAD + 1,           # 6  (0..4  + pad 5)
    PLAYER_REL_PAD + 1,    # 5  (0..3  + pad 4)
)
ACT_DENSE_DIM: int = 20

# Privileged Full-State Critic dimensions (STRICTLY SEPARATE from Public Actor!)
HIDDEN_PLAYER_SCALAR_DIM: int = 4
HIDDEN_DEV_DECK_MAX_LEN: int = DEV_DECK_SIZE  # 25
HIDDEN_DEV_DECK_CAT_DIM: int = 2
HIDDEN_DEV_DECK_CAT_VOCABS: tuple[int, ...] = (DEV_PAD + 1, DEV_DECK_SIZE)
HIDDEN_GLOBAL_DIM: int = 10

PUBLIC_OBS_KEYS: tuple[str, ...] = (
    "hex_cat",
    "hex_dense",
    "vtx_cat",
    "vtx_dense",
    "edge_cat",
    "edge_dense",
    "player_cat",
    "player_dense",
    "hist_cat",
    "hist_dense",
    "hist_mask",
    "global_cat",
    "global_dense",
    "act_cat",
    "act_dense",
    "legal_mask",
)

FULL_OBS_KEYS: tuple[str, ...] = (
    "hidden_opp_res",
    "hidden_opp_dev_old",
    "hidden_opp_dev_new",
    "hidden_player_scalars",
    "hidden_dev_deck_cat",
    "hidden_dev_deck_mask",
    "hidden_global",
)


# ---------------------------------------------------------------------------
# Stateless Strictly-Public Card-Counting Belief Reconstruction
# (100.0% ZERO hidden-info leakage; bit-exact with src/catan/ai/featurizer.ts)
# ---------------------------------------------------------------------------


@njit(cache=True)
def reconstruct_public_beliefs_row(
    st: np.ndarray,
    out_belief: np.ndarray,      # float32[4, 5]
    out_steal_unc: np.ndarray,   # float32[4]
) -> None:
    """Reconstruct strictly-public card-counting beliefs for all players using ONLY:
    - `publicHistory` ring buffer (last <= 64 strictly-public events),
    - public `bank[0..4]` counts (hard upper bound `19 - bank[r]`),
    - public `players[p].resourceCount`, and
    - public `hexes` terrain layout (for setup Round 2 starting resources).

    NEVER reads any player's private hand (`P_RES`) or hidden dev cards.
    """
    n_players = int(st[S_NUM_PLAYERS])
    hlen = int(st[S_HIST_LEN])
    head = int(st[S_HIST_HEAD])
    oldest = (head - hlen) % HIST_CAP if hlen > 0 else 0

    # Fix #12: Exact wrap-around-safe check for whether the ENTIRE game history from Turn 0
    # is present in the 64-entry ring buffer:
    # - During setup (`turnNumber == 0`): total entries <= 4 * N <= 16 < 64 (never wrapped).
    # - Past setup (`turnNumber >= 1`): exact iff all `4 * N` Turn-0 free setup builds are still present!
    cur_turn = int(st[S_TURN_NUMBER])
    if cur_turn == 0:
        full_from_start = True
    else:
        turn0_free_builds = 0
        for k in range(hlen):
            slot = (oldest + k) % HIST_CAP
            base = O_HIST + slot * HIST_WIDTH
            if int(st[base + 0]) == HIST_BUILD and int(st[base + 1]) == 0 and int(st[base + 5]) == 1:
                turn0_free_builds += 1
        full_from_start = turn0_free_builds == 4 * n_players

    init_val = np.float32(0.0) if full_from_start else np.float32(0.5)
    for p in range(MAX_PLAYERS):
        out_steal_unc[p] = np.float32(0.0)
        for r in range(NUM_RESOURCES):
            out_belief[p, r] = init_val if p < n_players else np.float32(0.0)

    setup_outposts_seen = np.zeros(MAX_PLAYERS, dtype=np.int16)

    for k in range(hlen):
        slot = (oldest + k) % HIST_CAP
        base = O_HIST + slot * HIST_WIDTH
        kind = int(st[base + 0])
        turn = int(st[base + 1])
        actor = int(st[base + 2])

        if kind == HIST_PRODUCTION:
            for p in range(n_players):
                for r in range(NUM_RESOURCES):
                    g = int(st[base + 4 + p * NUM_RESOURCES + r])
                    if g > 0:
                        out_belief[p, r] = np.float32(float(out_belief[p, r]) + float(g))

        elif kind == HIST_DISCARD:
            r = int(st[base + 3])
            v = float(out_belief[actor, r]) - 1.0
            out_belief[actor, r] = np.float32(v if v > 0.0 else 0.0)

        elif kind == HIST_ROBBER_STEAL:
            victim = int(st[base + 3])
            s = 0.0
            for r in range(NUM_RESOURCES):
                bv = float(out_belief[victim, r])
                if bv > 0.0:
                    s += bv
            for r in range(NUM_RESOURCES):
                q = (float(out_belief[victim, r]) / s) if s > 1e-6 else 0.2
                nv = float(out_belief[victim, r]) - q
                out_belief[victim, r] = np.float32(nv if nv > 0.0 else 0.0)
                out_belief[actor, r] = np.float32(float(out_belief[actor, r]) + q)
            out_steal_unc[actor] = np.float32(float(out_steal_unc[actor]) + 1.0)
            out_steal_unc[victim] = np.float32(float(out_steal_unc[victim]) + 1.0)

        elif kind == HIST_MARITIME_TRADE:
            gr = int(st[base + 3])
            ga = int(st[base + 4])
            wr = int(st[base + 5])
            vg = float(out_belief[actor, gr]) - float(ga)
            out_belief[actor, gr] = np.float32(vg if vg > 0.0 else 0.0)
            out_belief[actor, wr] = np.float32(float(out_belief[actor, wr]) + 1.0)

        elif kind == HIST_DOMESTIC_TRADE:
            partner = int(st[base + 3])
            for r in range(NUM_RESOURCES):
                gv = int(st[base + 4 + r])
                wv = int(st[base + 9 + r])
                if gv != 0 or wv != 0:
                    va = float(out_belief[actor, r]) - float(gv) + float(wv)
                    vp = float(out_belief[partner, r]) + float(gv) - float(wv)
                    out_belief[actor, r] = np.float32(va if va > 0.0 else 0.0)
                    out_belief[partner, r] = np.float32(vp if vp > 0.0 else 0.0)

        elif kind == HIST_BUILD:
            struct_kind = int(st[base + 3])
            target_idx = int(st[base + 4])
            is_free = int(st[base + 5])
            if is_free == 1:
                if full_from_start and struct_kind == 1 and turn == 0:
                    prev_cnt = int(setup_outposts_seen[actor])
                    setup_outposts_seen[actor] = np.int16(prev_cnt + 1)
                    if prev_cnt == 1:
                        # Round 2 setup outpost grants 1 per adjacent non-barren hex!
                        hdeg = int(VERTEX_ADJ_H_DEG[target_idx])
                        for i in range(hdeg):
                            h = int(VERTEX_ADJ_H[target_idx, i])
                            terr = int(st[O_HEX_TERRAIN + h])
                            if terr != TERRAIN_BARREN:
                                out_belief[actor, terr] = np.float32(
                                    float(out_belief[actor, terr]) + 1.0
                                )
            else:
                if struct_kind == 0:
                    cost = COST_ROAD
                elif struct_kind == 1:
                    cost = COST_OUTPOST
                else:
                    cost = COST_CITY
                for r in range(NUM_RESOURCES):
                    c = int(cost[r])
                    if c > 0:
                        v = float(out_belief[actor, r]) - float(c)
                        out_belief[actor, r] = np.float32(v if v > 0.0 else 0.0)

        elif kind == HIST_BUY_DEV_CARD:
            for r in range(NUM_RESOURCES):
                c = int(COST_DEV[r])
                if c > 0:
                    v = float(out_belief[actor, r]) - float(c)
                    out_belief[actor, r] = np.float32(v if v > 0.0 else 0.0)

        elif kind == HIST_YEAR_OF_PLENTY:
            r = int(st[base + 3])
            out_belief[actor, r] = np.float32(float(out_belief[actor, r]) + 1.0)

        elif kind == HIST_HARBOR_MONOPOLY:
            r = int(st[base + 3])
            tot_stolen = int(st[base + 4])
            out_belief[actor, r] = np.float32(float(out_belief[actor, r]) + float(tot_stolen))
            for opp in range(n_players):
                if opp != actor:
                    out_belief[opp, r] = np.float32(0.0)

    # Project onto public Bank upper-bounds (`19 - bank[r]`) and exact public `resourceCount`
    in_circ = np.empty(NUM_RESOURCES, dtype=np.float32)
    in_circ_sum = 0.0
    for r in range(NUM_RESOURCES):
        rem = float(BANK_SUPPLY_PER_RESOURCE - int(st[O_BANK + r]))
        if rem < 0.0:
            rem = 0.0
        in_circ[r] = np.float32(rem)
        in_circ_sum += rem

    for p in range(n_players):
        pub_total = float(st[O_PLAYERS + p * PLAYER_STRIDE + P_RES_TOTAL])
        if pub_total <= 0.0:
            out_steal_unc[p] = np.float32(0.0)
            for r in range(NUM_RESOURCES):
                out_belief[p, r] = np.float32(0.0)
            continue
        s = 0.0
        for r in range(NUM_RESOURCES):
            v = float(out_belief[p, r])
            if v < 0.0:
                v = 0.0
            cap = float(in_circ[r])
            if v > cap:
                v = cap
            out_belief[p, r] = np.float32(v)
            s += v
        if s <= 1e-6:
            if in_circ_sum > 1e-6:
                scale = pub_total / in_circ_sum
                for r in range(NUM_RESOURCES):
                    out_belief[p, r] = np.float32(float(in_circ[r]) * scale)
            else:
                uni = np.float32(pub_total / 5.0)
                for r in range(NUM_RESOURCES):
                    out_belief[p, r] = uni
        else:
            scale = pub_total / s
            for r in range(NUM_RESOURCES):
                out_belief[p, r] = np.float32(float(out_belief[p, r]) * scale)


# ---------------------------------------------------------------------------
# Single-Row Strictly-Public Observation & Action Encoder
# ---------------------------------------------------------------------------


@njit(cache=True)
def featurize_public_row(
    st: np.ndarray,
    legal_actions: np.ndarray,
    legal_count: int,
    hex_cat: np.ndarray,
    hex_dense: np.ndarray,
    vtx_cat: np.ndarray,
    vtx_dense: np.ndarray,
    edge_cat: np.ndarray,
    edge_dense: np.ndarray,
    player_cat: np.ndarray,
    player_dense: np.ndarray,
    hist_cat: np.ndarray,
    hist_dense: np.ndarray,
    hist_mask: np.ndarray,
    global_cat: np.ndarray,
    global_dense: np.ndarray,
    act_cat: np.ndarray,
    act_dense: np.ndarray,
    legal_mask: np.ndarray,
) -> None:
    """Encode all strictly-public actor tensors for one environment row."""
    n_players = int(st[S_NUM_PLAYERS])
    active_p = int(st[S_ACTIVE_PLAYER])
    ego = get_current_actor(st)
    if ego < 0:
        ego = active_p
    phase = int(st[S_PHASE])
    turn = int(st[S_TURN_NUMBER])
    rob_hex = int(st[S_ROBBER_HEX])
    last_sum = int(st[S_LAST_DIE1]) + int(st[S_LAST_DIE2])
    plen = int(st[S_PROMPT_LEN])
    pkind = int(st[O_PROMPTS + 0]) if plen > 0 else 0
    pa0 = int(st[O_PROMPTS + 2]) if plen > 0 else 0
    pa1 = int(st[O_PROMPTS + 3]) if plen > 0 else 0
    in_setup = phase == PHASE_SETUP_1 or phase == PHASE_SETUP_2

    # Precompute vertex distance-rule flags and vertex static pips for reuse across tokens
    v_open_dist = np.zeros(NUM_VERTICES, dtype=np.int8)
    v_total_pips = np.zeros(NUM_VERTICES, dtype=np.float32)
    for v in range(NUM_VERTICES):
        if int(st[O_VERTEX_OWNER + v]) < 0:
            ok = True
            vdeg = int(VERTEX_ADJ_V_DEG[v])
            for i in range(vdeg):
                if int(st[O_VERTEX_OWNER + int(VERTEX_ADJ_V[v, i])]) >= 0:
                    ok = False
                    break
            if ok:
                v_open_dist[v] = np.int8(1)
        tp = 0
        hdeg = int(VERTEX_ADJ_H_DEG[v])
        for i in range(hdeg):
            h = int(VERTEX_ADJ_H[v, i])
            if int(st[O_HEX_TERRAIN + h]) != TERRAIN_BARREN:
                tp += int(NUMBER_PIPS[int(st[O_HEX_TOKEN + h])])
        v_total_pips[v] = np.float32(tp)

    # -----------------------------------------------------------------------
    # 1. 19 Hex Tokens
    # -----------------------------------------------------------------------
    hex_opp_power_w = np.zeros(NUM_HEXES, dtype=np.float32)
    hex_ego_power_w = np.zeros(NUM_HEXES, dtype=np.float32)

    for h in range(NUM_HEXES):
        terr = int(st[O_HEX_TERRAIN + h])
        tok = int(st[O_HEX_TOKEN + h])
        is_rob = 1 if h == rob_hex else 0
        pips = int(NUMBER_PIPS[tok]) if terr != TERRAIN_BARREN else 0
        pips_norm = np.float32(pips / 5.0)

        hex_cat[h, 0] = np.int16(h)
        hex_cat[h, 1] = np.int16(terr)
        hex_cat[h, 2] = np.int16(tok)
        hex_cat[h, 3] = np.int16(is_rob)

        for j in range(HEX_DENSE_DIM):
            hex_dense[h, j] = np.float32(0.0)
        hex_dense[h, 0] = pips_norm
        hex_dense[h, 1] = np.float32(1.0 if (tok == 6 or tok == 8) else 0.0)
        hex_dense[h, 2] = np.float32(is_rob)
        hex_dense[h, 3] = np.float32(0.0) if is_rob == 1 else pips_norm

        open_c = 0
        rel_pow = np.zeros(MAX_PLAYERS, dtype=np.float32)
        for c in range(6):
            v = int(HEX_VERTICES[h, c])
            if int(v_open_dist[v]) == 1:
                open_c += 1
            vo = int(st[O_VERTEX_OWNER + v])
            if vo >= 0:
                rel = (vo - ego) % n_players
                w = 2.0 if int(st[O_VERTEX_BLDG + v]) == BLDG_CITY else 1.0
                rel_pow[rel] = np.float32(float(rel_pow[rel]) + w)

        opp_sum = 0.0
        for rel in range(MAX_PLAYERS):
            pw = float(rel_pow[rel])
            hex_dense[h, 4 + rel] = np.float32(pw / 6.0)
            hex_dense[h, 8 + rel] = np.float32((pw * float(pips_norm)) / 6.0)
            if rel == 0:
                hex_ego_power_w[h] = np.float32((pw * float(pips)) / 30.0)
            else:
                opp_sum += pw
        hex_opp_power_w[h] = np.float32((opp_sum * float(pips)) / 30.0)
        hex_dense[h, 12] = np.float32(open_c / 6.0)
        hex_dense[h, 13] = np.float32(1.0 if (last_sum > 0 and tok == last_sum) else 0.0)

    # -----------------------------------------------------------------------
    # 2. 54 Vertex Tokens
    # -----------------------------------------------------------------------
    player_prod_pips = np.zeros((MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32)

    for v in range(NUM_VERTICES):
        vo = int(st[O_VERTEX_OWNER + v])
        vb = int(st[O_VERTEX_BLDG + v])
        owner_rel = ((vo - ego) % n_players) if vo >= 0 else PLAYER_REL_PAD
        h_idx = int(VERTEX_HARBOR_IDX[v])
        htype = int(st[O_HARBOR_TYPE + h_idx]) if h_idx >= 0 else HARBOR_NONE

        has_ego_r = False
        has_opp_r = False
        edeg = int(VERTEX_INC_E_DEG[v])
        for i in range(edeg):
            eo = int(st[O_EDGE_OWNER + int(VERTEX_INC_E[v, i])])
            if eo == ego:
                has_ego_r = True
            elif eo >= 0:
                has_opp_r = True

        topo_buildable = 0
        if int(v_open_dist[v]) == 1:
            if in_setup or has_ego_r:
                topo_buildable = 1

        vtx_cat[v, 0] = np.int16(v)
        vtx_cat[v, 1] = np.int16(owner_rel)
        vtx_cat[v, 2] = np.int16(vb)
        vtx_cat[v, 3] = np.int16(htype)
        vtx_cat[v, 4] = np.int16(topo_buildable)

        for j in range(VTX_DENSE_DIM):
            vtx_dense[v, j] = np.float32(0.0)

        hdeg = int(VERTEX_ADJ_H_DEG[v])
        res_mask = 0
        unblocked_pips = 0
        rob_adj = 0
        bldg_mult = 2.0 if vb == BLDG_CITY else (1.0 if vb == BLDG_OUTPOST else 0.0)

        for i in range(hdeg):
            h = int(VERTEX_ADJ_H[v, i])
            if h == rob_hex:
                rob_adj = 1
            terr = int(st[O_HEX_TERRAIN + h])
            if terr != TERRAIN_BARREN:
                pips = int(NUMBER_PIPS[int(st[O_HEX_TOKEN + h])])
                vtx_dense[v, terr] = np.float32(float(vtx_dense[v, terr]) + pips / 15.0)
                res_mask |= 1 << terr
                if h != rob_hex:
                    unblocked_pips += pips
                    if vo >= 0:
                        player_prod_pips[vo, terr] = np.float32(
                            float(player_prod_pips[vo, terr]) + bldg_mult * float(pips)
                        )

        div_cnt = 0
        for r in range(NUM_RESOURCES):
            if (res_mask & (1 << r)) != 0:
                div_cnt += 1

        vtx_dense[v, 5] = np.float32(float(v_total_pips[v]) / 15.0)
        vtx_dense[v, 6] = np.float32(unblocked_pips / 15.0)
        vtx_dense[v, 7] = np.float32(div_cnt / 3.0)
        vtx_dense[v, 8] = np.float32(hdeg / 3.0)
        vtx_dense[v, 9] = np.float32(v_open_dist[v])
        vtx_dense[v, 10] = np.float32(1.0 if has_ego_r else 0.0)
        vtx_dense[v, 11] = np.float32(1.0 if has_opp_r else 0.0)
        vtx_dense[v, 12] = np.float32(1.0 if (vo == ego and vb == BLDG_OUTPOST) else 0.0)
        vtx_dense[v, 13] = np.float32(1.0 if h_idx >= 0 else 0.0)
        vtx_dense[v, 14] = np.float32(rob_adj)
        vtx_dense[v, 15] = np.float32(1.0 if (pkind == PROMPT_SETUP_ROAD and pa0 == v) else 0.0)

    # -----------------------------------------------------------------------
    # 3. 72 Edge Tokens
    # -----------------------------------------------------------------------
    for e in range(NUM_EDGES):
        eo = int(st[O_EDGE_OWNER + e])
        owner_rel = ((eo - ego) % n_players) if eo >= 0 else PLAYER_REL_PAD
        u = int(EDGE_VERTICES[e, 0])
        w = int(EDGE_VERTICES[e, 1])

        is_buildable = 0
        if eo < 0:
            if pkind == PROMPT_SETUP_ROAD:
                if u == pa0 or w == pa0:
                    is_buildable = 1
            elif can_build_road_at(st, ego, e):
                is_buildable = 1

        edge_cat[e, 0] = np.int16(e)
        edge_cat[e, 1] = np.int16(owner_rel)
        edge_cat[e, 2] = np.int16(is_buildable)
        edge_cat[e, 3] = st[O_EDGE_ON_LR + e]

        ou = int(st[O_VERTEX_OWNER + u])
        ow = int(st[O_VERTEX_OWNER + w])
        t_ego_b = 1.0 if (ou == ego or ow == ego) else 0.0
        t_opp_b = 1.0 if ((ou >= 0 and ou != ego) or (ow >= 0 and ow != ego)) else 0.0
        open_u = int(v_open_dist[u]) == 1
        open_w = int(v_open_dist[w]) == 1
        best_open_p = 0.0
        if open_u and float(v_total_pips[u]) > best_open_p:
            best_open_p = float(v_total_pips[u])
        if open_w and float(v_total_pips[w]) > best_open_p:
            best_open_p = float(v_total_pips[w])

        t_ego_r = 0.0
        t_opp_r = 0.0
        adeg = int(EDGE_ADJ_E_DEG[e])
        for i in range(adeg):
            neo = int(st[O_EDGE_OWNER + int(EDGE_ADJ_E[e, i])])
            if neo == ego:
                t_ego_r = 1.0
            elif neo >= 0:
                t_opp_r = 1.0

        edge_dense[e, 0] = np.float32(EDGE_IS_COASTAL[e])
        edge_dense[e, 1] = np.float32(1.0 if int(EDGE_HARBOR_IDX[e]) >= 0 else 0.0)
        edge_dense[e, 2] = np.float32(t_ego_b)
        edge_dense[e, 3] = np.float32(t_opp_b)
        edge_dense[e, 4] = np.float32(1.0 if (open_u or open_w) else 0.0)
        edge_dense[e, 5] = np.float32(best_open_p / 15.0)
        edge_dense[e, 6] = np.float32(t_ego_r)
        edge_dense[e, 7] = np.float32(t_opp_r)

    # -----------------------------------------------------------------------
    # 4. 4 Ego-Rotated Player Tokens (STRICTLY PUBLIC + Public Card-Counting Belief)
    # -----------------------------------------------------------------------
    pub_belief = np.zeros((MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32)
    pub_steal_unc = np.zeros(MAX_PLAYERS, dtype=np.float32)
    reconstruct_public_beliefs_row(st, pub_belief, pub_steal_unc)

    trade_active = int(st[S_TRADE_ACTIVE]) == 1
    trade_proposer = int(st[S_TRADE_PROPOSER])
    lr_owner = int(st[S_LONGEST_ROAD_OWNER])
    la_owner = int(st[S_LARGEST_ARMY_OWNER])

    for rel in range(MAX_PLAYERS):
        for j in range(PLAYER_DENSE_DIM):
            player_dense[rel, j] = np.float32(0.0)
        if rel >= n_players:
            player_cat[rel, 0] = np.int16(PLAYER_REL_PAD)
            player_cat[rel, 1] = np.int16(0)
            player_cat[rel, 2] = np.int16(0)
            player_cat[rel, 3] = np.int16(0)
            continue

        p = (ego + rel) % n_players
        po = O_PLAYERS + p * PLAYER_STRIDE

        player_cat[rel, 0] = np.int16(rel)
        player_cat[rel, 1] = np.int16(1 if p == active_p else 0)
        player_cat[rel, 2] = np.int16(1 if p == lr_owner else 0)
        player_cat[rel, 3] = np.int16(1 if p == la_owner else 0)

        res_tot = int(st[po + P_RES_TOTAL])
        player_dense[rel, 0] = np.float32(1.0)
        player_dense[rel, 1] = np.float32(1.0 if rel == 0 else 0.0)
        player_dense[rel, 2] = np.float32(int(st[po + P_PUBLIC_VP]) / 10.0)
        player_dense[rel, 3] = np.float32(min(res_tot, 20) / 10.0)
        player_dense[rel, 4] = np.float32(1.0 if res_tot > 7 else 0.0)
        player_dense[rel, 5] = np.float32(int(st[po + P_UNPLAYED_TOTAL]) / 10.0)
        player_dense[rel, 6] = np.float32(int(st[po + P_PLAYED_KNIGHTS]) / 6.0)
        player_dense[rel, 7] = np.float32(int(st[po + P_PLAYED_DEV + DEV_ROAD_WORKS]) / 2.0)
        player_dense[rel, 8] = np.float32(int(st[po + P_PLAYED_DEV + DEV_BOUNTIFUL_CATCH]) / 2.0)
        player_dense[rel, 9] = np.float32(int(st[po + P_PLAYED_DEV + DEV_HARBOR_MONOPOLY]) / 2.0)
        player_dense[rel, 10] = np.float32(int(st[po + P_ROADS_BUILT]) / 15.0)
        player_dense[rel, 11] = np.float32(int(st[po + P_OUTPOSTS_BUILT]) / 5.0)
        player_dense[rel, 12] = np.float32(int(st[po + P_CITIES_BUILT]) / 4.0)
        player_dense[rel, 13] = np.float32(int(st[po + P_LONGEST_ROAD]) / 15.0)

        hmask = int(st[po + P_HARBOR_MASK])
        for hb in range(6):
            player_dense[rel, 14 + hb] = np.float32(1.0 if (hmask & (1 << hb)) != 0 else 0.0)

        for r in range(NUM_RESOURCES):
            player_dense[rel, 20 + r] = np.float32(float(player_prod_pips[p, r]) / 15.0)
            player_dense[rel, 25 + r] = np.float32(float(pub_belief[p, r]) / 10.0)

        unc_norm = float(pub_steal_unc[p]) / 5.0
        if unc_norm > 1.0:
            unc_norm = 1.0
        player_dense[rel, 30] = np.float32(unc_norm)

        if trade_active:
            player_dense[rel, 31] = np.float32(1.0 if p == trade_proposer else 0.0)
            ts = int(st[O_TRADE_STATUS + p])
            player_dense[rel, 32] = np.float32(
                1.0 if (ts == TRADE_STATUS_ACCEPTED or ts == TRADE_STATUS_COUNTERED) else 0.0
            )
            player_dense[rel, 33] = np.float32(1.0 if ts == TRADE_STATUS_DECLINED else 0.0)

    # -----------------------------------------------------------------------
    # 5. 32 Ordered Public History Tokens (Most Recent <= 32 Entries, Oldest -> Newest)
    # -----------------------------------------------------------------------
    hlen = int(st[S_HIST_LEN])
    head = int(st[S_HIST_HEAD])
    show_len = hlen if hlen <= HIST_MAX_LEN else HIST_MAX_LEN
    start_slot = (head - show_len) % HIST_CAP if show_len > 0 else 0

    for i in range(HIST_MAX_LEN):
        for j in range(HIST_DENSE_DIM):
            hist_dense[i, j] = np.float32(0.0)
        if i >= show_len:
            hist_mask[i] = False
            hist_cat[i, 0] = np.int16(HIST_NONE)
            hist_cat[i, 1] = np.int16(PLAYER_REL_PAD)
            hist_cat[i, 2] = np.int16(5)
            hist_cat[i, 3] = np.int16(EDGE_PAD)
            continue

        hist_mask[i] = True
        slot = (start_slot + i) % HIST_CAP
        base = O_HIST + slot * HIST_WIDTH
        kind = int(st[base + 0])
        h_turn = int(st[base + 1])
        h_actor = int(st[base + 2])
        actor_rel = ((h_actor - ego) % n_players) if h_actor >= 0 else PLAYER_REL_PAD

        c2 = 5
        c3 = EDGE_PAD

        hist_dense[i, 0] = np.float32((i + 1) / float(show_len))
        td = turn - h_turn
        if td < 0:
            td = 0
        elif td > 20:
            td = 20
        hist_dense[i, 1] = np.float32(td / 20.0)

        if kind == HIST_ROLL:
            rsum = int(st[base + 5])
            c3 = rsum
            hist_dense[i, 2] = np.float32(rsum / 12.0)

        elif kind == HIST_PRODUCTION:
            rsum = int(st[base + 3])
            c3 = rsum
            hist_dense[i, 2] = np.float32(rsum / 12.0)
            for r in range(NUM_RESOURCES):
                tot_r = 0
                for p in range(n_players):
                    tot_r += int(st[base + 4 + p * NUM_RESOURCES + r])
                hist_dense[i, 3 + r] = np.float32(tot_r / 5.0)

        elif kind == HIST_DISCARD:
            r = int(st[base + 3])
            c2 = r
            hist_dense[i, 3 + r] = np.float32(-0.2)

        elif kind == HIST_ROBBER_MOVE:
            c3 = int(st[base + 3])

        elif kind == HIST_ROBBER_STEAL:
            vic = int(st[base + 3])
            c2 = (vic - ego) % n_players

        elif kind == HIST_MARITIME_TRADE:
            gr = int(st[base + 3])
            ga = int(st[base + 4])
            wr = int(st[base + 5])
            c2 = gr
            c3 = wr
            hist_dense[i, 3 + gr] = np.float32(-ga / 5.0)
            hist_dense[i, 3 + wr] = np.float32(0.2)

        elif kind == HIST_DOMESTIC_TRADE:
            part = int(st[base + 3])
            c2 = (part - ego) % n_players
            for r in range(NUM_RESOURCES):
                gv = int(st[base + 4 + r])
                wv = int(st[base + 9 + r])
                hist_dense[i, 3 + r] = np.float32((wv - gv) / 5.0)

        elif kind == HIST_BUILD:
            sk = int(st[base + 3])
            tidx = int(st[base + 4])
            is_free = int(st[base + 5])
            c2 = sk
            c3 = tidx
            if is_free == 0:
                cost = COST_ROAD if sk == 0 else (COST_OUTPOST if sk == 1 else COST_CITY)
                for r in range(NUM_RESOURCES):
                    hist_dense[i, 3 + r] = np.float32(-int(cost[r]) / 5.0)
            else:
                hist_dense[i, 3 + sk] = np.float32(0.2)

        elif kind == HIST_BUY_DEV_CARD:
            for r in range(NUM_RESOURCES):
                hist_dense[i, 3 + r] = np.float32(-int(COST_DEV[r]) / 5.0)

        elif kind == HIST_PLAY_DEV_CARD:
            c2 = int(st[base + 3])

        elif kind == HIST_YEAR_OF_PLENTY:
            r = int(st[base + 3])
            c2 = r
            hist_dense[i, 3 + r] = np.float32(0.2)

        elif kind == HIST_HARBOR_MONOPOLY:
            r = int(st[base + 3])
            tot_st = int(st[base + 4])
            c2 = r
            hist_dense[i, 3 + r] = np.float32(tot_st / 5.0)

        elif kind == HIST_VICTORY:
            hist_dense[i, 3] = np.float32(int(st[base + 3]) / 10.0)

        hist_cat[i, 0] = np.int16(kind)
        hist_cat[i, 1] = np.int16(actor_rel)
        hist_cat[i, 2] = np.int16(c2)
        hist_cat[i, 3] = np.int16(c3)

    # -----------------------------------------------------------------------
    # 6. Global State Tokens (Including Ego's Own Private Hand & Devs ONLY!)
    # -----------------------------------------------------------------------
    pc_id = 0 if n_players <= 3 else 1
    global_cat[0] = np.int16(pc_id)
    global_cat[1] = st[S_BOARD_LAYOUT]
    global_cat[2] = np.int16(phase)
    global_cat[3] = np.int16(pkind)
    global_cat[4] = np.int16((active_p - ego) % n_players)

    for j in range(GLOBAL_DENSE_DIM):
        global_dense[j] = np.float32(0.0)

    for r in range(NUM_RESOURCES):
        global_dense[r] = np.float32(int(st[O_BANK + r]) / float(BANK_SUPPLY_PER_RESOURCE))
    global_dense[5] = np.float32(int(st[S_DEV_DECK_LEN]) / float(DEV_DECK_SIZE))
    global_dense[6] = np.float32(min(turn, 100) / 50.0)
    global_dense[7] = np.float32(last_sum / 12.0)
    global_dense[8] = np.float32(1.0 if last_sum == 7 else 0.0)
    global_dense[9] = np.float32(st[S_DEV_PLAYED_THIS_TURN])
    global_dense[10] = np.float32(int(st[S_DOMESTIC_OFFERS_THIS_TURN]) / 4.0)
    global_dense[11] = np.float32(int(st[S_LONGEST_ROAD_LEN]) / 15.0)
    global_dense[12] = np.float32(int(st[S_LARGEST_ARMY_SIZE]) / 10.0)

    if pkind == PROMPT_DISCARD_SEVEN or pkind == PROMPT_ROAD_BUILDING or pkind == PROMPT_YEAR_OF_PLENTY:
        global_dense[13] = np.float32(min(pa0, 10) / 5.0)
    if pkind == PROMPT_MOVE_ROBBER or pkind == PROMPT_STEAL_RESOURCE:
        global_dense[14] = np.float32(1.0 if pa0 == PHASE_PRE_ROLL else 0.0)
    elif pkind == PROMPT_ROAD_BUILDING or pkind == PROMPT_YEAR_OF_PLENTY:
        global_dense[14] = np.float32(1.0 if pa1 == PHASE_PRE_ROLL else 0.0)

    if trade_active:
        global_dense[15] = np.float32(1.0)
        for r in range(NUM_RESOURCES):
            global_dense[16 + r] = np.float32(int(st[O_TRADE_GIVE + r]) / 4.0)
            global_dense[21 + r] = np.float32(int(st[O_TRADE_WANT + r]) / 4.0)

    # Ego's own exact resources & unplayed Dev cards (100% private to ego only!)
    po_ego = O_PLAYERS + ego * PLAYER_STRIDE
    for r in range(NUM_RESOURCES):
        global_dense[26 + r] = np.float32(int(st[po_ego + P_RES + r]) / 10.0)
    for d in range(NUM_DEV_TYPES):
        global_dense[31 + d] = np.float32(int(st[po_ego + P_UNPLAYED_OLD + d]) / 5.0)
        global_dense[36 + d] = np.float32(int(st[po_ego + P_UNPLAYED_NEW + d]) / 5.0)
    global_dense[41] = np.float32(int(st[po_ego + P_TOTAL_VP]) / 10.0)
    ego_vp_cards = int(st[po_ego + P_UNPLAYED_OLD + DEV_MARITIME_CHARTER]) + int(
        st[po_ego + P_UNPLAYED_NEW + DEV_MARITIME_CHARTER]
    )
    global_dense[42] = np.float32(ego_vp_cards / 5.0)
    global_dense[43] = np.float32(1.0 if _can_afford_cost(st, ego, COST_ROAD) else 0.0)
    global_dense[44] = np.float32(1.0 if _can_afford_cost(st, ego, COST_OUTPOST) else 0.0)
    global_dense[45] = np.float32(1.0 if _can_afford_cost(st, ego, COST_CITY) else 0.0)
    global_dense[46] = np.float32(1.0 if _can_afford_cost(st, ego, COST_DEV) else 0.0)
    for r in range(NUM_RESOURCES):
        global_dense[47 + r] = np.float32(get_maritime_rate(st, ego, r) / 4.0)

    # -----------------------------------------------------------------------
    # 7. Legal Action Pointer Tensors
    # -----------------------------------------------------------------------
    max_k = legal_mask.shape[0]
    k_lim = legal_count if legal_count < max_k else max_k

    for k in range(max_k):
        for j in range(ACT_DENSE_DIM):
            act_dense[k, j] = np.float32(0.0)
        if k >= k_lim:
            legal_mask[k] = False
            act_cat[k, 0] = np.int16(ACTION_TYPE_PAD)
            act_cat[k, 1] = np.int16(HEX_PAD)
            act_cat[k, 2] = np.int16(VERTEX_PAD)
            act_cat[k, 3] = np.int16(EDGE_PAD)
            act_cat[k, 4] = np.int16(RES_PAD)
            act_cat[k, 5] = np.int16(RES_PAD)
            act_cat[k, 6] = np.int16(PLAYER_REL_PAD)
            continue

        legal_mask[k] = True
        atype = int(legal_actions[k, 0])
        arg0 = int(legal_actions[k, 1])
        arg1 = int(legal_actions[k, 2])

        t_hex = HEX_PAD
        t_vtx = VERTEX_PAD
        t_edge = EDGE_PAD
        p_res = RES_PAD
        s_res = RES_PAD
        t_prel = PLAYER_REL_PAD

        if atype == ACT_PLACE_SETUP_OUTPOST or atype == ACT_BUILD_OUTPOST or atype == ACT_BUILD_CITY:
            t_vtx = arg0
            act_dense[k, 10] = np.float32(float(v_total_pips[arg0]) / 15.0)
            act_dense[k, 11] = np.float32(1.0 if int(VERTEX_HARBOR_IDX[arg0]) >= 0 else 0.0)
            act_dense[k, 14] = np.float32(1.0)
            if atype == ACT_BUILD_OUTPOST:
                for r in range(NUM_RESOURCES):
                    act_dense[k, r] = np.float32(int(COST_OUTPOST[r]) / 4.0)
                # Detect opponent road split (>= 2 incident edges owned by same opponent!)
                opp_edge_cnt = np.zeros(MAX_PLAYERS, dtype=np.int8)
                edeg = int(VERTEX_INC_E_DEG[arg0])
                for i in range(edeg):
                    eo = int(st[O_EDGE_OWNER + int(VERTEX_INC_E[arg0, i])])
                    if eo >= 0 and eo != ego:
                        opp_edge_cnt[eo] = np.int8(int(opp_edge_cnt[eo]) + 1)
                        if int(opp_edge_cnt[eo]) >= 2:
                            act_dense[k, 15] = np.float32(1.0)
            elif atype == ACT_BUILD_CITY:
                for r in range(NUM_RESOURCES):
                    act_dense[k, r] = np.float32(int(COST_CITY[r]) / 4.0)

        elif atype == ACT_PLACE_SETUP_ROAD or atype == ACT_BUILD_ROAD or atype == ACT_PLACE_ROAD_BUILDING_ROAD:
            t_edge = arg0
            if atype == ACT_BUILD_ROAD:
                for r in range(NUM_RESOURCES):
                    act_dense[k, r] = np.float32(int(COST_ROAD[r]) / 4.0)

        elif atype == ACT_MOVE_ROBBER:
            t_hex = arg0
            act_dense[k, 12] = hex_opp_power_w[arg0]
            act_dense[k, 13] = hex_ego_power_w[arg0]

        elif atype == ACT_STEAL_RESOURCE:
            t_prel = (arg0 - ego) % n_players
            act_dense[k, 19] = np.float32(int(st[O_PLAYERS + arg0 * PLAYER_STRIDE + P_RES_TOTAL]) / 15.0)

        elif atype == ACT_DISCARD_RESOURCE:
            p_res = arg0
            act_dense[k, arg0] = np.float32(0.25)

        elif atype == ACT_MARITIME_TRADE:
            p_res = arg0
            s_res = arg1
            rate = get_maritime_rate(st, ego, arg0)
            act_dense[k, arg0] = np.float32(rate / 4.0)
            act_dense[k, 5 + arg1] = np.float32(0.25)
            act_dense[k, 16] = np.float32(1.0)
            act_dense[k, 18] = np.float32(rate / 4.0)

        elif atype == ACT_PROPOSE_TRADE:
            if arg0 >= 0:
                t_prel = (arg0 - ego) % n_players
            best_g = 0
            best_w = 0
            for r in range(NUM_RESOURCES):
                gv = int(legal_actions[k, 3 + r])
                wv = int(legal_actions[k, 8 + r])
                act_dense[k, r] = np.float32(gv / 4.0)
                act_dense[k, 5 + r] = np.float32(wv / 4.0)
                if gv > best_g:
                    best_g = gv
                    p_res = r
                if wv > best_w:
                    best_w = wv
                    s_res = r
            act_dense[k, 16] = np.float32(1.0)

        elif atype == ACT_ACCEPT_TRADE:
            # From responder's perspective: responder gives `offer.want`, receives `offer.give`!
            t_prel = (trade_proposer - ego) % n_players
            for r in range(NUM_RESOURCES):
                act_dense[k, r] = np.float32(int(st[O_TRADE_WANT + r]) / 4.0)
                act_dense[k, 5 + r] = np.float32(int(st[O_TRADE_GIVE + r]) / 4.0)
            act_dense[k, 16] = np.float32(1.0)

        elif atype == ACT_DECLINE_TRADE or atype == ACT_CANCEL_TRADE or atype == ACT_END_TURN:
            act_dense[k, 17] = np.float32(1.0)

        elif atype == ACT_CONFIRM_TRADE:
            t_prel = (arg0 - ego) % n_players
            og = O_TRADE_OFFER_GIVE + arg0 * NUM_RESOURCES
            ow = O_TRADE_OFFER_WANT + arg0 * NUM_RESOURCES
            for r in range(NUM_RESOURCES):
                act_dense[k, r] = np.float32(int(st[og + r]) / 4.0)
                act_dense[k, 5 + r] = np.float32(int(st[ow + r]) / 4.0)
            act_dense[k, 16] = np.float32(1.0)
            act_dense[k, 19] = np.float32(int(st[O_PLAYERS + arg0 * PLAYER_STRIDE + P_RES_TOTAL]) / 15.0)

        elif atype == ACT_BUY_DEV_CARD:
            for r in range(NUM_RESOURCES):
                act_dense[k, r] = np.float32(int(COST_DEV[r]) / 4.0)

        elif atype == ACT_TAKE_YEAR_OF_PLENTY_RESOURCE:
            p_res = arg0
            act_dense[k, 5 + arg0] = np.float32(0.25)

        elif atype == ACT_PLAY_HARBOR_MONOPOLY:
            p_res = arg0
            # Expected gain strictly from PUBLIC card-counting beliefs of opponents!
            exp_gain = 0.0
            for opp in range(n_players):
                if opp != ego:
                    exp_gain += float(pub_belief[opp, arg0])
            act_dense[k, 5 + arg0] = np.float32(exp_gain / 4.0)

        act_cat[k, 0] = np.int16(atype)
        act_cat[k, 1] = np.int16(t_hex)
        act_cat[k, 2] = np.int16(t_vtx)
        act_cat[k, 3] = np.int16(t_edge)
        act_cat[k, 4] = np.int16(p_res)
        act_cat[k, 5] = np.int16(s_res)
        act_cat[k, 6] = np.int16(t_prel)


# ---------------------------------------------------------------------------
# Single-Row Full-State Privileged Critic Encoder (STRICTLY SEPARATE!)
# ---------------------------------------------------------------------------


@njit(cache=True)
def featurize_full_row(
    st: np.ndarray,
    hidden_opp_res: np.ndarray,
    hidden_opp_dev_old: np.ndarray,
    hidden_opp_dev_new: np.ndarray,
    hidden_player_scalars: np.ndarray,
    hidden_dev_deck_cat: np.ndarray,
    hidden_dev_deck_mask: np.ndarray,
    hidden_global: np.ndarray,
) -> None:
    """Encode complete privileged ground-truth state for Asymmetric Self-Play Critic V(s_full)."""
    n_players = int(st[S_NUM_PLAYERS])
    ego = get_current_actor(st)
    if ego < 0:
        ego = int(st[S_ACTIVE_PLAYER])

    ego_tot_vp = int(st[O_PLAYERS + ego * PLAYER_STRIDE + P_TOTAL_VP])
    max_opp_vp = 0

    for rel in range(MAX_PLAYERS):
        for r in range(NUM_RESOURCES):
            hidden_opp_res[rel, r] = np.float32(0.0)
        for d in range(NUM_DEV_TYPES):
            hidden_opp_dev_old[rel, d] = np.float32(0.0)
            hidden_opp_dev_new[rel, d] = np.float32(0.0)
        for j in range(HIDDEN_PLAYER_SCALAR_DIM):
            hidden_player_scalars[rel, j] = np.float32(0.0)
        if rel >= n_players:
            continue

        p = (ego + rel) % n_players
        po = O_PLAYERS + p * PLAYER_STRIDE
        for r in range(NUM_RESOURCES):
            hidden_opp_res[rel, r] = np.float32(int(st[po + P_RES + r]) / 10.0)
        for d in range(NUM_DEV_TYPES):
            hidden_opp_dev_old[rel, d] = np.float32(int(st[po + P_UNPLAYED_OLD + d]) / 5.0)
            hidden_opp_dev_new[rel, d] = np.float32(int(st[po + P_UNPLAYED_NEW + d]) / 5.0)

        tot_vp = int(st[po + P_TOTAL_VP])
        if rel > 0 and tot_vp > max_opp_vp:
            max_opp_vp = tot_vp
        vp_cards = int(st[po + P_UNPLAYED_OLD + DEV_MARITIME_CHARTER]) + int(
            st[po + P_UNPLAYED_NEW + DEV_MARITIME_CHARTER]
        )
        hidden_player_scalars[rel, 0] = np.float32(tot_vp / 10.0)
        hidden_player_scalars[rel, 1] = np.float32(vp_cards / 5.0)
        hidden_player_scalars[rel, 2] = np.float32(1.0 if _can_afford_cost(st, p, COST_CITY) else 0.0)
        hidden_player_scalars[rel, 3] = np.float32(1.0 if _can_afford_cost(st, p, COST_OUTPOST) else 0.0)

    dlen = int(st[S_DEV_DECK_LEN])
    rem_counts = np.zeros(NUM_DEV_TYPES, dtype=np.int16)
    for k in range(HIDDEN_DEV_DECK_MAX_LEN):
        if k < dlen:
            dt = int(st[O_DEV_DECK + k])
            hidden_dev_deck_cat[k, 0] = np.int16(dt)
            hidden_dev_deck_cat[k, 1] = np.int16(k)
            hidden_dev_deck_mask[k] = True
            rem_counts[dt] = np.int16(int(rem_counts[dt]) + 1)
        else:
            hidden_dev_deck_cat[k, 0] = np.int16(DEV_PAD)
            hidden_dev_deck_cat[k, 1] = np.int16(k)
            hidden_dev_deck_mask[k] = False

    for j in range(HIDDEN_GLOBAL_DIM):
        hidden_global[j] = np.float32(0.0)
    if dlen > 0:
        top_dt = int(st[O_DEV_DECK + 0])
        hidden_global[0] = np.float32(1.0 if top_dt == DEV_MARITIME_CHARTER else 0.0)
        hidden_global[1] = np.float32(1.0 if top_dt == DEV_COAST_GUARD else 0.0)
        hidden_global[9] = np.float32(int(rem_counts[DEV_MARITIME_CHARTER]) / float(dlen))
    for d in range(NUM_DEV_TYPES):
        hidden_global[2 + d] = np.float32(int(rem_counts[d]) / 14.0)
    hidden_global[7] = np.float32(max_opp_vp / 10.0)
    hidden_global[8] = np.float32((ego_tot_vp - max_opp_vp) / 10.0)


# ---------------------------------------------------------------------------
# Parallel Batch Encoding & Fused Step+Featurize Kernels
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def encode_public_batch_kernel(
    state_i16: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    hex_cat: np.ndarray,
    hex_dense: np.ndarray,
    vtx_cat: np.ndarray,
    vtx_dense: np.ndarray,
    edge_cat: np.ndarray,
    edge_dense: np.ndarray,
    player_cat: np.ndarray,
    player_dense: np.ndarray,
    hist_cat: np.ndarray,
    hist_dense: np.ndarray,
    hist_mask: np.ndarray,
    global_cat: np.ndarray,
    global_dense: np.ndarray,
    act_cat: np.ndarray,
    act_dense: np.ndarray,
    legal_mask: np.ndarray,
) -> None:
    n = state_i16.shape[0]
    for i in prange(n):
        featurize_public_row(
            state_i16[i],
            legal_actions[i],
            int(legal_counts[i]),
            hex_cat[i],
            hex_dense[i],
            vtx_cat[i],
            vtx_dense[i],
            edge_cat[i],
            edge_dense[i],
            player_cat[i],
            player_dense[i],
            hist_cat[i],
            hist_dense[i],
            hist_mask[i],
            global_cat[i],
            global_dense[i],
            act_cat[i],
            act_dense[i],
            legal_mask[i],
        )


@njit(parallel=True, cache=True)
def encode_full_batch_kernel(
    state_i16: np.ndarray,
    hidden_opp_res: np.ndarray,
    hidden_opp_dev_old: np.ndarray,
    hidden_opp_dev_new: np.ndarray,
    hidden_player_scalars: np.ndarray,
    hidden_dev_deck_cat: np.ndarray,
    hidden_dev_deck_mask: np.ndarray,
    hidden_global: np.ndarray,
) -> None:
    n = state_i16.shape[0]
    for i in prange(n):
        featurize_full_row(
            state_i16[i],
            hidden_opp_res[i],
            hidden_opp_dev_old[i],
            hidden_opp_dev_new[i],
            hidden_player_scalars[i],
            hidden_dev_deck_cat[i],
            hidden_dev_deck_mask[i],
            hidden_global[i],
        )


@njit(parallel=True, cache=True)
def step_and_featurize_batch_kernel(
    state_i16: np.ndarray,
    rng_state: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    action_indices: np.ndarray,
    dones: np.ndarray,
    winners: np.ndarray,
    acting_players: np.ndarray,
    auto_reset: bool,
    reset_seeds: np.ndarray,
    num_players_arr: np.ndarray,
    board_layouts_arr: np.ndarray,
    vp_to_win: int,
    max_episode_steps: int,
    include_full: bool,
    hex_cat: np.ndarray,
    hex_dense: np.ndarray,
    vtx_cat: np.ndarray,
    vtx_dense: np.ndarray,
    edge_cat: np.ndarray,
    edge_dense: np.ndarray,
    player_cat: np.ndarray,
    player_dense: np.ndarray,
    hist_cat: np.ndarray,
    hist_dense: np.ndarray,
    hist_mask: np.ndarray,
    global_cat: np.ndarray,
    global_dense: np.ndarray,
    act_cat: np.ndarray,
    act_dense: np.ndarray,
    legal_mask: np.ndarray,
    hidden_opp_res: np.ndarray,
    hidden_opp_dev_old: np.ndarray,
    hidden_opp_dev_new: np.ndarray,
    hidden_player_scalars: np.ndarray,
    hidden_dev_deck_cat: np.ndarray,
    hidden_dev_deck_mask: np.ndarray,
    hidden_global: np.ndarray,
) -> None:
    """Single fused parallel kernel: step + auto-reset + public (+ optional full) featurization."""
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
        else:
            lc = int(legal_counts[i])
            a_idx = int(action_indices[i])
            if lc > 0 and 0 <= a_idx < lc:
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
            else:
                dones[i] = False
                winners[i] = np.int16(-1)

        acting_players[i] = np.int16(get_current_actor(st))
        featurize_public_row(
            st,
            legal_actions[i],
            int(legal_counts[i]),
            hex_cat[i],
            hex_dense[i],
            vtx_cat[i],
            vtx_dense[i],
            edge_cat[i],
            edge_dense[i],
            player_cat[i],
            player_dense[i],
            hist_cat[i],
            hist_dense[i],
            hist_mask[i],
            global_cat[i],
            global_dense[i],
            act_cat[i],
            act_dense[i],
            legal_mask[i],
        )
        if include_full:
            featurize_full_row(
                st,
                hidden_opp_res[i],
                hidden_opp_dev_old[i],
                hidden_opp_dev_new[i],
                hidden_player_scalars[i],
                hidden_dev_deck_cat[i],
                hidden_dev_deck_mask[i],
                hidden_global[i],
            )


# ---------------------------------------------------------------------------
# Python Convenience Batch Wrappers
# ---------------------------------------------------------------------------


def featurize_public_batch(bufs: EnvBuffers, max_k: int | None = None) -> dict[str, np.ndarray]:
    """Encode strictly-public actor observations for an `EnvBuffers` batch."""
    n = bufs.state_i16.shape[0]
    k = max(1, int(bufs.legal_counts.max())) if max_k is None else int(max_k)
    hex_cat = np.empty((n, NUM_HEXES, HEX_CAT_DIM), dtype=np.int16)
    hex_dense = np.empty((n, NUM_HEXES, HEX_DENSE_DIM), dtype=np.float32)
    vtx_cat = np.empty((n, NUM_VERTICES, VTX_CAT_DIM), dtype=np.int16)
    vtx_dense = np.empty((n, NUM_VERTICES, VTX_DENSE_DIM), dtype=np.float32)
    edge_cat = np.empty((n, NUM_EDGES, EDGE_CAT_DIM), dtype=np.int16)
    edge_dense = np.empty((n, NUM_EDGES, EDGE_DENSE_DIM), dtype=np.float32)
    player_cat = np.empty((n, MAX_PLAYERS, PLAYER_CAT_DIM), dtype=np.int16)
    player_dense = np.empty((n, MAX_PLAYERS, PLAYER_DENSE_DIM), dtype=np.float32)
    hist_cat = np.empty((n, HIST_MAX_LEN, HIST_CAT_DIM), dtype=np.int16)
    hist_dense = np.empty((n, HIST_MAX_LEN, HIST_DENSE_DIM), dtype=np.float32)
    hist_mask = np.empty((n, HIST_MAX_LEN), dtype=np.bool_)
    global_cat = np.empty((n, GLOBAL_CAT_DIM), dtype=np.int16)
    global_dense = np.empty((n, GLOBAL_DENSE_DIM), dtype=np.float32)
    act_cat = np.empty((n, k, ACT_CAT_DIM), dtype=np.int16)
    act_dense = np.empty((n, k, ACT_DENSE_DIM), dtype=np.float32)
    legal_mask = np.empty((n, k), dtype=np.bool_)

    encode_public_batch_kernel(
        bufs.state_i16,
        bufs.legal_actions,
        bufs.legal_counts,
        hex_cat,
        hex_dense,
        vtx_cat,
        vtx_dense,
        edge_cat,
        edge_dense,
        player_cat,
        player_dense,
        hist_cat,
        hist_dense,
        hist_mask,
        global_cat,
        global_dense,
        act_cat,
        act_dense,
        legal_mask,
    )
    return {
        "hex_cat": hex_cat,
        "hex_dense": hex_dense,
        "vtx_cat": vtx_cat,
        "vtx_dense": vtx_dense,
        "edge_cat": edge_cat,
        "edge_dense": edge_dense,
        "player_cat": player_cat,
        "player_dense": player_dense,
        "hist_cat": hist_cat,
        "hist_dense": hist_dense,
        "hist_mask": hist_mask,
        "global_cat": global_cat,
        "global_dense": global_dense,
        "act_cat": act_cat,
        "act_dense": act_dense,
        "legal_mask": legal_mask,
        "legal_counts": bufs.legal_counts.copy(),
    }


def featurize_full_batch(bufs: EnvBuffers) -> dict[str, np.ndarray]:
    """Encode strictly-separate full-state privileged tensors for Asymmetric Self-Play Critic."""
    n = bufs.state_i16.shape[0]
    hidden_opp_res = np.empty((n, MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32)
    hidden_opp_dev_old = np.empty((n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32)
    hidden_opp_dev_new = np.empty((n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32)
    hidden_player_scalars = np.empty((n, MAX_PLAYERS, HIDDEN_PLAYER_SCALAR_DIM), dtype=np.float32)
    hidden_dev_deck_cat = np.empty((n, HIDDEN_DEV_DECK_MAX_LEN, HIDDEN_DEV_DECK_CAT_DIM), dtype=np.int16)
    hidden_dev_deck_mask = np.empty((n, HIDDEN_DEV_DECK_MAX_LEN), dtype=np.bool_)
    hidden_global = np.empty((n, HIDDEN_GLOBAL_DIM), dtype=np.float32)

    encode_full_batch_kernel(
        bufs.state_i16,
        hidden_opp_res,
        hidden_opp_dev_old,
        hidden_opp_dev_new,
        hidden_player_scalars,
        hidden_dev_deck_cat,
        hidden_dev_deck_mask,
        hidden_global,
    )
    return {
        "hidden_opp_res": hidden_opp_res,
        "hidden_opp_dev_old": hidden_opp_dev_old,
        "hidden_opp_dev_new": hidden_opp_dev_new,
        "hidden_player_scalars": hidden_player_scalars,
        "hidden_dev_deck_cat": hidden_dev_deck_cat,
        "hidden_dev_deck_mask": hidden_dev_deck_mask,
        "hidden_global": hidden_global,
    }


__all__ = [
    "HEX_DIST",
    "HEX_ADJ_MATRIX",
    "VERTEX_ALL_PAIRS_DIST",
    "VERTEX_ADJ_MATRIX",
    "HEX_CAT_DIM",
    "HEX_CAT_VOCABS",
    "HEX_DENSE_DIM",
    "VTX_CAT_DIM",
    "VTX_CAT_VOCABS",
    "VTX_DENSE_DIM",
    "EDGE_CAT_DIM",
    "EDGE_CAT_VOCABS",
    "EDGE_DENSE_DIM",
    "PLAYER_CAT_DIM",
    "PLAYER_CAT_VOCABS",
    "PLAYER_DENSE_DIM",
    "HIST_MAX_LEN",
    "HIST_CAT_DIM",
    "HIST_CAT_VOCABS",
    "HIST_DENSE_DIM",
    "GLOBAL_CAT_DIM",
    "GLOBAL_CAT_VOCABS",
    "GLOBAL_DENSE_DIM",
    "ACT_CAT_DIM",
    "ACT_CAT_VOCABS",
    "ACT_DENSE_DIM",
    "HIDDEN_PLAYER_SCALAR_DIM",
    "HIDDEN_DEV_DECK_MAX_LEN",
    "HIDDEN_DEV_DECK_CAT_DIM",
    "HIDDEN_DEV_DECK_CAT_VOCABS",
    "HIDDEN_GLOBAL_DIM",
    "PUBLIC_OBS_KEYS",
    "FULL_OBS_KEYS",
    "reconstruct_public_beliefs_row",
    "featurize_public_row",
    "featurize_full_row",
    "encode_public_batch_kernel",
    "encode_full_batch_kernel",
    "step_and_featurize_batch_kernel",
    "featurize_public_batch",
    "featurize_full_batch",
]
