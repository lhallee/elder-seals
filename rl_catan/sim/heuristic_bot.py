"""Blazing-fast Numba `@njit` Strong Heuristic Bot for Isles of Casco.

Mirrors `src/catan/engine/heuristicBot.ts` strictly using public board state
plus the acting player's own hand/unplayed Dev cards (zero hidden-info peeking).
Used as:
1. The 10% Strong Heuristic Anchor in Multi-Agent League Self-Play PPO.
2. The fast 3P/4P validation & benchmark opponent (hundreds of games/sec on CPU).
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
    ACT_ROLL_DICE,
    ACT_STEAL_RESOURCE,
    ACT_TAKE_YEAR_OF_PLENTY_RESOURCE,
    BLDG_CITY,
    BLDG_OUTPOST,
    EDGE_IS_COASTAL,
    EDGE_VERTICES,
    HARBOR_GENERIC,
    HEX_VERTICES,
    LARGEST_ARMY_MIN_KNIGHTS,
    LONGEST_ROAD_MIN_LENGTH,
    MAX_CITIES_PER_PLAYER,
    MAX_OUTPOSTS_PER_PLAYER,
    MAX_PLAYERS,
    NUM_HEXES,
    NUM_RESOURCES,
    NUM_VERTICES,
    NUMBER_PIPS,
    PHASE_PRE_ROLL,
    PROMPT_SETUP_ROAD,
    TERRAIN_BARREN,
    VERTEX_ADJ_H,
    VERTEX_ADJ_H_DEG,
    VERTEX_ADJ_V,
    VERTEX_ADJ_V_DEG,
    VERTEX_HARBOR_IDX,
    VERTEX_INC_E,
    VERTEX_INC_E_DEG,
)
from .engine import (
    O_EDGE_OWNER,
    O_HARBOR_TYPE,
    O_HEX_TERRAIN,
    O_HEX_TOKEN,
    O_PLAYERS,
    O_PROMPTS,
    O_TRADE_GIVE,
    O_TRADE_WANT,
    O_VERTEX_BLDG,
    O_VERTEX_OWNER,
    P_CITIES_BUILT,
    P_LONGEST_ROAD,
    P_OUTPOSTS_BUILT,
    P_PLAYED_KNIGHTS,
    P_PUBLIC_VP,
    P_RES,
    P_RES_TOTAL,
    P_ROADS_BUILT,
    P_TOTAL_VP,
    PLAYER_STRIDE,
    S_LARGEST_ARMY_OWNER,
    S_LARGEST_ARMY_SIZE,
    S_LONGEST_ROAD_LEN,
    S_LONGEST_ROAD_OWNER,
    S_NUM_PLAYERS,
    S_PHASE,
    S_PROMPT_LEN,
    S_ROBBER_HEX,
    S_TRADE_PROPOSER,
    S_VP_TO_WIN,
    can_build_outpost_at,
    get_current_actor,
    get_maritime_rate,
)
from .featurizer import reconstruct_public_beliefs_row


@njit(cache=True)
def _count_immediate_builds_arr(hand: np.ndarray) -> float:
    score = 0.0
    if int(hand[3]) >= 2 and int(hand[4]) >= 3:
        score += 6.0
    if int(hand[0]) >= 1 and int(hand[1]) >= 1 and int(hand[2]) >= 1 and int(hand[3]) >= 1:
        score += 4.5
    if int(hand[2]) >= 1 and int(hand[3]) >= 1 and int(hand[4]) >= 1:
        score += 2.2
    if int(hand[0]) >= 1 and int(hand[1]) >= 1:
        score += 1.5
    return score


@njit(cache=True)
def _vertex_profile(st: np.ndarray, v: int, out_res_pips: np.ndarray) -> tuple[float, int, int, float]:
    for r in range(NUM_RESOURCES):
        out_res_pips[r] = np.float32(0.0)
    total_pips = 0.0
    num_mask = 0
    hdeg = int(VERTEX_ADJ_H_DEG[v])
    for i in range(hdeg):
        h = int(VERTEX_ADJ_H[v, i])
        terr = int(st[O_HEX_TERRAIN + h])
        if terr == TERRAIN_BARREN:
            continue
        tok = int(st[O_HEX_TOKEN + h])
        pips = float(NUMBER_PIPS[tok])
        total_pips += pips
        out_res_pips[terr] = np.float32(float(out_res_pips[terr]) + pips)
        if tok > 0:
            num_mask |= 1 << tok
    dist_res = 0
    for r in range(NUM_RESOURCES):
        if float(out_res_pips[r]) > 0.0:
            dist_res += 1
    dist_nums = 0
    for t in range(2, 13):
        if (num_mask & (1 << t)) != 0:
            dist_nums += 1
    hbonus = 0.0
    h_idx = int(VERTEX_HARBOR_IDX[v])
    if h_idx >= 0:
        ht = int(st[O_HARBOR_TYPE + h_idx])
        hbonus = 2.6 if ht == HARBOR_GENERIC else 2.1
    return total_pips, dist_res, dist_nums, hbonus


@njit(cache=True)
def _score_resource_need(
    hand: np.ndarray, my_pips: np.ndarray, r: int, has_outposts: bool, has_cities: bool
) -> float:
    need = 1.0
    if int(hand[r]) == 0:
        need += 1.4
    elif int(hand[r]) >= 3:
        need -= 0.7
    if has_cities and (r == 3 or r == 4):
        need += 0.9
    if has_outposts and (r == 0 or r == 1):
        need += 0.7
    if float(my_pips[r]) <= 0.0:
        need += 0.8
    return need


@njit(cache=True)
def choose_heuristic_action_row(
    st: np.ndarray,
    legal_actions: np.ndarray,
    legal_count: int,
    tie_seed: np.uint32,
) -> int:
    """Return index in `[0, legal_count)` chosen by the fair strong heuristic bot."""
    if legal_count <= 1:
        return 0
    actor = get_current_actor(st)
    if actor < 0:
        return 0

    n_players = int(st[S_NUM_PLAYERS])
    po = O_PLAYERS + actor * PLAYER_STRIDE
    vp_to_win = int(st[S_VP_TO_WIN])
    my_total_vp = int(st[po + P_TOTAL_VP])
    has_outposts = int(st[po + P_OUTPOSTS_BUILT]) < MAX_OUTPOSTS_PER_PLAYER
    has_cities = int(st[po + P_CITIES_BUILT]) < MAX_CITIES_PER_PLAYER

    hand = np.empty(NUM_RESOURCES, dtype=np.int16)
    for r in range(NUM_RESOURCES):
        hand[r] = st[po + P_RES + r]
    tmp_hand = np.empty(NUM_RESOURCES, dtype=np.int16)

    # Actor's current pip profile
    my_pips = np.zeros(NUM_RESOURCES, dtype=np.float32)
    for v in range(NUM_VERTICES):
        if int(st[O_VERTEX_OWNER + v]) == actor:
            mult = 2.0 if int(st[O_VERTEX_BLDG + v]) == BLDG_CITY else 1.0
            hdeg = int(VERTEX_ADJ_H_DEG[v])
            for i in range(hdeg):
                h = int(VERTEX_ADJ_H[v, i])
                terr = int(st[O_HEX_TERRAIN + h])
                if terr != TERRAIN_BARREN:
                    pips = float(NUMBER_PIPS[int(st[O_HEX_TOKEN + h])]) * mult
                    my_pips[terr] = np.float32(float(my_pips[terr]) + pips)

    max_opp_pub_vp = 0
    for p in range(n_players):
        if p != actor:
            ovp = int(st[O_PLAYERS + p * PLAYER_STRIDE + P_PUBLIC_VP])
            if ovp > max_opp_pub_vp:
                max_opp_pub_vp = ovp

    # Lazily compute public card-counting beliefs only if Monopoly is in legal_actions
    has_mono = False
    for k in range(legal_count):
        if int(legal_actions[k, 0]) == ACT_PLAY_HARBOR_MONOPOLY:
            has_mono = True
            break
    pub_belief = np.zeros((MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32)
    pub_unc = np.zeros(MAX_PLAYERS, dtype=np.float32)
    if has_mono:
        reconstruct_public_beliefs_row(st, pub_belief, pub_unc)

    v_res_pips = np.empty(NUM_RESOURCES, dtype=np.float32)
    scores = np.empty(legal_count, dtype=np.float32)
    best_score = -1e9

    for k in range(legal_count):
        atype = int(legal_actions[k, 0])
        arg0 = int(legal_actions[k, 1])
        arg1 = int(legal_actions[k, 2])
        sc = -5.0

        if atype == ACT_PLACE_SETUP_OUTPOST:
            tp, dr, dn, hb = _vertex_profile(st, arg0, v_res_pips)
            missing_fill = 0.0
            for r in range(NUM_RESOURCES):
                if float(my_pips[r]) <= 0.0 and float(v_res_pips[r]) > 0.0:
                    missing_fill += 2.4 if (r == 0 or r == 1 or r == 3) else 1.6
            sc = tp * 1.45 + float(dr) * 2.2 + float(dn) * 0.9 + missing_fill + hb

        elif atype == ACT_PLACE_SETUP_ROAD:
            u = int(EDGE_VERTICES[arg0, 0])
            w = int(EDGE_VERTICES[arg0, 1])
            anchor = int(st[O_PROMPTS + 2]) if (int(st[S_PROMPT_LEN]) > 0 and int(st[O_PROMPTS]) == PROMPT_SETUP_ROAD) else u
            target = w if u == anchor else u
            best_next = 0.0
            vdeg = int(VERTEX_ADJ_V_DEG[target])
            for i in range(vdeg):
                nv = int(VERTEX_ADJ_V[target, i])
                if nv != anchor and can_build_outpost_at(st, actor, nv, False):
                    tp, _dr, _dn, hb = _vertex_profile(st, nv, v_res_pips)
                    if tp + hb > best_next:
                        best_next = tp + hb
            sc = best_next + (0.6 if int(EDGE_IS_COASTAL[arg0]) == 0 else 0.0)

        elif atype == ACT_ROLL_DICE:
            sc = 10.0

        elif atype == ACT_DISCARD_RESOURCE:
            for r in range(NUM_RESOURCES):
                tmp_hand[r] = hand[r]
            tmp_hand[arg0] = np.int16(int(tmp_hand[arg0]) - 1)
            keep_b = _count_immediate_builds_arr(tmp_hand)
            need = _score_resource_need(hand, my_pips, arg0, has_outposts, has_cities)
            excess = 2.0 if int(hand[arg0]) >= 3 else 0.0
            sc = keep_b * 2.0 - need * 1.6 + excess

        elif atype == ACT_MOVE_ROBBER:
            terr = int(st[O_HEX_TERRAIN + arg0])
            tok = int(st[O_HEX_TOKEN + arg0])
            pips = float(NUMBER_PIPS[tok]) if terr != TERRAIN_BARREN else 0.0
            if pips <= 0.0:
                sc = -2.0
            else:
                own_pen = 0.0
                opp_gain = 0.0
                steal_mask = 0
                steal_cnt = 0
                for c in range(6):
                    v = int(HEX_VERTICES[arg0, c])
                    vo = int(st[O_VERTEX_OWNER + v])
                    if vo < 0:
                        continue
                    wt = 2.0 if int(st[O_VERTEX_BLDG + v]) == BLDG_CITY else 1.0
                    if vo == actor:
                        own_pen += pips * wt * 3.5
                    else:
                        ovp = int(st[O_PLAYERS + vo * PLAYER_STRIDE + P_PUBLIC_VP])
                        lmult = 1.5 if (ovp >= max_opp_pub_vp and max_opp_pub_vp >= 4) else 1.0
                        opp_gain += pips * wt * lmult
                        if (steal_mask & (1 << vo)) == 0 and int(st[O_PLAYERS + vo * PLAYER_STRIDE + P_RES_TOTAL]) > 0:
                            steal_mask |= 1 << vo
                            steal_cnt += 1
                sc = opp_gain + float(steal_cnt) * 3.5 - own_pen

        elif atype == ACT_STEAL_RESOURCE:
            v_tot = int(st[O_PLAYERS + arg0 * PLAYER_STRIDE + P_RES_TOTAL])
            if v_tot == 0:
                sc = -100.0
            else:
                v_vp = int(st[O_PLAYERS + arg0 * PLAYER_STRIDE + P_PUBLIC_VP])
                sc = float(v_vp) * 3.0 + float(min(v_tot, 7)) * 0.5

        elif atype == ACT_BUILD_CITY:
            tp, _dr, _dn, _hb = _vertex_profile(st, arg0, v_res_pips)
            wins_now = 1000.0 if (my_total_vp + 1 >= vp_to_win) else 0.0
            sc = wins_now + 65.0 + tp * 2.1

        elif atype == ACT_BUILD_OUTPOST:
            tp, _dr, _dn, hb = _vertex_profile(st, arg0, v_res_pips)
            wins_now = 1000.0 if (my_total_vp + 1 >= vp_to_win) else 0.0
            # Bonus if vertex touches >=2 edges of an opponent (road split!)
            split_bonus = 0.0
            lr_o = int(st[S_LONGEST_ROAD_OWNER])
            if lr_o >= 0 and lr_o != actor:
                ec = 0
                edeg = int(VERTEX_INC_E_DEG[arg0])
                for i in range(edeg):
                    if int(st[O_EDGE_OWNER + int(VERTEX_INC_E[arg0, i])]) == lr_o:
                        ec += 1
                if ec >= 2:
                    split_bonus = 14.0
            sc = wins_now + 55.0 + tp * 1.9 + hb * 2.5 + split_bonus

        elif atype == ACT_BUILD_ROAD or atype == ACT_PLACE_ROAD_BUILDING_ROAD:
            is_free = atype == ACT_PLACE_ROAD_BUILDING_ROAD
            cur_lr = int(st[po + P_LONGEST_ROAD])
            est_new_lr = cur_lr + 1
            gains_lr = (
                int(st[S_LONGEST_ROAD_OWNER]) != actor
                and est_new_lr >= LONGEST_ROAD_MIN_LENGTH
                and est_new_lr > int(st[S_LONGEST_ROAD_LEN])
            )
            wins_now = 1000.0 if (gains_lr and my_total_vp + 2 >= vp_to_win) else 0.0
            unlock_b = 0.0
            for end_k in range(2):
                v = int(EDGE_VERTICES[arg0, end_k])
                if can_build_outpost_at(st, actor, v, False):
                    tp, _dr, _dn, hb = _vertex_profile(st, v, v_res_pips)
                    val = tp * 1.4 + hb * 2.0
                    if val > unlock_b:
                        unlock_b = val
            lr_bonus = 48.0 if gains_lr else (8.0 if est_new_lr >= LONGEST_ROAD_MIN_LENGTH - 1 else 3.0)
            base = 25.0 if is_free else 12.0
            sc = wins_now + base + lr_bonus + unlock_b

        elif atype == ACT_BUY_DEV_CARD:
            sc = 38.0 if my_total_vp >= 7 else 26.0

        elif atype == ACT_PLAY_COAST_GUARD:
            knights_next = int(st[po + P_PLAYED_KNIGHTS]) + 1
            claims_la = (
                int(st[S_LARGEST_ARMY_OWNER]) != actor
                and knights_next >= LARGEST_ARMY_MIN_KNIGHTS
                and knights_next > int(st[S_LARGEST_ARMY_SIZE])
            )
            wins_now = 1000.0 if (claims_la and my_total_vp + 2 >= vp_to_win) else 0.0
            rob_h = int(st[S_ROBBER_HEX])
            blocks_me = False
            for c in range(6):
                if int(st[O_VERTEX_OWNER + int(HEX_VERTICES[rob_h, c])]) == actor:
                    blocks_me = True
                    break
            sc = wins_now + (52.0 if claims_la else 0.0) + (
                35.0 if (blocks_me and int(st[S_PHASE]) == PHASE_PRE_ROLL) else 18.0
            )

        elif atype == ACT_PLAY_ROAD_WORKS:
            sc = 34.0 if int(st[po + P_ROADS_BUILT]) <= 13 else 15.0

        elif atype == ACT_PLAY_BOUNTIFUL_CATCH:
            sc = 36.0

        elif atype == ACT_TAKE_YEAR_OF_PLENTY_RESOURCE:
            for r in range(NUM_RESOURCES):
                tmp_hand[r] = hand[r]
            tmp_hand[arg0] = np.int16(int(tmp_hand[arg0]) + 1)
            b_sc = _count_immediate_builds_arr(tmp_hand)
            need = _score_resource_need(hand, my_pips, arg0, has_outposts, has_cities)
            sc = b_sc * 4.0 + need * 2.0

        elif atype == ACT_PLAY_HARBOR_MONOPOLY:
            est_gain = 0.0
            for opp in range(n_players):
                if opp != actor:
                    est_gain += float(pub_belief[opp, arg0])
            sc = (32.0 + est_gain * 5.0) if est_gain >= 2.0 else (8.0 + est_gain * 2.0)

        elif atype == ACT_MARITIME_TRADE:
            rate = get_maritime_rate(st, actor, arg0)
            before_b = _count_immediate_builds_arr(hand)
            for r in range(NUM_RESOURCES):
                tmp_hand[r] = hand[r]
            tmp_hand[arg0] = np.int16(int(tmp_hand[arg0]) - rate)
            tmp_hand[arg1] = np.int16(int(tmp_hand[arg1]) + 1)
            after_b = _count_immediate_builds_arr(tmp_hand)
            drop_danger = 6.0 if int(st[po + P_RES_TOTAL]) > 7 else 0.0
            if after_b > before_b:
                sc = 24.0 + (after_b - before_b) * 5.0 - float(rate) * 1.5 + drop_danger
            else:
                sc = drop_danger - float(rate) * 2.0

        elif atype == ACT_PROPOSE_TRADE:
            # Heuristic avoids spammy domestic trade proposals (matches heuristicBot.ts includeDomesticTrades=false)
            sc = -10.0

        elif atype == ACT_ACCEPT_TRADE:
            proposer = int(st[S_TRADE_PROPOSER])
            prop_vp = int(st[O_PLAYERS + proposer * PLAYER_STRIDE + P_PUBLIC_VP])
            if prop_vp >= vp_to_win - 2:
                sc = -25.0
            else:
                before_b = _count_immediate_builds_arr(hand)
                g_sum = 0
                w_sum = 0
                for r in range(NUM_RESOURCES):
                    gv = int(st[O_TRADE_GIVE + r])
                    wv = int(st[O_TRADE_WANT + r])
                    g_sum += gv
                    w_sum += wv
                    tmp_hand[r] = np.int16(int(hand[r]) + gv - wv)
                after_b = _count_immediate_builds_arr(tmp_hand)
                sc = (after_b - before_b) * 5.0 + float(g_sum - w_sum) * 3.0

        elif atype == ACT_DECLINE_TRADE:
            sc = 1.5

        elif atype == ACT_CONFIRM_TRADE:
            sc = 8.0

        elif atype == ACT_CANCEL_TRADE:
            sc = 0.0

        elif atype == ACT_END_TURN:
            sc = 4.0

        scores[k] = np.float32(sc)
        if sc > best_score:
            best_score = sc

    # Deterministic near-tie break within 0.15 score using tie_seed
    ties = 0
    for k in range(legal_count):
        if best_score - float(scores[k]) <= 0.15:
            ties += 1
    pick_ord = int(tie_seed % np.uint32(ties)) if ties > 1 else 0
    seen = 0
    for k in range(legal_count):
        if best_score - float(scores[k]) <= 0.15:
            if seen == pick_ord:
                return k
            seen += 1
    return 0


@njit(parallel=True, cache=True)
def choose_heuristic_batch_kernel(
    state_i16: np.ndarray,
    legal_actions: np.ndarray,
    legal_counts: np.ndarray,
    env_mask: np.ndarray,
    tie_seeds: np.ndarray,
    out_actions: np.ndarray,
) -> None:
    """Compute heuristic actions in parallel for every row where `env_mask[i]` is True."""
    n = state_i16.shape[0]
    for i in prange(n):
        if env_mask[i]:
            lc = int(legal_counts[i])
            if lc > 0:
                out_actions[i] = np.int32(
                    choose_heuristic_action_row(state_i16[i], legal_actions[i], lc, tie_seeds[i])
                )
            else:
                out_actions[i] = np.int32(0)
