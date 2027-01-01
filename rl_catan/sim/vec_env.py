"""Vectorized `BatchCatanEnv` and cloneable `SingleCatanEnv` wrappers for the
L1-cache-packed Numba Isles of Casco (Catan 5e) simulator and V2 featurizer.
"""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np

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
    ACTION_TYPE_IDS,
    BLDG_CITY,
    BLDG_OUTPOST,
    DEFAULT_VP_TO_WIN,
    DEV_TYPE_IDS,
    HARBOR_TYPE_IDS,
    LAYOUT_BEGINNER,
    LAYOUT_TO_IDX,
    LAYOUT_VARIABLE,
    MAX_PLAYERS,
    NUM_DEV_TYPES,
    NUM_EDGES,
    NUM_HARBORS,
    NUM_HEXES,
    NUM_RESOURCES,
    NUM_VERTICES,
    OUTCOME_ONGOING,
    OUTCOME_TRUNCATED,
    OUTCOME_WON,
    PHASE_IDS,
    PROMPT_KIND_IDS,
    RESOURCE_IDS,
    TERRAIN_IDS,
)
from .engine import (
    DEFAULT_MAX_EPISODE_STEPS,
    EnvBuffers,
    HIST_BUILD,
    HIST_BUY_DEV_CARD,
    HIST_CAP,
    HIST_DISCARD,
    HIST_DOMESTIC_TRADE,
    HIST_HARBOR_MONOPOLY,
    HIST_MARITIME_TRADE,
    HIST_PLAY_DEV_CARD,
    HIST_PRODUCTION,
    HIST_ROBBER_MOVE,
    HIST_ROBBER_STEAL,
    HIST_ROLL,
    HIST_VICTORY,
    HIST_WIDTH,
    HIST_YEAR_OF_PLENTY,
    MAX_LEGAL_ACTIONS,
    O_BANK,
    O_DEV_DECK,
    O_EDGE_OWNER,
    O_HARBOR_TYPE,
    O_HEX_TERRAIN,
    O_HEX_TOKEN,
    O_HIST,
    O_PLAYERS,
    O_PROMPTS,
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
    PROMPT_WIDTH,
    S_ACTIVE_PLAYER,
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
    S_TURN_NUMBER,
    S_WINNER,
    apply_action_row,
    assert_invariants_row,
    gen_legal_actions_row,
    get_current_actor,
    init_env_row,
    reset_batch_kernel,
    step_batch_raw_kernel,
)
from .featurizer import (
    ACT_CAT_DIM,
    ACT_DENSE_DIM,
    EDGE_CAT_DIM,
    EDGE_DENSE_DIM,
    GLOBAL_CAT_DIM,
    GLOBAL_DENSE_DIM,
    HEX_CAT_DIM,
    HEX_DENSE_DIM,
    HIDDEN_DEV_DECK_CAT_DIM,
    HIDDEN_DEV_DECK_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PLAYER_SCALAR_DIM,
    HIST_CAT_DIM,
    HIST_DENSE_DIM,
    HIST_MAX_LEN,
    PLAYER_CAT_DIM,
    PLAYER_DENSE_DIM,
    VTX_CAT_DIM,
    VTX_DENSE_DIM,
    encode_full_batch_kernel,
    encode_public_batch_kernel,
    featurize_full_batch,
    featurize_public_batch,
    step_and_featurize_batch_kernel,
)


def decode_action_to_ts(row: np.ndarray) -> dict[str, Any]:
    """Decode one `int16[ACTION_WIDTH]` action row to exact TypeScript `CatanAction` dict."""
    atype = int(row[0])
    arg0 = int(row[1])
    arg1 = int(row[2])
    name = ACTION_TYPE_IDS[atype]

    if atype in (ACT_PLACE_SETUP_OUTPOST, ACT_BUILD_OUTPOST, ACT_BUILD_CITY):
        return {"type": name, "vertexIndex": arg0}
    if atype in (ACT_PLACE_SETUP_ROAD, ACT_BUILD_ROAD, ACT_PLACE_ROAD_BUILDING_ROAD):
        return {"type": name, "edgeIndex": arg0}
    if atype == ACT_MOVE_ROBBER:
        return {"type": name, "hexIndex": arg0}
    if atype == ACT_STEAL_RESOURCE:
        return {"type": name, "victimIndex": arg0}
    if atype in (ACT_DISCARD_RESOURCE, ACT_TAKE_YEAR_OF_PLENTY_RESOURCE, ACT_PLAY_HARBOR_MONOPOLY):
        return {"type": name, "resource": RESOURCE_IDS[arg0]}
    if atype == ACT_MARITIME_TRADE:
        return {
            "type": name,
            "giveResource": RESOURCE_IDS[arg0],
            "receiveResource": RESOURCE_IDS[arg1],
        }
    if atype == ACT_CONFIRM_TRADE:
        return {"type": name, "partnerIndex": arg0}
    if atype == ACT_PROPOSE_TRADE:
        return {
            "type": name,
            "give": {RESOURCE_IDS[r]: int(row[3 + r]) for r in range(NUM_RESOURCES)},
            "want": {RESOURCE_IDS[r]: int(row[8 + r]) for r in range(NUM_RESOURCES)},
            "targetPlayerIndex": None if arg0 < 0 else arg0,
        }
    if atype == ACT_COUNTER_TRADE:
        return {
            "type": name,
            "give": {RESOURCE_IDS[r]: int(row[3 + r]) for r in range(NUM_RESOURCES)},
            "want": {RESOURCE_IDS[r]: int(row[8 + r]) for r in range(NUM_RESOURCES)},
        }
    return {"type": name}


def extract_state_snapshot(st: np.ndarray, rng_state: int) -> dict[str, Any]:
    """Extract canonical comparable snapshot matching TS `CatanGameState` fields 1:1."""
    n = int(st[S_NUM_PLAYERS])
    players = []
    for p in range(n):
        po = O_PLAYERS + p * PLAYER_STRIDE
        hmask = int(st[po + P_HARBOR_MASK])
        harbors = [HARBOR_TYPE_IDS[hb] for hb in range(6) if (hmask & (1 << hb)) != 0]
        unp_counts = {
            DEV_TYPE_IDS[d]: int(st[po + P_UNPLAYED_OLD + d]) + int(st[po + P_UNPLAYED_NEW + d])
            for d in range(NUM_DEV_TYPES)
        }
        played_counts = {
            DEV_TYPE_IDS[d]: int(st[po + P_PLAYED_DEV + d])
            for d in range(NUM_DEV_TYPES)
            if d != 1
        }
        players.append(
            {
                "seatIndex": p,
                "resources": {RESOURCE_IDS[r]: int(st[po + P_RES + r]) for r in range(NUM_RESOURCES)},
                "resourceCount": int(st[po + P_RES_TOTAL]),
                "unplayedDevCount": int(st[po + P_UNPLAYED_TOTAL]),
                "unplayedDevCounts": unp_counts,
                "playedDevCounts": played_counts,
                "playedKnights": int(st[po + P_PLAYED_KNIGHTS]),
                "roadsBuilt": int(st[po + P_ROADS_BUILT]),
                "outpostsBuilt": int(st[po + P_OUTPOSTS_BUILT]),
                "citiesBuilt": int(st[po + P_CITIES_BUILT]),
                "longestRoadLength": int(st[po + P_LONGEST_ROAD]),
                "hasLongestRoad": int(st[S_LONGEST_ROAD_OWNER]) == p,
                "hasLargestArmy": int(st[S_LARGEST_ARMY_OWNER]) == p,
                "harbors": harbors,
                "publicVictoryPoints": int(st[po + P_PUBLIC_VP]),
                "totalVictoryPoints": int(st[po + P_TOTAL_VP]),
            }
        )

    hlen = int(st[S_HIST_LEN])
    head = int(st[S_HIST_HEAD])
    oldest = (head - hlen) % HIST_CAP if hlen > 0 else 0
    hist_kinds = []
    hist_entries: list[list[int]] = []
    for k in range(hlen):
        slot = (oldest + k) % HIST_CAP
        base = O_HIST + slot * HIST_WIDTH
        kind = int(st[base + 0])
        hist_kinds.append(kind)
        h_turn = int(st[base + 1])
        h_actor = int(st[base + 2])
        if kind == HIST_ROLL:
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3]), int(st[base + 4]), int(st[base + 5])])
        elif kind == HIST_PRODUCTION:
            gained_flat = [int(st[base + 4 + p * NUM_RESOURCES + r]) for p in range(n) for r in range(NUM_RESOURCES)]
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3])] + gained_flat)
        elif kind in (HIST_DISCARD, HIST_ROBBER_MOVE, HIST_ROBBER_STEAL, HIST_PLAY_DEV_CARD, HIST_YEAR_OF_PLENTY, HIST_VICTORY):
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3])])
        elif kind == HIST_MARITIME_TRADE:
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3]), int(st[base + 4]), int(st[base + 5])])
        elif kind == HIST_DOMESTIC_TRADE:
            gv = [int(st[base + 4 + r]) for r in range(NUM_RESOURCES)]
            wv = [int(st[base + 9 + r]) for r in range(NUM_RESOURCES)]
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3])] + gv + wv)
        elif kind == HIST_BUILD:
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3]), int(st[base + 4]), int(st[base + 5])])
        elif kind == HIST_BUY_DEV_CARD:
            hist_entries.append([kind, h_turn, h_actor])
        elif kind == HIST_HARBOR_MONOPOLY:
            hist_entries.append([kind, h_turn, h_actor, int(st[base + 3]), int(st[base + 4])])
        else:
            hist_entries.append([kind, h_turn, h_actor])

    plen = int(st[S_PROMPT_LEN])
    prompts = [PROMPT_KIND_IDS[int(st[O_PROMPTS + i * PROMPT_WIDTH])] for i in range(plen)]

    d1 = int(st[S_LAST_DIE1])
    d2 = int(st[S_LAST_DIE2])
    last_roll = None if d1 == 0 else [d1, d2, d1 + d2]

    return {
        "rngState": int(rng_state),
        "turnNumber": int(st[S_TURN_NUMBER]),
        "phase": PHASE_IDS[int(st[S_PHASE])],
        "activePlayerIndex": int(st[S_ACTIVE_PLAYER]),
        "robberHexIndex": int(st[S_ROBBER_HEX]),
        "hexes": [
            [TERRAIN_IDS[int(st[O_HEX_TERRAIN + h])], None if int(st[O_HEX_TOKEN + h]) == 0 else int(st[O_HEX_TOKEN + h])]
            for h in range(NUM_HEXES)
        ],
        "harbors": [HARBOR_TYPE_IDS[int(st[O_HARBOR_TYPE + i])] for i in range(NUM_HARBORS)],
        "vertices": [
            None
            if int(st[O_VERTEX_OWNER + v]) < 0
            else [int(st[O_VERTEX_OWNER + v]), "port_city" if int(st[O_VERTEX_BLDG + v]) == BLDG_CITY else "outpost"]
            for v in range(NUM_VERTICES)
        ],
        "edges": [None if int(st[O_EDGE_OWNER + e]) < 0 else int(st[O_EDGE_OWNER + e]) for e in range(NUM_EDGES)],
        "bank": {RESOURCE_IDS[r]: int(st[O_BANK + r]) for r in range(NUM_RESOURCES)},
        "devDeck": [DEV_TYPE_IDS[int(st[O_DEV_DECK + k])] for k in range(int(st[S_DEV_DECK_LEN]))],
        "devDeckRemaining": int(st[S_DEV_DECK_LEN]),
        "longestRoadOwner": None if int(st[S_LONGEST_ROAD_OWNER]) < 0 else int(st[S_LONGEST_ROAD_OWNER]),
        "longestRoadLength": int(st[S_LONGEST_ROAD_LEN]),
        "largestArmyOwner": None if int(st[S_LARGEST_ARMY_OWNER]) < 0 else int(st[S_LARGEST_ARMY_OWNER]),
        "largestArmySize": int(st[S_LARGEST_ARMY_SIZE]),
        "devCardPlayedThisTurn": bool(st[S_DEV_PLAYED_THIS_TURN]),
        "domesticTradeOffersThisTurn": int(st[S_DOMESTIC_OFFERS_THIS_TURN]),
        "lastRoll": last_roll,
        "promptKinds": prompts,
        "outcomeStatus": (
            "won"
            if int(st[S_OUTCOME]) == OUTCOME_WON
            else ("truncated" if int(st[S_OUTCOME]) == OUTCOME_TRUNCATED else "ongoing")
        ),
        "winnerIndex": None if int(st[S_WINNER]) < 0 else int(st[S_WINNER]),
        "players": players,
        "publicHistoryLen": hlen,
        "publicHistoryKinds": hist_kinds,
        "publicHistoryPayloads": hist_entries,
    }


class BatchCatanEnv:
    """High-throughput vectorized Numba Isles of Casco environment for self-play RL."""

    def __init__(
        self,
        num_envs: int,
        player_counts: Sequence[int] = (3, 4),
        board_layouts: Sequence[str | int] = ("beginner", "variable"),
        vp_to_win: int = DEFAULT_VP_TO_WIN,
        seed: int = 42,
        include_full: bool = True,
        auto_reset: bool = True,
        max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS,
        max_k: int = MAX_LEGAL_ACTIONS,
    ) -> None:
        self.num_envs = int(num_envs)
        self.player_counts = np.array([int(p) for p in player_counts], dtype=np.int16)
        self.board_layouts = np.array(
            [LAYOUT_TO_IDX[b] if isinstance(b, str) else int(b) for b in board_layouts],
            dtype=np.int16,
        )
        self.vp_to_win = int(vp_to_win)
        self.include_full = bool(include_full)
        self.auto_reset = bool(auto_reset)
        self.max_episode_steps = int(max_episode_steps)
        self.max_k = int(max_k)

        self._rng = np.random.default_rng(seed)
        self._next_seed = int(seed) * 1000003 + 1
        self.bufs = EnvBuffers.allocate(self.num_envs)

        # Preallocated output buffers (zero per-step Python/NumPy heap allocation!)
        n = self.num_envs
        k = self.max_k
        self._dones = np.zeros(n, dtype=np.bool_)
        self._winners = np.full(n, -1, dtype=np.int16)
        self._acting_players = np.zeros(n, dtype=np.int16)

        self._hex_cat = np.empty((n, NUM_HEXES, HEX_CAT_DIM), dtype=np.int16)
        self._hex_dense = np.empty((n, NUM_HEXES, HEX_DENSE_DIM), dtype=np.float32)
        self._vtx_cat = np.empty((n, NUM_VERTICES, VTX_CAT_DIM), dtype=np.int16)
        self._vtx_dense = np.empty((n, NUM_VERTICES, VTX_DENSE_DIM), dtype=np.float32)
        self._edge_cat = np.empty((n, NUM_EDGES, EDGE_CAT_DIM), dtype=np.int16)
        self._edge_dense = np.empty((n, NUM_EDGES, EDGE_DENSE_DIM), dtype=np.float32)
        self._player_cat = np.empty((n, MAX_PLAYERS, PLAYER_CAT_DIM), dtype=np.int16)
        self._player_dense = np.empty((n, MAX_PLAYERS, PLAYER_DENSE_DIM), dtype=np.float32)
        self._hist_cat = np.empty((n, HIST_MAX_LEN, HIST_CAT_DIM), dtype=np.int16)
        self._hist_dense = np.empty((n, HIST_MAX_LEN, HIST_DENSE_DIM), dtype=np.float32)
        self._hist_mask = np.empty((n, HIST_MAX_LEN), dtype=np.bool_)
        self._global_cat = np.empty((n, GLOBAL_CAT_DIM), dtype=np.int16)
        self._global_dense = np.empty((n, GLOBAL_DENSE_DIM), dtype=np.float32)
        self._act_cat = np.empty((n, k, ACT_CAT_DIM), dtype=np.int16)
        self._act_dense = np.empty((n, k, ACT_DENSE_DIM), dtype=np.float32)
        self._legal_mask = np.empty((n, k), dtype=np.bool_)

        # Strictly separate full-state critic buffers
        self._hidden_opp_res = np.empty((n, MAX_PLAYERS, NUM_RESOURCES), dtype=np.float32)
        self._hidden_opp_dev_old = np.empty((n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32)
        self._hidden_opp_dev_new = np.empty((n, MAX_PLAYERS, NUM_DEV_TYPES), dtype=np.float32)
        self._hidden_player_scalars = np.empty((n, MAX_PLAYERS, HIDDEN_PLAYER_SCALAR_DIM), dtype=np.float32)
        self._hidden_dev_deck_cat = np.empty((n, HIDDEN_DEV_DECK_MAX_LEN, HIDDEN_DEV_DECK_CAT_DIM), dtype=np.int16)
        self._hidden_dev_deck_mask = np.empty((n, HIDDEN_DEV_DECK_MAX_LEN), dtype=np.bool_)
        self._hidden_global = np.empty((n, HIDDEN_GLOBAL_DIM), dtype=np.float32)

        # Preallocated reset config scratch arrays
        self._reset_seeds = np.zeros(n, dtype=np.int64)
        self._reset_pcs = np.zeros(n, dtype=np.int16)
        self._reset_layouts = np.zeros(n, dtype=np.int16)

    def _fill_reset_arrays(self) -> None:
        n = self.num_envs
        self._reset_seeds[:] = np.arange(self._next_seed, self._next_seed + n, dtype=np.int64)
        self._next_seed += n
        if self.player_counts.size == 1:
            self._reset_pcs[:] = self.player_counts[0]
        else:
            self._reset_pcs[:] = self.player_counts[self._rng.integers(0, self.player_counts.size, size=n)]
        if self.board_layouts.size == 1:
            self._reset_layouts[:] = self.board_layouts[0]
        else:
            self._reset_layouts[:] = self.board_layouts[self._rng.integers(0, self.board_layouts.size, size=n)]

    def _build_obs_dict(self, trim_k: bool = True) -> dict[str, Any]:
        k = max(1, int(self.bufs.legal_counts.max())) if trim_k else self.max_k
        obs: dict[str, Any] = {
            "hex_cat": self._hex_cat,
            "hex_dense": self._hex_dense,
            "vtx_cat": self._vtx_cat,
            "vtx_dense": self._vtx_dense,
            "edge_cat": self._edge_cat,
            "edge_dense": self._edge_dense,
            "player_cat": self._player_cat,
            "player_dense": self._player_dense,
            "hist_cat": self._hist_cat,
            "hist_dense": self._hist_dense,
            "hist_mask": self._hist_mask,
            "global_cat": self._global_cat,
            "global_dense": self._global_dense,
            "act_cat": self._act_cat[:, :k, :],
            "act_dense": self._act_dense[:, :k, :],
            "legal_mask": self._legal_mask[:, :k],
            "legal_counts": self.bufs.legal_counts,
            "acting_players": self._acting_players,
        }
        if self.include_full:
            obs["full"] = {
                "hidden_opp_res": self._hidden_opp_res,
                "hidden_opp_dev_old": self._hidden_opp_dev_old,
                "hidden_opp_dev_new": self._hidden_opp_dev_new,
                "hidden_player_scalars": self._hidden_player_scalars,
                "hidden_dev_deck_cat": self._hidden_dev_deck_cat,
                "hidden_dev_deck_mask": self._hidden_dev_deck_mask,
                "hidden_global": self._hidden_global,
            }
        return obs

    def reset(self, encode: bool = True) -> dict[str, Any]:
        self._fill_reset_arrays()
        reset_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            self._reset_seeds,
            self._reset_pcs,
            self._reset_layouts,
            self.vp_to_win,
        )
        for i in range(self.num_envs):
            self._acting_players[i] = np.int16(get_current_actor(self.bufs.state_i16[i]))
        if not encode:
            return {"legal_counts": self.bufs.legal_counts, "acting_players": self._acting_players}
        encode_public_batch_kernel(
            self.bufs.state_i16,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            self._hex_cat,
            self._hex_dense,
            self._vtx_cat,
            self._vtx_dense,
            self._edge_cat,
            self._edge_dense,
            self._player_cat,
            self._player_dense,
            self._hist_cat,
            self._hist_dense,
            self._hist_mask,
            self._global_cat,
            self._global_dense,
            self._act_cat,
            self._act_dense,
            self._legal_mask,
        )
        if self.include_full:
            encode_full_batch_kernel(
                self.bufs.state_i16,
                self._hidden_opp_res,
                self._hidden_opp_dev_old,
                self._hidden_opp_dev_new,
                self._hidden_player_scalars,
                self._hidden_dev_deck_cat,
                self._hidden_dev_deck_mask,
                self._hidden_global,
            )
        return self._build_obs_dict()

    def step_raw(self, action_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure simulation step without observation encoding (peak steps/sec)."""
        self._fill_reset_arrays()
        step_batch_raw_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            action_indices,
            self._dones,
            self._winners,
            self.auto_reset,
            self._reset_seeds,
            self._reset_pcs,
            self._reset_layouts,
            self.vp_to_win,
            self.max_episode_steps,
        )
        return self.bufs.legal_counts, self._dones, self._winners

    def step(self, action_indices: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """Fused parallel step + auto-reset + complete public (+ optional full) featurization."""
        self._fill_reset_arrays()
        step_and_featurize_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            action_indices,
            self._dones,
            self._winners,
            self._acting_players,
            self.auto_reset,
            self._reset_seeds,
            self._reset_pcs,
            self._reset_layouts,
            self.vp_to_win,
            self.max_episode_steps,
            self.include_full,
            self._hex_cat,
            self._hex_dense,
            self._vtx_cat,
            self._vtx_dense,
            self._edge_cat,
            self._edge_dense,
            self._player_cat,
            self._player_dense,
            self._hist_cat,
            self._hist_dense,
            self._hist_mask,
            self._global_cat,
            self._global_dense,
            self._act_cat,
            self._act_dense,
            self._legal_mask,
            self._hidden_opp_res,
            self._hidden_opp_dev_old,
            self._hidden_opp_dev_new,
            self._hidden_player_scalars,
            self._hidden_dev_deck_cat,
            self._hidden_dev_deck_mask,
            self._hidden_global,
        )
        return self._build_obs_dict(), self._dones.copy(), self._winners.copy()


class SingleCatanEnv:
    """Cloneable single-environment wrapper for parity, leakage proofs, and search."""

    def __init__(
        self,
        player_count: int = 4,
        board_layout: str | int = "variable",
        seed: int = 42,
        vp_to_win: int = DEFAULT_VP_TO_WIN,
        include_full: bool = True,
    ) -> None:
        self.player_count = int(player_count)
        self.board_layout = LAYOUT_TO_IDX[board_layout] if isinstance(board_layout, str) else int(board_layout)
        self.seed = int(seed)
        self.vp_to_win = int(vp_to_win)
        self.include_full = bool(include_full)
        self.bufs = EnvBuffers.allocate(1)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        rng = init_env_row(
            self.bufs.state_i16[0],
            np.int64(self.seed),
            self.player_count,
            self.board_layout,
            self.vp_to_win,
        )
        self.bufs.rng_state[0] = rng
        self.bufs.legal_counts[0] = np.int16(
            gen_legal_actions_row(self.bufs.state_i16[0], self.bufs.legal_actions[0])
        )
        return self.featurize(include_full=self.include_full)

    def clone(self) -> "SingleCatanEnv":
        other = SingleCatanEnv(
            player_count=self.player_count,
            board_layout=self.board_layout,
            seed=self.seed,
            vp_to_win=self.vp_to_win,
            include_full=self.include_full,
        )
        other.bufs = self.bufs.copy()
        return other

    @property
    def num_legal_actions(self) -> int:
        return int(self.bufs.legal_counts[0])

    @property
    def is_done(self) -> bool:
        return int(self.bufs.state_i16[0, S_OUTCOME]) != OUTCOME_ONGOING

    @property
    def acting_player(self) -> int:
        return int(get_current_actor(self.bufs.state_i16[0]))

    def get_ts_actions(self) -> list[dict[str, Any]]:
        cnt = int(self.bufs.legal_counts[0])
        return [decode_action_to_ts(self.bufs.legal_actions[0, k]) for k in range(cnt)]

    def extract_state(self) -> dict[str, Any]:
        return extract_state_snapshot(self.bufs.state_i16[0], int(self.bufs.rng_state[0]))

    def assert_invariants(self) -> None:
        assert_invariants_row(self.bufs.state_i16[0])

    def featurize(self, include_full: bool | None = None) -> dict[str, Any]:
        use_full = self.include_full if include_full is None else bool(include_full)
        k = max(1, int(self.bufs.legal_counts[0]))
        pub_b = featurize_public_batch(self.bufs, max_k=k)
        obs: dict[str, Any] = {key: val[0] for key, val in pub_b.items() if key != "legal_counts"}
        obs["legal_count"] = int(self.bufs.legal_counts[0])
        obs["acting_player"] = self.acting_player
        if use_full:
            full_b = featurize_full_batch(self.bufs)
            obs["full"] = {key: val[0] for key, val in full_b.items()}
        return obs

    def step(
        self, action_idx: int, validate: bool = True, encode: bool = True
    ) -> tuple[dict[str, Any] | None, bool, int]:
        st = self.bufs.state_i16[0]
        actor = int(get_current_actor(st))
        new_rng, ok = apply_action_row(
            st, self.bufs.rng_state[0], actor, self.bufs.legal_actions[0, action_idx], validate
        )
        if not ok:
            raise ValueError(f"Illegal action index {action_idx} for actor {actor}")
        self.bufs.rng_state[0] = new_rng
        self.bufs.legal_counts[0] = np.int16(gen_legal_actions_row(st, self.bufs.legal_actions[0]))
        done = int(st[S_OUTCOME]) != OUTCOME_ONGOING
        winner = int(st[S_WINNER])
        if not encode:
            return None, done, winner
        return self.featurize(include_full=self.include_full), done, winner
