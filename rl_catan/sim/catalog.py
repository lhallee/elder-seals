"""Static game catalog, frozen persistent IDs, and precomputed 19-hex / 54-vertex /
72-edge / 9-harbor planar topology tables for Isles of Casco (100.0% mechanically
isomorphic to official Base 3-4 Player 5th Edition Catan).

Matches `docs/catan/CATAN_RULES_SPEC.md`, `tests/catan/canonical-catan-5e.json`,
`src/catan/engine/persistentIds.ts`, and `src/catan/engine/board.ts` 1:1.
"""

from __future__ import annotations

from collections import deque
import numpy as np

# ---------------------------------------------------------------------------
# Frozen Schema & Core Rule Constants
# ---------------------------------------------------------------------------

PERSISTENT_ID_SCHEMA_VERSION: int = 1

NUM_HEXES: int = 19
NUM_VERTICES: int = 54
NUM_EDGES: int = 72
NUM_HARBORS: int = 9
NUM_RESOURCES: int = 5
NUM_TERRAINS: int = 6
NUM_DEV_TYPES: int = 5
MAX_PLAYERS: int = 4

BANK_SUPPLY_PER_RESOURCE: int = 19
MAX_ROADS_PER_PLAYER: int = 15
MAX_OUTPOSTS_PER_PLAYER: int = 5
MAX_CITIES_PER_PLAYER: int = 4
DEV_DECK_SIZE: int = 25
DEFAULT_VP_TO_WIN: int = 10
SEVEN_DISCARD_THRESHOLD: int = 7
LONGEST_ROAD_MIN_LENGTH: int = 5
LONGEST_ROAD_VP: int = 2
LARGEST_ARMY_MIN_KNIGHTS: int = 3
LARGEST_ARMY_VP: int = 2
MAX_DOMESTIC_TRADE_OFFERS_PER_TURN: int = 4

# ---------------------------------------------------------------------------
# Frozen Theme-Agnostic Persistent IDs & Canonical Engine IDs
# ---------------------------------------------------------------------------

HEX_PERSISTENT_IDS: tuple[str, ...] = tuple(f"H{i:02d}" for i in range(NUM_HEXES))
VERTEX_PERSISTENT_IDS: tuple[str, ...] = tuple(f"V{i:02d}" for i in range(NUM_VERTICES))
EDGE_PERSISTENT_IDS: tuple[str, ...] = tuple(f"E{i:02d}" for i in range(NUM_EDGES))
HARBOR_PERSISTENT_IDS: tuple[str, ...] = tuple(f"P{i}" for i in range(NUM_HARBORS))
RESOURCE_PERSISTENT_IDS: tuple[str, ...] = tuple(f"RES{i}" for i in range(NUM_RESOURCES))
DEV_PERSISTENT_IDS: tuple[str, ...] = tuple(f"DEV{i}" for i in range(NUM_DEV_TYPES))
PLAYER_PERSISTENT_IDS: tuple[str, ...] = tuple(f"PL{i}" for i in range(MAX_PLAYERS))

RESOURCE_IDS: tuple[str, ...] = ("timber", "granite", "wool", "wheat", "iron")
RESOURCE_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(RESOURCE_IDS)}
RES_TIMBER: int = 0
RES_GRANITE: int = 1
RES_WOOL: int = 2
RES_WHEAT: int = 3
RES_IRON: int = 4
RES_PAD: int = 5

TERRAIN_IDS: tuple[str, ...] = ("timber", "granite", "wool", "wheat", "iron", "barren")
TERRAIN_TO_IDX: dict[str, int] = {t: i for i, t in enumerate(TERRAIN_IDS)}
TERRAIN_BARREN: int = 5

HARBOR_TYPE_IDS: tuple[str, ...] = ("generic", "timber", "granite", "wool", "wheat", "iron")
HARBOR_TYPE_TO_IDX: dict[str, int] = {h: i for i, h in enumerate(HARBOR_TYPE_IDS)}
HARBOR_GENERIC: int = 0
HARBOR_NONE: int = 6  # Categorical embedding pad/none index

DEV_TYPE_IDS: tuple[str, ...] = (
    "coast_guard",       # DEV0 (Knight, 14)
    "maritime_charter",  # DEV1 (VP, 5)
    "road_works",        # DEV2 (Road Building, 2)
    "bountiful_catch",   # DEV3 (Year of Plenty, 2)
    "harbor_monopoly",   # DEV4 (Monopoly, 2)
)
DEV_TYPE_TO_IDX: dict[str, int] = {d: i for i, d in enumerate(DEV_TYPE_IDS)}
DEV_COAST_GUARD: int = 0
DEV_MARITIME_CHARTER: int = 1
DEV_ROAD_WORKS: int = 2
DEV_BOUNTIFUL_CATCH: int = 3
DEV_HARBOR_MONOPOLY: int = 4
DEV_PAD: int = 5

DEV_DECK_COUNTS = np.array([14, 5, 2, 2, 2], dtype=np.int16)
TERRAIN_POOL_COUNTS = np.array([4, 3, 4, 4, 3, 1], dtype=np.int16)

# Unshuffled canonical pools matching CATAN_RULES_SPEC.md Section 4.3
INITIAL_TERRAIN_POOL = np.array(
    [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5],
    dtype=np.int16,
)
INITIAL_HARBOR_POOL = np.array([0, 0, 0, 0, 1, 2, 3, 4, 5], dtype=np.int16)
INITIAL_DEV_DECK_POOL = np.array(
    [0] * 14 + [1] * 5 + [2] * 2 + [3] * 2 + [4] * 2,
    dtype=np.int16,
)

# Official A..R spiral token sequence
SPIRAL_ALPHA_TOKENS = np.array(
    [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11],
    dtype=np.int16,
)

# Probability pips indexed by dice sum 0..12
NUMBER_PIPS = np.array([0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1], dtype=np.int16)
NUMBER_PROBS = (NUMBER_PIPS.astype(np.float32) / np.float32(36.0)).astype(np.float32)

# Build / buy costs: [timber, granite, wool, wheat, iron]
COST_ROAD = np.array([1, 1, 0, 0, 0], dtype=np.int16)
COST_OUTPOST = np.array([1, 1, 1, 1, 0], dtype=np.int16)
COST_CITY = np.array([0, 0, 0, 2, 3], dtype=np.int16)
COST_DEV = np.array([0, 0, 1, 1, 1], dtype=np.int16)

# Building types on vertices
BLDG_NONE: int = 0
BLDG_OUTPOST: int = 1
BLDG_CITY: int = 2

# Board layouts
LAYOUT_BEGINNER: int = 0
LAYOUT_VARIABLE: int = 1
LAYOUT_IDS: tuple[str, ...] = ("beginner", "variable")
LAYOUT_TO_IDX: dict[str, int] = {"beginner": LAYOUT_BEGINNER, "variable": LAYOUT_VARIABLE}

# Top-level FSM phases
PHASE_SETUP_1: int = 0
PHASE_SETUP_2: int = 1
PHASE_PRE_ROLL: int = 2
PHASE_MAIN: int = 3
PHASE_FINISHED: int = 4
PHASE_IDS: tuple[str, ...] = (
    "setup_round_1",
    "setup_round_2",
    "pre_roll",
    "main",
    "finished",
)
PHASE_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(PHASE_IDS)}

# Pending prompt kinds
PROMPT_NONE: int = 0
PROMPT_SETUP_OUTPOST: int = 1
PROMPT_SETUP_ROAD: int = 2
PROMPT_DISCARD_SEVEN: int = 3
PROMPT_MOVE_ROBBER: int = 4
PROMPT_STEAL_RESOURCE: int = 5
PROMPT_ROAD_BUILDING: int = 6
PROMPT_YEAR_OF_PLENTY: int = 7
PROMPT_TRADE_RESPONSE: int = 8
PROMPT_TRADE_CONFIRM: int = 9
PROMPT_KIND_IDS: tuple[str, ...] = (
    "none",
    "setup_outpost",
    "setup_road",
    "discard_seven",
    "move_robber",
    "steal_resource",
    "road_building",
    "year_of_plenty",
    "trade_response",
    "trade_confirm",
)
PROMPT_KIND_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(PROMPT_KIND_IDS)}
NUM_PROMPT_KINDS: int = len(PROMPT_KIND_IDS)  # 10

# Outcome codes
OUTCOME_ONGOING: int = 0
OUTCOME_WON: int = 1
OUTCOME_TRUNCATED: int = 2

# 24 Canonical Action Types (exact Section 9.1 union)
ACT_PLACE_SETUP_OUTPOST: int = 0
ACT_PLACE_SETUP_ROAD: int = 1
ACT_ROLL_DICE: int = 2
ACT_DISCARD_RESOURCE: int = 3
ACT_MOVE_ROBBER: int = 4
ACT_STEAL_RESOURCE: int = 5
ACT_MARITIME_TRADE: int = 6
ACT_PROPOSE_TRADE: int = 7
ACT_ACCEPT_TRADE: int = 8
ACT_DECLINE_TRADE: int = 9
ACT_COUNTER_TRADE: int = 10
ACT_CONFIRM_TRADE: int = 11
ACT_CANCEL_TRADE: int = 12
ACT_BUILD_ROAD: int = 13
ACT_BUILD_OUTPOST: int = 14
ACT_BUILD_CITY: int = 15
ACT_BUY_DEV_CARD: int = 16
ACT_PLAY_COAST_GUARD: int = 17
ACT_PLAY_ROAD_WORKS: int = 18
ACT_PLACE_ROAD_BUILDING_ROAD: int = 19
ACT_PLAY_BOUNTIFUL_CATCH: int = 20
ACT_TAKE_YEAR_OF_PLENTY_RESOURCE: int = 21
ACT_PLAY_HARBOR_MONOPOLY: int = 22
ACT_END_TURN: int = 23

ACTION_TYPE_IDS: tuple[str, ...] = (
    "place_setup_outpost",
    "place_setup_road",
    "roll_dice",
    "discard_resource",
    "move_robber",
    "steal_resource",
    "maritime_trade",
    "propose_trade",
    "accept_trade",
    "decline_trade",
    "counter_trade",
    "confirm_trade",
    "cancel_trade",
    "build_road",
    "build_outpost",
    "build_city",
    "buy_dev_card",
    "play_coast_guard",
    "play_road_works",
    "place_road_building_road",
    "play_bountiful_catch",
    "take_year_of_plenty_resource",
    "play_harbor_monopoly",
    "end_turn",
)
ACTION_TYPE_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(ACTION_TYPE_IDS)}
NUM_ACTION_TYPES: int = len(ACTION_TYPE_IDS)  # 24
ACTION_TYPE_PAD: int = NUM_ACTION_TYPES

# Pad indices for categorical embeddings
HEX_PAD: int = NUM_HEXES        # 19
VERTEX_PAD: int = NUM_VERTICES  # 54
EDGE_PAD: int = NUM_EDGES       # 72
PLAYER_REL_PAD: int = MAX_PLAYERS  # 4

# ---------------------------------------------------------------------------
# Exact Pointy-Top 19-Hex, 54-Vertex, 72-Edge, 9-Harbor Planar Topology
# ---------------------------------------------------------------------------

_CORNER_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, -2),   # 0: N
    (1, -1),   # 1: NE
    (1, 1),    # 2: SE
    (0, 2),    # 3: S
    (-1, 1),   # 4: SW
    (-1, -1),  # 5: NW
)

_HEX_DIR_OFFSETS: tuple[tuple[int, int], ...] = (
    (1, -1),   # 0: NE
    (1, 0),    # 1: E
    (0, 1),    # 2: SE
    (-1, 1),   # 3: SW
    (-1, 0),   # 4: W
    (0, -1),   # 5: NW
)

_SIDE_NAME_TO_DIR: dict[str, int] = {
    "NE": 0,
    "E": 1,
    "SE": 2,
    "SW": 3,
    "W": 4,
    "NW": 5,
}

# Locked P0..P8 harbor specs: (hexIndex, sideName, seaHexQ, seaHexR, beginnerTypeName)
# Official 5e clockwise sea-frame harbors from P0 (H00 NW):
# [generic, wheat, iron, generic, wool, generic, generic, granite, timber]
_HARBOR_SPECS: tuple[tuple[int, str, int, int, str], ...] = (
    (0, "NW", 0, -3, "generic"),
    (1, "NE", 2, -3, "wheat"),
    (6, "NE", 3, -2, "iron"),
    (11, "E", 3, 0, "generic"),
    (15, "SE", 1, 2, "wool"),
    (17, "SE", -1, 3, "generic"),
    (16, "SW", -3, 3, "generic"),
    (12, "W", -3, 1, "granite"),
    (3, "W", -2, -1, "timber"),
)


def _build_topology() -> dict[str, np.ndarray]:
    # 1. 19 hexes sorted by (r, q) ascending
    hex_qr_list: list[tuple[int, int]] = []
    for r in range(-2, 3):
        for q in range(-2, 3):
            s = -q - r
            if -2 <= s <= 2:
                hex_qr_list.append((q, r))
    hex_qr_list.sort(key=lambda qr: (qr[1], qr[0]))
    assert len(hex_qr_list) == NUM_HEXES
    qr_to_hex = {qr: i for i, qr in enumerate(hex_qr_list)}

    # 2. 54 unique vertices on exact integer lattice sorted by (vy, vx) ascending
    v_set: set[tuple[int, int]] = set()
    for q, r in hex_qr_list:
        cx, cy = 2 * q + r, 3 * r
        for dx, dy in _CORNER_OFFSETS:
            v_set.add((cx + dx, cy + dy))
    v_list = sorted(v_set, key=lambda xy: (xy[1], xy[0]))
    assert len(v_list) == NUM_VERTICES
    xy_to_v = {xy: i for i, xy in enumerate(v_list)}

    # 3. Hex vertices & 72 unique edges sorted by (vMin, vMax)
    hex_vertices = np.empty((NUM_HEXES, 6), dtype=np.int16)
    e_set: set[tuple[int, int]] = set()
    for h_idx, (q, r) in enumerate(hex_qr_list):
        cx, cy = 2 * q + r, 3 * r
        corners = [xy_to_v[(cx + dx, cy + dy)] for dx, dy in _CORNER_OFFSETS]
        hex_vertices[h_idx] = corners
        for c in range(6):
            u, w = corners[c], corners[(c + 1) % 6]
            e_set.add((u, w) if u < w else (w, u))
    e_list = sorted(e_set)
    assert len(e_list) == NUM_EDGES
    pair_to_e = {pair: i for i, pair in enumerate(e_list)}

    hex_edges = np.empty((NUM_HEXES, 6), dtype=np.int16)
    hex_neighbors = np.full((NUM_HEXES, 6), -1, dtype=np.int16)
    hex_neighbor_deg = np.zeros(NUM_HEXES, dtype=np.int16)
    for h_idx, (q, r) in enumerate(hex_qr_list):
        for d in range(6):
            u = int(hex_vertices[h_idx, d])
            w = int(hex_vertices[h_idx, (d + 1) % 6])
            hex_edges[h_idx, d] = pair_to_e[(u, w) if u < w else (w, u)]
            dq, dr = _HEX_DIR_OFFSETS[d]
            nb = qr_to_hex.get((q + dq, r + dr))
            if nb is not None:
                hex_neighbors[h_idx, hex_neighbor_deg[h_idx]] = nb
                hex_neighbor_deg[h_idx] += 1

    # Hex-hex cube distance (19x19) and adjacency matrix (19x19)
    hex_qr = np.array(hex_qr_list, dtype=np.int16)
    hex_dist = np.zeros((NUM_HEXES, NUM_HEXES), dtype=np.int16)
    hex_adj_matrix = np.zeros((NUM_HEXES, NUM_HEXES), dtype=np.int16)
    for i in range(NUM_HEXES):
        qi, ri = int(hex_qr[i, 0]), int(hex_qr[i, 1])
        si = -qi - ri
        for j in range(NUM_HEXES):
            qj, rj = int(hex_qr[j, 0]), int(hex_qr[j, 1])
            sj = -qj - rj
            d = (abs(qi - qj) + abs(ri - rj) + abs(si - sj)) // 2
            hex_dist[i, j] = d
            if d == 1:
                hex_adj_matrix[i, j] = 1

    # Vertex adjacencies (sorted ascending to match canonical-catan-5e.json)
    v_adj_v_sets: list[set[int]] = [set() for _ in range(NUM_VERTICES)]
    v_inc_e_sets: list[set[int]] = [set() for _ in range(NUM_VERTICES)]
    v_adj_h_sets: list[set[int]] = [set() for _ in range(NUM_VERTICES)]
    e_adj_h_sets: list[set[int]] = [set() for _ in range(NUM_EDGES)]

    for e_idx, (u, w) in enumerate(e_list):
        v_adj_v_sets[u].add(w)
        v_adj_v_sets[w].add(u)
        v_inc_e_sets[u].add(e_idx)
        v_inc_e_sets[w].add(e_idx)

    for h_idx in range(NUM_HEXES):
        for c in range(6):
            v_adj_h_sets[int(hex_vertices[h_idx, c])].add(h_idx)
            e_adj_h_sets[int(hex_edges[h_idx, c])].add(h_idx)

    vertex_adj_v = np.full((NUM_VERTICES, 3), -1, dtype=np.int16)
    vertex_adj_v_deg = np.zeros(NUM_VERTICES, dtype=np.int16)
    vertex_inc_e = np.full((NUM_VERTICES, 3), -1, dtype=np.int16)
    vertex_inc_e_deg = np.zeros(NUM_VERTICES, dtype=np.int16)
    vertex_adj_h = np.full((NUM_VERTICES, 3), -1, dtype=np.int16)
    vertex_adj_h_deg = np.zeros(NUM_VERTICES, dtype=np.int16)

    for v in range(NUM_VERTICES):
        av = sorted(v_adj_v_sets[v])
        vertex_adj_v_deg[v] = len(av)
        for k, nb in enumerate(av):
            vertex_adj_v[v, k] = nb
        ie = sorted(v_inc_e_sets[v])
        vertex_inc_e_deg[v] = len(ie)
        for k, e in enumerate(ie):
            vertex_inc_e[v, k] = e
        ah = sorted(v_adj_h_sets[v])
        vertex_adj_h_deg[v] = len(ah)
        for k, h in enumerate(ah):
            vertex_adj_h[v, k] = h

    # Vertex-vertex all-pairs shortest path (54x54) and adjacency matrix (54x54)
    vertex_all_pairs_dist = np.full((NUM_VERTICES, NUM_VERTICES), 99, dtype=np.int16)
    vertex_adj_matrix = np.zeros((NUM_VERTICES, NUM_VERTICES), dtype=np.int16)
    for src in range(NUM_VERTICES):
        vertex_all_pairs_dist[src, src] = 0
        q_bfs: deque[int] = deque([src])
        while q_bfs:
            cur = q_bfs.popleft()
            cd = int(vertex_all_pairs_dist[src, cur])
            for k in range(int(vertex_adj_v_deg[cur])):
                nb = int(vertex_adj_v[cur, k])
                if cur == src:
                    vertex_adj_matrix[src, nb] = 1
                if vertex_all_pairs_dist[src, nb] > cd + 1:
                    vertex_all_pairs_dist[src, nb] = cd + 1
                    q_bfs.append(nb)

    # Edge tables
    edge_vertices = np.array(e_list, dtype=np.int16)
    edge_adj_h = np.full((NUM_EDGES, 2), -1, dtype=np.int16)
    edge_adj_h_deg = np.zeros(NUM_EDGES, dtype=np.int16)
    edge_is_coastal = np.zeros(NUM_EDGES, dtype=np.int16)
    edge_adj_e = np.full((NUM_EDGES, 4), -1, dtype=np.int16)
    edge_adj_e_deg = np.zeros(NUM_EDGES, dtype=np.int16)

    for e_idx in range(NUM_EDGES):
        ah = sorted(e_adj_h_sets[e_idx])
        edge_adj_h_deg[e_idx] = len(ah)
        for k, h in enumerate(ah):
            edge_adj_h[e_idx, k] = h
        if len(ah) == 1:
            edge_is_coastal[e_idx] = 1
        u, w = int(edge_vertices[e_idx, 0]), int(edge_vertices[e_idx, 1])
        ae = sorted((v_inc_e_sets[u] | v_inc_e_sets[w]) - {e_idx})
        edge_adj_e_deg[e_idx] = len(ae)
        for k, ne in enumerate(ae):
            edge_adj_e[e_idx, k] = ne

    # Harbors P0..P8
    harbor_hex = np.empty(NUM_HARBORS, dtype=np.int16)
    harbor_edge = np.empty(NUM_HARBORS, dtype=np.int16)
    harbor_vertices = np.empty((NUM_HARBORS, 2), dtype=np.int16)
    beginner_harbor_type = np.empty(NUM_HARBORS, dtype=np.int16)
    vertex_harbor_idx = np.full(NUM_VERTICES, -1, dtype=np.int16)
    edge_harbor_idx = np.full(NUM_EDGES, -1, dtype=np.int16)

    for p_idx, (h_idx, side_name, _sq, _sr, btype) in enumerate(_HARBOR_SPECS):
        d = _SIDE_NAME_TO_DIR[side_name]
        e_idx = int(hex_edges[h_idx, d])
        u, w = int(edge_vertices[e_idx, 0]), int(edge_vertices[e_idx, 1])
        harbor_hex[p_idx] = h_idx
        harbor_edge[p_idx] = e_idx
        harbor_vertices[p_idx, 0] = u
        harbor_vertices[p_idx, 1] = w
        beginner_harbor_type[p_idx] = HARBOR_TYPE_TO_IDX[btype]
        vertex_harbor_idx[u] = p_idx
        vertex_harbor_idx[w] = p_idx
        edge_harbor_idx[e_idx] = p_idx

    return {
        "hex_qr": hex_qr,
        "hex_vertices": hex_vertices,
        "hex_edges": hex_edges,
        "hex_neighbors": hex_neighbors,
        "hex_neighbor_deg": hex_neighbor_deg,
        "hex_dist": hex_dist,
        "hex_adj_matrix": hex_adj_matrix,
        "vertex_lattice": np.array(v_list, dtype=np.int16),
        "vertex_adj_v": vertex_adj_v,
        "vertex_adj_v_deg": vertex_adj_v_deg,
        "vertex_inc_e": vertex_inc_e,
        "vertex_inc_e_deg": vertex_inc_e_deg,
        "vertex_adj_h": vertex_adj_h,
        "vertex_adj_h_deg": vertex_adj_h_deg,
        "vertex_harbor_idx": vertex_harbor_idx,
        "vertex_all_pairs_dist": vertex_all_pairs_dist,
        "vertex_adj_matrix": vertex_adj_matrix,
        "edge_vertices": edge_vertices,
        "edge_adj_h": edge_adj_h,
        "edge_adj_h_deg": edge_adj_h_deg,
        "edge_is_coastal": edge_is_coastal,
        "edge_harbor_idx": edge_harbor_idx,
        "edge_adj_e": edge_adj_e,
        "edge_adj_e_deg": edge_adj_e_deg,
        "harbor_hex": harbor_hex,
        "harbor_edge": harbor_edge,
        "harbor_vertices": harbor_vertices,
        "beginner_harbor_type": beginner_harbor_type,
    }


_TOPO = _build_topology()

HEX_QR: np.ndarray = _TOPO["hex_qr"]
HEX_VERTICES: np.ndarray = _TOPO["hex_vertices"]
HEX_EDGES: np.ndarray = _TOPO["hex_edges"]
HEX_NEIGHBORS: np.ndarray = _TOPO["hex_neighbors"]
HEX_NEIGHBOR_DEG: np.ndarray = _TOPO["hex_neighbor_deg"]
HEX_DIST: np.ndarray = _TOPO["hex_dist"]
HEX_ADJ_MATRIX: np.ndarray = _TOPO["hex_adj_matrix"]

VERTEX_LATTICE: np.ndarray = _TOPO["vertex_lattice"]
VERTEX_ADJ_V: np.ndarray = _TOPO["vertex_adj_v"]
VERTEX_ADJ_V_DEG: np.ndarray = _TOPO["vertex_adj_v_deg"]
VERTEX_INC_E: np.ndarray = _TOPO["vertex_inc_e"]
VERTEX_INC_E_DEG: np.ndarray = _TOPO["vertex_inc_e_deg"]
VERTEX_ADJ_H: np.ndarray = _TOPO["vertex_adj_h"]
VERTEX_ADJ_H_DEG: np.ndarray = _TOPO["vertex_adj_h_deg"]
VERTEX_HARBOR_IDX: np.ndarray = _TOPO["vertex_harbor_idx"]
VERTEX_ALL_PAIRS_DIST: np.ndarray = _TOPO["vertex_all_pairs_dist"]
VERTEX_ADJ_MATRIX: np.ndarray = _TOPO["vertex_adj_matrix"]

EDGE_VERTICES: np.ndarray = _TOPO["edge_vertices"]
EDGE_ADJ_H: np.ndarray = _TOPO["edge_adj_h"]
EDGE_ADJ_H_DEG: np.ndarray = _TOPO["edge_adj_h_deg"]
EDGE_IS_COASTAL: np.ndarray = _TOPO["edge_is_coastal"]
EDGE_HARBOR_IDX: np.ndarray = _TOPO["edge_harbor_idx"]
EDGE_ADJ_E: np.ndarray = _TOPO["edge_adj_e"]
EDGE_ADJ_E_DEG: np.ndarray = _TOPO["edge_adj_e_deg"]

HARBOR_HEX: np.ndarray = _TOPO["harbor_hex"]
HARBOR_EDGE: np.ndarray = _TOPO["harbor_edge"]
HARBOR_VERTICES: np.ndarray = _TOPO["harbor_vertices"]
BEGINNER_HARBOR_TYPE: np.ndarray = _TOPO["beginner_harbor_type"]

# Exact Beginner Board (Section 4.2)
BEGINNER_ROBBER_HEX: int = 9
BEGINNER_HEX_TERRAIN = np.array(
    [
        RES_IRON, RES_WOOL, RES_TIMBER,                                  # r = -2 (H00..H02)
        RES_WHEAT, RES_GRANITE, RES_WOOL, RES_GRANITE,                   # r = -1 (H03..H06)
        RES_WHEAT, RES_TIMBER, TERRAIN_BARREN, RES_TIMBER, RES_IRON,     # r =  0 (H07..H11)
        RES_TIMBER, RES_IRON, RES_WHEAT, RES_WOOL,                       # r = +1 (H12..H15)
        RES_GRANITE, RES_WHEAT, RES_WOOL,                                # r = +2 (H16..H18)
    ],
    dtype=np.int16,
)
BEGINNER_HEX_TOKEN = np.array(
    [
        10, 2, 9,
        12, 6, 4, 10,
        9, 11, 0, 3, 8,
        8, 3, 4, 5,
        5, 6, 11,
    ],
    dtype=np.int16,
)

# Exact 6 CCW inward spiral orders starting from corners (H00, H07, H16, H18, H11, H02)
SPIRAL_ORDERS = np.array(
    [
        [0, 3, 7, 12, 16, 17, 18, 15, 11, 6, 2, 1, 4, 8, 13, 14, 10, 5, 9],
        [7, 12, 16, 17, 18, 15, 11, 6, 2, 1, 0, 3, 8, 13, 14, 10, 5, 4, 9],
        [16, 17, 18, 15, 11, 6, 2, 1, 0, 3, 7, 12, 13, 14, 10, 5, 4, 8, 9],
        [18, 15, 11, 6, 2, 1, 0, 3, 7, 12, 16, 17, 14, 10, 5, 4, 8, 13, 9],
        [11, 6, 2, 1, 0, 3, 7, 12, 16, 17, 18, 15, 10, 5, 4, 8, 13, 14, 9],
        [2, 1, 0, 3, 7, 12, 16, 17, 18, 15, 11, 6, 5, 4, 8, 13, 14, 10, 9],
    ],
    dtype=np.int16,
)

# Canonical single-resource trade pairs for RL compact domestic trade enumeration:
# 3 ratios: (1:1), (2:1), (1:2) across all 20 ordered (give_res, want_res) pairs with give != want -> 60 offers.
_RL_TRADE_OFFERS_LIST: list[tuple[int, int, int, int]] = []
for _g_amt, _w_amt in ((1, 1), (2, 1), (1, 2)):
    for _gr in range(NUM_RESOURCES):
        for _wr in range(NUM_RESOURCES):
            if _gr != _wr:
                _RL_TRADE_OFFERS_LIST.append((_gr, _g_amt, _wr, _w_amt))
RL_CANONICAL_TRADE_OFFERS = np.array(_RL_TRADE_OFFERS_LIST, dtype=np.int16)  # (60, 4)
