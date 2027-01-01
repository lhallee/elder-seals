"""Static game catalog, canonical ID tables, and precomputed graph topology
for Elder Seals — The Four Thresholds of Maine.

100% isomorphic to `src/engine/catalog.ts` and `src/engine/board.ts`.
All index orders match TypeScript declaration order verbatim.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Ordered ID Tuples (MUST match src/engine/catalog.ts verbatim)
# ---------------------------------------------------------------------------

TOWN_IDS: tuple[str, ...] = (
    "portland",
    "bangor",
    "eastport",
    "bar_harbor",
)

LOCATION_IDS: tuple[str, ...] = (
    # Portland (0..5)
    "union_station",
    "observatory_hill",
    "old_port_precinct",
    "portland_head_light",
    "custom_house_lodge",
    "munjoy_wharf",
    # Bangor (6..11)
    "kenduskeag_cafe",
    "sawmill_ruins",
    "cedar_chapel",
    "penobscot_inn",
    "timber_homestead",
    "caribou_bog",
    # Eastport (12..17)
    "quoddy_shipyard",
    "passamaquoddy_infirmary",
    "sardine_cannery",
    "old_sow_promenade",
    "tidewater_curios",
    "tidal_wharves",
    # Bar Harbor (18..23)
    "acadia_pines",
    "jordan_pond_lodge",
    "harbor_fish_market",
    "thunder_hole_wharf",
    "criterion_theater",
    "bass_harbor_light",
)

ROLE_IDS: tuple[str, ...] = (
    "investigator",
    "physician",
    "chauffeur",
    "slayer",
    "illusionist",
    "esotericist",
    "correspondent",
)

OLD_ONE_IDS: tuple[str, ...] = (
    "cthulhu",
    "azathoth",
    "atlach_nacha",
    "dagon",
    "hastur",
    "ithaqua",
    "nyarlathotep",
    "shub_niggurath",
    "shudde_mell",
    "tsathoggua",
    "yig",
    "yog_sothoth",
)

RELIC_IDS: tuple[str, ...] = (
    "beacon_lamp",
    "scrimshaw_idol",
    "granite_fetish",
    "bowdoin_folio",
    "granite_ward_stone",
    "mariners_sandglass",
    "fresnel_lens",
    "sigil_of_leng",
    "silver_harbor_key",
    "fog_bell_chime",
    "caulked_iron_box",
    "binnacle_mirror",
)

DIFFICULTY_IDS: tuple[str, ...] = (
    "introductory",
    "standard",
    "expert",
)

LOSS_REASONS: tuple[str, ...] = (
    "cthulhu_awakened",
    "no_cultists_in_supply",
    "no_shoggoths_in_supply",
    "player_deck_exhausted",
    "all_investigators_insane",
)

ACTION_TYPE_IDS: tuple[str, ...] = (
    "walk",                              # 0
    "take_bus",                          # 1
    "correspondent_bus_hop",             # 2
    "use_gate",                          # 3
    "defeat_cultist",                    # 4
    "defeat_shoggoth",                   # 5
    "give_clue",                         # 6
    "take_clue",                         # 7
    "give_relic",                        # 8
    "take_relic",                        # 9
    "seal_gate",                         # 10
    "esotericist_move_cultist",          # 11
    "esotericist_move_shoggoth",         # 12
    "esotericist_insane_move_cultists",  # 13
    "correspondent_insane_recover_clue", # 14
    "play_relic",                        # 15
    "end_actions",                       # 16
    "advance_draw",                      # 17
    "continue_after_dread_rising",       # 18
    "advance_summon",                    # 19
    "resolve_hand_limit_discard",        # 20
    "resolve_shoggoth_tie_break",        # 21
    "resolve_insane_sanctuary",          # 22
    "resolve_atlach_nacha",              # 23
    "resolve_shudde_mell",               # 24
    "resolve_tsathoggua",                # 25
    "resolve_folio_order",               # 26
)

PHASE_PROMPT_IDS: tuple[str, ...] = (
    "phase_actions",                         # 0
    "phase_draw",                            # 1
    "phase_summon",                          # 2
    "phase_game_over",                       # 3
    "prompt_hand_limit_discard",             # 4
    "prompt_shoggoth_tie_break",             # 5
    "prompt_insane_seal_sanctuary",          # 6
    "prompt_atlach_nacha_choice",            # 7
    "prompt_shudde_mell_loss",               # 8
    "prompt_tsathoggua_discard",             # 9
    "prompt_bowdoin_folio_order",            # 10
    "prompt_between_dread_rising",           # 11
    "prompt_insane_illusionist_must_play_relic",  # 12
    "prompt_between_summoning_cards",        # 13
    "prompt_post_summoning_window",          # 14
)

# Display Names for readable action labels
TOWN_NAMES: tuple[str, ...] = ("Portland", "Bangor", "Eastport", "Bar Harbor")
LOCATION_NAMES: tuple[str, ...] = (
    "Union Station", "Observatory Hill", "Old Port Precinct", "Portland Head Light",
    "Custom House Lodge", "Munjoy Wharf",
    "Kenduskeag Depot", "Old Sawmill", "Cedar Chapel", "Penobscot Inn",
    "Timber Homestead", "Caribou Bog",
    "Quoddy Salvage Yard", "Quoddy Infirmary", "Sardine Cannery", "Old Sow Seawall",
    "Tidewater Curios", "Tidal Wharves",
    "Acadia Pines", "Jordan Pond Lodge", "Harbor Market", "Thunder Hole Pier",
    "Criterion Theater", "Bass Harbor Light",
)
ROLE_NAMES: tuple[str, ...] = (
    "Harbor Detective", "Coastal Physician", "Timberland Driver", "Deepwater Harpooner",
    "Antiquarian Illusionist", "Lighthouse Keeper", "Gazette Correspondent",
)
OLD_ONE_NAMES: tuple[str, ...] = (
    "Cthulhu", "Azathoth", "Atlach-Nacha", "Dagon", "Hastur", "Ithaqua",
    "Nyarlathotep", "Shub-Niggurath", "Shudde M'ell", "Tsathoggua", "Yig", "Yog-Sothoth",
)
RELIC_NAMES: tuple[str, ...] = (
    "Keeper's Beacon Lamp", "Scrimshaw Idol", "Granite Sea-Fetish", "Bowdoin Folio",
    "Granite Ward Stone", "Mariner's Sandglass", "Abyssal Fresnel Lens", "Sigil of Leng",
    "Silver Lighthouse Key", "Chime of the Fog Bell", "Caulked Iron Strongbox", "Binnacle Mirror",
)

# Reverse Lookup Dicts
TOWN_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(TOWN_IDS)}
LOC_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(LOCATION_IDS)}
ROLE_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(ROLE_IDS)}
OLD_ONE_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(OLD_ONE_IDS)}
RELIC_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(RELIC_IDS)}
DIFF_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(DIFFICULTY_IDS)}
ACTION_TYPE_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(ACTION_TYPE_IDS)}
LOSS_TO_IDX: dict[str, int] = {k: i + 1 for i, k in enumerate(LOSS_REASONS)}

# ---------------------------------------------------------------------------
# Integer Constants (Numba-friendly)
# ---------------------------------------------------------------------------

NUM_TOWNS = 4
NUM_LOCS = 24
NUM_ROLES = 7
NUM_OLD_ONES = 12
NUM_RELICS = 12
NUM_ACTION_TYPES = 28  # 0..26 real + 27 pad

TOWN_PAD = 4
LOC_PAD = 24
ROLE_PAD = 7
OLD_ONE_UNREVEALED = 12
RELIC_PAD = 12
PLAYER_REL_PAD = 4
ACTION_TYPE_PAD = 27

# Roles
ROLE_INVESTIGATOR = 0
ROLE_PHYSICIAN = 1
ROLE_CHAUFFEUR = 2
ROLE_SLAYER = 3
ROLE_ILLUSIONIST = 4
ROLE_ESOTERICIST = 5
ROLE_CORRESPONDENT = 6

# Old Ones
OO_CTHULHU = 0
OO_AZATHOTH = 1
OO_ATLACH_NACHA = 2
OO_DAGON = 3
OO_HASTUR = 4
OO_ITHAQUA = 5
OO_NYARLATHOTEP = 6
OO_SHUB_NIGGURATH = 7
OO_SHUDDE_MELL = 8
OO_TSATHOGGUA = 9
OO_YIG = 10
OO_YOG_SOTHOTH = 11

# Relics
REL_BEACON_LAMP = 0
REL_SCRIMSHAW_IDOL = 1
REL_GRANITE_FETISH = 2
REL_BOWDOIN_FOLIO = 3
REL_GRANITE_WARD_STONE = 4
REL_MARINERS_SANDGLASS = 5
REL_FRESNEL_LENS = 6
REL_SIGIL_OF_LENG = 7
REL_SILVER_HARBOR_KEY = 8
REL_FOG_BELL_CHIME = 9
REL_CAULKED_IRON_BOX = 10
REL_BINNACLE_MIRROR = 11

# Action Types
ACT_WALK = 0
ACT_TAKE_BUS = 1
ACT_CORRESPONDENT_BUS_HOP = 2
ACT_USE_GATE = 3
ACT_DEFEAT_CULTIST = 4
ACT_DEFEAT_SHOGGOTH = 5
ACT_GIVE_CLUE = 6
ACT_TAKE_CLUE = 7
ACT_GIVE_RELIC = 8
ACT_TAKE_RELIC = 9
ACT_SEAL_GATE = 10
ACT_ESOTERICIST_MOVE_CULTIST = 11
ACT_ESOTERICIST_MOVE_SHOGGOTH = 12
ACT_ESOTERICIST_INSANE_MOVE_CULTISTS = 13
ACT_CORRESPONDENT_INSANE_RECOVER_CLUE = 14
ACT_PLAY_RELIC = 15
ACT_END_ACTIONS = 16
ACT_ADVANCE_DRAW = 17
ACT_CONTINUE_AFTER_DREAD_RISING = 18
ACT_ADVANCE_SUMMON = 19
ACT_RESOLVE_HAND_LIMIT_DISCARD = 20
ACT_RESOLVE_SHOGGOTH_TIE_BREAK = 21
ACT_RESOLVE_INSANE_SANCTUARY = 22
ACT_RESOLVE_ATLACH_NACHA = 23
ACT_RESOLVE_SHUDDE_MELL = 24
ACT_RESOLVE_TSATHOGGUA = 25
ACT_RESOLVE_FOLIO_ORDER = 26

# Phases
PHASE_ACTIONS = 0
PHASE_DRAW = 1
PHASE_SUMMON = 2
PHASE_GAME_OVER = 3

# Outcomes
OUTCOME_ONGOING = 0
OUTCOME_WON = 1
OUTCOME_LOST = 2

# Loss Reason Codes (0 = none/ongoing/won, 1..5 = LOSS_REASONS)
LOSS_NONE = 0
LOSS_CTHULHU = 1
LOSS_NO_CULTISTS = 2
LOSS_NO_SHOGGOTHS = 3
LOSS_DECK_EXHAUSTED = 4
LOSS_ALL_INSANE = 5

# Prompt Kinds (0 = none, 1..11 = prompts; phase_prompt_id = 3 + prompt_kind in 0..15)
PROMPT_NONE = 0
PROMPT_HAND_LIMIT = 1
PROMPT_SHOGGOTH_TIE_BREAK = 2
PROMPT_INSANE_SANCTUARY = 3
PROMPT_ATLACH_NACHA = 4
PROMPT_SHUDDE_MELL = 5
PROMPT_TSATHOGGUA = 6
PROMPT_BOWDOIN_FOLIO = 7
PROMPT_BETWEEN_DREAD_RISING = 8
PROMPT_INSANE_ILLUSIONIST_RELIC = 9
PROMPT_BETWEEN_SUMMONING = 10
PROMPT_POST_SUMMONING = 11

# Continuation Frame Kinds
CONT_DREAD_RISING_STEP = 1
CONT_PLACE_CULTISTS = 2
CONT_DAGON_GATES = 3
CONT_SHUB_NIGGURATH_DRAWS = 4
CONT_SHOGGOTH_MOVE_WAVE = 5
CONT_SANITY_ROLLS = 6
CONT_POST_DRAW_FINALIZE = 7
CONT_RESUME_SUMMONING_STEP = 8
CONT_FINISH_TURN = 9
CONT_CHECK_HAND_LIMIT = 10
CONT_POST_SANCTUARY_ARRIVAL = 11
CONT_RESUME_ATLACH_NACHA = 12

# Sanity Roll Reasons
SANITY_USE_GATE = 0
SANITY_RELIC_PLAY = 1
SANITY_ENTERED_SHOGGOTH = 2
SANITY_SHOGGOTH_ENTERED = 3
SANITY_DREAD_RISING = 4
SANITY_INSANE_SLAYER_EMPTY = 5

# Card ID Ranges (0..43 Clues, 44..55 Relics, 56..59 Dread Rising)
CLUE_CARD_BASE = 0
RELIC_CARD_BASE = 44
DREAD_CARD_BASE = 56
TOTAL_CULTIST_SUPPLY = 26
TOTAL_SHOGGOTH_SUPPLY = 3
STARTING_SANITY = 4
MAX_SANITY = 4
MAX_CULTISTS_PER_LOC = 3
START_LOC = 0  # union_station
SANCTUARY_LOCS = np.array([8, 13], dtype=np.int32)  # cedar_chapel, passamaquoddy_infirmary

# ---------------------------------------------------------------------------
# Static NumPy Lookup Tables (Passed Directly into Numba @njit Functions)
# ---------------------------------------------------------------------------

# Location -> Town (0..3)
LOC_TOWN = np.array([i // 6 for i in range(24)], dtype=np.int32)

# Gate Location per Town
GATE_LOCS = np.array([3, 7, 13, 23], dtype=np.int32)
LOC_IS_GATE = np.zeros(24, dtype=np.int8)
LOC_IS_GATE[GATE_LOCS] = 1

# Bus Stops
BUS_STOP_LOCS = np.array([0, 5, 9, 14, 20], dtype=np.int32)
LOC_IS_BUS_STOP = np.zeros(24, dtype=np.int8)
LOC_IS_BUS_STOP[BUS_STOP_LOCS] = 1

# Sanctuaries
LOC_IS_SANCTUARY = np.zeros(24, dtype=np.int8)
LOC_IS_SANCTUARY[SANCTUARY_LOCS] = 1

# Shoggoth Move Icon on Summoning Card (exact 8: 2 per town)
LOC_HAS_SHOGGOTH_ICON = np.zeros(24, dtype=np.int8)
for _loc_name in (
    "observatory_hill",
    "custom_house_lodge",
    "penobscot_inn",
    "caribou_bog",
    "tidewater_curios",
    "tidal_wharves",
    "acadia_pines",
    "jordan_pond_lodge",
):
    LOC_HAS_SHOGGOTH_ICON[LOC_TO_IDX[_loc_name]] = 1

# Town Connectivity Matrix (4x4): Portland<->(Bangor, Eastport), Bar Harbor<->(Bangor, Eastport)
TOWN_CONNECTED = np.array(
    [
        [0, 1, 1, 0],  # portland
        [1, 0, 0, 1],  # bangor
        [1, 0, 0, 1],  # eastport
        [0, 1, 1, 0],  # bar_harbor
    ],
    dtype=np.int8,
)

# Exact 31 Undirected Edges in RAW_EDGES order (matching catalog.ts verbatim!)
_RAW_EDGES: tuple[tuple[str, str], ...] = (
    # Portland intra-town (8)
    ("union_station", "observatory_hill"),
    ("observatory_hill", "old_port_precinct"),
    ("observatory_hill", "portland_head_light"),
    ("old_port_precinct", "portland_head_light"),
    ("old_port_precinct", "custom_house_lodge"),
    ("old_port_precinct", "munjoy_wharf"),
    ("portland_head_light", "custom_house_lodge"),
    ("custom_house_lodge", "munjoy_wharf"),
    # Bangor intra-town (6)
    ("kenduskeag_cafe", "cedar_chapel"),
    ("sawmill_ruins", "cedar_chapel"),
    ("cedar_chapel", "timber_homestead"),
    ("cedar_chapel", "penobscot_inn"),
    ("penobscot_inn", "timber_homestead"),
    ("timber_homestead", "caribou_bog"),
    # Eastport intra-town (6)
    ("quoddy_shipyard", "tidewater_curios"),
    ("passamaquoddy_infirmary", "tidewater_curios"),
    ("passamaquoddy_infirmary", "sardine_cannery"),
    ("sardine_cannery", "tidewater_curios"),
    ("sardine_cannery", "old_sow_promenade"),
    ("old_sow_promenade", "tidal_wharves"),
    # Bar Harbor intra-town (7)
    ("acadia_pines", "jordan_pond_lodge"),
    ("acadia_pines", "harbor_fish_market"),
    ("jordan_pond_lodge", "harbor_fish_market"),
    ("harbor_fish_market", "thunder_hole_wharf"),
    ("harbor_fish_market", "criterion_theater"),
    ("thunder_hole_wharf", "bass_harbor_light"),
    ("criterion_theater", "bass_harbor_light"),
    # Cross-town routes (4)
    ("union_station", "kenduskeag_cafe"),
    ("munjoy_wharf", "quoddy_shipyard"),
    ("tidal_wharves", "acadia_pines"),
    ("caribou_bog", "jordan_pond_lodge"),
)

MAX_DEGREE = 6
ADJ_LIST = np.full((24, MAX_DEGREE), -1, dtype=np.int32)
ADJ_DEG = np.zeros(24, dtype=np.int32)
ADJ_MATRIX = np.zeros((24, 24), dtype=np.int8)

for _u_name, _v_name in _RAW_EDGES:
    _u = LOC_TO_IDX[_u_name]
    _v = LOC_TO_IDX[_v_name]
    ADJ_LIST[_u, ADJ_DEG[_u]] = _v
    ADJ_DEG[_u] += 1
    ADJ_LIST[_v, ADJ_DEG[_v]] = _u
    ADJ_DEG[_v] += 1
    ADJ_MATRIX[_u, _v] = 1
    ADJ_MATRIX[_v, _u] = 1

# Precomputed All-Pairs Shortest Path Distances (24x24, unweighted BFS)
ALL_PAIRS_DIST = np.full((24, 24), 99, dtype=np.int32)
for _src in range(24):
    ALL_PAIRS_DIST[_src, _src] = 0
    _queue = [_src]
    _head = 0
    while _head < len(_queue):
        _cur = _queue[_head]
        _head += 1
        _d = ALL_PAIRS_DIST[_src, _cur]
        for _k in range(ADJ_DEG[_cur]):
            _nb = int(ADJ_LIST[_cur, _k])
            if ALL_PAIRS_DIST[_src, _nb] > _d + 1:
                ALL_PAIRS_DIST[_src, _nb] = _d + 1
                _queue.append(_nb)

# Precomputed Canonical Walk Options (exact order of board.ts getWalkOptions!)
# Mode 0: one, Mode 1: one_or_two, Mode 2: exactly_two
MAX_WALK_OPTS = 16
WALK_OPT_TO = np.full((3, 24, MAX_WALK_OPTS), -1, dtype=np.int32)
WALK_OPT_VIA = np.full((3, 24, MAX_WALK_OPTS), -1, dtype=np.int32)
WALK_OPT_COUNT = np.zeros((3, 24), dtype=np.int32)

for _from in range(24):
    # Mode 0: one
    _cnt = 0
    for _k in range(ADJ_DEG[_from]):
        _to = int(ADJ_LIST[_from, _k])
        WALK_OPT_TO[0, _from, _cnt] = _to
        WALK_OPT_VIA[0, _from, _cnt] = -1
        _cnt += 1
    WALK_OPT_COUNT[0, _from] = _cnt

    # Mode 1: one_or_two
    _seen = set()
    _cnt = 0
    for _k in range(ADJ_DEG[_from]):
        _to = int(ADJ_LIST[_from, _k])
        _seen.add(_to)
        WALK_OPT_TO[1, _from, _cnt] = _to
        WALK_OPT_VIA[1, _from, _cnt] = -1
        _cnt += 1
    for _k1 in range(ADJ_DEG[_from]):
        _mid = int(ADJ_LIST[_from, _k1])
        for _k2 in range(ADJ_DEG[_mid]):
            _dest = int(ADJ_LIST[_mid, _k2])
            if _dest == _from or _dest in _seen:
                continue
            _seen.add(_dest)
            WALK_OPT_TO[1, _from, _cnt] = _dest
            WALK_OPT_VIA[1, _from, _cnt] = _mid
            _cnt += 1
    WALK_OPT_COUNT[1, _from] = _cnt

    # Mode 2: exactly_two (NOTE: matches board.ts verbatim — allows dest == from!)
    _seen2 = set()
    _cnt = 0
    for _k1 in range(ADJ_DEG[_from]):
        _mid = int(ADJ_LIST[_from, _k1])
        for _k2 in range(ADJ_DEG[_mid]):
            _dest = int(ADJ_LIST[_mid, _k2])
            if _dest in _seen2:
                continue
            _seen2.add(_dest)
            WALK_OPT_TO[2, _from, _cnt] = _dest
            WALK_OPT_VIA[2, _from, _cnt] = _mid
            _cnt += 1
    WALK_OPT_COUNT[2, _from] = _cnt

# Summoning Rate Track indexed by revealed Old Ones count (0..6)
SUMMONING_RATE_TRACK = np.array([2, 2, 2, 2, 3, 3, 3], dtype=np.int32)

# Sanity Die 6-face table: 0=blank, 1=lose_1, 2=lose_2, 3=spawn_2_cultists
SANITY_DIE_FACES_6 = np.array([0, 0, 1, 1, 2, 3], dtype=np.int32)

# Role Stats (indexed by role 0..6)
ROLE_SANE_MAX_ACTIONS = np.array([4, 5, 4, 4, 4, 4, 4], dtype=np.int32)
ROLE_INSANE_MAX_ACTIONS = np.array([3, 4, 3, 3, 3, 3, 3], dtype=np.int32)
ROLE_SANE_HAND_LIMIT = np.array([7, 7, 7, 7, 8, 7, 7], dtype=np.int32)
ROLE_INSANE_HAND_LIMIT = np.array([7, 7, 7, 7, 7, 7, 7], dtype=np.int32)

# Old One Kinds: 0=final_boss, 1=permanent, 2=instant
OLD_ONE_KIND = np.array(
    [
        0,  # cthulhu
        1,  # azathoth
        2,  # atlach_nacha
        2,  # dagon
        2,  # hastur
        1,  # ithaqua
        1,  # nyarlathotep
        2,  # shub_niggurath
        2,  # shudde_mell
        2,  # tsathoggua
        1,  # yig
        1,  # yog_sothoth
    ],
    dtype=np.int8,
)
RANDOMIZABLE_OLD_ONES = np.arange(1, 12, dtype=np.int32)

# Relic Metadata (indexed by relic_id 0..11)
RELIC_REQUIRES_SANITY_ROLL = np.array(
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1], dtype=np.int8
)
RELIC_ACTIONS_PHASE_ONLY = np.array(
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8
)

# Difficulty Table (indexed by 0=introductory, 1=standard, 2=expert)
DIFF_CLUES_REMOVED_PER_TOWN = np.array([0, 1, 2], dtype=np.int32)
DIFF_TOTAL_CLUES = np.array([44, 40, 36], dtype=np.int32)

# Player Count Table (indexed by player_count 0..4; valid entries 2, 3, 4)
PC_STARTING_HAND = np.array([0, 0, 4, 3, 2], dtype=np.int32)
PC_RELICS_IN_DECK = np.array([0, 0, 4, 5, 6], dtype=np.int32)
PC_SHUDDE_MELL_LOSS = np.array([0, 0, 3, 4, 5], dtype=np.int32)
PC_TSATHOGGUA_DISCARD = np.array([0, 0, 2, 3, 4], dtype=np.int32)

# Precomputed Dread Rising Pile End Indices for (difficulty 0..2, player_count_idx 0..2, pile 0..3)
DREAD_PILE_SIZES = np.zeros((3, 3, 4), dtype=np.int32)
DREAD_PILE_ENDS = np.zeros((3, 3, 4), dtype=np.int32)
for _d in range(3):
    for _pc_idx, _pc in enumerate((2, 3, 4)):
        _undealt = int(DIFF_TOTAL_CLUES[_d]) + int(PC_RELICS_IN_DECK[_pc]) - int(PC_STARTING_HAND[_pc]) * _pc
        _acc = 0
        for _p in range(4):
            _sz = (_undealt // 4) + (1 if _p < (_undealt % 4) else 0) + 1
            DREAD_PILE_SIZES[_d, _pc_idx, _p] = _sz
            _acc += _sz
            DREAD_PILE_ENDS[_d, _pc_idx, _p] = _acc


def card_uid(card_id: int) -> str:
    """Convert internal card integer ID (0..59) to exact TypeScript `uid` string."""
    if 0 <= card_id < 44:
        town = TOWN_IDS[card_id // 11]
        num = (card_id % 11) + 1
        return f"clue_{town}_{num:02d}"
    if 44 <= card_id < 56:
        return f"relic_{RELIC_IDS[card_id - 44]}"
    if 56 <= card_id < 60:
        return f"dread_rising_{card_id - 55}"
    raise ValueError(f"Invalid card_id: {card_id}")


def uid_to_card_id(uid: str) -> int:
    """Convert TypeScript `uid` string to internal card integer ID (0..59)."""
    if uid.startswith("clue_"):
        # clue_bar_harbor_01 -> split from right
        rest = uid[5:]
        town_str, num_str = rest.rsplit("_", 1)
        return TOWN_TO_IDX[town_str] * 11 + (int(num_str) - 1)
    if uid.startswith("relic_"):
        return RELIC_CARD_BASE + RELIC_TO_IDX[uid[6:]]
    if uid.startswith("dread_rising_"):
        return DREAD_CARD_BASE + (int(uid[13:]) - 1)
    raise ValueError(f"Invalid card uid: {uid}")
