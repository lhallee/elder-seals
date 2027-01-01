# Isles of Casco: Formal Rules & State-Machine Specification

**Title:** *Isles of Casco* (19th-Century Coastal Maine Maritime Trade & Settlement)  
**Setting:** Casco Bay & Gulf of Maine Archipelago (1840s coastal lumbering, red granite quarrying, sheep pastures, river wheat, Katahdin iron, and coastal merchant piers).  
**Mechanical Baseline:** 100.0% mechanically and graph-theoretically isomorphic to the official **Base 3-4 Player 5th Edition Rulebook & Almanac** (2015 / 2020 English printings).  
**Primary Verification Sources:**
- Official Base 3-4 Player 5th Edition Rulebook (Setup, Beginner Map Illustration A, Turn Overview, Building, Trading, Development Cards, Ending the Game).
- Official Base 3-4 Player 5th Edition Almanac (Combined Trade/Build Phase, Bank Shortages, Development Card Pre-Roll Timing, Domestic Trade Restrictions, Longest Road Splits & Ties, Road Building / Year of Plenty / Monopoly Edge Cases, Variable Setup with `A..R` Spiral Tokens, Victory On-Your-Turn Rule).

---

## 1. Original 19th-Century Coastal Maine Theme & 1:1 Isomorphism Table

All gameplay display labels, assets, and copy use an original 19th-century Coastal Maine maritime theme (*Isles of Casco*) with zero third-party publisher branding. Every game mechanic, probability, supply count, cost vector, board vertex/edge adjacency, harbor span, and edge-case ruling is 100.0% isomorphic to the official 5th Edition base game.

### 1.1 Resources & Terrain Hexes (`19` Hexes, `95` Bank Resource Cards)

| Index | `persistentId` | `engineId` | Display Resource | Terrain Hex Name | Canonical 5e Counterpart | Hex Count | Bank Supply |
|---:|---|---|---|---|---|---:|---:|
| `0` | `RES0` | `timber` | Timber | Spruce Forest | Lumber / Forest | 4 | 19 |
| `1` | `RES1` | `granite` | Granite | Red Granite Quarry | Brick / Hills | 3 | 19 |
| `2` | `RES2` | `wool` | Wool | Coastal Pasture | Wool / Pasture | 4 | 19 |
| `3` | `RES3` | `wheat` | Wheat | River Wheat | Grain / Fields | 4 | 19 |
| `4` | `RES4` | `iron` | Iron | Katahdin Iron Crags | Ore / Mountains | 3 | 19 |
| `5` *(terrain only)* | *(non-resource)* | `barren` | *(none)* | Fogbound Barrens | Desert | 1 | 0 |

### 1.2 Pieces, Buildings & Costs

| `engineId` | Display Name | Canonical 5e | Max Supply / Player | Build Cost (`[RES0..RES4]`) | VP Value | Production Yield |
|---|---|---|---:|---|---:|---:|
| `road` | Timber Road | Road | 15 | `[1, 1, 0, 0, 0]` (1 Timber, 1 Granite) | 0 | 0 |
| `outpost` | Outpost | Settlement | 5 | `[1, 1, 1, 1, 0]` (1 Timber, 1 Granite, 1 Wool, 1 Wheat) | 1 | 1 |
| `port_city` | Port City | City | 4 | `[0, 0, 0, 2, 3]` (2 Wheat, 3 Iron; upgrades own Outpost) | 2 | 2 |
| `brigand` | Brigand | Robber | 1 (shared) | Starts on `barren` hex; blocks hex production | 0 | Blocks hex |

- **Buy Development Card Cost:** `[0, 0, 1, 1, 1]` (1 Wool, 1 Wheat, 1 Iron).

### 1.3 Development Cards (`25` Total)

| Index | `persistentId` | `engineId` | Display Name | Canonical 5e | Deck Count | Playable Class |
|---:|---|---|---|---|---:|---|
| `0` | `DEV0` | `coast_guard` | Coast Guard | Knight | 14 | Active (`+1` toward Largest Watch; moves Brigand + steals) |
| `1` | `DEV1` | `maritime_charter` | Maritime Charter | Victory Point (+1 VP) | 5 | Passive (hidden `+1 VP`; auto-revealed on winning turn; exempt from 1/turn & same-turn ban) |
| `2` | `DEV2` | `road_works` | Road Works | Road Building | 2 | Active (place up to 2 free Timber Roads) |
| `3` | `DEV3` | `bountiful_catch` | Bountiful Catch | Year of Plenty | 2 | Active (take up to 2 resource cards from Bank) |
| `4` | `DEV4` | `harbor_monopoly` | Harbor Monopoly | Monopoly | 2 | Active (claim all cards of 1 chosen resource from all opponents) |

*(The 5 `maritime_charter` cards are mechanically identical `DEV1` cards; UI layers may attach five Maine flavor titles such as Portland Customs Charter, Penobscot Lighthouse Grant, Bath Shipyard Patent, Casco Exchange Charter, and Bowdoin Marine Academy without altering the engine or RL card enum.)*

### 1.4 Special Awards (`2` Awards, `+2 VP` Each)

| `engineId` | Display Name | Canonical 5e | Threshold | VP Bonus | Steal Rule |
|---|---|---|---:|---:|---|
| `longest_trade_route` | Longest Trade Route | Longest Road | `>= 5` continuous Timber Roads | `+2` | Strictly greater (`>`) to steal; exact Almanac split/tie rules (Section 6) |
| `largest_watch` | Largest Watch | Largest Army | `>= 3` played Coast Guard cards | `+2` | Strictly greater (`>`) to steal |

---

## 2. Frozen Theme-Agnostic Persistent ID Registry (`PERSISTENT_ID_SCHEMA_VERSION = 1`)

Every mechanical entity owns an immutable opaque `persistentId` mapped 1:1 to a 0-based `canonicalIndex`. Display strings (`name`, `label`, `subtitle`, `flavorText`) are strictly presentation-layer metadata; renaming any theme label MUST produce zero diff in engine transitions, save files, network messages, telemetry, or RL feature tensors.

| Entity Kind | Count | Persistent IDs | Canonical Index Range |
|---|---:|---|---|
| Hex | 19 | `H00`..`H18` | `0..18` |
| Vertex | 54 | `V00`..`V53` | `0..53` |
| Edge | 72 | `E00`..`E71` | `0..71` |
| Harbor | 9 | `P0`..`P8` | `0..8` |
| Resource | 5 | `RES0`..`RES4` | `0..4` |
| Dev Card Type | 5 | `DEV0`..`DEV4` | `0..4` |
| Player Slot | 4 | `PL0`..`PL3` | `0..3` |

**NEVER renumber or reassign any `persistentId` or `canonicalIndex` once frozen.**

---

## 3. Component Inventory & Player Counts

- **Official Player Counts:** `3` players (`PL0..PL2`) and `4` players (`PL0..PL3`). All rules, board geometry (`19` hexes), Bank supplies (`19` per resource), Dev deck (`25` cards), piece limits (`15` roads / `5` outposts / `4` cities per active player), and victory threshold (`10` VP) are identical between 3-player and 4-player games (in 3-player games, seat `PL3` is unused).
- **Optional Non-Official 2-Player Friendly Variant (`official: false`):** If explicitly enabled as a casual sandbox toggle (`playerCount: 2`), uses seats `PL0..PL1` on the standard 19-hex board to 10 VP with no extra neutral pieces. All conformance and competitive RL runs target official 3P and 4P.
- **Number Tokens (`18` total):** `[2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]`.
  - Probability pips (ways out of 36 on `2d6`): `2->1, 3->2, 4->3, 5->4, 6->5, 8->5, 9->4, 10->3, 11->2, 12->1`.
  - Red high-probability tokens: `6` and `8` (`5` pips each).
- **Harbors (`9` total):** `4` Generic (`3:1`) and `5` Specialized (`2:1`, one per resource `RES0..RES4`).

---

## 4. Exact Planar Board Topology (`19` Hexes, `54` Vertices, `72` Edges, `9` Harbors)

### 4.1 Coordinate System & Canonical Ordering

All coordinates use **pointy-top hexagons** (horizontal rows of `3, 4, 5, 4, 3` hexes) with axial coordinates `(q, r)` and cube coordinate `s = -q - r` satisfying `-2 <= q, r, s <= 2`.

1. **19 Hexes (`H00..H18`):** Sorted lexicographically by `(r, q)` ascending (top-to-bottom, left-to-right):
   - Row `r = -2`: `H00=(0,-2)`, `H01=(1,-2)`, `H02=(2,-2)`
   - Row `r = -1`: `H03=(-1,-1)`, `H04=(0,-1)`, `H05=(1,-1)`, `H06=(2,-1)`
   - Row `r =  0`: `H07=(-2,0)`, `H08=(-1,0)`, `H09=(0,0)` *(center)*, `H10=(1,0)`, `H11=(2,0)`
   - Row `r = +1`: `H12=(-2,1)`, `H13=(-1,1)`, `H14=(0,1)`, `H15=(1,1)`
   - Row `r = +2`: `H16=(-2,2)`, `H17=(-1,2)`, `H18=(0,2)`
   - Unit circumradius `R = 1` Euclidean center (SVG y-down): `x = sqrt(3) * (q + r / 2)`, `y = 1.5 * r`.

2. **54 Vertices (`V00..V53`):** Deduplicated via an **exact integer lattice `(vx, vy)`** with zero floating-point rounding drift!
   - Hex `(q, r)` lattice center: `(cx, cy) = (2q + r, 3r)`.
   - Six corners clockwise from North (`c = 0..5`):
     - `0 (N)`:  `(cx,     cy - 2)`
     - `1 (NE)`: `(cx + 1, cy - 1)`
     - `2 (SE)`: `(cx + 1, cy + 1)`
     - `3 (S)`:  `(cx,     cy + 2)`
     - `4 (SW)`: `(cx - 1, cy + 1)`
     - `5 (NW)`: `(cx - 1, cy - 1)`
   - Exact unit Euclidean coordinate: `x = vx * (sqrt(3) / 2)`, `y = vy * 0.5`.
   - Vertices are sorted lexicographically by `(vy, vx)` ascending to assign `V00..V53`.
   - **Verified Graph Invariants:**
     - Vertex degree distribution: `18` vertices of degree `2`, `36` vertices of degree `3` (`sum(deg) = 144 = 2 * 72`).
     - Adjacent-hex count distribution: `18` vertices touch `1` hex, `12` vertices touch `2` hexes (`30` coastal vertices), `24` vertices touch `3` hexes (`24` interior vertices).

3. **72 Edges (`E00..E71`):** All unique undirected adjacent corner pairs `(min(u, w), max(u, w))` across the 19 hexes, sorted lexicographically by `(vMin, vMax)`.
   - `30` coastal edges (touch `1` land hex) and `42` interior edges (touch `2` land hexes).
   - Planar Euler characteristic: `V - E + F = 54 - 72 + (19 + 1) = 2`.
   - Each hex's 6 sides clockwise from NE (`d = 0..5`, connecting corner `d` to `(d + 1) % 6`):
     - `0 (NE)`: neighbor `(q + 1, r - 1)`
     - `1 (E)`:  neighbor `(q + 1, r)`
     - `2 (SE)`: neighbor `(q,     r + 1)`
     - `3 (SW)`: neighbor `(q - 1, r + 1)`
     - `4 (W)`:  neighbor `(q - 1, r)`
     - `5 (NW)`: neighbor `(q,     r - 1)`

4. **9 Coastal Harbors (`P0..P8`):** Exact 3-fold rotational symmetry matching the 6 interlocking 5th Edition sea-frame pieces (alternating 9 Harbor hexes and 9 Plain Sea hexes around Ring 3). No two harbors share a vertex (`18` distinct harbor vertices; minimum gap between harbor edges is `2` empty coastal edges).

| `persistentId` | Index | Land Hex | Side | Coastal Edge | Spanned Vertices | Outward Sea Hex `(q, r)` | Beginner Harbor Type |
|---|---:|---|---|---|---|---|---|
| `P0` | `0` | `H00 (0,-2)` | `NW` | `E00` | `(V00, V03)` | `(0, -3)` | `generic` (`3:1`) |
| `P1` | `1` | `H01 (1,-2)` | `NE` | `E03` | `(V01, V05)` | `(2, -3)` | `wheat` (`2:1`) |
| `P2` | `2` | `H06 (2,-1)` | `NE` | `E17` | `(V10, V15)` | `(3, -2)` | `iron` (`2:1`) |
| `P3` | `3` | `H11 (2,0)` | `E` | `E38` | `(V26, V32)` | `(3, 0)` | `generic` (`3:1`) |
| `P4` | `4` | `H15 (1,1)` | `SE` | `E61` | `(V42, V46)` | `(1, 2)` | `wool` (`2:1`) |
| `P5` | `5` | `H17 (-1,2)` | `SE` | `E69` | `(V49, V52)` | `(-1, 3)` | `generic` (`3:1`) |
| `P6` | `6` | `H16 (-2,2)` | `SW` | `E66` | `(V47, V51)` | `(-3, 3)` | `generic` (`3:1`) |
| `P7` | `7` | `H12 (-2,1)` | `W` | `E49` | `(V33, V38)` | `(-3, 1)` | `granite` (`2:1`) |
| `P8` | `8` | `H03 (-1,-1)` | `W` | `E18` | `(V11, V16)` | `(-2, -1)` | `timber` (`2:1`) |

### 4.2 Beginner Fixed Board Layout (`boardLayout: 'beginner'`)

Matches the official 5th Edition Starting Set-up for Beginners (center `barren` hex `H09`, zero adjacent `6`/`8` tokens, exact 4/3/4/4/3/1 terrain distribution, fixed `P0..P8` harbor order above):

| Row | Hexes (`persistentId`: Terrain / Token) |
|---|---|
| `r = -2` | `H00`: `iron` / `10`, `H01`: `wool` / `2`, `H02`: `timber` / `9` |
| `r = -1` | `H03`: `wheat` / `12`, `H04`: `granite` / `6`, `H05`: `wool` / `4`, `H06`: `granite` / `10` |
| `r =  0` | `H07`: `wheat` / `9`, `H08`: `timber` / `11`, `H09`: `barren` / `null` *(Brigand)*, `H10`: `timber` / `3`, `H11`: `iron` / `8` |
| `r = +1` | `H12`: `timber` / `8`, `H13`: `iron` / `3`, `H14`: `wheat` / `4`, `H15`: `wool` / `5` |
| `r = +2` | `H16`: `granite` / `5`, `H17`: `wheat` / `6`, `H18`: `wool` / `11` |

*(Standard snake draft runs on `boardLayout: 'beginner'` by default in both 3P and 4P so players choose starting spots on a known balanced board.)*

### 4.3 Variable Board Setup (`boardLayout: 'variable'`) & Official `A..R` Spiral

Exact deterministic setup using Mulberry32 PRNG (`src/catan/engine/rng.ts`):
1. **Terrains:** Fisher-Yates shuffle the 19-tile pool `[timber x4, granite x3, wool x4, wheat x4, iron x3, barren x1]` onto `H00..H18`.
2. **Harbors:** Fisher-Yates shuffle the 9-harbor pool `[generic x4, timber, granite, wool, wheat, iron]` onto `P0..P8`.
3. **Number Tokens (`A..R` Counter-Clockwise Spiral):**
   - Official alphabetical token sequence `A..R`:
     `[5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11]`
   - Draw `cornerIdx = nextInt(rngState, 6)` choosing one of the 6 outer corners (`H00`, `H07`, `H16`, `H18`, `H11`, `H02`).
   - Traverse the exact 19-hex counter-clockwise inward spiral starting at that corner (all 6 canonical `spiralOrders` are tabulated in `tests/catan/canonical-catan-5e.json`).
   - Skip the single `barren` hex (`numberToken = null`); assign `A..R` sequentially to the 18 resource hexes.
   - **Verified Mathematical Theorem:** Across all `6` starting corners and all `19` possible `barren` hex placements (`114` total configurations), **zero** adjacent hexes ever both carry a red token (`6` or `8`). Zero rejection loops are required, and `assertInvariants` still asserts non-adjacency unconditionally.
4. **Brigand:** Starts on the single `barren` hex (`robberHexIndex`).
5. **Development Deck:** Fisher-Yates shuffle the 25-card pool `[coast_guard x14, maritime_charter x5, road_works x2, bountiful_catch x2, harbor_monopoly x2]`.

---

## 5. Formal Turn & Prompt Finite State Machine (FSM)

### 5.1 Top-Level Phases

- `'setup_round_1'`: Snake draft forward (`activePlayerIndex = 0 -> 1 -> ... -> N-1`).
- `'setup_round_2'`: Snake draft reverse (`activePlayerIndex = N-1 -> ... -> 1 -> 0`).
- `'pre_roll'`: Start of an active player's turn before rolling `2d6`.
- `'main'`: Combined Trade/Build phase after resolving the dice roll.
- `'finished'`: Terminal state (`outcome = { status: 'won', winnerIndex, reason: 'victory_points' }`).

Whenever `promptQueue.length > 0`, ONLY actions matching `promptQueue[0]` (performed by `promptQueue[0].playerIndex`) are legal.

### 5.2 Setup Snake Draft (`setup_round_1` & `setup_round_2`)

1. Each player's setup turn pushes `setup_outpost` followed by `setup_road { anchorVertex }`.
2. **`place_setup_outpost { vertexIndex }`:**
   - Legal iff `vertexIndex` is unoccupied AND every adjacent vertex in `vertices[vertexIndex].adjacentVertexIndices` is unoccupied (**Distance Rule**: minimum `2` edges between any two buildings on the board).
   - No road connectivity required during setup.
   - Places free Outpost (`outpostsBuilt += 1`).
   - **Round 2 Starting Resources:** If `phase === 'setup_round_2'`, immediately grant `1` resource card from Bank for each adjacent non-`barren` hex of `vertexIndex` (in ascending hex index order; `0..3` cards).
   - Pushes `setup_road { playerIndex: activePlayerIndex, anchorVertex: vertexIndex }`.
3. **`place_setup_road { edgeIndex }`:**
   - Legal iff `edgeIndex` is unoccupied AND incident to `prompt.anchorVertex` (MUST attach to the Outpost placed in the immediately preceding step — never to the 1st Outpost during Round 2).
   - Places free Timber Road (`roadsBuilt += 1`).
   - Advances snake draft:
     - In `setup_round_1`: if `activePlayerIndex < N - 1`, increment `activePlayerIndex`; else switch to `setup_round_2` keeping `activePlayerIndex = N - 1` (last player places twice in a row).
     - In `setup_round_2`: if `activePlayerIndex > 0`, decrement `activePlayerIndex`; else transition to `phase = 'pre_roll'`, `activePlayerIndex = 0`, `turnNumber = 1`, `promptQueue = []`.

### 5.3 Start-of-Turn Victory Check & `pre_roll` Phase

1. **Start-of-Turn Victory Check:** Immediately upon transitioning into `phase = 'pre_roll'` for a new `activePlayerIndex = p`, evaluate `totalVictoryPoints(state, p) >= victoryPointsToWin`. If true, reveal `p`'s hidden `maritime_charter` cards and transition immediately to `phase = 'finished'`. (Handles off-turn VP transfers cleanly.)
2. **Legal Actions in `pre_roll` (when `promptQueue` is empty):**
   - `roll_dice`: Rolls `2d6` via `roll2d6(rngState)`.
   - Any non-VP Development Card held with `boughtTurn < turnNumber` if `!devCardPlayedThisTurn`:
     - `play_coast_guard` (`DEV0`)
     - `play_road_works` (`DEV2`)
     - `play_bountiful_catch` (`DEV3`)
     - `play_harbor_monopoly { resource }` (`DEV4`)
   - *Official 5th Edition Almanac:* ALL playable development cards (not only Coast Guard / Knight) may be played before rolling dice. After a pre-roll Dev card resolves (unless it immediately wins the game!), control returns to `pre_roll` and the active player MUST still roll dice before trading, building, buying Dev cards, or ending their turn.

### 5.4 Dice Roll Resolution (`roll_dice`)

Roll `(die1, die2)` with `sum = die1 + die2`.

#### Case A: `sum !== 7` (Resource Production & Official Bank Shortage Rule)
1. Identify all unblocked matching hexes: `h.numberToken === sum && h.index !== state.robberHexIndex`.
2. For each resource `r` in `RES0..RES4` (`0..4`), sum `owed[p][r]` over all matching hexes of terrain `r` (`+1` per Outpost of player `p`, `+2` per Port City of player `p`).
3. Let `totalOwed = sum_p owed[p][r]` and `recipients = [p : owed[p][r] > 0]`.
4. **Bank Shortage Rule (applied independently per resource `r`):**
   - If `totalOwed === 0`: no transfer.
   - Else if `state.bank[r] >= totalOwed`: transfer `owed[p][r]` to each player `p`; `state.bank[r] -= totalOwed`.
   - Else (`state.bank[r] < totalOwed`):
     - If `recipients.length === 1`: the single recipient `p = recipients[0]` receives all remaining `state.bank[r]` cards (possibly `0`), and `state.bank[r]` becomes `0`.
     - If `recipients.length >= 2`: **no player receives any cards of resource `r`** on this roll; `state.bank[r]` stays unchanged.
5. Transition to `phase = 'main'`.

#### Case B: `sum === 7` (Brigand Raid)
1. **7-Discard Queue (`discard_seven`):** Scan players clockwise starting from `activePlayerIndex` (`(activePlayerIndex + k) % N`, `k = 0..N-1`). For every player `p` with `totalCards(p) > 7` (i.e. `>= 8`), enqueue `{ kind: 'discard_seven', playerIndex: p, remaining: Math.floor(totalCards(p) / 2) }`.
   - Each player resolves their discard via sequential atomic `discard_resource { resource }` actions (`hand[resource] >= 1`), returning each discarded card publicly to `bank[resource]` until `remaining === 0`.
2. **Move Brigand (`move_robber`):** Enqueue `{ kind: 'move_robber', playerIndex: activePlayerIndex, returnPhase: 'main' }` after all `discard_seven` prompts.
   - `move_robber { hexIndex }`: Legal iff `0 <= hexIndex <= 18` AND `hexIndex !== state.robberHexIndex`. Moving onto or back onto `barren` is **legal**.
3. **Mandatory Steal (`steal_resource`, Official 5e Almanac p. 8):** Collect all distinct opponents `opp !== activePlayerIndex` owning at least one Outpost or Port City adjacent to `hexIndex` (`adjacentOpponents`, ordered by seat index, deduplicated when an opponent holds multiple buildings on the same hex), and check whether at least one of them holds `>= 1` resource card (`anyHasCards`).
   - If `adjacentOpponents.length === 0` OR `!anyHasCards`: no steal occurs; restore `phase = prompt.returnPhase`.
   - Else (`anyHasCards === true`): ALL `adjacentOpponents` (including any adjacent opponent holding `0` cards!) are eligible targets in `victims` (Almanac p. 8: *"If there are 2 or more such players, you may choose your victim. ... If that player has no cards, you get nothing!"*).
     - If `victims.length === 1` (necessarily holds `>= 1` card): mandatory steal executes immediately from `victims[0]` (emitting both `robber_moved` and `robber_stole` in the same step); restore `phase = prompt.returnPhase`.
     - If `victims.length >= 2`: push `{ kind: 'steal_resource', playerIndex: activePlayerIndex, victims, returnPhase: prompt.returnPhase }`; active player resolves with `steal_resource { victimIndex }` (`victimIndex` in `victims`). If the chosen victim holds `>= 1` card, execute the canonical steal below; if the chosen victim holds `0` cards, resolve cleanly with `0` cards stolen (`stolenResource: null`, PRNG state unchanged).
4. **Canonical Steal PRNG Algorithm (Bit-Exact TS <-> Numba):**
   - Let `total = sum_{r=0..4} victim.resources[r]`.
   - Draw `pick = nextInt(rngState, total)`.
   - Walk `r = 0..4` (`RES0..RES4` order): subtract `victim.resources[r]` from `pick`; the first `r` where `pick < victim.resources[r]` is `stolenResource`.
   - Transfer 1 `stolenResource` from `victim` to `activePlayer`.

### 5.5 Combined Trade & Build Phase (`phase = 'main'`)

Official 5th Edition Almanac p. 6 (*Combined Trade/Build Phase*): Active player may freely interleave Maritime Trade, Domestic Trade, Building, Buying Dev Cards, and Playing 1 Dev Card in any order until winning or calling `end_turn`.

#### A. Maritime Trade (`maritime_trade { giveResource, receiveResource }`)
- Legal iff `giveResource !== receiveResource`, `bank[receiveResource] >= 1`, and `hand[giveResource] >= rate`.
- Effective ratio `rate = getMaritimeTradeRate(state, activePlayerIndex, giveResource)`:
  - `2` if active player has an Outpost or Port City on either vertex of the `2:1` harbor matching `giveResource`;
  - else `3` if active player has an Outpost or Port City on either vertex of any `3:1` generic harbor;
  - else `4`.
- Usable on the **same turn** an Outpost is built on that harbor; retained after upgrading that Outpost to a Port City.

#### B. Domestic Trade (`propose_trade` -> `accept_trade` / `decline_trade` / `counter_trade` -> `confirm_trade` / `cancel_trade`)
- **Active-Player Exclusivity:** Only `activePlayerIndex` may call `propose_trade`; opponents may never trade with each other.
- **Offer Validity (`give`, `want` 5-resource bundles):**
  - Non-empty on both sides: `sum(give) >= 1` AND `sum(want) >= 1` (**no gifts / zero-for-X trades**).
  - Disjoint resource sets: for every `r` in `0..4`, `!(give[r] > 0 && want[r] > 0)` (**no same-resource-both-sides trades**, e.g. 2 wool for 1 wool is illegal).
  - Active player affordability: `activePlayer.resources[r] >= give[r]` for all `r`.
  - **Unlimited Human Offers vs Bounded RL Enumeration:** Per Official 5e Almanac p. 7, `validateAction` and `applyAction` place **no cap** on domestic trade offers per turn (humans may negotiate freely). Compact RL/bot enumeration in `getLegalActions` caps generated `propose_trade` offers at `MAX_DOMESTIC_TRADE_OFFERS_PER_TURN = 4` (`state.domesticTradeOffersThisTurn < 4`) to keep MDP episode lengths bounded.
  - `targetPlayerIndex`: either `null` (broadcast to all opponents in clockwise order from `activePlayerIndex`) or a specific opponent seat (`!== activePlayerIndex`).
- **Opponent Response (`trade_response` prompt, one opponent at a time in clockwise order):**
  - `accept_trade`: legal iff responder holds `resources[r] >= want[r]` for all `r`. Records responder as accepted with original terms `(give, want)`.
  - `decline_trade`: always legal.
  - `counter_trade { give, want }` *(accepted by `validateAction` & `applyAction` for human negotiation; omitted from compact RL `getLegalActions`)*: legal iff `give`/`want` are non-empty, disjoint, AND responder can afford `want` (`responder.resources[r] >= want[r]`). **MUST NOT validate proposer affordability of `give` during `trade_response`** (Almanac p. 7 negotiation happens without seeing the proposer's hand; checking proposer hand here would leak private cards via rejection oracle and break redacted guest validation!). Records responder's counter terms `(give, want)`.
- **Resolution (`trade_confirm` prompt):**
  - If zero opponents accepted or countered: auto-cancel and return to `main`.
  - If `>= 1` opponent accepted or countered: push `trade_confirm` for `activePlayerIndex`.
    - `confirm_trade { partnerIndex }`: legal iff `partnerIndex` accepted or countered AND `activePlayer` can afford `terms.give` AND `partnerIndex` can afford `terms.want` (`getLegalActions` filters out unaffordable counters!). Executes the swap atomically (Bank untouched) and returns to `main`.
    - `cancel_trade`: always legal; cancels without swapping and returns to `main`.
- **RL Canonical Offer Enumeration (`getLegalActions`):** Enumerates broadcast (`targetPlayerIndex: null`) tactical offers (`1:1`, `2:1`, `1:2` single-resource pairs affordable by active player) while `domesticTradeOffersThisTurn < 4`, whereas `validateAction` accepts any legal multi-resource bundle, optional specific target, and unlimited offers per turn.

#### C. Building Actions
1. **`build_road { edgeIndex }`:**
   - Cost `[1, 1, 0, 0, 0]` paid to Bank; `roadsBuilt < 15`; edge unoccupied.
   - **Connectivity & Opponent Blocking:** At least one endpoint `v` of `edgeIndex` MUST satisfy:
     - Active player owns an Outpost/Port City at `v`, **OR**
     - `v` does **NOT** hold an opponent's Outpost or Port City AND active player owns at least one road incident to `v`.
     - *(An opponent's building at `v` strictly blocks extending through `v` from a road ending at `v`. You may still build into `v` if the edge's OTHER endpoint connects to your unblocked network.)*
   - Recomputes Longest Trade Route for all players; checks victory for `activePlayerIndex`.
2. **`build_outpost { vertexIndex }`:**
   - Cost `[1, 1, 1, 1, 0]` paid to Bank; `outpostsBuilt < 5`; vertex unoccupied.
   - **Distance Rule:** All adjacent vertices of `vertexIndex` are unoccupied (by any player).
   - **Road Connectivity:** At least one edge incident to `vertexIndex` carries a Timber Road owned by `activePlayerIndex`.
   - **Legal on Opponent Roads:** Placing an Outpost on a vertex shared by opponent roads is legal (provided Distance Rule & own-road connectivity hold) and splits that opponent's road network!
   - Recomputes Longest Trade Route for **all** players; checks victory for `activePlayerIndex` ONLY.
3. **`build_city { vertexIndex }`:**
   - Cost `[0, 0, 0, 2, 3]` paid to Bank; `citiesBuilt < 4`; vertex currently holds `activePlayerIndex`'s own `outpost`.
   - Upgrades `outpost -> port_city`, decrements `outpostsBuilt -= 1` (**returning the Outpost piece to the player's supply**), increments `citiesBuilt += 1`.
   - Checks victory for `activePlayerIndex`.

#### D. Development Cards
1. **`buy_dev_card`:**
   - Cost `[0, 0, 1, 1, 1]` paid to Bank; `devDeck.length >= 1`.
   - Pops top card from `devDeck`, appends `{ type, boughtTurn: state.turnNumber }` to `unplayedDevCards`.
   - Immediately checks victory for `activePlayerIndex` (a newly bought `maritime_charter` can win on the exact turn bought, even if another Dev card was already played this turn!).
2. **Play Rules (All Non-VP Dev Cards):**
   - Legal in `pre_roll` or `main` (empty `promptQueue`) iff `!state.devCardPlayedThisTurn` AND player owns a matching card in `unplayedDevCards` with `boughtTurn < state.turnNumber`.
   - Consumes the card (`devCardPlayedThisTurn = true`, moves to `playedDevCards`).
   - **`play_coast_guard` (`DEV0`):** Increments `playedKnights += 1`; recomputes Largest Watch (`>= 3`, strictly greater to steal). **Checks victory immediately** (if claiming Largest Watch reaches `>= 10` VP, wins right away without a post-victory robber move!). Otherwise pushes `move_robber { playerIndex: activePlayerIndex, returnPhase: currentPhase }`.
   - **`play_road_works` (`DEV2`):** If `roadsBuilt < 15` and at least one legal road edge exists, pushes `road_building { playerIndex: activePlayerIndex, roadsRemaining: 2, returnPhase: currentPhase }`; otherwise exits cleanly with `0` free roads placed. Each `place_road_building_road { edgeIndex }` places 1 free road (obeying standard road connectivity), recomputes Longest Trade Route, checks victory immediately (winning on the 1st road if `>= 10` VP!), decrements `roadsRemaining`, and exits early if `roadsRemaining === 0` OR `roadsBuilt >= 15` OR no legal road edge remains.
   - **`play_bountiful_catch` (`DEV3`):** If total cards across `bank[0..4] > 0`, pushes `year_of_plenty { playerIndex: activePlayerIndex, picksRemaining: 2, returnPhase: currentPhase }`; otherwise exits cleanly with `0` cards taken. Each `take_year_of_plenty_resource { resource }` (legal iff `bank[resource] >= 1`) moves 1 card from Bank to active player, decrements `picksRemaining`, and exits early if `picksRemaining === 0` OR Bank is completely empty (`sum(bank) === 0`).
   - **`play_harbor_monopoly { resource }` (`DEV4`):** Immediately transfers ALL cards of `resource` from every opponent (`opp !== activePlayerIndex`) to `activePlayerIndex` (Bank untouched; if all opponents hold `0`, card is still spent and `0` cards transfer).

#### E. End Turn (`end_turn`)
- Legal iff `phase === 'main'` and `promptQueue.length === 0`.
- Resets `devCardPlayedThisTurn = false`, `domesticTradeOffersThisTurn = 0`.
- Advances `activePlayerIndex = (activePlayerIndex + 1) % playerCount`, `turnNumber += 1`, `phase = 'pre_roll'`.
- Immediately executes the Start-of-Turn Victory Check (Section 5.3).

---

## 6. Longest Trade Route & Largest Watch

### 6.1 Exact Longest Trade Route Length (`computePlayerLongestRoad`)

For player `p`, let $E_p$ be the set of edges carrying `p`'s Timber Roads. A valid continuous trade route is a **simple-edge trail** $(v_0, e_1, v_1, e_2, \dots, e_k, v_k)$ such that:
1. Every edge $e_i \in E_p$ connects $v_{i-1}$ and $v_i$, and all edges $e_1, \dots, e_k$ are pairwise distinct (no edge reused).
2. **Opponent Building Split:** For every **interior** vertex $v_1, \dots, v_{k-1}$, vertex $v_i$ MUST NOT hold an opponent's Outpost or Port City (`vertexOwner[v_i] === null || vertexOwner[v_i] === p`). *(Endpoints $v_0$ and $v_k$ MAY hold an opponent's building — that building terminates the trail!)*
3. **Vertex Revisits Allowed:** Vertices MAY be revisited (e.g., a 6-edge hex cycle + 1-edge tail = length `7` lollipop revisiting the junction vertex once) provided no edge is reused and no interior vertex holds an opponent building. Branching paths do NOT add together.

`computePlayerLongestRoad(state, p)` returns the maximum edge length $L_p$ over all valid trails in $E_p$ (computed by exact backtracking DFS over `<= 15` edges).

### 6.2 Unified Official 5th Edition Ownership / Split / Tie Rule

Whenever any road or Outpost is placed, recompute `L[p]` for all active players `p = 0..N-1`. Let `prevOwner = state.longestRoadOwner`, `maxLen = max(L)`, and `leaders = [p : L[p] === maxLen]`:

1. If `maxLen < 5`: `longestRoadOwner = null`, `longestRoadLength = 0`.
2. Else if `leaders.length === 1`: `longestRoadOwner = leaders[0]`, `longestRoadLength = maxLen` (transfers immediately even if an opponent's split knocked the prior holder strictly below a single new leader!).
3. Else (`leaders.length >= 2`, a tie at `maxLen >= 5`):
   - **Almanac Special Case A (Current Holder Remains Tied):** If `prevOwner !== null && L[prevOwner] === maxLen`: **`prevOwner` KEEPS Longest Trade Route** (`longestRoadOwner = prevOwner`, `longestRoadLength = maxLen`).
   - **Almanac Special Case B (Two or More Other Players Tie / Unowned Tie):** Otherwise (`prevOwner === null || L[prevOwner] < maxLen`): **Award returns to UNOWNED** (`longestRoadOwner = null`, `longestRoadLength = 0`) until a single player uniquely holds the maximum length `>= 5`.

### 6.3 Largest Watch (`>= 3` Played Coast Guard Cards)

Whenever active player `p` plays a `coast_guard` (`DEV0`):
- If `state.largestArmyOwner === null`: claim if `p.playedKnights >= 3`.
- Else if `state.largestArmyOwner !== p`: steal ONLY if `p.playedKnights > state.largestArmySize` (strictly greater).
- Update `largestArmySize = p.playedKnights` whenever the holder plays another `coast_guard`.

---

## 7. Victory Condition & Own-Turn-Only Rule

- **Total Victory Points (`totalVictoryPoints(state, p)`):**
  `outpostsBuilt * 1 + citiesBuilt * 2 + (hasLongestRoad ? 2 : 0) + (hasLargestArmy ? 2 : 0) + count(unplayedDevCards where type === 'maritime_charter')`
- **Public Victory Points (`publicVictoryPoints(state, p)`):** Same sum **excluding** unrevealed `maritime_charter` cards (until `outcome.status === 'won'`, when all VP cards of the winner are revealed).
- **Own-Turn-Only Victory Rule (Official 5e Almanac):**
  - Victory (`>= 10` VP) is checked **ONLY for `state.activePlayerIndex`** (never for off-turn players!).
  - Check points:
    1. Immediately upon entering `activePlayerIndex`'s turn (`pre_roll` entry after `end_turn`).
    2. Immediately after any action by `activePlayerIndex` that can increase their VP: `build_outpost`, `build_city`, `build_road`, `place_road_building_road`, `buy_dev_card`, `play_coast_guard`.
  - If an off-turn player reaches `>= 10` VP on someone else's turn (e.g. via another player splitting a third player's Longest Trade Route and transferring the `+2 VP` award), the game **continues**. They win only if they still hold `>= 10` VP when their own turn starts!

---

## 8. Public vs Private Information & Per-Viewer Redaction Boundary

To guarantee **0.0 hidden-information leakage** across P2P multiplayer (`src/catan/net/redaction.ts`), spectators, and the RL public actor (`rl_catan/sim/featurizer.py` & `src/catan/ai/featurizer.ts`):

| Field / Event | Authoritative Host & Privileged RL Critic | Player `viewerSeat === p` | Opponents (`viewerSeat !== p`) & Spectators |
|---|---|---|---|
| Board, hexes, tokens, harbors, robber, buildings, roads, `bank`, `turnNumber`, `activePlayerIndex`, `phase`, `lastRoll`, `pendingPrompt`, `longestRoad*`, `largestArmy*` | Full | Full | Full |
| `devDeck` (exact card order) | Full | Redacted (`[]`, only `devDeckRemaining: number`) | Redacted (`[]`, only `devDeckRemaining: number`) |
| `rngState` & `seed` (state, `game_started` event, lobby) | Full | Redacted (`0` / `null` until `outcome.status === 'won'`) | Redacted (`0` / `null` until `outcome.status === 'won'`) |
| `players[p].resources` (`[RES0..RES4]`) | Full | Full for `p === viewerSeat` | Redacted (only `resourceCount: number`) |
| `players[p].unplayedDevCards` (types & `boughtTurn`) | Full | Full for `p === viewerSeat`; **all players'** `maritime_charter` VP cards revealed on `outcome.status === 'won'` (Almanac p. 14) | Redacted (only `unplayedDevCount: number` and public `unplayedDevBoughtTurns: number[]`; all `maritime_charter` cards revealed on win) |
| `players[p].publicVictoryPoints`, `playedKnights`, `playedDevCards`, `roadsBuilt`, `outpostsBuilt`, `citiesBuilt`, `longestRoadLength`, `harbors` | Full | Full | Full |
| Event `robber_stole.stolenResource` | Full | Visible ONLY if `viewerSeat === thiefIndex \|\| viewerSeat === victimIndex` | `null` |
| Event `dev_card_bought.cardType` | Full | Visible ONLY if `viewerSeat === playerIndex` | `null` |
| Event `resource_discarded` (7-discard) | Full | Full (public: returned to matching Bank stacks) | Full |
| `state.publicHistory` ring buffer | Strictly public facts only | Full (zero hidden fields ever stored) | Full (zero hidden fields ever stored) |

---

## 9. Canonical Action Schema, State Invariants & PRNG Contract

### 9.1 Canonical `CatanAction` Discriminated Union

| Action `type` | Payload Fields | Legal Context |
|---|---|---|
| `place_setup_outpost` | `{ vertexIndex: number }` | `prompt.kind === 'setup_outpost'` |
| `place_setup_road` | `{ edgeIndex: number }` | `prompt.kind === 'setup_road'` |
| `roll_dice` | `{}` | `phase === 'pre_roll'`, no prompt |
| `discard_resource` | `{ resource: ResourceId }` | `prompt.kind === 'discard_seven'` |
| `move_robber` | `{ hexIndex: number }` | `prompt.kind === 'move_robber'` |
| `steal_resource` | `{ victimIndex: PlayerIndex }` | `prompt.kind === 'steal_resource'` |
| `maritime_trade` | `{ giveResource: ResourceId, receiveResource: ResourceId }` | `phase === 'main'`, no prompt |
| `propose_trade` | `{ give: ResourceCounts, want: ResourceCounts, targetPlayerIndex?: PlayerIndex \| null }` | `phase === 'main'`, no prompt |
| `accept_trade` | `{}` | `prompt.kind === 'trade_response'` |
| `decline_trade` | `{}` | `prompt.kind === 'trade_response'` |
| `counter_trade` | `{ give: ResourceCounts, want: ResourceCounts }` | `prompt.kind === 'trade_response'` *(human UI; excluded from compact RL action list)* |
| `confirm_trade` | `{ partnerIndex: PlayerIndex }` | `prompt.kind === 'trade_confirm'` |
| `cancel_trade` | `{}` | `prompt.kind === 'trade_confirm'` |
| `build_road` | `{ edgeIndex: number }` | `phase === 'main'`, no prompt |
| `build_outpost` | `{ vertexIndex: number }` | `phase === 'main'`, no prompt |
| `build_city` | `{ vertexIndex: number }` | `phase === 'main'`, no prompt |
| `buy_dev_card` | `{}` | `phase === 'main'`, no prompt |
| `play_coast_guard` | `{}` | `pre_roll` or `main`, no prompt |
| `play_road_works` | `{}` | `pre_roll` or `main`, no prompt |
| `place_road_building_road` | `{ edgeIndex: number }` | `prompt.kind === 'road_building'` |
| `play_bountiful_catch` | `{}` | `pre_roll` or `main`, no prompt |
| `take_year_of_plenty_resource` | `{ resource: ResourceId }` | `prompt.kind === 'year_of_plenty'` |
| `play_harbor_monopoly` | `{ resource: ResourceId }` | `pre_roll` or `main`, no prompt |
| `end_turn` | `{}` | `phase === 'main'`, no prompt |

### 9.2 Mandatory `assertInvariants(state)` Checks

Every transition in both TypeScript (`src/catan/engine/`) and Python/Numba (`rl_catan/sim/`) MUST preserve:
1. **Exact Resource Conservation:** For every `r` in `RES0..RES4`, `bank[r] >= 0`, every `player.resources[r] >= 0`, and `bank[r] + sum_p player.resources[r] === 19`.
2. **Exact Development Card Conservation:** `devDeck.length + sum_p (unplayedDevCards[p].length + playedDevCards[p].length) === 25`, matching exact type counts `[14, 5, 2, 2, 2]`.
3. **Exact Piece Limits & Board Sync:** For every player `p`, `0 <= outpostsBuilt <= 5`, `0 <= citiesBuilt <= 4`, `0 <= roadsBuilt <= 15`, matching exact vertex/edge board occupancy counts.
4. **Distance Rule:** No two adjacent vertices on the board both carry a building.
5. **Robber Validity:** `0 <= robberHexIndex <= 18`.
6. **Non-Adjacent Red Tokens:** No two adjacent hexes both carry a `numberToken` in `{6, 8}`.
7. **Awards & VP Consistency:** `longestRoadOwner` and `largestArmyOwner` match recomputed exact awards; `publicVictoryPoints` and `totalVictoryPoints` match exact formulas.

### 9.3 Deterministic PRNG Contract (`src/catan/engine/rng.ts` <-> `rl_catan/sim/`)

- SplitMix32 seed normalization (`normalizeSeed`) + Mulberry32 `nextUint32` + unbiased rejection-sampled `nextInt(rngState, maxExclusive)`.
- `shuffle` uses Fisher-Yates from `i = length - 1` down to `1` drawing `nextInt(state, i + 1)`.
- `roll2d6` draws `die1 = nextInt(rngState, 6) + 1`, then `die2 = nextInt(rngState, 6) + 1`.
- Steal RNG draws `pick = nextInt(rngState, totalVictimCards)` and maps via canonical `RES0..RES4` prefix sums.
- Declarative conformance specification and all 87 verified edge-case transition tests live in `tests/catan/canonical-catan-5e.json`.
