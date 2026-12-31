# Elder Seals: Formal Rules Specification

**Title:** *Elder Seals — The Four Thresholds of Maine*  
**Setting:** 1920s Coastal & Timberland Maine (Casco Bay, Penobscot Woods, Mount Desert, and Passamaquoddy Bay).  
**Mechanical Baseline:** 100% mechanically isomorphic to *Pandemic: Reign of Cthulhu* (Chuck D. Yager / Matt Leacock, 2016 edition).  
**Primary Verification Sources:**
- Official 2016 12-page English Rulebook PDF (Pages 3-12: Components, Setup, Actions, Evil Stirs, Summoning, Shoggoths, Relics, Sanity, Play Example, Old Ones Fine Points, Relics Fine Points, Investigators Fine Points).
- Direct photographic verification of the complete physical 24-card Summoning deck (identifying the exact 8 Shoggoth-move cards), complete 12-card Old Ones deck, complete 12-card Relic deck, 7 Investigator cards (Sane + Insane), and 600-DPI game board inspection.

---

## 1. Original 1920s Maine Lovecraftian Branding & Complete Isomorphism Table

*Elder Seals* removes all third-party publisher branding and maps the four Lovecraftian New England towns onto real 1920s Maine coastal and timberland geography while preserving **100% exact mechanical and graph-theoretic isomorphism** (every vertex degree, every road edge, every bus stop, every Gate, both healing sanctuaries, the starting station, every Shoggoth-icon Summoning card, every Investigator ability, every Great Old One effect, and every Relic effect is identical 1:1). Public-domain Lovecraftian Mythos creatures and Great Old Ones (Cultists, Shoggoths, Cthulhu, Azathoth, Hastur, Nyarlathotep, Yog-Sothoth, Shub-Niggurath, Dagon, Ithaqua, Yig, Tsathoggua, Shudde M'ell, Atlach-Nacha) are retained.

### 1.1 Core Terminology Mapping

| Elder Seals Term | Canonical 2016 Counterpart | Mechanical Role |
| :--- | :--- | :--- |
| **Elder Seals — The Four Thresholds of Maine** | Pandemic: Reign of Cthulhu | Cooperative board game (2-4 investigators) |
| **Dread Rising** (4 cards) | Evil Stirs (4 cards) | Crisis cards shuffled into the 4 piles of the Player Deck |
| **Rite of Awakening** | Awakening Ritual | Reveals the next face-down Old One (no chain outbreaks) |
| **Seal / Warded Seal** | Seal Token / Elder Sign side | Placed on a sealed Gate; flipped to Warded by Granite Ward Stone |
| **Sanity Die** (6 faces) | Sanity Die (6 faces) | 2 Steady, 2 Fractured, 1 Shattered, 1 Ambush |
| **Steady** (2 faces) | Blank (2 faces) | No effect |
| **Fractured** (2 faces) | Delusional (2 faces) | Lose 1 Sanity token |
| **Shattered** (1 face) | Psychotic (1 face) | Lose 2 Sanity tokens |
| **Ambush** (1 face) | Paranoid (1 face) | Add 2 Cultists to your current location |
| **Walk** | Walk | 1 action: move along a connected route to an adjacent location |
| **Take the Bus** | Take the Bus | 1 action at any Bus Stop: discard Clue to travel |
| **Traverse Gate** | Use a Gate | 1 action: move between open Gates, then roll Sanity Die |
| **Defeat Cultist** | Defeat a Cultist | 1 action: remove 1 Cultist from current location |
| **Defeat Shoggoth** | Defeat a Shoggoth | 3 actions (same turn): remove 1 Shoggoth, draw 1 Relic from reserve |
| **Share Clue / Share Relic** | Give or Take 1 Clue / Relic | 1 action at same location (Clue must match current town) |
| **Seal Gate** | Seal a Gate | 1 action at open Gate: discard 5 matching Clues, clear 1 Cultist per town location |

### 1.2 Towns & 24 Locations Isomorphism (Maine SW / NW / NE / SE Layout)

| Maine Town (Region & Palette) | Canonical Town | Elder Seals ID | Elder Seals Name | Canonical Location | Special Properties | Shoggoth-Move Icon? |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Portland** (SW — Casco Bay; Warm Amber / Harbor Brick) | Arkham | `union_station` | Union Station | Train Station | **Start Location**, **Bus Stop** | No |
| Portland | Arkham | `observatory_hill` | Observatory Hill | University | Standard | **Yes** |
| Portland | Arkham | `old_port_precinct` | Old Port Precinct | Police Station | Standard | No |
| Portland | Arkham | `portland_head_light` | Portland Head Light | Park | **Portland Gate** | No |
| Portland | Arkham | `custom_house_lodge` | Custom House Lodge | Secret Lodge | Standard | **Yes** |
| Portland | Arkham | `munjoy_wharf` | Munjoy Wharf | Diner | **Bus Stop** | No |
| **Bangor** (NW — Penobscot Woods; Deep Spruce / Cedar) | Dunwich | `kenduskeag_cafe` | Kenduskeag Depot | Cafe | Standard | No |
| Bangor | Dunwich | `sawmill_ruins` | Old Sawmill | Old Mill | **Bangor Gate** | No |
| Bangor | Dunwich | `cedar_chapel` | Cedar Chapel | Church | **Healing Sanctuary** | No |
| Bangor | Dunwich | `penobscot_inn` | Penobscot Inn | Historic Inn | **Bus Stop** | **Yes** |
| Bangor | Dunwich | `timber_homestead` | Timber Homestead | Farmstead | Standard | No |
| Bangor | Dunwich | `caribou_bog` | Caribou Bog | Swamp | Standard | **Yes** |
| **Eastport** (NE — Passamaquoddy; Brine Teal / Sea-Fog) | Innsmouth | `quoddy_shipyard` | Quoddy Salvage Yard | Junkyard | Standard | No |
| Eastport | Innsmouth | `passamaquoddy_infirmary` | Quoddy Infirmary | Hospital | **Eastport Gate**, **Healing Sanctuary** | No |
| Eastport | Innsmouth | `sardine_cannery` | Sardine Cannery | Factory | **Bus Stop** | No |
| Eastport | Innsmouth | `old_sow_promenade` | Old Sow Seawall | Boardwalk | Standard | No |
| Eastport | Innsmouth | `tidewater_curios` | Tidewater Curios | Pawn Shop | Standard | **Yes** |
| Eastport | Innsmouth | `tidal_wharves` | Tidal Wharves | Docks | Standard | **Yes** |
| **Bar Harbor** (SE — Mount Desert; Slate Cobalt / Sea-Granite) | Kingsport | `acadia_pines` | Acadia Pines | Woods | Standard | **Yes** |
| Bar Harbor | Kingsport | `jordan_pond_lodge` | Jordan Pond Lodge | Great Hall | Standard | **Yes** |
| Bar Harbor | Kingsport | `harbor_fish_market` | Harbor Market | Market | **Bus Stop** | No |
| Bar Harbor | Kingsport | `thunder_hole_wharf` | Thunder Hole Pier | Wharf | Standard | No |
| Bar Harbor | Kingsport | `criterion_theater` | Criterion Theater | Theater | Standard | No |
| Bar Harbor | Kingsport | `bass_harbor_light` | Bass Harbor Light | Graveyard | **Bar Harbor Gate** | No |

**Verified Counts:** 4 Towns, 24 Locations (6 per town), 4 Gates (1 per town), 5 Bus Stops (2 in Portland: `union_station` & `munjoy_wharf`; 1 each in Bangor, Eastport, Bar Harbor), 2 Healing Sanctuaries (`cedar_chapel`, `passamaquoddy_infirmary`), and exactly **8 Summoning cards with the Shoggoth-move icon** (exact 2 per town; 0 on Gate locations).

### 1.3 Investigators Isomorphism (7 Roles)

| Elder Seals ID | Elder Seals Role (1920s Maine) | Canonical Role | Sane Actions | Insane Actions |
| :--- | :--- | :--- | :---: | :---: |
| `investigator` | Harbor Detective | Detective | 4 | 3 |
| `physician` | Coastal Physician | Doctor | 5 | 4 |
| `chauffeur` | Timberland Driver | Driver | 4 | 3 |
| `slayer` | Deepwater Harpooner | Hunter | 4 | 3 |
| `illusionist` | Antiquarian Illusionist | Magician | 4 | 3 |
| `esotericist` | Lighthouse Keeper | Occultist | 4 | 3 |
| `correspondent` | Gazette Correspondent | Reporter | 4 | 3 |

### 1.4 Great Old Ones Isomorphism (12 Cards)

| Elder Seals ID | Great Old One | Epithet | Type | Mechanical Summary |
| :--- | :--- | :--- | :--- | :--- |
| `cthulhu` | Cthulhu | The Sleeper of R'lyeh | Final (`X`) | Always slot 7; awakening immediately ends the game in defeat. |
| `azathoth` | Azathoth | The Nuclear Chaos | Permanent ($\infty$) | Permanently remove 3 Cultists from unused supply (pool 26 -> 23). |
| `atlach_nacha` | Atlach-Nacha | The Weaver of the Abyss | Instant | Each investigator places 1 Cultist on their space or loses 1 Sanity (`lose_sanity` legal only if `!isInsane && sanity >= 2`; Insane or `sanity === 1` must choose `place_cultist`). |
| `dagon` | Dagon | Lord of the Deep | Instant | Place 1 Cultist on every Gate location (open or sealed). |
| `hastur` | Hastur | The Unspeakable | Instant | Draw bottom Summoning card, place 1 Shoggoth there, discard it, then move every Shoggoth 1 step toward nearest open Gate. |
| `ithaqua` | Ithaqua | The Wind-Walker | Permanent ($\infty$) | To Walk out of a location with >= 2 Cultists, must first Defeat a Cultist there. |
| `nyarlathotep` | Nyarlathotep | The Crawling Chaos | Permanent ($\infty$) | Investigators may no longer perform Traverse Gate (Use a Gate). |
| `shub_niggurath` | Shub-Niggurath | The Black Goat of the Woods | Instant | Draw 4 cards from bottom of Summoning deck, place 1 Cultist on each, discard them. |
| `shudde_mell` | Shudde M'ell | The Burrower Beneath | Instant | All players collectively lose 3 / 4 / 5 Sanity tokens (for 2 / 3 / 4 players). |
| `tsathoggua` | Tsathoggua | The Sleeper of N'kai | Instant | All players collectively discard 2 / 3 / 4 cards from hand (for 2 / 3 / 4 players). |
| `yig` | Yig | Father of Serpents | Permanent ($\infty$) | Sealing a Gate requires 1 additional Clue card from a connected town. |
| `yog_sothoth` | Yog-Sothoth | The Key and the Gate | Permanent ($\infty$) | Only the active player may play Relic cards. |

### 1.5 Relics Isomorphism (12 Cards — 1920s Maine Artifacts)

| Elder Seals ID | Elder Seals Name | Canonical Name | Sanity Roll? | Mechanical Summary |
| :--- | :--- | :--- | :---: | :--- |
| `beacon_lamp` | Keeper's Beacon Lamp | Alhazred's Flame | Yes | Remove up to 4 Cultists (from any spaces) OR 1 Shoggoth anywhere on board (no Relic reward). |
| `scrimshaw_idol` | Scrimshaw Idol | Alien Carving | Yes | Active player gains +3 actions this turn (Actions phase only). |
| `granite_fetish` | Granite Sea-Fetish | Bizarre Statue | Yes | Skip the next Summoning step (draw 0 Summoning cards). |
| `bowdoin_folio` | Bowdoin Folio | Book of Shadow | Yes | Look at and reorder the top 4 cards of the Player Deck (or all remaining if < 4). |
| `granite_ward_stone` | Granite Ward Stone | Elder Sign | Yes | Pick a town with a sealed Gate; flip its Seal to Warded. No new Cultist or Shoggoth may be placed in that town. |
| `mariners_sandglass` | Mariner's Sandglass | Last Hourglass | Yes | Active player takes any 1 Clue card from the Player discard pile into hand. |
| `fresnel_lens` | Abyssal Fresnel Lens | Mi-Go Eye | Yes | Next Gate sealed requires 1 fewer Clue card (may apply to Yig's connected-town card). |
| `sigil_of_leng` | Sigil of Leng | Seal of Leng | Yes | Permanently cancel 1 revealed Permanent ($\infty$) Old One (returns Azathoth's 3 Cultists to supply). |
| `silver_harbor_key` | Silver Lighthouse Key | Silver Key | Yes | Active player instantly moves to any location on the board (triggers Shoggoth check if occupied). |
| `fog_bell_chime` | Chime of the Fog Bell | Song of Kadath | **No** | All players regain 1 Sanity OR one player regains full Sanity (4). Cures insanity without sanctuary teleport. |
| `caulked_iron_box` | Caulked Iron Strongbox | Warded Box | **No** | Until the end of the playing player's next turn, no player makes Sanity rolls. |
| `binnacle_mirror` | Binnacle Mirror | Xaos Mirror | Yes | Swap 1 Clue card in your hand with 1 Clue card in any other player's hand, regardless of locations. |

---

## 2. Exact Component Inventory

Verified directly from Official Rulebook Pages 4-5:
- **1 Game Board:** 24 interconnected Maine locations across 4 towns, 7 Old One track spaces (`0..5` plus final slot `X`), printed Summoning Rate track.
- **26 Cultist Figures** (global supply pool).
- **3 Shoggoth Figures** (global supply pool).
- **4 Seal Tokens** (one per town; reverse side is the Granite Ward Stone / Elder Sign).
- **7 Investigator Cards** (double-sided: Sane / Insane) and **7 Investigator Figures**.
- **18 Sanity Tokens** (each investigator starts with 4; max 4 per investigator).
- **1 Custom 6-sided Sanity Die:** 2 Steady (`blank`), 2 Fractured (`lose_1_sanity`), 1 Shattered (`lose_2_sanity`), 1 Ambush (`spawn_2_cultists`).
- **12 Old One Cards:** Cthulhu + 11 randomized Old Ones (5 Permanent, 6 Instant).
- **44 Clue Cards:** 11 per town (Portland, Bangor, Eastport, Bar Harbor).
- **12 Relic Cards:** unique single-use artifacts (removed from the game when played).
- **4 Dread Rising Cards** (*Evil Stirs*): ALWAYS 4 cards across all difficulties (official rulebook p. 4-5; difficulty scales by removing Clue cards, NOT adding Dread Rising cards).
- **24 Summoning Cards:** 1 per board location; exactly 8 carry the Shoggoth-move icon (2 per town).

---

## 3. Exact Board Graph & Topology

### 3.1 Adjacency List (24 Vertices, 31 Undirected Edges)

Every edge is undirected and symmetric (100% isomorphic to the 2016 board graph):

**Portland / Casco Bay (8 intra-town edges + 2 cross-town routes):**
1. `union_station` <-> `observatory_hill`, `kenduskeag_cafe` (Bangor — Maine Central Rail)
2. `observatory_hill` <-> `union_station`, `old_port_precinct`, `portland_head_light`
3. `old_port_precinct` <-> `observatory_hill`, `portland_head_light`, `custom_house_lodge`, `munjoy_wharf`
4. `portland_head_light` <-> `observatory_hill`, `old_port_precinct`, `custom_house_lodge`
5. `custom_house_lodge` <-> `old_port_precinct`, `portland_head_light`, `munjoy_wharf`
6. `munjoy_wharf` <-> `old_port_precinct`, `custom_house_lodge`, `quoddy_shipyard` (Eastport — Gulf of Maine Night Packet)

**Bangor / Penobscot Woods (6 intra-town edges + 2 cross-town routes):**
7. `kenduskeag_cafe` <-> `union_station` (Portland), `cedar_chapel`
8. `sawmill_ruins` <-> `cedar_chapel` *(degree 1 dead-end Gate)*
9. `cedar_chapel` <-> `kenduskeag_cafe`, `sawmill_ruins`, `timber_homestead`, `penobscot_inn`
10. `penobscot_inn` <-> `cedar_chapel`, `timber_homestead`
11. `timber_homestead` <-> `cedar_chapel`, `penobscot_inn`, `caribou_bog`
12. `caribou_bog` <-> `timber_homestead`, `jordan_pond_lodge` (Bar Harbor — Penobscot Timber Road)

**Eastport / Passamaquoddy (6 intra-town edges + 2 cross-town routes):**
13. `quoddy_shipyard` <-> `munjoy_wharf` (Portland), `tidewater_curios`
14. `passamaquoddy_infirmary` <-> `tidewater_curios`, `sardine_cannery`
15. `sardine_cannery` <-> `passamaquoddy_infirmary`, `tidewater_curios`, `old_sow_promenade`
16. `old_sow_promenade` <-> `sardine_cannery`, `tidal_wharves`
17. `tidewater_curios` <-> `quoddy_shipyard`, `passamaquoddy_infirmary`, `sardine_cannery`
18. `tidal_wharves` <-> `old_sow_promenade`, `acadia_pines` (Bar Harbor — Downeast Coastal Road)

**Bar Harbor / Mount Desert (7 intra-town edges + 2 cross-town routes):**
19. `acadia_pines` <-> `tidal_wharves` (Eastport), `jordan_pond_lodge`, `harbor_fish_market`
20. `jordan_pond_lodge` <-> `caribou_bog` (Bangor), `acadia_pines`, `harbor_fish_market`
21. `harbor_fish_market` <-> `acadia_pines`, `jordan_pond_lodge`, `thunder_hole_wharf`, `criterion_theater`
22. `thunder_hole_wharf` <-> `harbor_fish_market`, `bass_harbor_light`
23. `criterion_theater` <-> `harbor_fish_market`, `bass_harbor_light`
24. `bass_harbor_light` <-> `thunder_hole_wharf`, `criterion_theater`

*(Mechanically, the Maine Central Rail line `union_station <-> kenduskeag_cafe` and the Gulf of Maine Night Packet sea route `munjoy_wharf <-> quoddy_shipyard` function identically to normal adjacent Walk/Shoggoth edges; their `routeStyle` is purely cartographic.)*

### 3.2 Town-Level Macro-Adjacency (for Yig)

The 4 towns form a strict 4-cycle connected by exactly 4 inter-town routes:
- **Portland** connects to: `bangor` (`union_station` <-> `kenduskeag_cafe`) and `eastport` (`munjoy_wharf` <-> `quoddy_shipyard`). NOT Bar Harbor.
- **Bangor** connects to: `portland` and `bar_harbor` (`caribou_bog` <-> `jordan_pond_lodge`). NOT Eastport.
- **Eastport** connects to: `portland` and `bar_harbor` (`tidal_wharves` <-> `acadia_pines`). NOT Bangor.
- **Bar Harbor** connects to: `bangor` and `eastport`. NOT Portland.

### 3.3 Summoning Rate Track

Printed directly under the Old One slots on the board:
- **0 Old Ones revealed (starting rate):** `2`
- **1st Old One revealed (slot 0):** `2`
- **2nd Old One revealed (slot 1):** `2`
- **3rd Old One revealed (slot 2):** `2`
- **4th Old One revealed (slot 3):** `3`
- **5th Old One revealed (slot 4):** `3`
- **6th Old One revealed (slot 5):** `3`
- **7th Old One revealed (slot 6, Cthulhu):** `X` (immediate defeat)

Thus `SUMMONING_RATE_BY_REVEALED_COUNT = [2, 2, 2, 2, 3, 3, 3]`.

---

## 4. Official Setup Procedure

Follow Official Rulebook Steps 1-8 (Pages 4-5) in exact sequence:

1. **Board & Supply:** Place 26 Cultists and 3 Shoggoths in supply. All 4 Gates start open and unwarded. Place **Cthulhu** face-down in slot 6 (`X`).
2. **Old Ones Track:** Shuffle the other 11 Old One cards, place 6 face-down in slots `0..5` to the left of Cthulhu, and remove the remaining 5 unused Old Ones from the game.
3. **Initial Board Seeding (Cultists & Shoggoth):** Shuffle all 24 Summoning cards to form the Summoning Deck.
   - Reveal top 2 cards: place **3 Cultists** on each location.
   - Reveal next 2 cards: place **2 Cultists** on each location.
   - Reveal next 2 cards: place **1 Cultist** on each location.
   - Reveal 1 more card (7th): place **1 Shoggoth** on that location.
   - Place all 7 revealed cards face-up in the Summoning Discard Pile. (Shoggoth-move icons on these 7 setup cards do **NOT** trigger Shoggoth movement; total seeded Cultists = 12, leaving 14 in supply; seeded Shoggoths = 1, leaving 2 in supply.)
4. **Investigators:** Supports **2, 3, or 4 investigators** (solo play uses 2 investigators controlled by one player under 2-player rules). Official drafting deals 2 random Investigator cards; first player chooses 1, refill to 2, next player chooses, etc. (Digital lobby also supports explicit role selection or random assignment.)
   - Place every chosen investigator at **`union_station`** (Union Station, Portland).
   - Give every investigator **4 Sanity tokens** (`sanity = 4`, `isInsane = false`).
   - *Setup Edge Case (Union Station Shoggoth):* If the 7th setup Summoning card placed the initial Shoggoth on `union_station`, every investigator starting there immediately rolls the Sanity Die before Turn 1 begins (verified by designer/community FAQ; note any Cultists spawned by Ambush on `union_station` follow normal 3-cultist cap & Rite of Awakening rules).
5. **Difficulty (Clue Card Adjustment):**
   - **Introductory:** keep all **44 Clue cards** (11 per town).
   - **Standard:** remove **1 Clue card per town** -> **40 Clue cards** (10 per town).
   - **Expert:** remove **2 Clue cards per town** -> **36 Clue cards** (9 per town).
6. **Relic Selection & Initial Hands:**
   - Shuffle all 12 Relic cards. Randomly select **4 / 5 / 6 Relics** for **2 / 3 / 4 investigators**, respectively.
   - Place the remaining **8 / 7 / 6 unused Relics** face-down as the **Relic Reserve Pile** (used when defeating Shoggoths and for the Antiquarian Illusionist's starting Relic).
   - Shuffle the selected Relics into the difficulty-adjusted Clue cards to form the pre-crisis Player Deck.
   - Deal starting hands from this deck:
     - **2 investigators:** **4 cards** each (8 dealt)
     - **3 investigators:** **3 cards** each (9 dealt)
     - **4 investigators:** **2 cards** each (8 dealt)
   - **Antiquarian Illusionist Starting Ability:** If the Antiquarian Illusionist (`illusionist`) is in play, draw 1 Relic from the **Relic Reserve Pile** and add it to their starting hand (happens after the Relic Reserve Pile is formed; their Sane hand limit is 8).
7. **Insert Dread Rising (Evil Stirs) Cards:**
   - Divide the remaining Player Deck into **4 face-down piles** as equal in size as possible.
   - Shuffle **1 Dread Rising card** into each of the 4 piles.
   - Stack the 4 piles to form the final Player Deck, placing **smaller piles at the bottom** (larger piles on top).
8. **Begin Play:** First player starts Turn 1 in the `actions` phase.

---

## 5. Turn Structure

Each investigator's turn consists of **3 strict sequential phases**:

1. **Actions Phase (`actions`):** Perform **up to** the investigator's maximum actions (normally 4 Sane / 3 Insane; Coastal Physician has 5 Sane / 4 Insane; modified by Scrimshaw Idol +3, going insane -1, or becoming sane +1). Players may repeat actions or stop early (`end_actions`).
   - *Insane Antiquarian Illusionist Requirement:* Do **NOT** block `end_actions` while holding a Relic (rulebook p. 12 requires playing a Relic *"during your turn"*, not before ending Actions, so players may hold `granite_fetish` until after Step 2). Instead, at the end of Step 3 (immediately before turn handoff), if the active investigator is an **Insane Antiquarian Illusionist** with `!playedRelicThisTurn` and `hand` contains at least 1 Relic, open `PendingInsaneIllusionistRelicPrompt`. Strictly while forced by this prompt, any held Relic — including `scrimshaw_idol` (`mode: 'noop'`, granting 0 actions), `sigil_of_leng` (`targetOldOneId: null`), `granite_ward_stone` (`town: null`), `mariners_sandglass` (`cardUid: null`), `beacon_lamp` (`mode: 'noop'`), `binnacle_mirror` (`mode: 'noop'`), or `bowdoin_folio` on an empty deck — may be played *"even if the effect would do nothing"* (rulebook p. 12), preventing any deadlock.
2. **Draw Cards Phase (`draw`):** Draw the top **2 cards together** from the Player Deck.
   - **Immediate Loss Check:** If, when about to draw, **fewer than 2 cards** remain in the Player Deck, the investigators immediately **lose** (`player_deck_exhausted`). Never reshuffle the Player Discard Pile.
   - Add drawn Clue and Relic cards to the active investigator's hand.
   - **Resolve Dread Rising Cards:** If 1 Dread Rising card is drawn, resolve all 4 steps completely before any Relic may be played or hand limit checked. If **2 Dread Rising cards** are drawn together, resolve all 4 steps of the first card, open an optional Relic-play window (rulebook p. 8: *"When 2 Evil Stirs are drawn together, Relics can be played after resolving the first Evil Stirs"*), then resolve all 4 steps of the second card. Remove resolved Dread Rising cards from the game (do NOT draw replacements).
   - **Hand Limit Check:** After resolving any Dread Rising cards (or any card gain / Illusionist insanity transition), if an investigator holds more than their hand limit (**7**, or **8** for Sane Antiquarian Illusionist), open `PendingHandLimitPrompt`. The recipient resolves it via `resolve_hand_limit_discard` OR any legal `play_relic`, repeating until `hand.length <= mustReduceTo`.
3. **Summoning Phase (`summon`):**
   - If **Granite Sea-Fetish** (*Bizarre Statue*) is active, consume `skipNextSummoningStep` and skip Step 3 entirely (flip 0 cards).
   - Otherwise, lock `cardsToDraw = currentSummoningRate` at the **start** of the Summoning phase (rulebook p. 8: *"If the summoning rate increases during the Summoning step, follow the summoning rate you were using at the beginning of the Summoning step. The new summoning rate only takes effect at the start of the next Summoning step."*).
   - Reveal cards **one at a time**:
     1. Place **1 Cultist** on the location named on the card (subject to Granite Ward Stone protection, 3-cultist cap -> Rite of Awakening, and cultist supply loss check).
     2. Discard the revealed card to the Summoning Discard Pile.
     3. If the card displays the **Shoggoth-move icon** (one of the 8 icon locations), move every Shoggoth currently on the board **1 location closer to the nearest open Gate** (see Section 8).
     4. *Empty Summoning Deck Mid-Step:* If the Summoning Deck ever runs empty during Step 3, shuffle the Summoning Discard Pile to form a new Summoning Deck, **excluding** cards already revealed during this current Summoning step (they stay in the discard pile; rulebook p. 8).
   - After resolving all drawn Summoning cards (and any Insane Illusionist mandatory Relic if still pending, plus checking `caulked_iron_box` expiry at end of owner's next turn), advance `activePlayerIndex = (activePlayerIndex + 1) % players.length` and begin the next turn.

---

## 6. Actions Reference

### 6.1 Movement Actions

*Universal Shoggoth Entry Rule:* Whenever ANY movement (Walk, Bus, Gate, Silver Lighthouse Key, or Insane Sanctuary Teleport) causes an investigator to **end their movement** on a location occupied by 1 or more Shoggoths, that investigator immediately rolls the **Sanity Die once** (even if multiple Shoggoths occupy the destination).

1. **Walk (1 action):**
   - Move to an adjacent location connected by a board route (road, rail, or packet line).
   - **Ithaqua Restriction:** If Ithaqua is awake (and uncanceled) and the investigator starts in a location with **>= 2 Cultists**, they cannot Walk out until they have performed `defeat_cultist` at that location (`defeatedCultistAtLocationThisTurn === locationId`), or Cultists at that location drop to `<= 1` by any other means (e.g., Lighthouse Keeper or Keeper's Beacon Lamp). `defeatedCultistAtLocationThisTurn` resets to `null` immediately whenever the investigator leaves that location (via Walk, Bus, Gate, Relic, or Sanctuary teleport) and at the start of each turn. Timberland Driver **ignores Ithaqua** on both Sane and Insane sides; Ithaqua does NOT block Bus, Gate, or Silver Lighthouse Key travel.
   - **Timberland Driver (Sane):** May move **1 or 2** route steps in a single Walk action. Passing through a Shoggoth on step 1 without stopping does NOT force a Sanity roll; stopping on a Shoggoth does.
   - **Timberland Driver (Insane):** **MUST** move **exactly 2** route steps in a single Walk action (may backtrack `A -> B -> A` if desired; cannot stop after 1 step). Still ignores Ithaqua.
2. **Take the Bus (1 action):**
   - Must currently stand on one of the **5 Bus Stops** (`union_station`, `munjoy_wharf`, `penobscot_inn`, `sardine_cannery`, `harbor_fish_market`).
   - Two modes (discard 1 Clue card to Player Discard Pile):
     - **Destination Town Ticket:** Discard a Clue card of town `T` -> move to **any location in town `T`**.
     - **Current Town Charter:** Discard a Clue card matching your **current town** -> move to **any location in any town** on the board.
   - **Gazette Correspondent (Sane):** May discard **any** Clue card (regardless of town) to move to **any location in any town**. Also has a separate 1-action ability **`correspondent_bus_hop`**: move from any Bus Stop to any other Bus Stop without discarding a card.
   - **Gazette Correspondent (Insane):** May **NO LONGER** perform `take_bus` (and loses `correspondent_bus_hop`).
3. **Traverse Gate / Use a Gate (1 action):**
   - Must stand on an **open (unsealed)** Gate location; move directly to any other **open (unsealed)** Gate location.
   - Cannot move from or to a sealed Gate.
   - **Blocked by Nyarlathotep:** If Nyarlathotep is awake (and uncanceled), `use_gate` is illegal.
   - **Sanity Roll:** After completing movement, roll the Sanity Die once for using the Gate. If the destination also contains a Shoggoth, roll the Sanity Die a **second** time (rulebook p. 6).

### 6.2 Special Actions

4. **Defeat Cultist (1 action):**
   - Remove **1 Cultist** from your current location and return it to the supply.
   - **Deepwater Harpooner (Sane & Insane):** Removes **ALL Cultists** from your current location for 1 action.
5. **Defeat Shoggoth (3 actions — must all be spent on the same turn):**
   - Remove **1 Shoggoth** from your current location and return it to the supply.
   - Immediately draw **1 Relic card** from the top of the **Relic Reserve Pile** and add it to your hand (triggers Hand Limit check if hand exceeds limit). If the Relic Reserve Pile is empty, the Shoggoth is still defeated with no Relic drawn.
   - *Note:* Removing a Shoggoth via Keeper's Beacon Lamp (Alhazred's Flame) does **NOT** grant a Relic.
   - **Deepwater Harpooner (Sane):** Once per turn, may perform `defeat_shoggoth` for **1 action** instead of 3 (still draws a Relic). *(Loses this discount when Insane.)*
6. **Give or Take 1 Clue Card (1 action):**
   - Both investigators must occupy the **exact same location** and agree.
   - The Clue card transferred **must match the town** of that shared location.
   - If the recipient exceeds their hand limit (7, or 8 for Sane Antiquarian Illusionist), they must immediately discard a card or play a Relic.
   - **Harbor Detective (Insane):** Whenever an Insane Harbor Detective participates (either as giver OR receiver, on their turn OR another player's turn), the active player must spend **2 actions** instead of 1. (Applies ONLY to Clue trades, NOT Relic trades.)
7. **Give or Take 1 Relic Card (1 action):**
   - Both investigators must occupy the **exact same location** and agree. Any Relic card may be transferred regardless of town.
   - Triggers Hand Limit check on the recipient if exceeded.
   - **Antiquarian Illusionist (Sane):** At **any time** (even outside their own turn, except mid-card-resolution), may Give or Take 1 Relic for **0 actions (free)** with an investigator sharing their location.
   - **Antiquarian Illusionist (Insane):** May **no longer Give** Relics (neither as a paid action nor free), though they may still **Take** Relics (costs 1 action).
8. **Seal a Gate (1 action):**
   - Must stand on an **open (unsealed)** Gate location of town `T`.
   - **Base Cost:** Discard **5 Clue cards** matching town `T` to the Player Discard Pile.
   - **Modifiers (stackable, with explicit Yig interaction from rulebook p. 11):**
     - **Harbor Detective (Sane & Insane):** Base matching-town requirement is **4** instead of 5. Cannot reduce Yig's extra connected-town card.
     - **Yig (Permanent, if active & uncanceled):** Must ALSO discard **1 Clue card** from a town directly connected to `T` (Section 3.2).
     - **Abyssal Fresnel Lens / Mi-Go Eye (if active):** Reduces total required Clue cards by **1** (and is then discarded). When Yig is active, the player may choose to apply this -1 discount either to the matching-town cards OR to Yig's connected-town card (e.g., with Yig + Lens + normal investigator: either 5 matching + 0 connected, OR 4 matching + 1 connected; with Harbor Detective + Yig + Lens: either 4 matching + 0 connected, OR 3 matching + 1 connected).
   - **Effects upon Sealing:**
     1. Place town `T`'s Seal token onto the Gate (`sealed = true`).
     2. **Immediate Victory Check:** If all 4 Gates are now sealed, investigators **win immediately** (skip remaining cleanup/teleport).
     3. Remove **1 Cultist** from **each** location in town `T` (that has >= 1 Cultist) and return them to supply.
     4. **Curing Insanity:** If the investigator who sealed the Gate was **Insane**, they **must** cure (cannot decline):
        - Choose **`cedar_chapel`** (Cedar Chapel) or **`passamaquoddy_infirmary`** (Quoddy Infirmary) and immediately teleport there.
        - Flip to their **Sane** side, restore full starting sanity (`sanity = 4`, `isInsane = false`), restore Sane abilities and action max, and **immediately gain +1 action on this turn** (even if sealing the Gate was their last action!).
        - If the chosen sanctuary contains a Shoggoth, roll the Sanity Die upon arrival.

### 6.3 Role-Specific Special Actions

- **Lighthouse Keeper / Esotericist (Sane):**
  - `esotericist_move_cultist` (**1 action**): Pick any 1 Cultist anywhere on the board and move it **1 or 2 connected steps** along board routes (`from -> to`, or `from -> via -> to`). Destination constraints: (a) destination `to` MUST have `< 3` Cultists (cannot exceed the 3-cultist cap; moving a Cultist never triggers a Rite of Awakening), and (b) cannot move a Cultist from outside a Granite-Ward-protected town into a Warded town (moving between locations within the same Warded town is permitted). Moving a Cultist out of a 2-cultist space lifts Ithaqua's restriction at that location.
  - `esotericist_move_shoggoth` (**2 actions**): Pick any 1 Shoggoth anywhere on the board and move it **1 connected step** to an adjacent location. If moved into a location occupied by investigator(s), each investigator there rolls the Sanity Die. Moving a Shoggoth onto an open Gate does NOT immediately trigger a Rite of Awakening (it only triggers when a Shoggoth on an open Gate would move via a Shoggoth-move icon or Hastur).
- **Lighthouse Keeper / Esotericist (Insane):**
  - `esotericist_insane_move_cultists` (**1 action**): Move **1 or 2 distinct Cultists** **1 connected step each** (subject to the same destination `< 3` Cultist cap and Warded-town entry rule, evaluated sequentially so two Cultists cannot push a destination over 3). Loses Shoggoth-moving ability.
- **Gazette Correspondent (Insane):**
  - `correspondent_insane_recover_clue` (**0 actions / free, once per turn**): Take 1 Clue card matching your current town from the Player Discard Pile into your hand (triggers Hand Limit check).

---

## 7. Dread Rising (Evil Stirs) Resolution

Whenever a Dread Rising card is drawn during Step 2 (Draw Cards), resolve all **4 steps strictly in order** (no Relic may be played between drawing a Dread Rising card and finishing its 4 steps):

1. **Fight the Madness:** Active investigator rolls the Sanity Die and applies its effect.
2. **Awakening:** Reveal the leftmost face-down Old One card on the track and apply its effect immediately (if Cthulhu, immediate defeat).
3. **A Shoggoth Appears:** Draw the **bottom** card of the Summoning Deck.
   - Place **1 Shoggoth** on that location (UNLESS that location's town is protected by **Granite Ward Stone / Elder Sign**, in which case skip placement — no supply loss!).
   - If not blocked by Ward and `shoggothSupply === 0`, immediate defeat (`no_shoggoths_in_supply`).
   - If any investigators occupy that location when the Shoggoth is placed, each of them rolls the Sanity Die.
   - Discard that Summoning card to the Summoning Discard Pile.
4. **Cultists Regroup:** Shuffle **only** the Summoning Discard Pile and place it face-down **on top of** the existing Summoning Deck.

Remove the Dread Rising card from the game. If **2 Dread Rising cards** were drawn in the same draw step: resolve all 4 steps of the first, open a Relic-play window, then resolve all 4 steps of the second (on the second card, only the single bottom Summoning card drawn in Step 3 is in the discard pile and goes back on top of the Summoning Deck).

---

## 8. Shoggoth Movement, Shortest Path & Tie-Breaking

Triggered **ONLY** by:
- A Summoning card with the Shoggoth-move icon revealed during **Step 3 (Summoning)** (NOT during Setup, Dread Rising Step 3, or Shub-Niggurath).
- **Hastur's** immediate awakening effect (after placing Hastur's Shoggoth).

Resolution for each Shoggoth currently on the board (process Shoggoths **1 at a time** in deterministic location order; when 2 or more Shoggoths occupy the same location, `remainingShoggothsToMove` contains duplicate `LocationId` entries — one entry per Shoggoth — and each move step immediately resolves investigator Sanity rolls before the next Shoggoth moves; if an Awakening Ritual ends the game via Cthulhu, stop immediately):
1. **Already on an Open Gate:** If the Shoggoth starts on an **open (unsealed)** Gate location, do NOT move it to another space — remove it from the board (return to supply) and immediately trigger a **Rite of Awakening**!
2. **Not on an Open Gate:** Compute the shortest unweighted route distance (BFS over the 31 board edges) from the Shoggoth's current location to every **open (unsealed)** Gate.
   - Let $d^*$ be the minimum distance to any open Gate.
   - Find all adjacent locations `nextLoc` such that `dist(nextLoc, someOpenGate) === d^* - 1`.
   - If there is **exactly 1** optimal next location, move the Shoggoth there automatically.
   - If there are **2 or more** distinct optimal next locations (either equidistant to 2+ open Gates, or 2 equally short routes to the same open Gate), open a **`shoggoth_tie_break`** prompt for the **active player** to choose among those optimal adjacent locations.
   - *Granite Ward Stone Note:* Granite Ward Stone prevents **placing** new Cultists or Shoggoths in a sealed town; an existing Shoggoth may still **move through** locations in a warded town en route to an open Gate.
   - **Sanity Roll on Entry:** If the Shoggoth moves into a location occupied by 1 or more investigators, **every investigator** in that location rolls the Sanity Die once.
   - **Entering an Open Gate:** Per Official Rulebook Pages 8 & 10 Play Example, a Shoggoth moving onto an open Gate stays on that Gate (triggering Sanity rolls for any investigators there). It is only removed and triggers a Rite of Awakening if it is **already on an open Gate when instructed to move again**.

---

## 9. Cultist Placement, Cap & Rite of Awakening

Whenever 1 or more Cultists are to be placed on location `L` (from Summoning, Ambush die roll, Atlach-Nacha, Dagon, or Shub-Niggurath), resolve **one Cultist at a time**:
1. **Ward Check:** If `L`'s town has `warded === true` (Granite Ward Stone), do NOT place the Cultist (and do NOT trigger Rite of Awakening or supply shortage).
2. **3-Cultist Cap:** If `L` already has **3 Cultists**, do **NOT** place a 4th Cultist (and do NOT consume a Cultist from supply). Instead, immediately trigger a **Rite of Awakening** (reveal the next Old One card and resolve its effect).
   - *Ambush (+2 Cultists) on 2 or 3 Cultists:* Processed one at a time (on 2 Cultists: 1st brings it to 3, 2nd triggers 1 Rite of Awakening; on 3 Cultists: each attempted placement triggers a Rite of Awakening).
3. **Supply Check:** If `L` has `< 3` Cultists and `cultistSupply === 0`, the investigators immediately **lose** (`no_cultists_in_supply`).
4. Otherwise decrement `cultistSupply` by 1 and increment `L.cultists` by 1.

---

## 10. Sanity Die, Insanity & Curing

### 10.1 Triggers Requiring a Sanity Roll
Unless **Caulked Iron Strongbox** (*Warded Box*) is active (or Insane Antiquarian Illusionist playing a Relic, or playing Chime of the Fog Bell / Caulked Iron Strongbox), roll the 6-sided Sanity Die:
1. After completing a **Traverse Gate** (`use_gate`) action.
2. After resolving the effect of a **Relic card** (the player who played it rolls).
3. Whenever you **enter** a location occupied by >= 1 Shoggoth, or whenever a Shoggoth **enters** your location (by placement during setup/Dread Rising/Hastur OR by movement during Summoning/Hastur/Lighthouse Keeper). *(Rolling once per entry/movement event, even if 2 Shoggoths occupy the destination; if using a Gate onto a Shoggoth, roll twice: once for Gate, once for Shoggoth.)*
4. As Step 1 of a drawn **Dread Rising** (*Evil Stirs*) card.
5. **Insane Deepwater Harpooner Special Roll:** Once per turn, the first time an Insane Deepwater Harpooner enters a location with **0 Cultists**, roll the Sanity Die — on Fractured or Shattered, place 1 Cultist there instead of losing Sanity (unless that location's town is protected by Granite Ward Stone, which blocks placing the Cultist and emits `ward_blocked_spawn`); Steady and Ambush are ignored. (Suppressed by Caulked Iron Strongbox!)

### 10.2 Going Insane & Effects
- Each investigator starts with `sanity = 4` (max 4).
- When `sanity` reaches `0`, the investigator immediately becomes **Insane** (`isInsane = true`):
  - **All-Insane Defeat Check:** If ALL investigators are now Insane, the game ends immediately in defeat (`all_investigators_insane`).
  - Maximum actions per turn decreases by 1 (4 -> 3; Coastal Physician 5 -> 4). If it is currently this investigator's `actions` phase and `actionsRemaining > 0`, immediately decrement `actionsRemaining` by 1 (minimum 0).
  - Special abilities switch exclusively to the **Insane** side.
  - **Antiquarian Illusionist Hand Limit Drop:** Hand limit drops immediately from 8 to 7; if holding 8 cards, must immediately resolve Hand Limit discard/Relic play.
- While Insane, an investigator **still rolls the Sanity Die** when instructed: Fractured/Shattered cause no further sanity loss, while **Ambush (+2 Cultists)** still applies in full!

### 10.3 Curing Insanity
Two ways to become Sane again:
1. **Sealing a Gate while Insane:** Mandatory teleport to `cedar_chapel` or `passamaquoddy_infirmary`, restore `sanity = 4`, flip to Sane side, immediately gain **+1 action** this turn.
2. **Chime of the Fog Bell (Song of Kadath):** Restores 1 Sanity (all players option) or full 4 Sanity (single player option). An Insane investigator who regains >= 1 Sanity flips to their Sane side, regains Sane abilities and action max, does **NOT** teleport to a sanctuary, and if it is currently their **Actions** step (including right after their last action before entering Draw), gains **+1 action** this turn! (Rulebook p. 11: if drawn during Draw step, playing it does NOT grant an extra action because Actions step has ended.)

---

## 11. Relic Timing & Fine Points

- Playing a Relic costs **0 actions** and removes the Relic permanently from the game.
- **Who may play:** Any player may play a Relic on any turn, **UNLESS Yog-Sothoth is awake (and uncanceled)**, in which case only the **active player** may play Relics.
- **When Relics may be played:** At any time during `actions`, between actions, right after the last action before `draw`, during `draw` after resolving a Dread Rising card (including between 2 Dread Rising cards drawn together), before/after `summon`, **EXCEPT** never in between drawing and resolving a card (e.g., cannot interrupt an in-progress Dread Rising card, cannot interrupt an Old One reveal, cannot interrupt a Summoning card mid-resolution).
- **Scrimshaw Idol (Alien Carving):** May only be played during the `actions` phase (not during `draw` or `summon`, rulebook p. 11), with one strict exception: if an **Insane Antiquarian Illusionist** is forced to play a Relic by `PendingInsaneIllusionistRelicPrompt` at the end of their turn, `scrimshaw_idol` may be played as a 0-action no-op (`mode: 'noop'`, *"even if the effect would do nothing"*, rulebook p. 12).
- **Caulked Iron Strongbox (Warded Box):** Suppresses ALL Sanity Die rolls until the end of the playing investigator's **next** turn.
  - If played during the playing investigator's own turn `T`: lasts through the remainder of turn `T`, all other players' turns, and ends at the end of that investigator's **next** turn `T + N`.
  - If played during another player's turn: lasts through the remainder of that round and ends at the end of the playing investigator's upcoming next turn.
- **Order of Relic Resolution:**
  1. Remove Relic from player's hand and from the game.
  2. Resolve the Relic's effect completely (including any interactive prompt such as `bowdoin_folio_order`).
  3. Unless the Relic requires no sanity roll (`fog_bell_chime`, `caulked_iron_box`), OR `caulked_iron_box` is active, OR the playing investigator is an **Insane Antiquarian Illusionist**, the playing investigator rolls the Sanity Die.

---

## 12. Victory & All 5 Defeat Conditions

- **Victory (checked immediately):** As soon as all **4 Gates are sealed**, investigators win immediately.
- **Defeat (checked immediately upon occurrence):**
  1. **`cthulhu_awakened`:** The 7th Old One (Cthulhu) is revealed.
  2. **`no_cultists_in_supply`:** A Cultist must be placed (or Azathoth requires removing 3 from supply when `<= 2` remain) and not enough Cultists remain in supply.
  3. **`no_shoggoths_in_supply`:** A Shoggoth must be placed (via Dread Rising Step 3 or Hastur, not blocked by Granite Ward Stone) and `shoggothSupply === 0`.
  4. **`player_deck_exhausted`:** At the start of Step 2 (`draw`), fewer than 2 cards remain in the Player Deck.
  5. **`all_investigators_insane`:** Every investigator in play is Insane (`sanity === 0`).

---

## 13. Verified Edge-Case Rulings Appendix

1. **Azathoth + Supply Check:** Revealing Azathoth removes 3 Cultists permanently from the unused supply (total pool 26 -> 23). If `cultistSupply <= 2` when revealed, investigators immediately lose (`no_cultists_in_supply`).
2. **Sigil of Leng + Azathoth:** Canceling Azathoth returns those 3 Cultists back to the unused supply (restoring pool to 26; rulebook p. 11).
3. **Sigil of Leng Targets:** May ONLY target a revealed **Permanent ($\infty$)** Old One (`azathoth`, `ithaqua`, `nyarlathotep`, `yig`, `yog_sothoth`). Cannot target Instant Old Ones or Cthulhu. (Exception: Insane Antiquarian Illusionist forced to play a Relic when holding only Sigil of Leng with no Permanent Old One revealed may play it for no effect, rulebook p. 12: *"even if the effect would do nothing"*.)
4. **Dagon + Sealed Gates:** Dagon places 1 Cultist on **all 4 Gate locations (open or sealed)**, skipping only towns whose Seal has been flipped to **Granite Ward Stone** (`warded === true`).
5. **Shub-Niggurath + Shoggoth Icons:** The 4 cards drawn from the bottom of the Summoning deck by Shub-Niggurath place 1 Cultist each and are discarded; any Shoggoth-move icons printed on them do **NOT** move Shoggoths (only Step 3 Summoning triggers Shoggoth-move icons).
6. **Hastur + Empty Shoggoth Supply / Open Gate:** If `shoggothSupply === 0` and Hastur's bottom card is not in a warded town, immediate defeat (`no_shoggoths_in_supply`). If Hastur places a Shoggoth onto an **open Gate**, Hastur's second sentence immediately moves every Shoggoth — removing that Shoggoth and triggering another **Rite of Awakening**!
7. **Shudde M'ell Insufficient Sanity:** Players distribute up to `3 / 4 / 5` sanity losses among sane investigators; if total sanity across all players is `<=` required loss, all remaining sanity is lost and all players become Insane -> immediate defeat (`all_investigators_insane`).
8. **Tsathoggua Insufficient Cards:** If total cards across all hands is fewer than `2 / 3 / 4`, all players discard every card in hand and resolution completes normally (rulebook p. 11).
9. **Bowdoin Folio with < 4 or 0 Cards:** If `1..3` cards remain in the Player Deck, look at and rearrange all remaining cards without triggering defeat. If `playerDeck.length === 0`, `bowdoin_folio` may still be played as a no-op (skips `bowdoin_folio_order` prompt and still triggers the post-Relic Sanity roll unless exempt).
10. **Hand Limit Always Enforced:** Checked whenever any investigator gains a card (Draw step after Dread Rising, Defeat Shoggoth Relic reward, Give/Take Clue or Relic, Mariner's Sandglass, Insane Gazette Correspondent free discard recovery, or Antiquarian Illusionist going insane from 8 -> 7). `PendingHandLimitPrompt` may be resolved via `resolve_hand_limit_discard` OR any legal `play_relic`, repeating until `hand.length <= mustReduceTo`.
11. **Single-Turn Shoggoth Kill:** All 3 actions of `defeat_shoggoth` must be spent together on the same turn (cannot split across turns).
12. **Entering a Space with 2+ Shoggoths:** Triggers **1** Sanity roll (not 2). Moving via Gate into a Shoggoth space triggers **2** Sanity rolls (1 for Gate, 1 for Shoggoth).
13. **Timberland Driver Passing Through a Shoggoth:** Passing through an intermediate space containing a Shoggoth on step 1 of a 2-step Walk does NOT trigger a Sanity roll; ending the Walk on a Shoggoth DOES.
14. **Granite Ward Stone on Unsealed Town:** Normally illegal (only towns with `sealed === true` and `warded === false` are valid targets), except Insane Antiquarian Illusionist forced-play with no valid target (plays for no effect).
15. **Deterministic Seeded Replay:** All shuffles and Sanity Die rolls draw from an explicit seedable PRNG stored in `GameState`, ensuring identical replays across clients, P2P multiplayer verification, and property-based fuzz testing.
