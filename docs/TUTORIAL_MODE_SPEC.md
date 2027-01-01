# Elder Seals Interactive Tutorial Mode Specification

This specification defines the UX, isolation architecture, three-module curriculum, and V2 AI Coach integration for **Elder Seals Interactive Tutorial Mode** across Desktop (`1280x720`, `1440x900`) and Phone (`390x844` portrait, `844x390` landscape). It is designed so `@engine` and `@visuals-opus` can implement the feature directly once the V2 AI suite (`CPU-Student-M`, optional WebGPU `Flagship-L`) and V2 Full Strategy Report land.

## 1. Design Goals and Anti-Clutter Invariants

- **Playable-first learning:** Players execute real legal engine actions through `src/engine/resolver.ts` (`applyAction`) on curated, invariant-valid (`assertInvariants`) Maine boards rather than clicking through static slides.
- **Zero map shift (`0px` invariant):** Tutorial guidance renders inside the existing fixed-height top stage (`GameStageBar` at `96px` desktop / `88px` short, `MobileStage` at `72px` portrait / `54px` landscape). The Maine chart never shifts or rescales when tutorial steps advance, pause, or reveal cards.
- **Zero permanent chrome and zero cold-load cost:** When Tutorial Mode is closed, the tabletop renders zero tutorial controls. The entire `src/tutorial/` module is lazy-loaded via `React.lazy` so initial Ward Gate and Lobby bundles add `0 KB`.
- **Device-native phrasing and controls:** Every interactive step branches copy and completion triggers cleanly between Desktop (`hover`, `Right-click` / `Shift+Click`, hotkeys `W/B/G/C/S/T/L/R/E/I/V/Ctrl+Z`) and Phone (`tap-to-peek`, pinch/pan + `+`/`-`/`Fit`/`Me`, `Long-press` ping, expandable `Hand` / `Team` / `Tools` bottom sheets).
- **Skippable and replayable:** Players may jump to any module or step from the Tutorial Hub, repeat any step via `Reset Step`, skip any scripted requirement via `Skip Step`, or exit cleanly at any moment.

## 2. Access Points and Session Safety

### 2.1 Entry Points

| Surface | Placement | Label and Icon | Behavior |
|---|---|---|---|
| Desktop Lobby (`RoomLobby.tsx`) | Top header bar beside `Study Archive` | `Learn to Play` (`GraduationCap` or `Compass`) + subtle `X/3` dot progress | Opens `TutorialHub` modal to launch any module |
| Phone Lobby (`RoomLobby.tsx`) | Top header bar icon + Quick Start card link | `Learn` / `Learn to Play` (`44px` tap target) | Opens `TutorialHub` bottom sheet or modal |
| Field Manual (`RulesModal.tsx`) | Header action button beside search bar | `Interactive Tutorial` | Closes `RulesModal` and opens `TutorialHub` |
| In-Game Menu (`SessionMenu.tsx` / `MobileSheets.tsx`) | Secondary list item under `Rules` | `Interactive Tutorial` | Opens `TutorialHub` safely without disturbing live session |

Completion state persists locally under a single lightweight key (`elder_seals.tutorial_progress.v1`, ~200 bytes JSON) storing completed module IDs and last-visited step IDs. It never writes into save bundles or multiplayer state.

### 2.2 Strict Sandbox Isolation (`TutorialTransport`)

Tutorial Mode must **never** corrupt live multiplayer rooms, overwrite saved games, or pollute the GitHub replay telemetry database.

1. **Isolated transport:** Tutorial Mode mounts its own lightweight `TutorialTransport` implementing `GameTransport` (`mode: 'solo'`, modeled on `FixtureTransport` in `src/ui/fixtureTransport.ts`). It runs strictly locally in memory and never opens PeerJS WebRTC connections.
2. **Live online room protection:**
   - From the Lobby (no active game), launching a tutorial mounts `<TutorialOverlay>` directly over the lobby.
   - From an active **Solo or Pass-and-Play** game, the live `GameControllerViewModel` stays mounted in memory beneath a full-viewport `<TutorialOverlay>` (so closing the tutorial returns to the exact live turn with zero reload).
   - From an active **Online** room (seated player or spectator), the live WebRTC transport stays connected in the background beneath `<TutorialOverlay>`. If `liveController.isMyTurn` flips to `true` while the player is inside the tutorial, a high-contrast return pill appears in the tutorial stage header (`"Your turn in <ROOM> - Return to Table"`) so teammates are never stalled.
3. **Zero save-mirror pollution:** `TutorialTransport` uses an isolated in-memory `StoragePair` (`tutorialMemoryStorage()`, reusing the `memoryStorage()` pattern in `src/ui/fixtureTransport.ts`). It never reads or writes `elder_seals.mirror.latest.v1` or `elder_seals.mirror.room.*`.
4. **Zero telemetry pollution:** `useGameController` accepts an optional `disableTelemetry: true` flag (or `TutorialOverlay` instantiates its own controller with telemetry disabled). Tutorial actions never increment `Study Archive`, never trigger `EndGameModal`'s GitHub submission UI, and never write to `elder_seals.telemetry_archive.v1`.
5. **Zero upfront AI download:** Modules 1 and 2 run 100% offline with zero neural weight fetches. Module 3 triggers lazy loading of the V2 browser coach (`public/ai/coach_weights_v2.bin` / optional WebGPU `flagship_v2_webgpu.onnx`, falling back cleanly to the built-in heuristic scorer if offline).

## 3. Tutorial Shell UX and Choreography

### 3.1 Tutorial Hub (`TutorialHub.tsx`)

Clicking any entry point opens a crisp 1926 Maine parchment dialog (Desktop `760px` max width; Phone `BottomSheet` at `82dvh`) presenting three cards:

1. **Module 1 - UI Mastery** (`~3 min`, 7 steps): Learn the chart, Threat Lens, Teamwork Inventory, Deck Ledger, Safe Undo, Map Pings, and AI Coach.
2. **Module 2 - Core Rules** (`~6 min`, 8 playable micro-turns): Play every turn phase, combat, Sanity and Insanity, trading, sealing a Gate, Dread Rising, and loss conditions.
3. **Module 3 - Winning Strategy and Coach Practice** (`~5 min`, 2P / 3P / 4P): Practice live turns with V2 AI Coach `Win Prob %` feedback and browse empirical "Wins / Risky / Dooms You" cards.

Each module card includes a `Start` / `Replay` button plus a collapsible step list so returning players can jump straight to a single topic (for example, "Dread Rising 4-Step Cascade" or "4P Strategy Guide").

### 3.2 Fixed-Stage Tutorial Bar (`0px` Map Shift)

While a tutorial scenario runs, `LiveTabletop` renders the normal Maine tabletop with one dedicated stage mode (`tutorial`) inside the existing fixed-height top bar:

- **Desktop (`GameStageBar.tsx`, `96px` / `short: 88px`):**
  - Left: Compact brass step badge (`M2 · 3/8`) + bold 1-line objective title + 1-line concise instruction/mechanism note.
  - Right: Compact utility buttons: `Reset Step`, `Skip Step`, `Modules`, and `Exit`.
  - During `EventTheater` playback (for example, watching a Sanity roll or Dread Rising step unfold), the stage cross-fades cleanly into the live `EventTheater` and returns to the Tutorial Bar when playback finishes, keeping `0px` map shift.
- **Phone (`MobileStage.tsx`, `72px` portrait / `54px` landscape):**
  - Displays the concise objective title + 1-line cue and a `Next` / `Skip` button; tapping the instruction text opens a parchment expansion card directly below the stage (identical to `PhoneTheater`'s `data-event-read` pattern), with `Reset`, `Modules`, and `Exit` controls inside the expanded card so the compact stage never crowds or wraps.

### 3.3 Non-Blocking Spotlights and Soft Guardrails

- **Visual spotlight:** Target elements (`[data-node=...]`, `[data-lens-toggle]`, `[data-open-discard]`, `[data-action=...]`, `[data-coach-pill]`, `[data-sheet-tab=...]`) receive a non-blocking `pointer-events: none` brass pulse ring so players see the authentic surrounding board and HUD at all times.
- **Soft action filter (Module 2):** Each scripted step declares an `allowedActionMatcher` predicate. If the player clicks an off-script legal action, `TutorialTransport` displays a gentle 1-line parchment hint in the Tutorial Bar (for example, *"Try trading a Portland Clue at Old Port Precinct first, or click Skip Step to explore freely"*) instead of executing an unintended move. Toggling `Free Explore` or clicking `Skip Step` removes constraints immediately.

## 4. Module 1 - UI Mastery (`~3 min`, 7 Steps)

**Scenario (`tutorial_m1_ui`, 3 Investigators, invariant-valid):**
- Party: Miriam Holloway (`esotericist`, Lighthouse Keeper) at `old_port_precinct` (2 Portland Clues + `Abyssal Fresnel Lens`); Evelyn Crowe (`slayer`, Deepwater Harpooner) at `portland_head_light` (1 Portland Clue, facing 1 Shoggoth + 2 Cultists); Nora Halstead (`correspondent`, Gazette Correspondent) at `penobscot_inn` (2 Portland Clues + `Granite Ward Stone`).
- Board state: `bangor` Gate (`sawmill_ruins`) sealed; `observatory_hill` at `3` Cultists (flashpoint); 2 Old Ones revealed (`dagon`, `yig`); 1 prior `Cultists Regroup` event in `eventHistory` so `Summoning Waves` displays a real Wave 1 Hot Top-Deck (`4` cards) alongside `3` cards in Discard.

| Step | Topic | Desktop Prompt and Action | Phone Prompt and Action | Completion Trigger |
|---|---|---|---|---|
| 1.1 | Chart Inspection & Shoggoth Path | Hover `portland_head_light` to read Cultist count, road distance, and the Shoggoth's shortest path to an open Gate. | Tap `+` or pinch to zoom, tap `portland_head_light` to open `LocationPeek`, then tap `Fit` or `Me`. | Inspected `portland_head_light` (plus 1 zoom/fit tap on Phone). |
| 1.2 | Threat Lens | Press `V` (or hold `Alt` / click `Threat Lens` in the top stage) to illuminate Hot Top-Deck waves, 3-Cultist flashpoints, and Shoggoth-move icons at once. | Tap `Tools` -> `Threat Lens` to highlight all active threats on the chart, then tap the active eye button on the stage to turn it off. | `lensOn` toggled on (and acknowledged/toggled off). |
| 1.3 | Fixed Stage & Event Pacing | Click `Norm` / `Fast` on the stage speed toggle, then click `Preview Beat` to watch a 2-event Summoning sequence using `Pause`, `Step Next`, or `Skip All` with `0px` map shift. | Open `Tools` to inspect speed controls, then tap `Preview Beat` and use `Step Next` or `Skip All` in `PhoneTheater`. | Speed changed or sample beat stepped/skipped to completion. |
| 1.4 | Teamwork Inventory & All Hands | Hover `Portland` on the 4-town Seal-Readiness strip in `The Expedition` rail to spotlight the Gate, then press `I` (or click `All Hands`) to inspect all 3 hands side-by-side. | Tap the `Team` tab to check Seal Readiness and co-located `Trade Now` cues, then tap `All Hands`. | `TeamInventoryModal` opened and closed (or `Next` clicked). |
| 1.5 | Deck Ledger & Dread Forecast | Click `Discard` or the `Deck` gauge in `TopAltarBar` to inspect Tab 1 (`Summoning Waves`: Hot vs Discard vs Deep + Shoggoth-move odds) and Tab 2 (`Player Deck`: Clues remaining + Dread Rising safe/danger piles). | Tap the Old Ones monolith button (`Old Ones & Decks`) -> `Deck Ledger` to view both `Summoning` and `Player Deck` tabs. | Both `summoning` and `player` tabs viewed in `DeckLedgerModal`. |
| 1.6 | Safe Undo & Map Pings | Walk Miriam 1 step to `custom_house_lodge`, press `Undo` (`Ctrl+Z`) to see pre-RNG rollback, then `Right-click` (or `Shift+Click`) `observatory_hill` to fire a team Map Ping. | Tap `custom_house_lodge` -> `Walk Here`, tap `Undo` on the stage, then `Long-press` `observatory_hill` (or tap `Ping` in `LocationPeek`). | Undo completed + 1 `BOARD_PING` fired on map. |
| 1.7 | AI Strategy Coach Toggle | Open `SessionMenu` -> toggle `AI Strategy Coach` on (heuristic fallback works instantly offline), expand `CoachPill` to inspect `Win Prob %` and top-3 reasons, then toggle it back off if desired. | Open `Menu` -> toggle `AI Strategy Coach`, tap `CoachPill` to read ranked advice, and note zero clutter when turned off. | `CoachPill` expanded once (or `Finish Module 1` clicked). |

## 5. Module 2 - Core Rules (`~6 min`, 8 Scripted Micro-Turns)

Each step loads a deterministic, `assertInvariants`-verified `GameState` (`src/engine/tutorialScenarios.ts`) with a pinned `rngState` so Sanity Die rolls, card draws, and Summoning reveals always demonstrate the target rule cleanly.

| Step | Rule Concept | Curated Board Setup | Guided Player Actions | Core Takeaway Shown in Stage |
|---|---|---|---|---|
| 2.1 | Actions, Walk, and Take Bus | Harbor Detective at `union_station` (Bus Stop, 4 actions), holding 1 Bangor Clue + 1 Portland Clue. | Walk to `observatory_hill` (`1` action), walk back or start at Bus Stop, then click `Take Bus` (`B`) spending the Bangor Clue to ride to `penobscot_inn`. | You get 4 actions while Sane (3 while Insane). From a Bus Stop, discard a town's Clue to reach that town, or your current town's Clue to go anywhere. |
| 2.2 | Traverse Gate & Sanity Die | Standing on open Gate `sawmill_ruins` (Bangor) at 4 Sanity; `portland_head_light` is open. Seeded die roll lands on `Fractured` (`-1` Sanity). | Click `Traverse Gate` (`G`) -> `portland_head_light`. Watch the Sanity Die roll in Event Theater. | Open Gates connect directly (`1` action), but always force a Sanity roll (2/6 Steady, 2/6 `-1`, 1/6 `-2`, 1/6 `+2` Cultists). |
| 2.3 | Defeating Cultists & Shoggoths | Deepwater Harpooner (`slayer`, 4 actions) at `munjoy_wharf` with 2 Cultists and 1 Shoggoth. | Click `Defeat Cultist` (`C`, `1` action - removes all Cultists as Harpooner, normally 1 per action), then `Defeat Shoggoth` (`S`, `1` action once/turn as Harpooner vs `3` normally) and claim a Reserve Relic. | Cultists never block walking, but a 4th triggers an Awakening. Shoggoths cost 3 actions (1 for Sane Harpooner), force Sanity rolls on entry, and reward 1 Relic when slain. |
| 2.4 | Insanity Flip & Sanctuary Cure | Investigator at `1` Sanity enters a Shoggoth space (inline `StageGuard` warns first!) and rolls `Fractured` -> flips to **Insane** (`3` max actions, flipped role card). | Confirm the scripted warning, inspect the flipped `Insane side` role card, and preview the Sanctuary banner (`Cedar Chapel` / `Quoddy Infirmary`) triggered when an Insane investigator seals a Gate. | At `0` Sanity you go Insane (`-1` action/turn, altered power). Sealing a Gate cures you at a Sanctuary with full Sanity and `+1` action; if everyone is Insane at once, you lose. |
| 2.5 | Sharing Cards & Relics | Two investigators co-located at `old_port_precinct` (Portland); active player holds 1 Portland Clue + `Abyssal Fresnel Lens` (`Any Time`, `Roll Sanity`), teammate holds 1 Portland Clue. | Click `Share Card` (`T`) to take the matching Portland Clue (`1` action), then click `Abyssal Fresnel Lens` to inspect `Any Time` / `Roll Sanity` tags and play it (`-1` Clue cost on next Seal). | Clues can only be traded at a location inside that Clue's town; Relics can be traded at any shared location (and for `0` actions anytime by a Sane Illusionist). |
| 2.6 | Sealing a Gate (Victory) | Active investigator stands on open Gate `portland_head_light` with 4 Portland Clues + active `Abyssal Fresnel Lens` (effective cost 4, or 5 normally). | Click `Seal Gate` (`L`) and confirm in `SealModal`. Watch the Gate flip Sealed and 1 Cultist clear from every Portland location. | Sealing all 4 Gates wins immediately and clears 1 Cultist from every space in that town. `Granite Ward Stone` can then permanently ward that town. |
| 2.7 | Draw 2 Cards & Dread Rising | `0` actions left; top 2 cards of `playerDeck` are deterministically a `Dread Rising` card + 1 Clue (pushing hand to `8/7` to demonstrate hand-limit discard). | Click `End Actions` -> `Draw 2 Player Cards`. Step through all 4 Dread Rising beats (Sanity roll -> Old One awakens -> Shoggoth spawns on bottom Summoning card -> Cultists Regroup puts discard on TOP of Summoning deck), then resolve hand-limit discard down to 7. | Never overlook Step 4 (`Cultists Regroup`): the exact locations just discarded return to the top of the Summoning deck as Wave 1. Open `Deck Ledger` to verify. |
| 2.8 | Summoning Phase & 5 Loss Conditions | Summoning phase (`Rate 2`): Card 1 carries the Shoggoth-move icon (advancing a Shoggoth 1 step toward `bass_harbor_light`); Card 2 hits a 3-Cultist space (`observatory_hill`) triggering a **Rite of Awakening** (advancing Old Ones track, showing rate jump `2 -> 3` at slot 4). | Click `Reveal Summoning Cards`, watch both beats, then review the compact 5-loss checklist card before finishing Module 2. | You lose immediately if: (1) Cthulhu (7th Old One) awakens, (2) a Cultist must spawn with 0 left, (3) a Shoggoth must spawn with 0 left, (4) fewer than 2 Player cards remain to draw, or (5) all investigators are Insane. |

## 6. Module 3 - Winning Strategy and V2 Coach Practice (`~5 min`)

Module 3 pairs **live playable coaching drills** with an **empirical strategy card deck** segmented by party size (**2P**, **3P**, and **4P**).

### 6.1 Live V2 Coach Practice Drills (2P, 3P, 4P)

Players select a party size (`2P`, `3P`, or `4P`) and one of three short playable drills (each runs 2 to 3 full turns on a verified winnable mid-game or opening board, with the V2 Coach active in **Practice Commentary Mode**):

1. **Drill A - Opening Consolidation (Turn 1):** Decide between early movement, clearing a cluster, or setting up an immediate Clue trade (`give_clue` / `take_clue`).
2. **Drill B - Hot-Wave and Shoggoth Triage (Midgame, Turn 6):** Balance a Wave-1 3-Cultist flashpoint, a Shoggoth 1 step from an open Gate, and Cultist supply dropping below 12.
3. **Drill C - Endgame Gate Race and Relic Timing (Late Game, Turn 11):** Sequence trades, `Abyssal Fresnel Lens` / `Granite Ward Stone` / `Caulked Iron Strongbox`, and Gate traversal to close the final Gates before Player Deck exhaustion or Cthulhu's awakening.

**Interactive Coach Feedback Loop (Zero Clutter):**
- Before the player acts, `CoachPill` displays `Win Prob: X%` and defaults to **Hint Hidden (`"Show Coach Advice"`)** so players think first (one click reveals Top 3 recommendations + probability bars + reasons).
- Right after the player commits a move, the Tutorial Bar shows a compact 1-line comparison pill:
  - Example (strong move): `"Strong line - Win Prob 34% -> 39% (+5pp). Matches Coach #1 (early Clue consolidation)."`
  - Example (suboptimal move): `"Risky line - Win Prob 34% -> 27% (-7pp). Coach preferred clearing Observatory Hill (3 Cultists in Wave 1)."` + an instant **`Undo & Try Coach's Line`** button (whenever no hidden card or Sanity roll occurred, or a tutorial-only `Rewind Drill Step` button even after a roll so players can compare counterfactual outcomes!).

### 6.2 Empirical "Wins / Okay-But-Risky / Dooms You" Strategy Cards (V2 Data Contract)

Accessible both as **Part B of Module 3** and as a dedicated **`Strategy Guide`** tab inside `RulesModal` (`Field Manual, 1926`), this reference displays concise, data-backed cards filterable by **`2P`**, **`3P`**, and **`4P`**.

All numbers and rankings must be populated directly from `rl/eval/deep_strategy_analysis.py` via a versioned JSON artifact (`public/ai/strategy_cards.json`) exported alongside the V2 web weights, following this strict TypeScript contract:

```ts
export type StrategyVerdict = 'wins' | 'risky' | 'dooms';

export interface StrategyCard {
  readonly id: string;
  readonly playerCount: 2 | 3 | 4;
  readonly verdict: StrategyVerdict;
  readonly headline: string;        // <= 48 chars (e.g. "Consolidate Clues on Turn 1")
  readonly takeaway: string;        // 1 crisp sentence explaining the board mechanism
  readonly statBadge: string;       // Compact empirical metric (e.g. "+6.8pp WR" or "22.0% vs 1.9%")
  readonly evidenceNote: string;    // Source model & sample size (e.g. "V2 Flagship-L, n=1,800 4P games")
  readonly practiceDrillId?: 'opening' | 'triage' | 'endgame';
}

export interface StrategyCardDeckV2 {
  readonly schemaVersion: 1;
  readonly generatedFrom: string;   // e.g. "V2 Flagship-L + OmniscientOracleV2 (5,400+ games)"
  readonly generatedAt: string;
  readonly cards: readonly StrategyCard[]; // 3-4 cards per verdict x 3 player counts (27-36 compact cards)
}
```

**Initial Baseline Seed Topics (v1 GH200 findings from `rl/analysis/STRATEGY_REPORT.md` - to be refreshed automatically from V2 `deep_strategy_analysis.py` across 2P, 3P, and 4P):**

| Tier | Badge Tone | 2P Focus (to refine with V2) | 3P Focus (to refine with V2) | 4P Focus (to refine with V2) |
|---|---|---|---|---|
| **Wins Games** | Emerald (`#1f6a55`) | Aggressive early Gate sealing with 4-card opening hands; leverage Harbor Detective (`19.6%` WR) and Granite Ward Stone (`23.2%`) on the first sealed town. | Highest natural balance (`30.8%` Intro / `18.3%` Std); pair Turn-1 Clue consolidation (`give_clue 21.9%`, `take_clue 20.0%`) with 1 dedicated Shoggoth hunter (`slayer 17.3%`). | Team composition is decisive (`22.0%` top roster vs `1.85%` bottom): pair Harbor Detective + Deepwater Harpooner + board-control support, and rendezvous for Clue trades before Turn 4. |
| **Okay-But-Risky** | Amber (`#9a5b12`) | Spending town Clues on early Bus hops before checking remaining town Clues in Deck Ledger; entering a Shoggoth space at `2` Sanity without Strongbox. | Delaying a Shoggoth kill while `2` Shoggoths remain in supply and a Dread Rising pile window is open; crossing Gates repeatedly before sealing Gate 1. | Holding 6-7 cards across two investigators right before a due Dread Rising, risking forced Clue discards on `Tsathoggua` or hand-limit overflow. |
| **Dooms You** | Crimson (`#9c1530`) | Leaving `0` Shoggoths in supply when a Dread Rising is imminent (instant loss), or ignoring Cultist supply below 12 (`32.6%` of losses). | Chasing isolated 1-Cultist spaces while a Wave-1 `3`-Cultist flashpoint sits on top of the Summoning deck after `Cultists Regroup`. | Drafting 4P parties lacking both Harbor Detective and Harpooner (`1.85%` WR), or splitting into 4 corners with zero Clue trades until Turn 8 while Summoning Rate hits 3. |

## 7. Implementation Blueprint and Ownership Split

To keep PRs small, testable, and cleanly isolated when Phase 2 implementation begins:

| Owner | Files to Create / Update | Scope |
|---|---|---|
| `@engine` | `src/engine/tutorialScenarios.ts`, `tests/engine/tutorialScenarios.test.ts` | Curated deterministic `GameState` builders for `tutorial_m1_ui`, `tutorial_m2_1..8`, and `tutorial_m3_*` drills. Unit test asserts `assertInvariants(state)` and verifies every scripted step's target action is legal and produces the expected deterministic event (Sanity roll, Dread Rising, Awakening Rite). |
| `@rl-trainer` | `rl/eval/deep_strategy_analysis.py` -> exports `public/ai/strategy_cards.json` | Emits `StrategyCardDeckV2` populated with real held-out 2P, 3P, and 4P empirical metrics (`Wins / Risky / Dooms You`) alongside `coach_weights_v2.bin` and `winnable_seeds.json`. |
| `@multiplayer` | `src/state/useGameController.ts` (minor option) | Add `disableTelemetry?: boolean` option on `UseGameControllerOptions` (default `false`) so tutorial sandboxes never touch `Study Archive` or GitHub auto-upload. |
| `@visuals-opus` | `src/tutorial/{types.ts,TutorialTransport.ts,tutorialSteps.ts,TutorialHub.tsx,TutorialOverlay.tsx,StrategyCardsView.tsx}`, plus small entry hooks in `RoomLobby.tsx`, `RulesModal.tsx`, `SessionMenu.tsx`, `MobileSheets.tsx`, `GameStageBar.tsx`, `MobileTabletop.tsx` | Lazy-loaded `src/tutorial/` chunk (`0 KB` on cold load), fixed-height Tutorial Stage bar (`0px` map shift), non-blocking spotlight rings, Desktop + Phone step variants, Module 3 Coach Commentary delta bar + `Rewind Drill Step`, and `Strategy Guide` tab inside `RulesModal`. |

## 8. Verification and Acceptance Checklist

Before shipping Interactive Tutorial Mode live:

1. **Engine invariants (`vitest`):** Every tutorial scenario in `src/engine/tutorialScenarios.ts` passes `assertInvariants()`, card-conservation checks, and deterministic scripted-step playback tests.
2. **Zero bundle regression (`npm run build`):** Initial cold-load chunk size does not increase (`src/tutorial/` emits as its own lazy chunk; `public/ai/coach_weights_v2.bin` stays `0 KB` until Module 3 or AI Coach is explicitly enabled).
3. **Zero layout shift (`browser-e2e.mjs`):** `BoardMap` `getBoundingClientRect()` shifts by `0px` across every Tutorial Bar step, Event Theater beat, and Coach Commentary pill on `1280x720`, `1440x900`, `390x844`, and `844x390` (`overflowX === 0`).
4. **Isolation proof (`vitest` + E2E):** Running Modules 1, 2, and 3 leaves `elder_seals.mirror.latest.v1`, `elder_seals.telemetry_archive.v1`, and any background online room `stateSeq` untouched (`0` stray writes, `0` console/page errors).
5. **Security hygiene:** `tests/e2e/security-hygiene.test.ts` stays green with zero passphrases, secrets, or private workspace paths anywhere in `docs/TUTORIAL_MODE_SPEC.md` or `src/tutorial/`.
