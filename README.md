# Elder Seals: The Four Thresholds of Maine

A 1920s coastal Maine cooperative board game built with a deterministic TypeScript rules engine, peer-to-peer WebRTC multiplayer, paced Event Resolution Theater playback, and a verified GitHub game-log dataset for strategy analysis.

**Play live:** [https://lhallee.github.io/elder-seals/](https://lhallee.github.io/elder-seals/)  
**Complete Rules & Mechanical Spec:** [docs/RULES_SPEC.md](docs/RULES_SPEC.md)

---

## Playing Modes

### 1. Solo Multi-Hand (2, 3, or 4 Investigators)
Control an entire expedition of 2, 3, or 4 investigators from one browser window. In the Expedition Lobby, select **Solo Multi-Hand**, pick your party size (`2`, `3`, or `4` investigators), choose specific roles or click **Randomize Party**, set the difficulty (`Introductory`, `Standard`, or `Expert`), and launch. Active turns and mid-turn prompts automatically switch to the investigator who needs to act next.

### 2. Local Pass-and-Play (2-4 Players)
Play with friends on one screen by choosing **Local Pass-and-Play** in the lobby and naming each seat.

### 3. Online Rooms (Peer-to-Peer WebRTC, Anyone Can Host)
No game server, account, or token is required. Anyone who unlocks the Ward Gate can host a table directly from a desktop or phone browser:
1. Unlock the Ward Gate and select **Online Room (WebRTC)**, enter your nickname, and click **Host New Table** to open a persistent Maine room code (for example `CASCO-4821`).
2. Share the room code via **Copy Invite Link** (`?room=CASCO-4821`), **Copy Watch Link** (`?room=CASCO-4821&watch=1`), or the native **Share Invite** button on mobile.
3. Guests open the invite URL (or enter the code under **Join Friend's Table**), speak the ward passphrase, automatically join the room, select an investigator, and click **Ready**.
4. **Unlimited Live Spectators:** Any number of friends can join via **Watch** (`?room=CASCO-4821&watch=1`) in the lobby or mid-game (and extra joiners once all 4 seats are occupied are automatically admitted as spectators). Spectators get a dedicated read-only **Spectator Lens** (switch between any investigator's live hand, view All Hands / Deck Ledger, watch lockstep Event Theater, and send brass eye-crest Map Pings) without blocking readiness or launch.
5. The host launches the game and remains the authoritative rules engine for all actions, while every peer sees synchronized Event Resolution Theater playback, Team Inventory / All Hands planning, collaborative Map Pings (right-click on desktop or long-press on phones), and configurable Safe Undo (before any Sanity roll or card reveal).

### 4. Bot Investigators, Watch Bots & AI Strategy Coach
- **Bot Teammates & Watch All-Bot Matches:** In Solo, Local, or Online Host lobbies, toggle any seat between **Human** and **Bot** (or click **+ Add Bot** in Online rooms to pair friends with AI teammates), or launch **Watch Bots** to spectate a live 2-4 Bot expedition with Event Theater, low-poly combat callouts, and live Win Prob %. Mid-game, the Host or Keeper can assign a Bot to any open or away seat, and the Bot yields automatically the instant a returning player rejoins or claims the seat.
- **Winnable Deals Only (Default ON):** Enabled by default in the lobby (`winnableDealsOnly`), combining a curated bank of **2,700 RL-verified winning deals** (`300` per bucket across all `9/9` Difficulty x Player Count combinations in `public/ai/winnable_seeds.json`) with a deterministic fair-start screener while keeping 100% honest RNG once play begins. Toggle it off for completely unscreened raw RNG.
- **Toggleable AI Strategy Coach (Default OFF):** Turn on **AI Strategy Coach** in the Lobby, Session Menu, or Phone Menu to lazy-load the compact `2.88 MB` GH200-trained quantized policy (`public/ai/coach_weights.bin`, trained over `179.3M` steps / `2.51M` games, `ECE = 0.0106`; **0 KB** fetched while off and no Bots are seated). Runs pure-TypeScript CPU inference in under 5 ms to display calibrated **Win Prob %**, top-3 legal move suggestions with plain-English explanations, and 1-tap **Apply**.

### 5. Automatic Phone & Tablet UI
On narrow viewports (below `900px` width, portrait or landscape), Elder Seals automatically switches to a thumb-friendly mobile layout with zero manual toggles: a compact top status bar, a fixed-height top Game Stage (zero map shift across phases), GPU-composited touch pan and pinch-to-zoom map controls (`+`, `-`, `Fit`, `Me`), long-press WebRTC map pings, and expandable bottom drawers for **Hand**, **Team & Seals**, and **Tools**. When a phone browser sleeps or switches apps during an online game, waking it back up automatically checks peer health and resyncs state from the host.

**Persistent Room Codes, Mid-Game Seat Handoff & Keeper Console:** Each online game keeps its Maine room code in the URL (`?room=CODE`) and in saved bundles, so refreshing a browser or resuming a saved game preserves the same room code and automatically rebinds returning players to their exact investigator seat. Any player can open the **Session Menu** to **Step Away (Spectate)**, toggle **Play for Teammate** (proxy control for an away seat), let a spectator **Claim Seat** mid-game, or click **Claim Host & Resume** if the host disconnects. Hosts and designated Keepers can also unlock the **Keeper Console** (session-only SHA-256 passphrase override) to swap seats, promote spectators, demote AFK seats, or temporarily control all seats without breaking rules validation.

**Table Preferences:** Open the Session Menu (or Phone **Menu**) at any time to toggle low-poly **Fun Animations** (combat slashes and event callouts, persisted per device), **Keep Screen Awake** (Screen Wake Lock API), **Haptics**, and **Sound Volume**.

---

## Data Science Game Archive

Every finished game (on both host and guest browsers) records its deterministic `seed`, exact `setup`, full ordered `actions` trace (with compact pre- and post-action board feature vectors), and final outcome metrics.

### Submitting Games to the Repository Database
- **One-click zero-setup submission:** On the Victory/Defeat screen or inside the **Expedition Study Archive**, click **Log Game to GitHub DB**. This opens a pre-filled `[Game Log]` GitHub Issue on `lhallee/elder-seals` (copying the JSON to your clipboard automatically if the trace exceeds URL length limits). Non-collaborators can submit directly without needing label permissions.
- **Optional automatic upload (local browser PAT):** In the Study Archive modal, you may optionally save a fine-grained GitHub Personal Access Token scoped **only** to `Issues: Write` on `lhallee/elder-seals`. The token stays strictly inside your own browser's `localStorage` (never stored in the repository or built bundle) and automatically submits each finished game once (deduplicated by `gameId`).
- **Deterministic CI verification:** When an issue labeled `game-log` or titled `[Game Log] ...` opens, [.github/workflows/ingest-game-log.yml](.github/workflows/ingest-game-log.yml) runs [scripts/ingest-game-log.ts](scripts/ingest-game-log.ts), which replays `setup + actions` step by step through `src/engine/` (`createGame`, `applyAction`, `assertInvariants`). Valid, non-duplicate completed games receive the `game-log` label, are appended to `data/games.jsonl` with their full replay trace saved under `data/replays/<YYYY-MM-DD>_<gameId>.json`, and close as `completed`. Tampered, illegal, or incomplete logs are rejected and closed as `not_planned` without touching `data/`.

### Dataset Schema

| Artifact | Purpose | Key Columns / Fields |
| :--- | :--- | :--- |
| `data/games.jsonl` | One flat JSON object per verified completed game | `gameId`, `startedAt`, `finishedAt`, `durationSeconds`, `mode`, `difficulty`, `playerCount`, `seed`, `allowUndo`, `winnableDealsOnly`, `investigators`, `oldOneDeckOrder`, `outcome`, `victory`, `lossReason`, `turnsPlayed`, `totalActions`, `avgActionsPerTurn`, `gatesSealed`, `oldOnesAwakened`, `insaneAtEnd`, `totalSanityAtEnd`, `dreadRisingDrawn`, `cultistsLeft`, `shoggothsLeft`, `playerDeckLeft`, `actionCountsByType`, `replayFile` |
| `data/replays/<YYYY-MM-DD>_<gameId>.json` | Full deterministic replay trace for step-level modeling | Full `GameTelemetryRecord` including `setup` and `actions[]` (`stepIndex`, `turn`, `phase`, `actorId`, `action`, `timestampMs`, `preFeatures`, `postFeatures`) |

### Loading in Python / pandas

```python
import pandas as pd

df = pd.read_json("data/games.jsonl", lines=True)
print(df.groupby(["difficulty", "playerCount"])["victory"].agg(["count", "mean"]))
```

You can also export your local browser archive directly as newline-delimited JSON (`.jsonl`) from the Study Archive modal for offline analysis in pandas or DuckDB.

---

## Rotating the Ward Gate Passphrase

The live site keeps casual visitors behind a client-side SHA-256 passphrase screen ("Speak the Ward"). No plaintext passphrase is stored in this repository or in the built JavaScript bundle.

To rotate the passphrase without changing source code:
1. Compute the lowercase 64-character SHA-256 hex digest of your new passphrase locally:
   ```bash
   node -e "const c=require('crypto'); process.stdout.write(c.createHash('sha256').update(process.argv[1].trim().toLowerCase()).digest('hex') + '\n')" "your-new-passphrase"
   ```
2. In GitHub repository settings (**Settings -> Secrets and variables -> Actions -> Variables**), set repository variable `VITE_WARD_PASSPHRASE_HASH` (or `VITE_GM_PASSPHRASE_HASH` for the Keeper Console override) to that 64-character hex digest.
3. Re-run the **Deploy Elder Seals to GitHub Pages** workflow (`workflow_dispatch`) or push a commit to `main`. Existing browser sessions unlock-tokens are automatically invalidated whenever the configured hash changes.

---

## Local Development & Verification

```bash
npm ci
npm run dev          # Local dev server
npm run typecheck    # Strict TypeScript check
npm test             # Rules engine, multiplayer, telemetry, and ingest CI unit tests
npm run build        # Production build into dist/ (relative base './')
npm run preview      # Serve built dist/ locally
```

To run the real-browser headless Chromium E2E suite against the production build:

```bash
ELDER_SEALS_WARD_PASS="<team-passphrase>" node tests/e2e/browser-e2e.mjs
```

---

## RL Simulator, PPO Training, Strategy Report & Weight Export (`rl/`)

The `rl/` directory holds a bit-exact Numba-accelerated Python port of `src/engine/` (`rl/sim/`), a masked action-embedding ResMLP Pointer policy (`rl/model/policy.py`, `1.39M` params), a CUDA BF16 vectorized PPO trainer (`rl/train/train_ppo.py`), held-out evaluator (`rl/eval/evaluate.py`), FP16/FP32 browser exporter (`rl/export/export_web_weights.py`), proven-winnable seed generator (`rl/export/generate_winnable_seeds.py`), and the full 1-hour GH200 analysis report with 6 publication-grade 300-dpi figures ([rl/analysis/STRATEGY_REPORT.md](rl/analysis/STRATEGY_REPORT.md)). Training checkpoints stay gitignored under `rl/checkpoints/`; exported browser artifacts live under `public/ai/`.

```bash
python rl/scripts/verify_parity.py
python rl/train/train_ppo.py --preset lambda_h100
python rl/export/export_web_weights.py --checkpoint rl/checkpoints/run_default/best.pt --out-dir public/ai
```
