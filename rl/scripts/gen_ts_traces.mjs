/**
 * Generates 540+ full seeded Elder Seals game traces from the authoritative
 * TypeScript engine (`src/engine/` + `src/ui/tacticalCues.ts`) using esbuild
 * in-memory bundling (zero edits outside `rl/`).
 *
 * Uses a coverage-maximizing stochastic policy so every mechanic is exercised:
 * all 7 Investigators (Sane & Insane), all 12 Old Ones, all 12 Relics, all 9
 * PendingInteraction prompts, Dread Rising chains, Shoggoth tie-breaks,
 * Gate Seals, Sanctuary cures, Granite Ward Stone, and Sigil of Leng.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '../..');

const GAMES_PER_CELL = Number(process.argv[2] ?? 60); // 60 * 9 cells = 540 games
const OUT_PATH = process.argv[3]
  ? path.resolve(process.argv[3])
  : path.join(ROOT, 'rl', 'traces', 'ts_parity_traces.jsonl');

// Bundle engine + tacticalCues in memory to a temp ESM file under rl/traces/
fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
const bundlePath = path.join(path.dirname(OUT_PATH), '_engine_bundle.mjs');

await esbuild.build({
  stdin: {
    contents: `
      export * from './src/engine/index.ts';
      export { readSummoningLedger, dreadOutlook, folioDrawCount } from './src/ui/tacticalCues.ts';
    `,
    resolveDir: ROOT,
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  platform: 'node',
  outfile: bundlePath,
  logLevel: 'silent',
});

const eng = await import(`file:///${bundlePath.replace(/\\/g, '/')}`);

// Deterministic choice PRNG for picking actions in the TS trace generator
function makePickerRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

/**
 * Coverage-maximizing weighted random policy:
 * boosts rare/high-value mechanics (seal_gate, play_relic, trade, defeat_shoggoth,
 * use_gate, role abilities) while still exploring all actions randomly.
 */
function pickActionIndex(legal, rand, mode) {
  if (legal.length === 1) return 0;
  if (mode === 'uniform') {
    return Math.floor(rand() * legal.length);
  }
  const weights = new Float64Array(legal.length);
  let total = 0;
  for (let i = 0; i < legal.length; i += 1) {
    const a = legal[i].action;
    let w = 1.0;
    if (a.type === 'seal_gate') w = 40.0;
    else if (a.type === 'play_relic') w = 6.0;
    else if (a.type === 'defeat_shoggoth') w = 15.0;
    else if (a.type === 'defeat_cultist') w = 5.0;
    else if (a.type === 'give_clue' || a.type === 'take_clue') w = 8.0;
    else if (a.type === 'give_relic' || a.type === 'take_relic') w = 4.0;
    else if (a.type === 'use_gate') w = 4.0;
    else if (a.type === 'correspondent_insane_recover_clue') w = 12.0;
    else if (a.type === 'correspondent_bus_hop') w = 3.0;
    else if (a.type === 'esotericist_move_shoggoth') w = 6.0;
    else if (a.type === 'esotericist_move_cultist') w = 0.25;
    else if (a.type === 'esotericist_insane_move_cultists') w = 0.15;
    else if (a.type === 'take_bus') w = 0.35;
    else if (a.type === 'end_actions') w = 0.4;
    else if (a.type === 'walk') w = 3.0;
    weights[i] = w;
    total += w;
  }
  let r = rand() * total;
  for (let i = 0; i < legal.length; i += 1) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return legal.length - 1;
}

function computeExactFolioAt(history) {
  let lastPlayedIdx = -1;
  for (let i = history.length - 1; i >= 0; i -= 1) {
    const e = history[i];
    if (e.kind === 'relic_played' && e.affectedRelic === 'bowdoin_folio') {
      lastPlayedIdx = i;
      break;
    }
  }
  if (lastPlayedIdx < 0) return null;
  let drawSteps = 0;
  for (let i = 0; i < lastPlayedIdx; i += 1) {
    const e = history[i];
    if (e.kind === 'cards_drawn' && e.cardRevealed?.deck === 'player') {
      drawSteps += 1;
    }
  }
  return 2 * drawSteps;
}

function serializeState(state, history) {
  const ledger = eng.readSummoningLedger(history, state.summoningDiscard);
  const folioAt = computeExactFolioAt(history);
  const dread = eng.dreadOutlook({
    difficulty: state.difficulty,
    playerCount: state.investigators.length,
    deckCount: state.playerDeck.length,
    drawn: state.removedDreadRisingCount,
    folioAt,
  });

  return {
    rngState: state.rngState,
    turnNumber: state.turnNumber,
    activePlayerIndex: state.activePlayerIndex,
    turnPhase: state.turnPhase,
    actionsRemaining: state.actionsRemaining,
    actionsTakenThisTurn: state.actionsTakenThisTurn ?? 0,
    bonusActionsThisTurn: state.bonusActionsThisTurn ?? 0,
    cultistSupply: state.cultistSupply,
    azathothRemovedCultists: state.azathothRemovedCultists,
    shoggothSupply: state.shoggothSupply,
    removedDreadRisingCount: state.removedDreadRisingCount,
    cultists: eng.LOCATION_IDS.map((id) => state.locations[id].cultists),
    shoggoths: eng.LOCATION_IDS.map((id) => state.locations[id].shoggoths),
    gates: eng.TOWN_IDS.map((t) => [state.gates[t].sealed ? 1 : 0, state.gates[t].warded ? 1 : 0]),
    oldOneTrack: state.oldOneTrack.map((s) => [s.oldOneId, s.revealed ? 1 : 0, s.canceledBySigil ? 1 : 0]),
    unusedOldOnes: state.unusedOldOnes,
    investigators: state.investigators.map((inv) => ({
      id: inv.id,
      locationId: inv.locationId,
      sanity: inv.sanity,
      isInsane: inv.isInsane,
      hand: inv.hand.map((c) => c.uid),
      usedSlayerDiscountThisTurn: inv.usedSlayerDiscountThisTurn,
      triggeredInsaneSlayerCheckThisTurn: inv.triggeredInsaneSlayerCheckThisTurn,
      usedInsaneCorrespondentFreeTakeThisTurn: inv.usedInsaneCorrespondentFreeTakeThisTurn,
      playedRelicThisTurn: inv.playedRelicThisTurn,
      defeatedCultistAtLocationThisTurn: inv.defeatedCultistAtLocationThisTurn,
    })),
    playerDeck: state.playerDeck.map((c) => c.uid),
    playerDiscard: state.playerDiscard.map((c) => c.uid),
    knownTopDeck: state.knownTopDeck.map((c) => c.uid),
    totalPlayerDeckDraws: state.totalPlayerDeckDraws,
    dreadRisingDrawIndices: state.dreadRisingDrawIndices,
    relicReserve: state.relicReserve.map((c) => c.uid),
    removedRelics: state.removedRelics,
    summoningDeck: state.summoningDeck,
    summoningDiscard: state.summoningDiscard,
    activeRelicEffects: state.activeRelicEffects,
    summoningProgress: state.summoningProgress,
    pendingPromptKinds: state.pendingPromptQueue.map((p) => p.kind),
    outcome: state.outcome,
    beliefWaves: ledger.waves,
    beliefNextDraw: ledger.nextDraw,
    beliefDreadSafe: dread.safe,
    beliefDreadNextProb: dread.nextDraw,
  };
}

const difficulties = ['introductory', 'standard', 'expert'];
const playerCounts = [2, 3, 4];
const stream = fs.createWriteStream(OUT_PATH, { encoding: 'utf8' });

let totalGames = 0;
let totalSteps = 0;
let maxLegalSeen = 0;
const actionTypeCounts = new Map();
const promptCounts = new Map();
const oldOneReveals = new Map();
const relicPlays = new Map();
const outcomeCounts = new Map();

const t0 = performance.now();

// Find a seed that places initial Shoggoth on Union Station to guarantee setup-roll coverage!
let unionStationShoggothSeed = null;
for (let s = 1; s <= 500; s += 1) {
  const g = eng.createGame({
    seed: s,
    difficulty: 'standard',
    players: [
      { investigatorId: 'investigator', displayName: 'P0' },
      { investigatorId: 'illusionist', displayName: 'P1' },
      { investigatorId: 'esotericist', displayName: 'P2' },
      { investigatorId: 'correspondent', displayName: 'P3' },
    ],
  });
  if (g.state.locations.union_station.shoggoths > 0) {
    unionStationShoggothSeed = s;
    break;
  }
}

let seedCounter = 1000;
for (const diff of difficulties) {
  for (const pc of playerCounts) {
    for (let gIdx = 0; gIdx < GAMES_PER_CELL; gIdx += 1) {
      seedCounter += 1;
      const seed = (gIdx === 0 && diff === 'standard' && pc === 4 && unionStationShoggothSeed !== null)
        ? unionStationShoggothSeed
        : seedCounter * 37 + gIdx;

      const roles = eng.pickRandomInvestigators(pc, seed ^ 0x517cc1b7);
      const players = roles.map((id, idx) => ({ investigatorId: id, displayName: `P${idx}` }));

      const init = eng.createGame({ seed, difficulty: diff, players });
      let state = init.state;
      const history = [...init.events];
      const pickerRand = makePickerRng(seed ^ 0x9e3779b9);
      const mode = gIdx % 4 === 0 ? 'uniform' : 'coverage';

      const steps = [];
      let guard = 0;
      const MAX_STEPS = 1200;

      // Record initial state + initial legal actions
      let legal = eng.getLegalActions(state);
      if (legal.length > maxLegalSeen) maxLegalSeen = legal.length;

      const initSnapshot = {
        state: serializeState(state, history),
        legalActions: legal.map((l) => l.action),
      };

      while (state.outcome.status === 'ongoing' && guard < MAX_STEPS) {
        guard += 1;
        if (legal.length === 0) {
          throw new Error(`Zero legal actions in ongoing game seed=${seed} step=${guard}`);
        }
        if (state.pendingPromptQueue.length > 0) {
          const pk = state.pendingPromptQueue[0].kind;
          promptCounts.set(pk, (promptCounts.get(pk) ?? 0) + 1);
        }

        const chosenIdx = pickActionIndex(legal, pickerRand, mode);
        const chosenAction = legal[chosenIdx].action;
        actionTypeCounts.set(chosenAction.type, (actionTypeCounts.get(chosenAction.type) ?? 0) + 1);
        if (chosenAction.type === 'play_relic') {
          relicPlays.set(chosenAction.payload.relicId, (relicPlays.get(chosenAction.payload.relicId) ?? 0) + 1);
        }

        const res = eng.applyAction(state, chosenAction);
        state = res.state;
        for (const ev of res.events) {
          history.push(ev);
          if (ev.kind === 'old_one_awakened' && ev.affectedOldOne) {
            oldOneReveals.set(ev.affectedOldOne, (oldOneReveals.get(ev.affectedOldOne) ?? 0) + 1);
          }
        }

        legal = eng.getLegalActions(state);
        if (legal.length > maxLegalSeen) maxLegalSeen = legal.length;

        // Include full legalActions array on every step for first 45 games (5 per cell),
        // and on every prompt/relic/seal/every-5th step + terminal for all remaining games
        const includeFullLegal =
          gIdx < 5 ||
          state.pendingPromptQueue.length > 0 ||
          chosenAction.type === 'play_relic' ||
          chosenAction.type === 'seal_gate' ||
          guard % 5 === 0 ||
          state.outcome.status !== 'ongoing';

        steps.push({
          idx: chosenIdx,
          legalCount: legal.length,
          state: serializeState(state, history),
          legalActions: includeFullLegal ? legal.map((l) => l.action) : null,
        });
        totalSteps += 1;
      }

      const ocKey = state.outcome.status === 'lost' ? `lost:${state.outcome.reason}` : state.outcome.status;
      outcomeCounts.set(ocKey, (outcomeCounts.get(ocKey) ?? 0) + 1);
      totalGames += 1;

      stream.write(
        JSON.stringify({
          seed,
          difficulty: diff,
          playerCount: pc,
          roles,
          init: initSnapshot,
          steps,
        }) + '\n',
      );
    }
  }
}

// Add 60 extra smart-heuristic games (Introductory 2P/3P/4P) to hit Wins,
// Granite Ward Stone, Deck Exhaustion, and No Shoggoths in Supply!
function pickSmartHeuristicIndex(state, legal, rand) {
  if (legal.length === 1) return 0;
  // Immediate priority: seal_gate > granite_ward_stone > defeat_shoggoth > defeat_cultist on 3-cultist loc
  for (let i = 0; i < legal.length; i += 1) {
    if (legal[i].action.type === 'seal_gate') return i;
  }
  for (let i = 0; i < legal.length; i += 1) {
    const a = legal[i].action;
    if (a.type === 'play_relic' && (a.payload.relicId === 'granite_ward_stone' || a.payload.relicId === 'fresnel_lens' || a.payload.relicId === 'granite_fetish' || a.payload.relicId === 'scrimshaw_idol' || a.payload.relicId === 'sigil_of_leng')) {
      return i;
    }
  }
  const active = state.investigators[state.activePlayerIndex];
  const actLoc = active.locationId;
  // Clear 3-cultist flashpoints or Shoggoths at current location
  for (let i = 0; i < legal.length; i += 1) {
    if (legal[i].action.type === 'defeat_shoggoth') return i;
  }
  if (state.locations[actLoc].cultists >= 2) {
    for (let i = 0; i < legal.length; i += 1) {
      if (legal[i].action.type === 'defeat_cultist') return i;
    }
  }
  // Prefer walking toward best open gate if holding >= 4 clues, or toward a 3-cultist flashpoint
  const cluesByTown = new Map();
  for (const c of active.hand) {
    if (c.kind === 'clue' && !state.gates[c.town].sealed) {
      cluesByTown.set(c.town, (cluesByTown.get(c.town) ?? 0) + 1);
    }
  }
  let targetLoc = null;
  const req = active.id === 'investigator' ? 4 : 5;
  for (const [town, cnt] of cluesByTown.entries()) {
    if (cnt >= req) {
      targetLoc = eng.TOWNS[town].gateLocationId;
      break;
    }
  }
  if (targetLoc === null) {
    for (const id of eng.LOCATION_IDS) {
      if (state.locations[id].cultists >= 3) {
        targetLoc = id;
        break;
      }
    }
  }
  if (targetLoc !== null && targetLoc !== actLoc) {
    let bestIdx = -1;
    let bestDist = eng.computeShortestDistance(actLoc, targetLoc);
    for (let i = 0; i < legal.length; i += 1) {
      const a = legal[i].action;
      if (a.type === 'walk' || a.type === 'correspondent_bus_hop') {
        const d = eng.computeShortestDistance(a.to, targetLoc);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
    }
    if (bestIdx >= 0) return bestIdx;
  }
  // Give/take clue if increases max clues in one hand
  for (let i = 0; i < legal.length; i += 1) {
    const a = legal[i].action;
    if (a.type === 'give_clue' || a.type === 'take_clue') {
      if (rand() < 0.7) return i;
    }
  }
  // Defeat any cultist at current location
  for (let i = 0; i < legal.length; i += 1) {
    if (legal[i].action.type === 'defeat_cultist') return i;
  }
  return pickActionIndex(legal, rand, 'coverage');
}

for (let hIdx = 0; hIdx < 60; hIdx += 1) {
  const pc = [2, 3, 4][hIdx % 3];
  const diff = hIdx < 45 ? 'introductory' : 'standard';
  const seed = 900000 + hIdx * 13;
  const roles = hIdx % 2 === 0
    ? ['investigator', 'physician', 'slayer', 'correspondent'].slice(0, pc)
    : eng.pickRandomInvestigators(pc, seed ^ 0x517cc1b7);
  const players = roles.map((id, idx) => ({ investigatorId: id, displayName: `P${idx}` }));

  const init = eng.createGame({ seed, difficulty: diff, players });
  let state = init.state;
  const history = [...init.events];
  const pickerRand = makePickerRng(seed ^ 0x12345678);
  let legal = eng.getLegalActions(state);
  if (legal.length > maxLegalSeen) maxLegalSeen = legal.length;

  const initSnapshot = {
    state: serializeState(state, history),
    legalActions: legal.map((l) => l.action),
  };

  const steps = [];
  let guard = 0;
  while (state.outcome.status === 'ongoing' && guard < 1200) {
    guard += 1;
    if (state.pendingPromptQueue.length > 0) {
      const pk = state.pendingPromptQueue[0].kind;
      promptCounts.set(pk, (promptCounts.get(pk) ?? 0) + 1);
    }
    const chosenIdx = pickSmartHeuristicIndex(state, legal, pickerRand);
    const chosenAction = legal[chosenIdx].action;
    actionTypeCounts.set(chosenAction.type, (actionTypeCounts.get(chosenAction.type) ?? 0) + 1);
    if (chosenAction.type === 'play_relic') {
      relicPlays.set(chosenAction.payload.relicId, (relicPlays.get(chosenAction.payload.relicId) ?? 0) + 1);
    }
    const res = eng.applyAction(state, chosenAction);
    state = res.state;
    for (const ev of res.events) {
      history.push(ev);
      if (ev.kind === 'old_one_awakened' && ev.affectedOldOne) {
        oldOneReveals.set(ev.affectedOldOne, (oldOneReveals.get(ev.affectedOldOne) ?? 0) + 1);
      }
    }
    legal = eng.getLegalActions(state);
    if (legal.length > maxLegalSeen) maxLegalSeen = legal.length;
    const includeFullLegal =
      hIdx < 10 ||
      state.pendingPromptQueue.length > 0 ||
      chosenAction.type === 'seal_gate' ||
      guard % 5 === 0 ||
      state.outcome.status !== 'ongoing';
    steps.push({
      idx: chosenIdx,
      legalCount: legal.length,
      state: serializeState(state, history),
      legalActions: includeFullLegal ? legal.map((l) => l.action) : null,
    });
    totalSteps += 1;
  }

  const ocKey = state.outcome.status === 'lost' ? `lost:${state.outcome.reason}` : state.outcome.status;
  outcomeCounts.set(ocKey, (outcomeCounts.get(ocKey) ?? 0) + 1);
  totalGames += 1;
  stream.write(
    JSON.stringify({ seed, difficulty: diff, playerCount: pc, roles, init: initSnapshot, steps }) + '\n',
  );
}

await new Promise((resolve) => stream.end(resolve));
fs.unlinkSync(bundlePath);

const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
console.log(
  JSON.stringify(
    {
      games: totalGames,
      steps: totalSteps,
      maxLegalSeen,
      elapsedSec: Number(elapsed),
      unionStationShoggothSeed,
      outcomes: Object.fromEntries(outcomeCounts),
      actionTypesCovered: actionTypeCounts.size,
      promptsCovered: Object.fromEntries(promptCounts),
      oldOnesRevealed: Object.fromEntries(oldOneReveals),
      relicsPlayed: Object.fromEntries(relicPlays),
      outPath: OUT_PATH,
    },
    null,
    2,
  ),
);
