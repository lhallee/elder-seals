/**
 * Generates seeded 3P/4P Isles of Casco game traces + 16-tensor TS public
 * featurizer snapshots (including redacted `CatanViewerState` parity checks
 * with `buy_dev_card` legal!) from the authoritative TypeScript engine
 * (`src/catan/engine/`), redactor (`src/catan/net/redaction.ts`), and TS
 * featurizer (`src/catan/ai/featurizer.ts`) via esbuild bundling.
 *
 * Usage:
 *   node rl_catan/scripts/gen_ts_catan_parity.mjs [numGames=100] [maxStepsPerGame=70]
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '../..');

const NUM_GAMES = Number(process.argv[2] ?? 100);
const MAX_STEPS = Number(process.argv[3] ?? 70);

const tmpDir = path.join(os.tmpdir(), 'isles_of_casco_parity');
fs.mkdirSync(tmpDir, { recursive: true });
const bundlePath = path.join(tmpDir, `_catan_parity_bundle_${process.pid}.mjs`);

await esbuild.build({
  stdin: {
    contents: `
      export * from './src/catan/engine/index.ts';
      export * from './src/catan/ai/featurizer.ts';
      export { redactGameStateForViewer } from './src/catan/net/redaction.ts';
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

const mod = await import(`file:///${bundlePath.replace(/\\/g, '/')}`);

function makePickerRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

const RES_IDS = ['timber', 'granite', 'wool', 'wheat', 'iron'];
const RES_TO_INT = { timber: 0, granite: 1, wool: 2, wheat: 3, iron: 4 };
const DEV_TO_INT = {
  coast_guard: 0,
  maritime_charter: 1,
  road_works: 2,
  bountiful_catch: 3,
  harbor_monopoly: 4,
};
const STRUCT_TO_INT = { road: 0, outpost: 1, port_city: 2 };
const HIST_KIND_TO_INT = {
  roll: 1,
  production: 2,
  discard: 3,
  robber_move: 4,
  robber_steal: 5,
  maritime_trade: 6,
  domestic_trade: 7,
  build: 8,
  buy_dev_card: 9,
  play_dev_card: 10,
  year_of_plenty: 11,
  harbor_monopoly: 12,
  victory: 13,
};

function encodeHistoryPayload(entry, playerCount) {
  const k = HIST_KIND_TO_INT[entry.kind];
  const t = entry.turnNumber;
  const a = entry.actorIndex;
  switch (entry.kind) {
    case 'roll':
      return [k, t, a, entry.die1, entry.die2, entry.sum];
    case 'production': {
      const flat = [];
      for (let p = 0; p < playerCount; p += 1) {
        const g = entry.gainedByPlayer[p];
        for (const r of RES_IDS) flat.push(g[r]);
      }
      return [k, t, a, entry.sum, ...flat];
    }
    case 'discard':
    case 'year_of_plenty':
      return [k, t, a, RES_TO_INT[entry.resource]];
    case 'robber_move':
      return [k, t, a, entry.toHexIndex];
    case 'robber_steal':
      return [k, t, a, entry.victimIndex];
    case 'maritime_trade':
      return [k, t, a, RES_TO_INT[entry.giveResource], entry.giveAmount, RES_TO_INT[entry.receiveResource]];
    case 'domestic_trade': {
      const gv = RES_IDS.map((r) => entry.give[r]);
      const wv = RES_IDS.map((r) => entry.want[r]);
      return [k, t, a, entry.partnerIndex, ...gv, ...wv];
    }
    case 'build':
      return [k, t, a, STRUCT_TO_INT[entry.structure], entry.targetIndex, entry.free ? 1 : 0];
    case 'buy_dev_card':
      return [k, t, a];
    case 'play_dev_card':
      return [k, t, a, DEV_TO_INT[entry.cardType]];
    case 'harbor_monopoly':
      return [k, t, a, RES_TO_INT[entry.resource], entry.totalStolen];
    case 'victory':
      return [k, t, a, entry.totalVictoryPoints];
    default:
      return [k, t, a];
  }
}

function snapshotState(st) {
  const players = st.players.map((pl) => {
    const unpCounts = {
      coast_guard: 0,
      maritime_charter: 0,
      road_works: 0,
      bountiful_catch: 0,
      harbor_monopoly: 0,
    };
    for (const c of pl.unplayedDevCards) {
      unpCounts[c.type] += 1;
    }
    const playedCounts = {
      coast_guard: 0,
      road_works: 0,
      bountiful_catch: 0,
      harbor_monopoly: 0,
    };
    for (const c of pl.playedDevCards) {
      playedCounts[c] += 1;
    }
    return {
      seatIndex: pl.seatIndex,
      resources: pl.resources,
      resourceCount: pl.resourceCount,
      unplayedDevCount: pl.unplayedDevCount,
      unplayedDevCounts: unpCounts,
      playedDevCounts: playedCounts,
      playedKnights: pl.playedKnights,
      roadsBuilt: pl.roadsBuilt,
      outpostsBuilt: pl.outpostsBuilt,
      citiesBuilt: pl.citiesBuilt,
      longestRoadLength: pl.longestRoadLength,
      hasLongestRoad: pl.hasLongestRoad,
      hasLargestArmy: pl.hasLargestArmy,
      harbors: [...pl.harbors],
      publicVictoryPoints: pl.publicVictoryPoints,
      totalVictoryPoints: mod.computeTotalVictoryPoints(st, pl.seatIndex),
    };
  });

  return {
    rngState: st.rngState >>> 0,
    turnNumber: st.turnNumber,
    phase: st.phase,
    activePlayerIndex: st.activePlayerIndex,
    robberHexIndex: st.robberHexIndex,
    hexes: st.hexes.map((h) => [h.terrain, h.numberToken]),
    harbors: st.harbors.map((h) => h.type),
    vertices: st.vertices.map((v) => (v === null ? null : [v.owner, v.kind])),
    edges: st.edges.map((e) => e),
    bank: st.bank,
    devDeck: [...st.devDeck],
    devDeckRemaining: st.devDeckRemaining,
    longestRoadOwner: st.longestRoadOwner,
    longestRoadLength: st.longestRoadLength,
    largestArmyOwner: st.largestArmyOwner,
    largestArmySize: st.largestArmySize,
    devCardPlayedThisTurn: st.devCardPlayedThisTurn,
    domesticTradeOffersThisTurn: st.domesticTradeOffersThisTurn,
    lastRoll: st.lastRoll === null ? null : [st.lastRoll.die1, st.lastRoll.die2, st.lastRoll.sum],
    promptKinds: st.promptQueue.map((p) => p.kind),
    outcomeStatus: st.outcome.status,
    winnerIndex: st.outcome.status === 'won' ? st.outcome.winnerIndex : null,
    players,
    publicHistoryLen: st.publicHistory.length,
    publicHistoryKinds: st.publicHistory.map((h) => HIST_KIND_TO_INT[h.kind]),
    publicHistoryPayloads: st.publicHistory.map((h) => encodeHistoryPayload(h, st.playerCount)),
  };
}

function serializeObs(obs) {
  return {
    hex_cat: Array.from(obs.hex_cat),
    hex_dense: Array.from(obs.hex_dense),
    vtx_cat: Array.from(obs.vtx_cat),
    vtx_dense: Array.from(obs.vtx_dense),
    edge_cat: Array.from(obs.edge_cat),
    edge_dense: Array.from(obs.edge_dense),
    player_cat: Array.from(obs.player_cat),
    player_dense: Array.from(obs.player_dense),
    hist_cat: Array.from(obs.hist_cat),
    hist_dense: Array.from(obs.hist_dense),
    hist_mask: Array.from(obs.hist_mask),
    global_cat: Array.from(obs.global_cat),
    global_dense: Array.from(obs.global_dense),
    act_cat: Array.from(obs.act_cat),
    act_dense: Array.from(obs.act_dense),
    legal_mask: Array.from(obs.legal_mask),
    legalCount: obs.legalCount,
    actingPlayer: obs.actingPlayer,
  };
}

function arraysEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function assertRedactedFeaturizerMatches(st, unredactedObs) {
  const ego = mod.getActingPlayerIndex(st);
  const redacted = mod.redactGameStateForViewer(st, [ego]);
  const redObs = mod.featurizePublicCatan(redacted);
  if (redObs.legalCount !== unredactedObs.legalCount) {
    throw new Error(
      `Redacted featurizer legalCount mismatch: red=${redObs.legalCount} vs full=${unredactedObs.legalCount}`,
    );
  }
  for (const key of mod.PUBLIC_OBS_KEYS) {
    if (!arraysEqual(redObs[key], unredactedObs[key])) {
      throw new Error(`Redacted featurizer mismatch on tensor '${key}'!`);
    }
  }
}

function pickCoverageAction(legal, rand) {
  if (legal.length <= 1) return 0;
  let totalW = 0;
  const weights = new Float64Array(legal.length);
  for (let i = 0; i < legal.length; i += 1) {
    const t = legal[i].type;
    let w = 1.0;
    if (t === 'build_city') w = 60.0;
    else if (t === 'build_outpost') w = 50.0;
    else if (t === 'build_road') w = 14.0;
    else if (t === 'buy_dev_card') w = 35.0;
    else if (
      t === 'play_coast_guard' ||
      t === 'play_road_works' ||
      t === 'play_bountiful_catch' ||
      t === 'play_harbor_monopoly'
    ) {
      w = 45.0;
    } else if (t === 'maritime_trade') w = 8.0;
    else if (t === 'propose_trade') w = 0.6;
    else if (t === 'accept_trade') w = 8.0;
    else if (t === 'confirm_trade') w = 18.0;
    else if (t === 'end_turn') w = 22.0;
    else if (t === 'roll_dice') w = 15.0;
    weights[i] = w;
    totalW += w;
  }
  let r = rand() * totalW;
  for (let i = 0; i < legal.length; i += 1) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return legal.length - 1;
}

const games = [];
const coverage = {
  totalSteps: 0,
  totalFeaturizerChecks: 0,
  redactedFeaturizerChecks: 0,
  redactedBuyDevChecks: 0,
  gamesWon: 0,
  domesticTradesCompleted: 0,
  maritimeTrades: 0,
  devCardsPlayed: 0,
  robberSteals: 0,
  sevenDiscards: 0,
  citiesBuilt: 0,
  outpostsBuilt: 0,
  histOverCapStates: 0,
};

for (let g = 0; g < NUM_GAMES; g += 1) {
  const playerCount = g % 2 === 0 ? 3 : 4;
  const boardLayout = g % 3 === 0 ? 'beginner' : 'variable';
  const seed = 1000 + g * 17;
  const rand = makePickerRng(seed ^ 0x5f3759df);

  let st = mod.createCatanGame({ seed, playerCount, boardLayout }).state;
  const initLegal = mod.getLegalActions(st);
  const actions = [];
  const checkpoints = [];
  const featSamples = [];

  checkpoints.push({
    stepIdx: 0,
    state: snapshotState(st),
    legalCount: initLegal.length,
    legalActions: g < 24 ? initLegal : null,
  });
  if (g < 12) {
    const obs0 = mod.featurizePublicCatan(st, initLegal);
    assertRedactedFeaturizerMatches(st, obs0);
    coverage.redactedFeaturizerChecks += 1;
    featSamples.push({ stepIdx: 0, obs: serializeObs(obs0) });
    coverage.totalFeaturizerChecks += 1;
  }

  const stepBudget = g < 10 ? Math.max(MAX_STEPS, 200) : MAX_STEPS;

  for (let s = 1; s <= stepBudget; s += 1) {
    if (st.phase === 'finished' || st.outcome.status !== 'ongoing') break;
    const legal = mod.getLegalActions(st);
    const idx = pickCoverageAction(legal, rand);
    const chosen = legal[idx];
    actions.push(idx);

    if (chosen.type === 'confirm_trade') coverage.domesticTradesCompleted += 1;
    else if (chosen.type === 'maritime_trade') coverage.maritimeTrades += 1;
    else if (
      chosen.type === 'play_coast_guard' ||
      chosen.type === 'play_road_works' ||
      chosen.type === 'play_bountiful_catch' ||
      chosen.type === 'play_harbor_monopoly'
    ) {
      coverage.devCardsPlayed += 1;
    } else if (chosen.type === 'discard_resource') coverage.sevenDiscards += 1;
    else if (chosen.type === 'build_city') coverage.citiesBuilt += 1;
    else if (chosen.type === 'build_outpost') coverage.outpostsBuilt += 1;

    const res = mod.applyAction(st, chosen);
    st = res.state;
    coverage.totalSteps += 1;

    for (const ev of res.events) {
      if (ev.type === 'robber_stole' && ev.stolenResource !== null) coverage.robberSteals += 1;
    }

    const nextLegal = mod.getLegalActions(st);
    const isFinal = st.phase === 'finished' || s === stepBudget;
    const wantCheckpoint = isFinal || (g < 12 && s % 15 === 0) || (g < 40 && s % 35 === 0);

    if (wantCheckpoint) {
      checkpoints.push({
        stepIdx: s,
        state: snapshotState(st),
        legalCount: nextLegal.length,
        legalActions: g < 16 || isFinal ? nextLegal : null,
      });
    }

    const hasBuyDev = nextLegal.some((a) => a.type === 'buy_dev_card');
    const interestingPrompt =
      st.promptQueue.length > 0 &&
      (st.promptQueue[0].kind === 'trade_response' ||
        st.promptQueue[0].kind === 'trade_confirm' ||
        st.promptQueue[0].kind === 'steal_resource' ||
        st.promptQueue[0].kind === 'discard_seven' ||
        st.promptQueue[0].kind === 'road_building' ||
        st.promptQueue[0].kind === 'year_of_plenty');

    if (
      (g < 10 &&
        (s % 30 === 0 ||
          isFinal ||
          (interestingPrompt && featSamples.length < 10) ||
          (hasBuyDev && coverage.redactedBuyDevChecks < 10))) ||
      (g < 24 && isFinal)
    ) {
      if (st.publicHistory.length >= 64) coverage.histOverCapStates += 1;
      const obs = mod.featurizePublicCatan(st, nextLegal);
      if (st.phase !== 'finished') {
        assertRedactedFeaturizerMatches(st, obs);
        coverage.redactedFeaturizerChecks += 1;
        if (hasBuyDev) coverage.redactedBuyDevChecks += 1;
      }
      featSamples.push({ stepIdx: s, obs: serializeObs(obs) });
      coverage.totalFeaturizerChecks += 1;
    }
  }

  if (st.outcome.status === 'won') coverage.gamesWon += 1;

  games.push({
    seed,
    playerCount,
    boardLayout,
    actions,
    checkpoints,
    featSamples,
  });
}

try {
  fs.unlinkSync(bundlePath);
} catch {
  // ignore cleanup failure
}

process.stdout.write(JSON.stringify({ numGames: games.length, coverage, games }));
