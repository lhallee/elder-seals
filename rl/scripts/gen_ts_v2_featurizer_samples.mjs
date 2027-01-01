/**
 * Emits 100+ diverse seeded Elder Seals states + all 20 TypeScript V2 public
 * observation tensors from `src/ai/featurizerV2.ts` (`featurizePublicV2`) to
 * stdout JSON for bit-exact cross-language parity checking against
 * `rl/sim/featurizer_v2.py` in `rl/tests/test_featurizer_v2.py`.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '../..');

const tmpBundle = path.join(os.tmpdir(), `elder_seals_v2_feat_${process.pid}.mjs`);

await esbuild.build({
  stdin: {
    contents: `
      export * from './src/engine/index.ts';
      export * from './src/ai/featurizerV2.ts';
    `,
    resolveDir: ROOT,
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  platform: 'node',
  outfile: tmpBundle,
  logLevel: 'silent',
});

let mod;
try {
  mod = await import(`file:///${tmpBundle.replace(/\\/g, '/')}`);
} finally {
  fs.rmSync(tmpBundle, { force: true });
}

function makeMulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

function pickWeightedActionIdx(legal, rand) {
  if (legal.length <= 1) return 0;
  const weights = new Float64Array(legal.length);
  let total = 0;
  for (let i = 0; i < legal.length; i += 1) {
    const a = legal[i].action;
    let w = 1.0;
    if (a.type === 'seal_gate') w = 40.0;
    else if (a.type === 'play_relic') {
      w =
        a.payload.relicId === 'bowdoin_folio' ||
        a.payload.relicId === 'caulked_iron_box' ||
        a.payload.relicId === 'mariners_sandglass'
          ? 24.0
          : 9.0;
    } else if (a.type === 'defeat_shoggoth') w = 15.0;
    else if (a.type === 'defeat_cultist') w = 4.0;
    else if (a.type === 'give_clue' || a.type === 'take_clue') w = 6.0;
    else if (a.type === 'give_relic' || a.type === 'take_relic') w = 5.0;
    else if (a.type === 'use_gate') w = 4.0;
    else if (a.type === 'correspondent_insane_recover_clue') w = 18.0;
    else if (a.type === 'correspondent_bus_hop') w = 3.0;
    else if (a.type === 'esotericist_move_shoggoth') w = 5.0;
    else if (a.type === 'esotericist_move_cultist') w = 0.25;
    else if (a.type === 'esotericist_insane_move_cultists') w = 0.15;
    else if (a.type === 'take_bus') w = 1.8;
    else if (a.type === 'end_actions') w = 1.2;
    else if (a.type === 'walk') w = 2.5;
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

const serializeObs = (obs) => {
  const out = {};
  for (const k of mod.PUBLIC_OBS_KEYS_V2) {
    out[k] = Array.from(obs[k]);
  }
  return out;
};

const diffs = ['introductory', 'standard', 'expert'];
const pcs = [2, 3, 4];
const rand = makeMulberry32(991122);

const coverage = {
  initPreAction: 0,
  folioPrompt: 0,
  folioKnownPostReorder: 0,
  multiWaveDepthGe2: 0,
  revThisStep: 0,
  summonDiscardRank: 0,
  playedRelic: 0,
  discardedRelic: 0,
  strongboxActive: 0,
  dreadDrawIndices: 0,
  pdiscSegGt0: 0,
  betweenSummoning: 0,
  postSummoning: 0,
  multiStepPrompts: [],
};
const promptSet = new Set();

const games = [];
let totalSampledStates = 0;

for (let g = 0; g < 36; g += 1) {
  const diff = diffs[g % 3];
  const pc = pcs[Math.floor(g / 3) % 3];
  const seed = 1001 + g * 37;
  const roles = mod.pickRandomInvestigators(pc, seed);
  const players = roles.map((investigatorId, idx) => ({
    investigatorId,
    displayName: `P${idx + 1}`,
  }));
  const init = mod.createGame({ seed, difficulty: diff, players });
  let state = init.state;
  const history = [...init.events];
  const actions = [];
  const samples = [];

  const recordSample = (stepIdx, label, obs) => {
    samples.push({
      stepIdx,
      label,
      tsObs: serializeObs(obs),
      legalCount: obs.legalCount,
    });
    totalSampledStates += 1;
    if (obs.global_dense[25] === 0) coverage.initPreAction += 1;
    const pk = state.pendingPromptQueue[0]?.kind;
    if (pk === 'bowdoin_folio_order') coverage.folioPrompt += 1;
    if (pk === 'between_summoning_cards') coverage.betweenSummoning += 1;
    if (pk === 'post_summoning_window') coverage.postSummoning += 1;
    if (pk !== undefined) promptSet.add(pk);
    if (state.knownTopDeck.length > 0) coverage.folioKnownPostReorder += 1;
    let maxWcat = 0;
    for (let l = 0; l < 24; l += 1) {
      const wc = obs.loc_cat[l * mod.LOC_CAT_DIM + 2];
      if (wc > maxWcat) maxWcat = wc;
      if (obs.loc_cat[l * mod.LOC_CAT_DIM + 3] > 0) coverage.summonDiscardRank += 1;
      if (obs.loc_cat[l * mod.LOC_CAT_DIM + 4] === 1) coverage.revThisStep += 1;
    }
    if (maxWcat >= 3) coverage.multiWaveDepthGe2 += 1;
    for (let r = 0; r < 12; r += 1) {
      const st = obs.relic_cat[r * mod.RELIC_CAT_DIM + 1];
      if (st === 4) coverage.playedRelic += 1;
      if (st === 5) coverage.discardedRelic += 1;
    }
    if (obs.global_dense[42] === 1.0) coverage.strongboxActive += 1;
    if (state.dreadRisingDrawIndices.length > 0) coverage.dreadDrawIndices += 1;
    for (let i = 0; i < state.playerDiscard.length && i < mod.PDISC_MAX_LEN; i += 1) {
      if (obs.pdisc_cat[i * mod.PDISC_CAT_DIM + 2] > 0) coverage.pdiscSegGt0 += 1;
    }
  };

  if (g < 9) {
    const legal0 = mod.getLegalActions(state);
    recordSample(0, 'init', mod.featurizePublicV2(state, legal0, history));
  }

  let samplesThisGame = samples.length;
  for (let step = 1; step <= 280; step += 1) {
    if (state.outcome.status !== 'ongoing') break;
    const legal = mod.getLegalActions(state);
    if (legal.length === 0) break;

    let idx = -1;
    if (coverage.folioPrompt < 6) {
      idx = legal.findIndex(
        (l) => l.action.type === 'play_relic' && l.action.payload.relicId === 'bowdoin_folio',
      );
    }
    if (idx < 0 && coverage.strongboxActive < 6) {
      idx = legal.findIndex(
        (l) => l.action.type === 'play_relic' && l.action.payload.relicId === 'caulked_iron_box',
      );
    }
    if (idx < 0 && coverage.discardedRelic < 4) {
      idx = legal.findIndex((l) => {
        const act = l.action;
        if (act.type !== 'resolve_hand_limit_discard') return false;
        const inv = state.investigators.find((i) => i.id === act.investigatorId);
        return inv?.hand.find((c) => c.uid === act.cardUid)?.kind === 'relic';
      });
    }
    if (idx < 0) idx = pickWeightedActionIdx(legal, rand);

    actions.push(idx);
    const res = mod.applyAction(state, legal[idx].action);
    state = res.state;
    history.push(...res.events);

    if (state.outcome.status !== 'ongoing') break;

    const nextLegal = mod.getLegalActions(state);
    const pk = state.pendingPromptQueue[0]?.kind;
    const mustCapture =
      pk === 'bowdoin_folio_order' ||
      pk === 'between_summoning_cards' ||
      pk === 'post_summoning_window' ||
      (state.knownTopDeck.length > 0 && coverage.folioKnownPostReorder < 8) ||
      (state.activeRelicEffects.strongboxImmunity !== null && coverage.strongboxActive < 6) ||
      (state.summoningProgress !== null &&
        state.summoningProgress.revealedThisStep.length > 0 &&
        coverage.revThisStep < 6) ||
      (state.playerDiscard.some((c) => c.kind === 'relic') && coverage.discardedRelic < 6);
    const isInteresting =
      mustCapture ||
      pk === 'shoggoth_tie_break' ||
      pk === 'tsathoggua_discard' ||
      pk === 'shudde_mell_loss' ||
      pk === 'atlach_nacha_choice' ||
      pk === 'hand_limit_discard' ||
      pk === 'between_dread_rising' ||
      pk === 'insane_seal_sanctuary' ||
      (state.playerDiscard.length >= 2 && state.dreadRisingDrawIndices.length >= 2) ||
      step % 45 === 0;

    if (isInteresting && (mustCapture || samplesThisGame < 6)) {
      const obs = mod.featurizePublicV2(state, nextLegal, history);
      recordSample(step, pk ?? state.turnPhase, obs);
      samplesThisGame += 1;
    }
  }

  games.push({ seed, difficulty: diff, playerCount: pc, roles, actions, samples });
}

coverage.multiStepPrompts = Array.from(promptSet).sort();
process.stdout.write(JSON.stringify({ totalSampledStates, coverage, games }));
