/**
 * Focused unit tests for strictly public table-history memory fields on GameState:
 * - `knownTopDeck` (Bowdoin Folio peek/reorder memory popping on each Player deck draw)
 * - `totalPlayerDeckDraws` (monotonic per-card draw counter starting at 0 after setup)
 * - `dreadRisingDrawIndices` (1-based draw indices recorded when Dread Rising is drawn)
 * - `assertInvariants` prefix & index enforcement
 * - Legacy pre-V2 JSON save compatibility via `normalizeGameState` & `parseSavedGameBundle`
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  createGame,
  getLegalActions,
  normalizeGameState,
  type GameState,
} from '../../src/engine';
import {
  computeStateChecksum,
  parseSavedGameBundle,
  SAVE_BUNDLE_FORMAT,
  SAVE_SCHEMA_VERSION,
  serializeSavedGameBundle,
  type LobbyState,
} from '../../src/net/protocol';
import {
  arrangeCards,
  findRngStateForDieSequence,
  isClueOf,
  isDreadRising,
  isRelicOf,
  makeCleanGame,
  withOldOneTrack,
} from './helpers';

/** Advance through any Summoning step or automatic prompt back to the next Draw phase. */
function stepToNextDrawPhase(initial: GameState): GameState {
  let s = initial;
  for (let guard = 0; guard < 40; guard += 1) {
    if (s.outcome.status !== 'ongoing') return s;
    if (s.turnPhase === 'draw' && s.pendingPromptQueue.length === 0) return s;

    const legal = getLegalActions(s);
    expect(legal.length).toBeGreaterThan(0);

    const endAct = legal.find((la) => la.action.type === 'end_actions');
    const contDread = legal.find((la) => la.action.type === 'continue_after_dread_rising');
    const advSummon = legal.find((la) => la.action.type === 'advance_summon');
    const chosen = endAct ?? contDread ?? advSummon ?? legal[0]!;
    s = applyAction(s, chosen.action).state;
    assertInvariants(s);
  }
  throw new Error('Failed to reach next draw phase within guard limit.');
}

describe('Public table-history memory on GameState', () => {
  it('initializes knownTopDeck, totalPlayerDeckDraws, and dreadRisingDrawIndices at setup', () => {
    const { state } = createGame({
      seed: 42,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Alice' },
        { investigatorId: 'physician', displayName: 'Bob' },
      ],
    });
    expect(state.knownTopDeck).toEqual([]);
    expect(state.totalPlayerDeckDraws).toBe(0);
    expect(state.dreadRisingDrawIndices).toEqual([]);
    expect(() => assertInvariants(state)).not.toThrow();
  });

  it('populates knownTopDeck on resolve_folio_order and pops element 0 on each card drawn across turns', () => {
    let state = makeCleanGame(['investigator', 'physician']);
    state = arrangeCards(state, {
      hands: {
        investigator: [isRelicOf('bowdoin_folio')],
        physician: [isClueOf('bangor')],
      },
      topOfDeck: [
        isClueOf('portland'),
        isClueOf('bangor'),
        isClueOf('eastport'),
        isClueOf('bar_harbor'),
        isClueOf('portland'),
      ],
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank']) };
    assertInvariants(state);

    const [orig0, orig1, orig2, orig3] = state.playerDeck.slice(0, 4);
    expect(orig0 && orig1 && orig2 && orig3).toBeTruthy();

    // Playing Bowdoin Folio opens the prompt; knownTopDeck stays empty until resolved
    const afterPlay = applyAction(state, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_bowdoin_folio',
      payload: { relicId: 'bowdoin_folio' },
    }).state;
    expect(afterPlay.pendingPromptQueue[0]?.kind).toBe('bowdoin_folio_order');
    expect(afterPlay.knownTopDeck).toEqual([]);
    assertInvariants(afterPlay);

    // Resolve reorder as [orig2, orig0, orig3, orig1]
    const desiredOrder = [orig2!, orig0!, orig3!, orig1!];
    const afterOrder = applyAction(afterPlay, {
      type: 'resolve_folio_order',
      orderedCardUids: desiredOrder.map((c) => c.uid),
    }).state;
    expect(afterOrder.knownTopDeck).toEqual(desiredOrder);
    expect(afterOrder.playerDeck.slice(0, 4)).toEqual(desiredOrder);
    expect(afterOrder.totalPlayerDeckDraws).toBe(0);
    assertInvariants(afterOrder);

    // Turn 1 draw: draws [orig2, orig0] -> pops 2 cards from knownTopDeck leaving [orig3, orig1]
    const beforeDraw1 = applyAction(afterOrder, { type: 'end_actions' }).state;
    const afterDraw1 = applyAction(beforeDraw1, { type: 'advance_draw' }).state;
    expect(afterDraw1.totalPlayerDeckDraws).toBe(2);
    expect(afterDraw1.knownTopDeck).toEqual([orig3!, orig1!]);
    expect(afterDraw1.playerDeck.slice(0, 2)).toEqual([orig3!, orig1!]);
    assertInvariants(afterDraw1);

    // Advance to Turn 2 draw -> draws [orig3, orig1] -> pops last 2 cards leaving []
    const beforeDraw2 = stepToNextDrawPhase(afterDraw1);
    const afterDraw2 = applyAction(beforeDraw2, { type: 'advance_draw' }).state;
    expect(afterDraw2.totalPlayerDeckDraws).toBe(4);
    expect(afterDraw2.knownTopDeck).toEqual([]);
    assertInvariants(afterDraw2);
  });

  it('handles Bowdoin Folio on 3-card and 1-card remaining decks and preserves knownTopDeck on deck-exhausted defeat', () => {
    // 3-card deck: resolve_folio_order stores 3 cards -> draw 2 leaves 1 -> next draw defeats without popping
    let s3 = makeCleanGame(['investigator', 'physician']);
    s3 = arrangeCards(s3, {
      hands: {
        investigator: [isRelicOf('bowdoin_folio')],
        physician: [],
      },
      exactDeck: [isClueOf('portland'), isClueOf('bangor'), isClueOf('eastport')],
    });
    s3 = { ...s3, rngState: findRngStateForDieSequence(['blank']) };
    const [a, b, c] = s3.playerDeck;

    const p3 = applyAction(s3, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_bowdoin_folio',
      payload: { relicId: 'bowdoin_folio' },
    }).state;
    const r3 = applyAction(p3, {
      type: 'resolve_folio_order',
      orderedCardUids: [c!.uid, a!.uid, b!.uid],
    }).state;
    expect(r3.knownTopDeck).toEqual([c!, a!, b!]);

    const afterFirstDraw = applyAction(
      applyAction(r3, { type: 'end_actions' }).state,
      { type: 'advance_draw' },
    ).state;
    expect(afterFirstDraw.totalPlayerDeckDraws).toBe(2);
    expect(afterFirstDraw.knownTopDeck).toEqual([b!]);
    expect(afterFirstDraw.playerDeck).toEqual([b!]);
    assertInvariants(afterFirstDraw);

    const beforeExhausted = stepToNextDrawPhase(afterFirstDraw);
    const defeated = applyAction(beforeExhausted, { type: 'advance_draw' }).state;
    expect(defeated.outcome.status).toBe('lost');
    if (defeated.outcome.status === 'lost') {
      expect(defeated.outcome.reason).toBe('player_deck_exhausted');
    }
    expect(defeated.totalPlayerDeckDraws).toBe(2);
    expect(defeated.knownTopDeck).toEqual([b!]);
    assertInvariants(defeated);

    // 1-card deck: Bowdoin Folio opens no prompt and immediately populates knownTopDeck with that 1 card
    let s1 = makeCleanGame(['investigator', 'physician']);
    s1 = arrangeCards(s1, {
      hands: {
        investigator: [isRelicOf('bowdoin_folio')],
        physician: [],
      },
      exactDeck: [isClueOf('bar_harbor')],
    });
    s1 = { ...s1, rngState: findRngStateForDieSequence(['blank']) };
    const onlyCard = s1.playerDeck[0]!;
    const afterPlay1 = applyAction(s1, {
      type: 'play_relic',
      actorId: 'investigator',
      cardUid: 'relic_bowdoin_folio',
      payload: { relicId: 'bowdoin_folio' },
    }).state;
    expect(afterPlay1.pendingPromptQueue).toEqual([]);
    expect(afterPlay1.knownTopDeck).toEqual([onlyCard]);
    assertInvariants(afterPlay1);
  });

  it('records 1-based dreadRisingDrawIndices accurately across single, double, and Folio-reordered draws', () => {
    // Use passive/non-blocking Old Ones so Dread Rising cascades resolve cleanly without interactive prompts
    let state = makeCleanGame(['investigator', 'physician']);
    state = withOldOneTrack(
      state,
      ['ithaqua', 'nyarlathotep', 'yig', 'yog_sothoth', 'azathoth', 'dagon'],
      0,
    );
    state = arrangeCards(state, {
      hands: {
        investigator: [isRelicOf('bowdoin_folio')],
        physician: [],
      },
      topOfDeck: [
        isDreadRising,       // Draw 1 -> index 1
        isClueOf('portland'), // Draw 2
        isClueOf('bangor'),   // Draw 3
        isDreadRising,       // Draw 4 -> index 4
        isClueOf('eastport'), // Will be reordered by Bowdoin Folio
        isDreadRising,       // Will be reordered by Bowdoin Folio
        isDreadRising,       // Will be reordered by Bowdoin Folio
        isClueOf('bar_harbor'),
      ],
    });
    state = { ...state, rngState: findRngStateForDieSequence(['blank', 'blank', 'blank', 'blank']) };
    assertInvariants(state);

    // Draw step 1: [Dread, Clue] -> totalPlayerDeckDraws=2, dreadRisingDrawIndices=[1]
    const draw1 = applyAction(
      applyAction(state, { type: 'end_actions' }).state,
      { type: 'advance_draw' },
    ).state;
    expect(draw1.totalPlayerDeckDraws).toBe(2);
    expect(draw1.dreadRisingDrawIndices).toEqual([1]);
    expect(draw1.removedDreadRisingCount).toBe(1);
    assertInvariants(draw1);

    // Draw step 2: [Clue, Dread] -> totalPlayerDeckDraws=4, dreadRisingDrawIndices=[1, 4]
    const beforeDraw2 = stepToNextDrawPhase(draw1);
    const draw2 = applyAction(
      { ...beforeDraw2, rngState: findRngStateForDieSequence(['blank', 'blank']) },
      { type: 'advance_draw' },
    ).state;
    expect(draw2.totalPlayerDeckDraws).toBe(4);
    expect(draw2.dreadRisingDrawIndices).toEqual([1, 4]);
    expect(draw2.removedDreadRisingCount).toBe(2);
    assertInvariants(draw2);

    // Advance to next actions phase and use Bowdoin Folio to put both remaining Dread Rising cards at slots 0 & 1
    let turn3 = draw2;
    for (let guard = 0; guard < 20; guard += 1) {
      if (turn3.turnPhase === 'actions' && turn3.pendingPromptQueue.length === 0) break;
      const legal = getLegalActions(turn3);
      const adv = legal.find((la) => la.action.type === 'advance_summon') ?? legal[0]!;
      turn3 = applyAction(turn3, adv.action).state;
    }
    expect(turn3.turnPhase).toBe('actions');

    const top4 = turn3.playerDeck.slice(0, 4);
    const dreads = top4.filter((c) => c.kind === 'dread_rising');
    const clues = top4.filter((c) => c.kind !== 'dread_rising');
    expect(dreads).toHaveLength(2);

    const folioPlay = applyAction(
      { ...turn3, rngState: findRngStateForDieSequence(['blank']) },
      {
        type: 'play_relic',
        actorId: 'investigator',
        cardUid: 'relic_bowdoin_folio',
        payload: { relicId: 'bowdoin_folio' },
      },
    ).state;
    const folioOrder = [...dreads, ...clues];
    const afterFolio = applyAction(folioPlay, {
      type: 'resolve_folio_order',
      orderedCardUids: folioOrder.map((c) => c.uid),
    }).state;
    expect(afterFolio.knownTopDeck).toEqual(folioOrder);

    // Draw step 3: draws BOTH Dread Rising cards at draw indices 5 and 6!
    const beforeDraw3 = applyAction(afterFolio, { type: 'end_actions' }).state;
    const draw3 = applyAction(
      { ...beforeDraw3, rngState: findRngStateForDieSequence(['blank', 'blank', 'blank']) },
      { type: 'advance_draw' },
    ).state;
    expect(draw3.totalPlayerDeckDraws).toBe(6);
    expect(draw3.dreadRisingDrawIndices).toEqual([1, 4, 5, 6]);
    expect(draw3.removedDreadRisingCount).toBe(4);
    expect(draw3.knownTopDeck).toEqual(clues);
    assertInvariants(draw3);
  });

  it('assertInvariants rejects stale or forged knownTopDeck and invalid dreadRisingDrawIndices', () => {
    const state = makeCleanGame(['investigator', 'physician']);
    const [c0, c1, c2, c3, c4] = state.playerDeck;

    // Swapped prefix order fails
    expect(() =>
      assertInvariants({ ...state, knownTopDeck: [c1!, c0!] }),
    ).toThrow(/knownTopDeck/);

    // Length > 4 fails
    expect(() =>
      assertInvariants({ ...state, knownTopDeck: [c0!, c1!, c2!, c3!, c4!] }),
    ).toThrow(/knownTopDeck length/);

    // Index 0 (not 1-based) or index > totalPlayerDeckDraws fails
    const withOneDreadRemoved: GameState = {
      ...state,
      playerDeck: state.playerDeck.filter((c) => c.uid !== state.playerDeck.find(isDreadRising)!.uid),
      removedDreadRisingCount: 1,
      totalPlayerDeckDraws: 2,
    };
    expect(() =>
      assertInvariants({ ...withOneDreadRemoved, dreadRisingDrawIndices: [0] }),
    ).toThrow(/dreadRisingDrawIndices/);
    expect(() =>
      assertInvariants({ ...withOneDreadRemoved, dreadRisingDrawIndices: [3] }),
    ).toThrow(/dreadRisingDrawIndices/);
  });

  it('gracefully normalizes legacy pre-V2 JSON saves lacking the new fields', () => {
    const { state: freshState, events } = createGame({
      seed: 108,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Alice' },
        { investigatorId: 'physician', displayName: 'Bob' },
      ],
    });

    // Strip the 3 V2 fields to synthesize an authentic legacy pre-V2 saved state
    const legacyRecord: Record<string, unknown> = { ...freshState };
    delete legacyRecord.knownTopDeck;
    delete legacyRecord.totalPlayerDeckDraws;
    delete legacyRecord.dreadRisingDrawIndices;
    const legacyState = legacyRecord as unknown as GameState;

    // Direct normalizeGameState defaults all 3 fields and is idempotent (same reference)
    const normalized = normalizeGameState(legacyState);
    expect(normalized.knownTopDeck).toEqual([]);
    expect(normalized.totalPlayerDeckDraws).toBe(0);
    expect(normalized.dreadRisingDrawIndices).toEqual([]);
    expect(normalizeGameState(normalized)).toBe(normalized);
    expect(() => assertInvariants(legacyState)).not.toThrow();
    expect(() => assertInvariants(normalized)).not.toThrow();

    // Direct applyAction on a raw legacy state normalizes automatically
    const afterEnd = applyAction(legacyState, { type: 'end_actions' }).state;
    const afterDraw = applyAction(afterEnd, { type: 'advance_draw' }).state;
    expect(afterDraw.totalPlayerDeckDraws).toBe(2);
    expect(afterDraw.knownTopDeck).toEqual([]);
    expect(afterDraw.dreadRisingDrawIndices.length).toBe(afterDraw.removedDreadRisingCount);
    assertInvariants(afterDraw);

    // Full SavedGameBundle JSON import with legacy checksum computed over stripped state
    const lobby: LobbyState = {
      roomCode: 'CASCO-1080',
      hostPlayerId: 'p0',
      mode: 'solo',
      phase: 'in_game',
      difficulty: 'standard',
      targetPlayerCount: 2,
      seed: 108,
      allowUndo: true,
      winnableDealsOnly: true,
      players: [
        {
          playerId: 'p0',
          peerId: null,
          name: 'Alice',
          isHost: true,
          ready: true,
          selectedInvestigatorId: 'investigator',
          assignedInvestigatorIds: ['investigator', 'physician'],
          connectionStatus: 'connected',
          lastSeenAt: 1000,
          latencyMs: 0,
        },
      ],
      updatedAt: 1000,
    };
    const legacyChecksum = computeStateChecksum(legacyState, 3);
    const legacyBundleJson = JSON.stringify({
      format: SAVE_BUNDLE_FORMAT,
      schemaVersion: SAVE_SCHEMA_VERSION,
      savedAt: 1000,
      roomCode: 'CASCO-1080',
      stateSeq: 3,
      lobby,
      state: legacyState,
      eventHistory: events,
      checksum: legacyChecksum,
    });

    const parsed = parseSavedGameBundle(legacyBundleJson);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    expect(parsed.bundle.state.knownTopDeck).toEqual([]);
    expect(parsed.bundle.state.totalPlayerDeckDraws).toBe(0);
    expect(parsed.bundle.state.dreadRisingDrawIndices).toEqual([]);
    expect(() => assertInvariants(parsed.bundle.state)).not.toThrow();

    // Re-serializing the normalized bundle round-trips cleanly with valid checksum
    const reParsed = parseSavedGameBundle(serializeSavedGameBundle(parsed.bundle));
    expect(reParsed.ok).toBe(true);
  });
});
