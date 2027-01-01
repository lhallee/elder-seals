import { describe, expect, it } from 'vitest';
import { getLegalActions } from '../engine/actions';
import { computeDistancesToOpenGates, computeShortestDistance } from '../engine/board';
import { LOCATION_IDS, SUMMONING_CARDS, TOWN_IDS } from '../engine/catalog';
import { applyAction, createGame } from '../engine/resolver';
import type { ClueCard, Difficulty, GameState, GateState, InvestigatorId, LocationId, PlayerCount, ResolutionEvent, TownId } from '../engine/types';
import { clueAccounts, dreadForecast, dreadOutlook, dreadPileSizes, entryRisk, folioDrawCount, readSummoningLedger, shoggothRoute, threatLens, walkActions } from './tacticalCues';

const PARTY: readonly InvestigatorId[] = ['investigator', 'physician', 'chauffeur', 'correspondent'];
const newGame = (seed: number, count: PlayerCount = 2, difficulty: Difficulty = 'standard') =>
  createGame({ seed, difficulty, players: PARTY.slice(0, count).map((investigatorId) => ({ investigatorId, displayName: investigatorId })) });

const same = (a: readonly LocationId[], b: readonly LocationId[]) => expect([...a].sort()).toEqual([...b].sort());
const opening = newGame(7);
const setupCards = opening.state.summoningDiscard;
const unseen = LOCATION_IDS.filter((id) => !setupCards.includes(id));

/** A public event on the opening board, as the Chronicle would record it. */
const event = (kind: ResolutionEvent['kind'], over: Partial<ResolutionEvent> = {}): ResolutionEvent => ({ ...opening.events[0]!, kind, affectedLocations: [], ...over });
const after = (turnPhase: 'draw' | 'summon') => ({ ...opening.events[0]!.after, turnPhase });
const reveal = (id: LocationId, from: 'top' | 'bottom') => event('summoning_card_revealed', { after: after(from === 'top' ? 'summon' : 'draw'), cardRevealed: { deck: 'summoning', label: id, locationId: id } });
const reshuffle = event('summoning_discard_reshuffled');

describe('readSummoningLedger', () => {
  it('opens with the 7 setup cards discarded and the other 17 never drawn', () => {
    const l = readSummoningLedger(opening.events, setupCards);
    same(l.discard, setupCards);
    same(l.deep, unseen);
    expect(l.waves).toEqual([]);
    expect(l.nextDraw).toEqual({ source: 'deep', size: 17, icons: unseen.filter((id) => SUMMONING_CARDS[id].hasShoggothMove).length });
  });

  it('turns the discard into a hot wave, then draws cards back out of it', () => {
    const bottom = unseen[0]!;
    const back = setupCards[0]!;
    const history = [...opening.events, reveal(bottom, 'bottom'), reshuffle];
    const hot = readSummoningLedger(history, []);
    same(hot.waves[0]!, [...setupCards, bottom]);
    expect(hot.places[bottom]).toEqual({ kind: 'hot', wave: 1 });
    const drawn = readSummoningLedger([...history, reveal(back, 'top')], [back]);
    expect(drawn.places[back]).toEqual({ kind: 'discard' });
    same(drawn.waves[0]!, [...setupCards.slice(1), bottom]);
  });

  it('stacks a second Dread Rising wave above what is left of the first', () => {
    const [a, b] = [unseen[0]!, unseen[1]!];
    const [x, y] = [setupCards[0]!, setupCards[1]!];
    const l = readSummoningLedger([...opening.events, reveal(a, 'bottom'), reshuffle, reveal(x, 'top'), reveal(y, 'top'), event('turn_started'), reveal(b, 'bottom'), reshuffle], []);
    same(l.waves[0]!, [x, y, b]);
    same(l.waves[1]!, [...setupCards.slice(2), a]);
    expect(l.places[x]).toEqual({ kind: 'hot', wave: 1 });
    expect(l.places[a]).toEqual({ kind: 'hot', wave: 2 });
    const pool = [x, y, b];
    expect(l.nextDraw).toEqual({ source: 'hot', size: 3, icons: pool.filter((id) => SUMMONING_CARDS[id].hasShoggothMove).length });
  });

  it('follows the public pile when the Chronicle starts mid-game', () => {
    const l = readSummoningLedger([reveal('caribou_bog', 'top')], ['acadia_pines']);
    expect(l.traced).toBe(false);
    expect(l.discard).toEqual(['acadia_pines']);
    expect(l.places.caribou_bog).toEqual({ kind: 'hot', wave: 1 });
  });

  it('matches the real deck, layer by layer, through whole games', () => {
    let waved = 0;
    let stacked = 0;
    for (let seed = 1; seed <= 60; seed += 1) {
      const game = newGame(seed, ([2, 3, 4] as const)[seed % 3]!, 'introductory');
      let state: GameState = game.state;
      let history: readonly ResolutionEvent[] = game.events;
      for (let n = 0; n < 400 && state.outcome.status === 'ongoing'; n += 1) {
        const legal = getLegalActions(state);
        // Cultists are fought when possible, so games last long enough to reshuffle more than once.
        const pick = legal.find((l) => l.category === 'defeat_cultist') ?? legal[(seed * 31 + n * 17) % legal.length]!;
        const step = applyAction(state, pick.action);
        state = step.state;
        history = [...history, ...step.events];
        const l = readSummoningLedger(history, state.summoningDiscard);
        expect(l).toEqual(readSummoningLedger(history, null));
        let at = 0;
        for (const layer of [...l.waves, l.deep]) { same(layer, state.summoningDeck.slice(at, at + layer.length)); at += layer.length; }
        expect(at).toBe(state.summoningDeck.length);
        waved += l.waves.length > 0 ? 1 : 0;
        stacked += l.waves.length > 1 ? 1 : 0;
      }
    }
    expect(waved).toBeGreaterThan(50);
    expect(stacked).toBeGreaterThan(5);
  });
});

describe('clueAccounts', () => {
  const clue = (town: TownId, n: number): ClueCard => ({ uid: `${town}${n}`, kind: 'clue', town });

  it.each([['introductory', 11], ['standard', 10], ['expert', 9]] as const)('accounts for every %s Clue', (difficulty, total) => {
    const { state } = newGame(3, 3, difficulty);
    for (const a of clueAccounts(state)) {
      expect(a.total).toBe(total);
      expect(a.unseen).toBe(state.playerDeck.filter((c) => c.kind === 'clue' && c.town === a.town).length);
    }
  });

  it('separates hands, discards and cards still unseen', () => {
    const { state } = newGame(3);
    const investigators = state.investigators.map((i, n) => ({ ...i, hand: n === 0 ? [clue('bangor', 1), clue('bangor', 2)] : [] }));
    const account = clueAccounts({ difficulty: 'standard', investigators, playerDiscard: [clue('bangor', 3), { uid: 'r', kind: 'relic', relicId: 'beacon_lamp' }] });
    expect(account.find((a) => a.town === 'bangor')).toEqual({ town: 'bangor', total: 10, inHands: 2, discarded: 1, unseen: 7 });
    expect(account.find((a) => a.town === 'portland')?.unseen).toBe(10);
  });
});

describe('dreadOutlook', () => {
  const ask = (taken: number, drawn: number, folioAt: number | null = null) => dreadOutlook({ difficulty: 'standard', playerCount: 2, deckCount: 40 - taken, drawn, folioAt });

  it('builds the piles the rules describe, larger piles on top', () => {
    expect(dreadPileSizes('standard', 2)).toEqual([10, 10, 10, 10]);
    expect(dreadPileSizes('introductory', 3)).toEqual([11, 11, 11, 11]);
    expect(dreadPileSizes('introductory', 4)).toEqual([12, 12, 11, 11]);
    for (const difficulty of ['introductory', 'standard', 'expert'] as const) {
      for (const count of [2, 3, 4] as const) expect(dreadPileSizes(difficulty, count).reduce((a, b) => a + b)).toBe(newGame(1, count, difficulty).state.playerDeck.length);
    }
  });

  it('puts 1 Dread Rising in the first pile', () => {
    expect(ask(0, 0)).toMatchObject({ turnsLeft: 20, safe: 0, window: 10, count: 1 });
    expect(ask(0, 0).nextDraw).toBeCloseTo(0.2);
    expect(ask(8, 0).nextDraw).toBe(1);
  });

  it('calls the rest of a pile safe once its card has shown', () => {
    expect(ask(4, 1)).toMatchObject({ safe: 6, window: 10, count: 1, nextDraw: 0 });
    expect(dreadForecast(ask(4, 1))).toEqual(['Next 6 cards 100% safe', '1 Dread Rising in the 10 cards after that']);
    expect(dreadForecast(ask(14, 1))).toEqual(['1 Dread Rising in next 6 cards']);
  });

  it('spans a pile edge within one draw', () => {
    const o = dreadOutlook({ difficulty: 'standard', playerCount: 2, deckCount: 31, drawn: 1 });
    expect(o).toMatchObject({ safe: 1, window: 10 });
    expect(o.nextDraw).toBeCloseTo(0.1);
  });

  it('reports an empty threat after the fourth', () => {
    expect(ask(34, 4)).toMatchObject({ count: 0, nextDraw: 0 });
  });

  it('widens the window while the Folio may have carried a card over a pile edge', () => {
    expect(ask(8, 1, 8)).toMatchObject({ safe: 0, window: 12, count: 1 });
    expect(ask(12, 2, 8)).toMatchObject({ safe: 8 });
    expect(ask(2, 1, 2)).toMatchObject({ safe: 8 });
  });

  it('never contradicts the real deck', () => {
    for (let seed = 1; seed <= 40; seed += 1) {
      const count = ([2, 3, 4] as const)[seed % 3]!;
      const { playerDeck } = newGame(seed, count, 'expert').state;
      for (let taken = 0; taken <= playerDeck.length; taken += 2) {
        const isDread = (c: (typeof playerDeck)[number]) => c.kind === 'dread_rising';
        const rest = playerDeck.slice(taken);
        const o = dreadOutlook({ difficulty: 'expert', playerCount: count, deckCount: rest.length, drawn: playerDeck.slice(0, taken).filter(isDread).length });
        expect(rest.slice(0, o.safe).some(isDread)).toBe(false);
        expect(rest.slice(o.safe, o.safe + o.window).filter(isDread)).toHaveLength(o.count);
        expect(o.turnsLeft).toBe(Math.floor(rest.length / 2));
        const next = rest.slice(0, 2).some(isDread);
        if (next) expect(o.nextDraw).toBeGreaterThan(0);
        else expect(o.nextDraw).toBeLessThan(1);
      }
    }
  });

  it('dates the Folio by the player cards drawn before it', () => {
    const drew = event('cards_drawn', { cardRevealed: { deck: 'player', label: '' } });
    expect(folioDrawCount([opening.events[0]!, drew, drew])).toBeNull();
    expect(folioDrawCount([opening.events[0]!, drew, drew, event('relic_played', { affectedRelic: 'bowdoin_folio' }), drew])).toBe(4);
  });

  it('does not take drawing the Folio, or trading it, for playing it', () => {
    const drew = event('cards_drawn', { cardRevealed: { deck: 'player', label: '' } });
    const [gained, traded, played] = (['relic_gained', 'card_traded', 'relic_played'] as const).map((kind) => event(kind, { affectedRelic: 'bowdoin_folio' }));
    expect(folioDrawCount([opening.events[0]!, drew, gained!, drew, traded!])).toBeNull();
    expect(folioDrawCount([opening.events[0]!, drew, gained!, played!, drew, traded!, drew])).toBe(2);
  });
});

describe('Shoggoths and roads', () => {
  const { gates, locations, investigators } = opening.state;
  const sealed = (...towns: readonly TownId[]) => Object.fromEntries(TOWN_IDS.map((t) => [t, { ...gates[t], sealed: towns.includes(t) }])) as Record<TownId, GateState>;
  const quiet = Object.fromEntries(LOCATION_IDS.map((id) => [id, { ...locations[id], cultists: 0, shoggoths: 0 }])) as typeof locations;

  it('forks at a tie and ends on an open Gate', () => {
    const r = shoggothRoute('harbor_fish_market', gates);
    expect(r).toMatchObject({ onGate: false, distance: 2, gates: ['bass_harbor_light'] });
    same(r.next, ['criterion_theater', 'thunder_hole_wharf']);
    expect(r.steps).toHaveLength(4);
  });

  it('only ever steps closer, whichever Gates are open', () => {
    for (const open of [sealed(), sealed('portland'), sealed('portland', 'bangor', 'eastport')]) {
      const far = computeDistancesToOpenGates(open);
      for (const from of LOCATION_IDS) for (const s of shoggothRoute(from, open).steps) expect(far[s.to]).toBe(far[s.from] - 1);
    }
  });

  it('marks a Shoggoth already on an open Gate, and none once all are sealed', () => {
    expect(shoggothRoute('bass_harbor_light', gates)).toMatchObject({ onGate: true, steps: [] });
    expect(shoggothRoute('bass_harbor_light', sealed(...TOWN_IDS))).toMatchObject({ onGate: false, distance: Infinity, steps: [] });
  });

  it('grades the risk of walking into a Shoggoth', () => {
    const board = { ...quiet, caribou_bog: { ...quiet.caribou_bog, shoggoths: 1 } };
    const mover = { sanity: 1, isInsane: false };
    expect(entryRisk('cedar_chapel', board, mover, false)).toBe('none');
    expect(entryRisk('caribou_bog', board, mover, false)).toBe('insanity');
    expect(entryRisk('caribou_bog', board, mover, true)).toBe('immune');
    expect(entryRisk('caribou_bog', board, { sanity: 2, isInsane: false }, false)).toBe('roll');
    expect(entryRisk('caribou_bog', board, { sanity: 0, isInsane: true }, false)).toBe('roll');
  });

  it('counts Walk actions by role', () => {
    const plain = investigators[0]!;
    const driver = { ...plain, id: 'chauffeur' as const };
    for (const to of LOCATION_IDS) {
      const roads = computeShortestDistance('union_station', to);
      expect(walkActions('union_station', to, plain)).toBe(roads);
      expect(walkActions('union_station', to, driver)).toBe(Math.ceil(roads / 2));
      const exact = walkActions('union_station', to, { ...driver, isInsane: true });
      if (exact !== null) expect(exact * 2).toBeGreaterThanOrEqual(roads);
    }
  });

  it('marks hot cards, flashpoints, and the next step of every Shoggoth', () => {
    const board = { ...quiet, sawmill_ruins: { ...quiet.sawmill_ruins, cultists: 3 }, harbor_fish_market: { ...quiet.harbor_fish_market, shoggoths: 1 } };
    const lens = threatLens(readSummoningLedger([...opening.events, reshuffle], []), board, gates);
    same([...lens.hot.keys()], setupCards);
    expect([...lens.flashpoints]).toEqual(['sawmill_ruins']);
    expect([...lens.movers].every((id) => lens.hot.has(id) && SUMMONING_CARDS[id].hasShoggothMove)).toBe(true);
    for (const id of ['sawmill_ruins', 'harbor_fish_market', 'criterion_theater', 'thunder_hole_wharf'] as const) expect(lens.marked.has(id)).toBe(true);
  });
});
