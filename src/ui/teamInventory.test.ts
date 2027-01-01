import { describe, expect, it } from 'vitest';
import { getLegalActions } from '../engine/actions';
import { BOARD_ADJACENCY, LOCATION_IDS, TOWN_IDS, TOWNS } from '../engine/catalog';
import { computeShortestDistance } from '../engine/board';
import { GAME_FIXTURES } from '../engine/fixtures';
import type { ClueCard, GameState, InvestigatorId, TownId } from '../engine/types';
import { clueGroups, limitTone, sealModifiers, sealReadiness } from './teamInventory';

const base = GAME_FIXTURES.midgame_crisis.state;
const clues = (town: TownId, n: number): readonly ClueCard[] => Array.from({ length: n }, (_, i) => ({ uid: `t-${town}-${i}`, kind: 'clue', town }));

/** The fixture table with chosen hands, all Gates open, and chosen modifiers. */
function table(hands: Partial<Record<InvestigatorId, readonly ClueCard[]>>, { yig = false, lens = 0, detective = true } = {}): GameState {
  const party = base.investigators.filter((i) => detective || i.id !== 'investigator');
  return {
    ...base,
    activePlayerIndex: 0,
    investigators: party.map((i) => ({ ...i, hand: hands[i.id] ?? [] })),
    gates: Object.fromEntries(TOWN_IDS.map((t) => [t, { ...base.gates[t], sealed: false, warded: false }])) as GameState['gates'],
    oldOneTrack: [{ ...base.oldOneTrack[0]!, oldOneId: yig ? 'yig' : 'dagon', revealed: true, canceledBySigil: false }],
    activeRelicEffects: { ...base.activeRelicEffects, nextGateSealCostReduction: lens },
  };
}

describe('sealReadiness', () => {
  it('pools the party against 4 Clues with the Harbor Detective and 5 without', () => {
    const hands = { physician: clues('bangor', 2), slayer: clues('bangor', 2) };
    expect(sealReadiness(table(hands), 'bangor')).toMatchObject({ status: 'ready', held: 4, needed: 4, missing: 0, soloId: null });
    expect(sealReadiness(table(hands, { detective: false }), 'bangor')).toMatchObject({ status: 'open', held: 4, needed: 5, missing: 1 });
  });

  it('asks for a connected-town Clue while Yig is awake, and lets the Lens waive whichever is cheaper', () => {
    const own = { investigator: clues('portland', 4) };
    expect(sealReadiness(table(own, { yig: true }), 'portland')).toMatchObject({ status: 'open', needed: 4, needsConnected: true, missing: 1 });
    expect(sealReadiness(table(own, { yig: true, lens: 1 }), 'portland')).toMatchObject({ status: 'ready', needed: 4, needsConnected: false });
    const mixed = { investigator: [...clues('portland', 3), ...clues('bangor', 1)] };
    expect(sealReadiness(table(mixed, { yig: true, lens: 1 }), 'portland')).toMatchObject({ status: 'ready', needed: 3, needsConnected: true });
    expect(sealModifiers(table(own, { yig: true, lens: 1 }), 'portland')).toHaveLength(3);
  });

  it('reads sealed and warded Gates from the board', () => {
    expect(sealReadiness(base, 'portland').status).toBe('warded');
    expect(sealReadiness(base, 'bangor').status).toBe('sealed');
  });

  it('names a solo sealer exactly when the engine lets them seal', () => {
    for (const yig of [false, true]) for (const lens of [0, 1]) for (const own of [2, 3, 4, 5]) for (const extra of [0, 1]) for (const id of ['investigator', 'physician'] as const) {
      const t = table({ [id]: [...clues('portland', own), ...clues('bangor', extra)] }, { yig, lens });
      const index = t.investigators.findIndex((i) => i.id === id);
      const atGate: GameState = {
        ...t, activePlayerIndex: index, turnPhase: 'actions', actionsRemaining: 4, pendingPromptQueue: [],
        investigators: t.investigators.map((i) => (i.id === id ? { ...i, locationId: TOWNS.portland.gateLocationId } : i)),
      };
      const engineAllows = getLegalActions(atGate).some((l) => l.action.type === 'seal_gate');
      expect({ yig, lens, own, extra, id, solo: sealReadiness(atGate, 'portland').soloId === id }).toEqual({ yig, lens, own, extra, id, solo: engineAllows });
    }
  });
});

describe('hand reading', () => {
  it('groups Clues in canonical town order and leaves empty towns out', () => {
    const hand = [...clues('bar_harbor', 1), ...clues('portland', 2), ...clues('eastport', 1)];
    expect(clueGroups(hand).map((g) => [g.town, g.cards.length])).toEqual([['portland', 2], ['eastport', 1], ['bar_harbor', 1]]);
  });

  it('warns one card below the limit and at it', () => {
    expect([5, 6, 7, 8].map((n) => limitTone(n, 7))).toEqual(['clear', 'near', 'full', 'full']);
    expect(limitTone(7, 8)).toBe('near');
  });

  it('counts roads symmetrically, one per step', () => {
    for (const a of LOCATION_IDS) for (const b of LOCATION_IDS) {
      const d = computeShortestDistance(a, b);
      expect(d).toBe(computeShortestDistance(b, a));
      if (a !== b) expect(Math.min(...BOARD_ADJACENCY[a].map((n) => computeShortestDistance(n, b)))).toBe(d - 1);
    }
  });
});
