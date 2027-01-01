/**
 * Focused regression tests for 2x2 rules-audit fixes #4, #5, #8, #10, and #11
 * in `src/catan/engine/`.
 */

import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  BEGINNER_HARBOR_TYPES,
  CATAN_BOARD_TOPOLOGY,
  chooseHeuristicAction,
  createCatanGame,
  createResourceCounts,
  EMPTY_RESOURCES,
  getLegalActions,
  MAX_DOMESTIC_TRADE_OFFERS_PER_TURN,
  normalizeCatanGameState,
  roll2d6,
  validateAction,
} from '../../../src/catan/engine';
import type { CatanGameState } from '../../../src/catan/engine';

function findRngForSum(sum: number): number {
  for (let s = 1; s < 50000; s += 1) {
    if (roll2d6(s).sum === sum) return s;
  }
  throw new Error(`No rngState for sum ${String(sum)}`);
}

function makeMainState(overrides?: Partial<CatanGameState>): CatanGameState {
  const base = createCatanGame({ seed: 77, playerCount: 3, boardLayout: 'beginner' }).state;
  return {
    ...base,
    phase: 'main',
    turnNumber: 5,
    promptQueue: [],
    ...overrides,
  };
}

describe('Audit Fixes #4, #5, #8, #10, #11 Regression Suite', () => {
  it('Fix #4: matches official 5e clockwise Beginner sea-frame harbor order P0..P8 independently', () => {
    const expected = [
      'generic',
      'wheat',
      'iron',
      'generic',
      'wool',
      'generic',
      'generic',
      'granite',
      'timber',
    ];
    expect(BEGINNER_HARBOR_TYPES).toEqual(expected);
    expect(CATAN_BOARD_TOPOLOGY.harbors.map((h) => h.beginnerType)).toEqual(expected);
  });

  it('Fix #5: counter_trade never peeks at proposer hidden hand and trade_confirm filters unaffordable counters', () => {
    const base = makeMainState();
    const players = base.players.map((p, idx) =>
      idx === 0
        ? { ...p, resources: createResourceCounts({ timber: 1 }), resourceCount: 1 }
        : idx === 1
          ? { ...p, resources: createResourceCounts({ wheat: 1 }), resourceCount: 1 }
          : p,
    );
    const bank = createResourceCounts({
      timber: 18,
      granite: 19,
      wool: 19,
      wheat: 18,
      iron: 19,
    });
    const state = { ...base, players, bank };
    assertInvariants(state);

    // Seat 0 proposes 1 timber for 1 wheat to seat 1
    const afterPropose = applyAction(state, {
      type: 'propose_trade',
      give: createResourceCounts({ timber: 1 }),
      want: createResourceCounts({ wheat: 1 }),
      targetPlayerIndex: 1,
    }).state;

    // Seat 1 submits a counter asking for 5 iron (unaffordable by Seat 0!)
    const counterAction = {
      type: 'counter_trade' as const,
      give: createResourceCounts({ iron: 5 }),
      want: createResourceCounts({ wheat: 1 }),
    };

    // Legal on authoritative state (zero private-hand oracle!)
    expect(validateAction(afterPropose, counterAction, 1)).toBeNull();

    // Also legal on a redacted guest view where Seat 0's hand is hidden (EMPTY_RESOURCES)
    const redactedForSeat1: CatanGameState = {
      ...afterPropose,
      devDeck: [],
      rngState: 0,
      players: afterPropose.players.map((p, idx) =>
        idx === 0 ? { ...p, resources: EMPTY_RESOURCES } : p,
      ),
    };
    expect(validateAction(redactedForSeat1, counterAction, 1)).toBeNull();

    // Applying counter enters trade_confirm; getLegalActions filters out unaffordable confirm_trade!
    const afterCounter = applyAction(afterPropose, counterAction, 1).state;
    expect(afterCounter.promptQueue[0]?.kind).toBe('trade_confirm');
    const legalConfirm = getLegalActions(afterCounter);
    expect(legalConfirm).toEqual([{ type: 'cancel_trade' }]);
    expect(validateAction(afterCounter, { type: 'confirm_trade', partnerIndex: 1 }, 0)).not.toBeNull();

    // Proposer cancels cleanly
    const afterCancel = applyAction(afterCounter, { type: 'cancel_trade' }, 0).state;
    expect(afterCancel.promptQueue).toHaveLength(0);
    assertInvariants(afterCancel);

    // Affordable accept on redacted proposer view STILL emits confirm_trade (Fix #5/#245)
    const afterAccept = applyAction(afterPropose, { type: 'accept_trade' }, 1).state;
    const redactedForProposer: CatanGameState = {
      ...afterAccept,
      devDeck: [],
      rngState: 0,
      players: afterAccept.players.map((p, idx) =>
        idx !== 0 ? { ...p, resources: EMPTY_RESOURCES } : p,
      ),
    };
    expect(getLegalActions(redactedForProposer)).toContainEqual({
      type: 'confirm_trade',
      partnerIndex: 1,
    });
    expect(validateAction(redactedForProposer, { type: 'confirm_trade', partnerIndex: 1 }, 0)).toBeNull();
  });

  it('Fix #8: buy_dev_card checks devDeckRemaining and normalizeCatanGameState preserves redacted counts', () => {
    const base = makeMainState();
    const players = base.players.map((p, idx) =>
      idx === 0
        ? {
            ...p,
            resources: createResourceCounts({ wool: 1, wheat: 1, iron: 1 }),
            resourceCount: 3,
          }
        : idx === 1
          ? {
              ...p,
              resources: EMPTY_RESOURCES,
              resourceCount: 4,
              unplayedDevCards: [],
              unplayedDevCount: 2,
            }
          : p,
    );

    const redacted: CatanGameState = {
      ...base,
      devDeck: [],
      devDeckRemaining: 17,
      players,
    };

    // Legal check & legal enumeration succeed on redacted state with devDeck: []
    expect(validateAction(redacted, { type: 'buy_dev_card' }, 0)).toBeNull();
    expect(getLegalActions(redacted).some((a) => a.type === 'buy_dev_card')).toBe(true);

    // normalizeCatanGameState preserves redacted devDeckRemaining, resourceCount, unplayedDevCount
    const normalized = normalizeCatanGameState(redacted);
    expect(normalized.devDeckRemaining).toBe(17);
    expect(normalized.players[1]!.resourceCount).toBe(4);
    expect(normalized.players[1]!.unplayedDevCount).toBe(2);

    // When devDeckRemaining === 0, buy_dev_card is rejected
    const emptyDeck = { ...redacted, devDeckRemaining: 0 };
    expect(validateAction(emptyDeck, { type: 'buy_dev_card' }, 0)).not.toBeNull();
    expect(getLegalActions(emptyDeck).some((a) => a.type === 'buy_dev_card')).toBe(false);
  });

  it('Fix #10: robber offers 0-card adjacent opponent when another adjacent opponent has cards, steals 0 cleanly without phantom history', () => {
    const base = makeMainState({
      robberHexIndex: 9,
      promptQueue: [
        { kind: 'move_robber', playerIndex: 0, returnPhase: 'main', reason: 'seven' },
      ],
    });
    const vertices = [...base.vertices];
    // Hex 4 vertices include V08 and V18 (non-adjacent)
    vertices[8] = { owner: 1, kind: 'outpost' }; // Seat 1 has 0 cards
    vertices[18] = { owner: 2, kind: 'outpost' }; // Seat 2 has 2 iron
    const players = base.players.map((p, idx) =>
      idx === 1
        ? { ...p, outpostsBuilt: 1, publicVictoryPoints: 1 }
        : idx === 2
          ? {
              ...p,
              outpostsBuilt: 1,
              publicVictoryPoints: 1,
              resources: createResourceCounts({ iron: 2 }),
              resourceCount: 2,
            }
          : p,
    );
    const bank = createResourceCounts({ timber: 19, granite: 19, wool: 19, wheat: 19, iron: 17 });
    const state = { ...base, vertices, players, bank };
    assertInvariants(state);

    // Moving robber to hex 4 prompts steal_resource with BOTH seats [1, 2]
    const moved = applyAction(state, { type: 'move_robber', hexIndex: 4 }).state;
    const top = moved.promptQueue[0];
    expect(top?.kind).toBe('steal_resource');
    if (top?.kind === 'steal_resource') {
      expect(top.victims).toEqual([1, 2]);
    }

    // Heuristic bot strongly prefers card-holding Seat 2 over 0-card Seat 1
    expect(chooseHeuristicAction(moved)).toEqual({ type: 'steal_resource', victimIndex: 2 });

    // Choosing 0-card Seat 1 succeeds cleanly: 0 transferred, rngState unchanged, no phantom history!
    const rngBefore = moved.rngState;
    const histBefore = moved.publicHistory.length;
    const stealRes = applyAction(moved, { type: 'steal_resource', victimIndex: 1 });
    expect(stealRes.state.rngState).toBe(rngBefore);
    expect(stealRes.state.players[0]!.resourceCount).toBe(0);
    expect(stealRes.state.players[1]!.resourceCount).toBe(0);
    expect(stealRes.state.publicHistory).toHaveLength(histBefore);
    const stoleEvt = stealRes.events.find((e) => e.type === 'robber_stole');
    expect(stoleEvt?.type === 'robber_stole' ? stoleEvt.stolenResource : 'missing').toBeNull();
    assertInvariants(stealRes.state);
  });

  it('Fix #11: unlimited human propose_trade in validateAction vs 4-offer RL cap in getLegalActions, and clamped perHex on sole-recipient shortage', () => {
    const base = makeMainState({ domesticTradeOffersThisTurn: MAX_DOMESTIC_TRADE_OFFERS_PER_TURN });
    const players = base.players.map((p, idx) =>
      idx === 0
        ? { ...p, resources: createResourceCounts({ timber: 1 }), resourceCount: 1 }
        : p,
    );
    const bank = createResourceCounts({ timber: 18, granite: 19, wool: 19, wheat: 19, iron: 19 });
    const tradeState = { ...base, players, bank };
    assertInvariants(tradeState);

    // Human validateAction accepts a 5th trade offer on the same turn
    expect(
      validateAction(
        tradeState,
        {
          type: 'propose_trade',
          give: createResourceCounts({ timber: 1 }),
          want: createResourceCounts({ wheat: 1 }),
          targetPlayerIndex: 1,
        },
        0,
      ),
    ).toBeNull();
    // Compact RL getLegalActions still stops emitting propose_trade at cap = 4
    expect(getLegalActions(tradeState).some((a) => a.type === 'propose_trade')).toBe(false);

    // Sole-recipient partial Bank shortage: Seat 0 has outpost (1) + city (2) on Hex 12 (timber 8),
    // Bank has only 2 timber left -> perHex payouts must sum to 2, matching totalsByPlayer!
    const prodBase = makeMainState({
      phase: 'pre_roll',
      rngState: findRngForSum(8),
    });
    const prodVertices = [...prodBase.vertices];
    prodVertices[28] = { owner: 0, kind: 'outpost' }; // Hex 12 timber 8 (+1)
    prodVertices[39] = { owner: 0, kind: 'port_city' }; // Hex 12 timber 8 (+2) -> total owed = 3
    const prodPlayers = prodBase.players.map((p, idx) =>
      idx === 0
        ? { ...p, outpostsBuilt: 1, citiesBuilt: 1, publicVictoryPoints: 3 }
        : idx === 2
          ? { ...p, resources: createResourceCounts({ timber: 17 }), resourceCount: 17 }
          : p,
    );
    const prodBank = createResourceCounts({ timber: 2, granite: 19, wool: 19, wheat: 19, iron: 19 });
    const prodState = { ...prodBase, vertices: prodVertices, players: prodPlayers, bank: prodBank };
    assertInvariants(prodState);

    const rolled = applyAction(prodState, { type: 'roll_dice' });
    assertInvariants(rolled.state);
    const prodEvt = rolled.events.find((e) => e.type === 'resources_produced');
    expect(prodEvt?.type).toBe('resources_produced');
    if (prodEvt?.type === 'resources_produced') {
      const perHexTimberSum = prodEvt.perHex
        .filter((h) => h.resource === 'timber')
        .reduce((acc, h) => acc + h.payouts.reduce((s, p) => s + p.amount, 0), 0);
      expect(perHexTimberSum).toBe(2);
      expect(prodEvt.totalsByPlayer[0]!.timber).toBe(2);
      expect(prodEvt.shortages[0]?.soleRecipientGrant).toBe(2);
    }
  });
});
