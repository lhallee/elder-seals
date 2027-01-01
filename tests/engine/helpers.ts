/**
 * Deterministic, invariant-preserving test builders and helpers for
 * `tests/engine/` verification of Elder Seals — The Four Thresholds of Maine.
 */

import { expect } from 'vitest';
import {
  LOCATION_IDS,
  OLD_ONE_SLOT_PRINTED_RATES,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWNS,
} from '../../src/engine/catalog';
import { assertInvariants } from '../../src/engine/invariants';
import { createBoardSnapshot, createGame } from '../../src/engine/resolver';
import { rollSanityDie } from '../../src/engine/rng';
import type {
  ClueCard,
  Difficulty,
  GameState,
  HandCard,
  InvestigatorId,
  LocationId,
  OldOneId,
  OldOneTrackSlot,
  PlayerCard,
  RelicCard,
  RelicId,
  ResolutionEvent,
  SanityDieFace,
  SetupPlayerConfig,
  TownId,
} from '../../src/engine/types';

export const isClueOf =
  (town: TownId) =>
  (c: PlayerCard): boolean =>
    c.kind === 'clue' && c.town === town;

export const isRelicOf =
  (relicId: RelicId) =>
  (c: PlayerCard): boolean =>
    c.kind === 'relic' && c.relicId === relicId;

export const isDreadRising = (c: PlayerCard): boolean => c.kind === 'dread_rising';

/**
 * Find a deterministic 32-bit `rngState` whose next `faces.length` consecutive
 * calls to `rollSanityDie` yield `faces` in exact order.
 */
export function findRngStateForDieSequence(faces: readonly SanityDieFace[]): number {
  for (let candidate = 1; candidate < 500_000; candidate += 1) {
    let rng = candidate >>> 0;
    let matched = true;
    for (const expected of faces) {
      const res = rollSanityDie(rng);
      if (res.face !== expected) {
        matched = false;
        break;
      }
      rng = res.rngState;
    }
    if (matched) {
      return candidate >>> 0;
    }
  }
  throw new Error(`Could not find rngState for die sequence [${faces.join(', ')}]`);
}

export function makeCleanGame(
  players: readonly InvestigatorId[],
  difficulty: Difficulty = 'standard',
  seed = 1001,
): GameState {
  const playerConfigs: SetupPlayerConfig[] = players.map((id) => ({
    investigatorId: id,
    displayName: id,
  }));
  // Pick a seed where Union Station does NOT receive the setup Shoggoth
  for (let offset = 0; offset < 50; offset += 1) {
    const res = createGame({
      seed: seed + offset,
      difficulty,
      players: playerConfigs,
    });
    if (res.state.locations.union_station.shoggoths === 0) {
      assertInvariants(res.state);
      return res.state;
    }
  }
  throw new Error('Could not find setup seed without Union Station Shoggoth');
}

export function setBoardMonsters(
  state: GameState,
  cultistsByLoc: Partial<Record<LocationId, number>>,
  shoggothsByLoc: Partial<Record<LocationId, number>>,
  azathothRemoved = state.azathothRemovedCultists,
): GameState {
  const locations = {} as Record<
    LocationId,
    { id: LocationId; cultists: number; shoggoths: number }
  >;
  let totalCultists = 0;
  let totalShoggoths = 0;
  for (const id of LOCATION_IDS) {
    const cultists = cultistsByLoc[id] ?? 0;
    const shoggoths = shoggothsByLoc[id] ?? 0;
    locations[id] = { id, cultists, shoggoths };
    totalCultists += cultists;
    totalShoggoths += shoggoths;
  }
  return {
    ...state,
    locations,
    cultistSupply: TOTAL_CULTIST_SUPPLY - totalCultists - azathothRemoved,
    azathothRemovedCultists: azathothRemoved,
    shoggothSupply: TOTAL_SHOGGOTH_SUPPLY - totalShoggoths,
  };
}

export function withOldOneTrack(
  state: GameState,
  sixOldOnes: readonly [OldOneId, OldOneId, OldOneId, OldOneId, OldOneId, OldOneId],
  revealedCount: number,
  canceledIds: readonly OldOneId[] = [],
): GameState {
  const allNonCthulhu: OldOneId[] = [
    'azathoth',
    'atlach_nacha',
    'dagon',
    'hastur',
    'ithaqua',
    'nyarlathotep',
    'shub_niggurath',
    'shudde_mell',
    'tsathoggua',
    'yig',
    'yog_sothoth',
  ];
  const onTrack = new Set<OldOneId>(sixOldOnes);
  const unusedOldOnes = allNonCthulhu.filter((id) => !onTrack.has(id));
  const canceled = new Set<OldOneId>(canceledIds);

  const oldOneTrack: OldOneTrackSlot[] = [
    ...sixOldOnes.map((oldOneId, idx) => ({
      slotIndex: idx,
      oldOneId,
      revealed: idx < revealedCount,
      canceledBySigil: idx < revealedCount && canceled.has(oldOneId),
      summoningRatePrinted: OLD_ONE_SLOT_PRINTED_RATES[idx]!,
    })),
    {
      slotIndex: 6,
      oldOneId: 'cthulhu',
      revealed: revealedCount >= 7,
      canceledBySigil: false,
      summoningRatePrinted: 'X',
    },
  ];
  const azathothActive = oldOneTrack.some(
    (s) => s.oldOneId === 'azathoth' && s.revealed && !s.canceledBySigil,
  );
  const azathothRemoved = azathothActive ? 3 : 0;
  const delta = azathothRemoved - state.azathothRemovedCultists;
  return {
    ...state,
    oldOneTrack,
    unusedOldOnes,
    azathothRemovedCultists: azathothRemoved,
    cultistSupply: state.cultistSupply - delta,
  };
}

export function withGates(
  state: GameState,
  overrides: Partial<Record<TownId, { readonly sealed?: boolean; readonly warded?: boolean }>>,
): GameState {
  const gates = { ...state.gates };
  for (const [town, patch] of Object.entries(overrides) as [
    TownId,
    { readonly sealed?: boolean; readonly warded?: boolean },
  ][]) {
    gates[town] = {
      town,
      locationId: TOWNS[town].gateLocationId,
      sealed: patch.sealed ?? state.gates[town].sealed,
      warded: patch.warded ?? state.gates[town].warded,
    };
  }
  return { ...state, gates };
}

export function withInvestigatorPatch(
  state: GameState,
  id: InvestigatorId,
  patch: Partial<{
    readonly locationId: LocationId;
    readonly sanity: number;
    readonly isInsane: boolean;
    readonly usedSlayerDiscountThisTurn: boolean;
    readonly triggeredInsaneSlayerCheckThisTurn: boolean;
    readonly usedInsaneCorrespondentFreeTakeThisTurn: boolean;
    readonly playedRelicThisTurn: boolean;
    readonly defeatedCultistAtLocationThisTurn: LocationId | null;
  }>,
): GameState {
  return {
    ...state,
    investigators: state.investigators.map((inv) => {
      if (inv.id !== id) return inv;
      const sanity = patch.sanity ?? inv.sanity;
      const isInsane = patch.isInsane ?? sanity === 0;
      return { ...inv, ...patch, sanity, isInsane };
    }),
  };
}

/**
 * Re-assign Clue, Relic, and Dread Rising cards across hands, discard, top/bottom
 * of Player Deck, and Relic Reserve while preserving exact 100% card conservation.
 */
export function arrangeCards(
  state: GameState,
  spec: {
    readonly hands?: Partial<Record<InvestigatorId, readonly ((c: PlayerCard) => boolean)[]>>;
    readonly discard?: readonly ((c: PlayerCard) => boolean)[];
    readonly topOfDeck?: readonly ((c: PlayerCard) => boolean)[];
    readonly exactDeck?: readonly ((c: PlayerCard) => boolean)[];
    readonly reserveTop?: readonly RelicId[];
  },
): GameState {
  const pool: PlayerCard[] = [
    ...state.playerDeck,
    ...state.playerDiscard,
    ...state.relicReserve,
    ...state.investigators.flatMap((inv) => inv.hand),
  ];

  const takeMatching = (pred: (c: PlayerCard) => boolean, desc: string): PlayerCard => {
    const idx = pool.findIndex(pred);
    if (idx === -1) {
      throw new Error(`arrangeCards could not find card matching: ${desc}`);
    }
    const [card] = pool.splice(idx, 1);
    return card!;
  };

  const reserveTopCards: RelicCard[] = (spec.reserveTop ?? []).map(
    (rid) => takeMatching(isRelicOf(rid), `reserveTop:${rid}`) as RelicCard,
  );

  const topCards: PlayerCard[] = (spec.topOfDeck ?? []).map((p, i) =>
    takeMatching(p, `topOfDeck[${String(i)}]`),
  );

  const exactDeckCards: PlayerCard[] | null = spec.exactDeck
    ? spec.exactDeck.map((p, i) => takeMatching(p, `exactDeck[${String(i)}]`))
    : null;

  const nextInvestigators = state.investigators.map((inv) => {
    const preds = spec.hands?.[inv.id];
    if (!preds) {
      return { ...inv, hand: [] as HandCard[] };
    }
    const cards = preds.map(
      (p, i) =>
        takeMatching((c) => c.kind !== 'dread_rising' && p(c), `hand(${inv.id})[${String(i)}]`) as HandCard,
    );
    return { ...inv, hand: cards };
  });

  const nextDiscard: HandCard[] = (spec.discard ?? []).map(
    (p, i) =>
      takeMatching((c) => c.kind !== 'dread_rising' && p(c), `discard[${String(i)}]`) as HandCard,
  );

  if (exactDeckCards !== null) {
    // Move all remaining non-dread cards into discard or reserve cleanly so deck has exact length
    const remainingRelics: RelicCard[] = [];
    const remainingHandCards: HandCard[] = [];
    const remainingDreads: PlayerCard[] = [];
    for (const c of pool) {
      if (c.kind === 'relic') remainingRelics.push(c);
      else if (c.kind === 'clue') remainingHandCards.push(c);
      else remainingDreads.push(c);
    }
    return {
      ...state,
      investigators: nextInvestigators,
      playerDiscard: [...nextDiscard, ...remainingHandCards],
      relicReserve: [...reserveTopCards, ...remainingRelics],
      playerDeck: exactDeckCards,
      knownTopDeck: [],
      removedDreadRisingCount: state.removedDreadRisingCount + remainingDreads.length,
    };
  }

  const desiredReserveCount = Math.max(reserveTopCards.length, state.relicReserve.length);
  const nextReserve: RelicCard[] = [...reserveTopCards];
  for (let i = pool.length - 1; i >= 0 && nextReserve.length < desiredReserveCount; i -= 1) {
    if (pool[i]!.kind === 'relic') {
      nextReserve.push(pool.splice(i, 1)[0] as RelicCard);
    }
  }

  return {
    ...state,
    investigators: nextInvestigators,
    playerDiscard: nextDiscard,
    relicReserve: nextReserve,
    playerDeck: [...topCards, ...pool],
    knownTopDeck: [],
  };
}

/**
 * Stack specific Summoning cards at the top and/or bottom of `summoningDeck`
 * while preserving exact 24-card uniqueness across deck + discard.
 */
export function arrangeSummoningDeck(
  state: GameState,
  spec: {
    readonly top?: readonly LocationId[];
    readonly bottom?: readonly LocationId[];
    readonly discard?: readonly LocationId[];
    readonly deckCount?: number;
  },
): GameState {
  const top = spec.top ?? [];
  const bottom = spec.bottom ?? [];
  const explicitDiscard = spec.discard ?? [];
  const reserved = new Set<LocationId>([...top, ...bottom, ...explicitDiscard]);
  const rest = LOCATION_IDS.filter((id) => !reserved.has(id));

  if (spec.deckCount !== undefined) {
    const neededFromRest = spec.deckCount - top.length - bottom.length;
    if (neededFromRest < 0 || neededFromRest > rest.length) {
      throw new Error(`Invalid deckCount ${String(spec.deckCount)}`);
    }
    return {
      ...state,
      summoningDeck: [...top, ...rest.slice(0, neededFromRest), ...bottom],
      summoningDiscard: [...explicitDiscard, ...rest.slice(neededFromRest)],
    };
  }

  const deck = [...top, ...rest, ...bottom];
  return {
    ...state,
    summoningDeck: deck,
    summoningDiscard: [...explicitDiscard],
  };
}

/**
 * Assert strict Event Resolution Theater snapshot continuity for any step:
 * - seq increases by +1 starting at preState.eventSeq + 1
 * - events[0].before matches preState snapshot
 * - events[i].after matches events[i+1].before
 * - events[last].after matches postState snapshot
 */
export function assertEventChainContinuity(
  preState: GameState,
  postState: GameState,
  events: readonly ResolutionEvent[],
): void {
  if (events.length === 0) {
    expect(postState.eventSeq).toBe(preState.eventSeq);
    return;
  }
  expect(events[0]!.seq).toBe(preState.eventSeq + 1);
  expect(events[events.length - 1]!.seq).toBe(postState.eventSeq);
  expect(events[0]!.before).toEqual(createBoardSnapshot(preState));
  for (let i = 0; i < events.length - 1; i += 1) {
    expect(events[i + 1]!.seq).toBe(events[i]!.seq + 1);
    expect(events[i]!.after).toEqual(events[i + 1]!.before);
  }
  expect(events[events.length - 1]!.after).toEqual(createBoardSnapshot(postState));
}

export function getClueUidsByTown(
  state: GameState,
  invId: InvestigatorId,
  town: TownId,
): readonly string[] {
  const inv = state.investigators.find((i) => i.id === invId)!;
  return inv.hand
    .filter((c): c is ClueCard => c.kind === 'clue' && c.town === town)
    .map((c) => c.uid);
}
