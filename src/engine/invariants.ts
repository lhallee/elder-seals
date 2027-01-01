/**
 * Formal state-invariant checker (`assertInvariants`) for Elder Seals.
 *
 * Verifies exact component conservation (26 Cultists, 3 Shoggoths, 24 Summoning
 * cards, 12 Old Ones with Cthulhu in slot 6, 12 Relics, 44/40/36 Clues, 4 Dread
 * Rising cards), sanity/insanity consistency, hand limits, phase invariants,
 * and guaranteed non-empty legal actions while ongoing (zero deadlocks).
 */

import {
  CLUES_PER_TOWN_FULL,
  DIFFICULTIES,
  LOCATION_IDS,
  LOCATIONS,
  MAX_CULTISTS_PER_LOCATION,
  MAX_SANITY,
  OLD_ONE_IDS,
  OLD_ONES_ON_TRACK,
  RELIC_IDS,
  TOTAL_CULTIST_SUPPLY,
  TOTAL_DREAD_RISING_CARDS,
  TOTAL_SHOGGOTH_SUPPLY,
  TOWN_IDS,
  TOWNS,
} from './catalog';
import { getLegalActions } from './actions';
import { areAllInvestigatorsInsane, getInvestigatorHandLimit } from './investigators';
import { isOldOneActive } from './oldOnes';
import type { GameState, LocationId, OldOneId, RelicId, TownId } from './types';

function assert(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`Elder Seals invariant violated: ${message}`);
  }
}

/**
 * Verify every conservation law, structural constraint, and deadlock-freedom
 * invariant on `state`. Throws loudly on any violation.
 */
export function assertInvariants(state: GameState): void {
  assert(state.version === 1, `Unsupported state version ${String(state.version)}`);
  assert(
    Number.isInteger(state.rngState) && state.rngState >= 0 && state.rngState <= 0xffffffff,
    `rngState must be a 32-bit unsigned integer, got ${String(state.rngState)}`,
  );
  assert(
    Number.isInteger(state.turnNumber) && state.turnNumber >= 1,
    `turnNumber must be >= 1, got ${String(state.turnNumber)}`,
  );
  assert(
    Number.isInteger(state.actionsRemaining) && state.actionsRemaining >= 0,
    `actionsRemaining must be >= 0, got ${String(state.actionsRemaining)}`,
  );
  const rawActionBookkeeping = state as Partial<GameState>;
  if (rawActionBookkeeping.actionsTakenThisTurn !== undefined) {
    assert(
      Number.isInteger(rawActionBookkeeping.actionsTakenThisTurn) &&
        rawActionBookkeeping.actionsTakenThisTurn >= 0,
      `actionsTakenThisTurn must be a non-negative integer, got ${String(rawActionBookkeeping.actionsTakenThisTurn)}`,
    );
  }
  if (rawActionBookkeeping.bonusActionsThisTurn !== undefined) {
    assert(
      Number.isInteger(rawActionBookkeeping.bonusActionsThisTurn) &&
        rawActionBookkeeping.bonusActionsThisTurn >= 0,
      `bonusActionsThisTurn must be a non-negative integer, got ${String(rawActionBookkeeping.bonusActionsThisTurn)}`,
    );
  }

  // 1. Cultist & Shoggoth conservation
  let cultistsOnBoard = 0;
  let shoggothsOnBoard = 0;
  for (const locId of LOCATION_IDS) {
    const loc = state.locations[locId];
    assert(loc !== undefined && loc.id === locId, `Missing or mismatched location "${locId}"`);
    assert(
      Number.isInteger(loc.cultists) &&
        loc.cultists >= 0 &&
        loc.cultists <= MAX_CULTISTS_PER_LOCATION,
      `Location "${locId}" has illegal cultist count ${String(loc.cultists)}`,
    );
    assert(
      Number.isInteger(loc.shoggoths) &&
        loc.shoggoths >= 0 &&
        loc.shoggoths <= TOTAL_SHOGGOTH_SUPPLY,
      `Location "${locId}" has illegal shoggoth count ${String(loc.shoggoths)}`,
    );
    cultistsOnBoard += loc.cultists;
    shoggothsOnBoard += loc.shoggoths;
  }

  assert(
    Number.isInteger(state.cultistSupply) && state.cultistSupply >= 0,
    `cultistSupply must be >= 0, got ${String(state.cultistSupply)}`,
  );
  assert(
    state.azathothRemovedCultists === 0 || state.azathothRemovedCultists === 3,
    `azathothRemovedCultists must be 0 or 3, got ${String(state.azathothRemovedCultists)}`,
  );
  assert(
    cultistsOnBoard + state.cultistSupply + state.azathothRemovedCultists ===
      TOTAL_CULTIST_SUPPLY,
    `Cultist conservation failed: board(${String(cultistsOnBoard)}) + supply(${String(state.cultistSupply)}) + azathoth(${String(state.azathothRemovedCultists)}) !== ${String(TOTAL_CULTIST_SUPPLY)}`,
  );

  if (state.outcome.status === 'ongoing') {
    const expectedAzathoth = isOldOneActive(state, 'azathoth') ? 3 : 0;
    assert(
      state.azathothRemovedCultists === expectedAzathoth,
      `azathothRemovedCultists (${String(state.azathothRemovedCultists)}) disagrees with Azathoth active status (${String(expectedAzathoth)})`,
    );
  }

  assert(
    Number.isInteger(state.shoggothSupply) && state.shoggothSupply >= 0,
    `shoggothSupply must be >= 0, got ${String(state.shoggothSupply)}`,
  );
  assert(
    shoggothsOnBoard + state.shoggothSupply === TOTAL_SHOGGOTH_SUPPLY,
    `Shoggoth conservation failed: board(${String(shoggothsOnBoard)}) + supply(${String(state.shoggothSupply)}) !== ${String(TOTAL_SHOGGOTH_SUPPLY)}`,
  );

  // 2. Gates & Wards
  let sealedCount = 0;
  for (const townId of TOWN_IDS) {
    const gate = state.gates[townId];
    assert(gate !== undefined && gate.town === townId, `Missing gate for town "${townId}"`);
    assert(
      gate.locationId === TOWNS[townId].gateLocationId,
      `Gate location mismatch for "${townId}"`,
    );
    if (gate.warded) {
      assert(gate.sealed, `Town "${townId}" cannot be Warded without being Sealed`);
    }
    if (gate.sealed) {
      sealedCount += 1;
    }
  }

  // 3. Old Ones track conservation (7 on track with Cthulhu at index 6 + 5 unused = 12)
  assert(
    state.oldOneTrack.length === OLD_ONES_ON_TRACK,
    `oldOneTrack must have ${String(OLD_ONES_ON_TRACK)} slots, got ${String(state.oldOneTrack.length)}`,
  );
  assert(
    state.oldOneTrack[6]?.oldOneId === 'cthulhu',
    `Slot 6 of oldOneTrack must always be Cthulhu, got ${String(state.oldOneTrack[6]?.oldOneId)}`,
  );
  assert(
    state.unusedOldOnes.length === OLD_ONE_IDS.length - OLD_ONES_ON_TRACK,
    `unusedOldOnes must have 5 entries, got ${String(state.unusedOldOnes.length)}`,
  );

  const seenOldOnes = new Set<OldOneId>();
  let seenUnrevealed = false;
  for (let i = 0; i < state.oldOneTrack.length; i += 1) {
    const slot = state.oldOneTrack[i]!;
    assert(slot.slotIndex === i, `Old One slotIndex mismatch at ${String(i)}`);
    assert(!seenOldOnes.has(slot.oldOneId), `Duplicate Old One "${slot.oldOneId}"`);
    seenOldOnes.add(slot.oldOneId);
    if (!slot.revealed) {
      seenUnrevealed = true;
      assert(!slot.canceledBySigil, `Unrevealed Old One "${slot.oldOneId}" cannot be canceled`);
    } else {
      assert(!seenUnrevealed, `Revealed Old One at slot ${String(i)} after unrevealed slot`);
    }
  }
  for (const unused of state.unusedOldOnes) {
    assert(!seenOldOnes.has(unused), `Duplicate Old One "${unused}" in unusedOldOnes`);
    seenOldOnes.add(unused);
  }
  assert(
    seenOldOnes.size === OLD_ONE_IDS.length,
    `Old One conservation failed: found ${String(seenOldOnes.size)} of ${String(OLD_ONE_IDS.length)}`,
  );

  // 4. Summoning Deck + Discard conservation (exact 24 unique locations)
  const seenSummon = new Set<LocationId>();
  for (const id of state.summoningDeck) {
    assert(LOCATIONS[id] !== undefined, `Unknown Summoning deck card "${id}"`);
    assert(!seenSummon.has(id), `Duplicate Summoning card "${id}" in summoningDeck`);
    seenSummon.add(id);
  }
  for (const id of state.summoningDiscard) {
    assert(LOCATIONS[id] !== undefined, `Unknown Summoning discard card "${id}"`);
    assert(!seenSummon.has(id), `Duplicate Summoning card "${id}" across deck/discard`);
    seenSummon.add(id);
  }
  assert(
    seenSummon.size === LOCATION_IDS.length,
    `Summoning deck conservation failed: found ${String(seenSummon.size)} of 24 cards`,
  );

  // 5. Investigators & Sanity invariants
  assert(
    state.investigators.length >= 2 && state.investigators.length <= 4,
    `Player count must be 2..4, got ${String(state.investigators.length)}`,
  );
  assert(
    state.activePlayerIndex >= 0 && state.activePlayerIndex < state.investigators.length,
    `activePlayerIndex ${String(state.activePlayerIndex)} out of bounds`,
  );
  const seenInvIds = new Set<string>();
  for (let i = 0; i < state.investigators.length; i += 1) {
    const inv = state.investigators[i]!;
    assert(!seenInvIds.has(inv.id), `Duplicate investigator "${inv.id}"`);
    seenInvIds.add(inv.id);
    assert(inv.playerIndex === i, `Investigator ${inv.id} has mismatched playerIndex`);
    assert(LOCATIONS[inv.locationId] !== undefined, `Invalid location "${inv.locationId}"`);
    assert(
      inv.maxSanity === MAX_SANITY &&
        Number.isInteger(inv.sanity) &&
        inv.sanity >= 0 &&
        inv.sanity <= inv.maxSanity,
      `Investigator ${inv.id} has illegal sanity ${String(inv.sanity)}`,
    );
    assert(
      inv.isInsane === (inv.sanity === 0),
      `Investigator ${inv.id} isInsane (${String(inv.isInsane)}) disagrees with sanity (${String(inv.sanity)})`,
    );
  }

  // 6. Player Deck, Discard, Hands, Relic Reserve, Removed Relics, Dread Rising conservation
  const diffConfig = DIFFICULTIES[state.difficulty];
  const expectedCluesPerTown = CLUES_PER_TOWN_FULL - diffConfig.cluesRemovedPerTown;
  const clueCountByTown: Record<TownId, number> = {
    portland: 0,
    bangor: 0,
    eastport: 0,
    bar_harbor: 0,
  };
  const seenRelics = new Set<RelicId>();
  const seenCardUids = new Set<string>();
  let dreadRisingInDeck = 0;

  const trackUniqueUid = (uid: string, zone: string): void => {
    assert(!seenCardUids.has(uid), `Duplicate card UID "${uid}" found in ${zone}`);
    seenCardUids.add(uid);
  };

  for (const card of state.playerDeck) {
    trackUniqueUid(card.uid, 'playerDeck');
    if (card.kind === 'clue') {
      clueCountByTown[card.town] += 1;
    } else if (card.kind === 'relic') {
      assert(!seenRelics.has(card.relicId), `Duplicate Relic "${card.relicId}"`);
      seenRelics.add(card.relicId);
    } else {
      dreadRisingInDeck += 1;
    }
  }

  for (const card of state.playerDiscard) {
    trackUniqueUid(card.uid, 'playerDiscard');
    if (card.kind === 'clue') {
      clueCountByTown[card.town] += 1;
    } else {
      assert(!seenRelics.has(card.relicId), `Duplicate Relic "${card.relicId}"`);
      seenRelics.add(card.relicId);
    }
  }

  for (const inv of state.investigators) {
    for (const card of inv.hand) {
      trackUniqueUid(card.uid, `hand(${inv.id})`);
      if (card.kind === 'clue') {
        clueCountByTown[card.town] += 1;
      } else {
        assert(!seenRelics.has(card.relicId), `Duplicate Relic "${card.relicId}"`);
        seenRelics.add(card.relicId);
      }
    }
  }

  for (const relic of state.relicReserve) {
    trackUniqueUid(relic.uid, 'relicReserve');
    assert(!seenRelics.has(relic.relicId), `Duplicate Relic "${relic.relicId}"`);
    seenRelics.add(relic.relicId);
  }

  for (const removedId of state.removedRelics) {
    assert(!seenRelics.has(removedId), `Duplicate Relic "${removedId}" in removedRelics`);
    seenRelics.add(removedId);
  }

  for (const townId of TOWN_IDS) {
    assert(
      clueCountByTown[townId] === expectedCluesPerTown,
      `Clue conservation failed for ${townId}: expected ${String(expectedCluesPerTown)}, got ${String(clueCountByTown[townId])}`,
    );
  }
  assert(
    seenRelics.size === RELIC_IDS.length,
    `Relic conservation failed: found ${String(seenRelics.size)} of ${String(RELIC_IDS.length)} Relics`,
  );
  assert(
    dreadRisingInDeck + state.removedDreadRisingCount === TOTAL_DREAD_RISING_CARDS,
    `Dread Rising conservation failed: deck(${String(dreadRisingInDeck)}) + removed(${String(state.removedDreadRisingCount)}) !== ${String(TOTAL_DREAD_RISING_CARDS)}`,
  );

  // 6b. Public table-history memory invariants (legacy-safe defaults when omitted)
  const rawMemory = state as Partial<GameState>;
  const knownTopDeck = rawMemory.knownTopDeck === undefined ? [] : rawMemory.knownTopDeck;
  assert(
    Array.isArray(knownTopDeck),
    'knownTopDeck must be an array when present',
  );
  assert(
    knownTopDeck.length <= 4,
    `knownTopDeck length (${String(knownTopDeck.length)}) cannot exceed 4`,
  );
  assert(
    knownTopDeck.length <= state.playerDeck.length,
    `knownTopDeck length (${String(knownTopDeck.length)}) exceeds playerDeck length (${String(state.playerDeck.length)})`,
  );
  for (let i = 0; i < knownTopDeck.length; i += 1) {
    const known = knownTopDeck[i]!;
    const actual = state.playerDeck[i]!;
    const exactMatch =
      known.uid === actual.uid &&
      known.kind === actual.kind &&
      (known.kind !== 'clue' || (actual.kind === 'clue' && known.town === actual.town)) &&
      (known.kind !== 'relic' || (actual.kind === 'relic' && known.relicId === actual.relicId));
    assert(
      exactMatch,
      `knownTopDeck[${String(i)}] ("${known.uid}") does not match playerDeck[${String(i)}] ("${actual.uid}")`,
    );
  }

  const totalPlayerDeckDraws =
    rawMemory.totalPlayerDeckDraws === undefined ? 0 : rawMemory.totalPlayerDeckDraws;
  assert(
    Number.isInteger(totalPlayerDeckDraws) && totalPlayerDeckDraws >= 0,
    `totalPlayerDeckDraws must be a non-negative integer, got ${String(totalPlayerDeckDraws)}`,
  );

  const dreadRisingDrawIndices =
    rawMemory.dreadRisingDrawIndices === undefined ? [] : rawMemory.dreadRisingDrawIndices;
  assert(
    Array.isArray(dreadRisingDrawIndices),
    'dreadRisingDrawIndices must be an array when present',
  );
  assert(
    dreadRisingDrawIndices.length <= TOTAL_DREAD_RISING_CARDS &&
      dreadRisingDrawIndices.length <= state.removedDreadRisingCount,
    `dreadRisingDrawIndices length (${String(dreadRisingDrawIndices.length)}) exceeds removedDreadRisingCount (${String(state.removedDreadRisingCount)})`,
  );
  let prevDreadIdx = 0;
  for (let i = 0; i < dreadRisingDrawIndices.length; i += 1) {
    const idx = dreadRisingDrawIndices[i]!;
    assert(
      Number.isInteger(idx) && idx >= 1 && idx <= totalPlayerDeckDraws,
      `dreadRisingDrawIndices[${String(i)}] (${String(idx)}) must be an integer in 1..${String(totalPlayerDeckDraws)}`,
    );
    assert(
      idx > prevDreadIdx,
      `dreadRisingDrawIndices must be strictly increasing, saw ${String(idx)} after ${String(prevDreadIdx)}`,
    );
    prevDreadIdx = idx;
  }

  // 7. Outcome, Phase, Hand Limit & Zero-Deadlock Consistency
  if (state.outcome.status === 'won') {
    assert(state.turnPhase === 'game_over', 'Won game must have turnPhase === "game_over"');
    assert(sealedCount === 4, `Won game must have all 4 Gates sealed, got ${String(sealedCount)}`);
  } else if (state.outcome.status === 'lost') {
    assert(state.turnPhase === 'game_over', 'Lost game must have turnPhase === "game_over"');
  } else {
    assert(state.turnPhase !== 'game_over', 'Ongoing game cannot have turnPhase === "game_over"');
    assert(sealedCount < 4, 'Ongoing game cannot have all 4 Gates already sealed');
    assert(!state.oldOneTrack[6]!.revealed, 'Ongoing game cannot have Cthulhu revealed');
    assert(!areAllInvestigatorsInsane(state), 'Ongoing game cannot have all investigators Insane');

    if (state.pendingPromptQueue.length === 0) {
      assert(
        state.continuationStack.length === 0,
        'Settled ongoing state (no pending prompt) must have an empty continuationStack',
      );
      for (const inv of state.investigators) {
        const limit = getInvestigatorHandLimit(inv);
        assert(
          inv.hand.length <= limit,
          `Investigator ${inv.id} holds ${String(inv.hand.length)} cards exceeding hand limit ${String(limit)} without a pending hand_limit_discard prompt`,
        );
      }
    }

    const legal = getLegalActions(state);
    assert(
      legal.length > 0,
      `Deadlock detected: ongoing game in phase "${state.turnPhase}" with prompt "${String(state.pendingPromptQueue[0]?.kind)}" has 0 legal actions`,
    );
  }
}
