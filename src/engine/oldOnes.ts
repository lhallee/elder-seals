/**
 * Great Old Ones rule queries, modifiers, and interactive-choice validators
 * for Elder Seals — The Four Thresholds of Maine.
 */

import { OLD_ONES, SUMMONING_RATE_TRACK } from './catalog';
import { ignoresIthaqua } from './investigators';
import type {
  GameState,
  InvestigatorId,
  InvestigatorState,
  OldOneId,
} from './types';

export interface TsathogguaDiscardItem {
  readonly investigatorId: InvestigatorId;
  readonly cardUid: string;
}

export function isOldOneActive(state: GameState, oldOneId: OldOneId): boolean {
  return state.oldOneTrack.some(
    (slot) => slot.oldOneId === oldOneId && slot.revealed && !slot.canceledBySigil,
  );
}

export function getRevealedOldOnesCount(state: GameState): number {
  let count = 0;
  for (const slot of state.oldOneTrack) {
    if (slot.revealed) {
      count += 1;
    }
  }
  return count;
}

export function getCurrentSummoningRate(state: GameState): number {
  const revealed = getRevealedOldOnesCount(state);
  const idx = Math.min(revealed, SUMMONING_RATE_TRACK.length - 1);
  return SUMMONING_RATE_TRACK[idx]!;
}

export function getNextUnrevealedOldOneSlotIndex(state: GameState): number | null {
  for (let i = 0; i < state.oldOneTrack.length; i += 1) {
    if (!state.oldOneTrack[i]!.revealed) {
      return i;
    }
  }
  return null;
}

export function getCancelablePermanentOldOnes(state: GameState): readonly OldOneId[] {
  return state.oldOneTrack
    .filter(
      (slot) =>
        slot.revealed &&
        !slot.canceledBySigil &&
        OLD_ONES[slot.oldOneId].kind === 'permanent',
    )
    .map((slot) => slot.oldOneId);
}

export function isIthaquaBlockingWalk(state: GameState, inv: InvestigatorState): boolean {
  if (!isOldOneActive(state, 'ithaqua')) {
    return false;
  }
  if (ignoresIthaqua(inv)) {
    return false;
  }
  const cultistsHere = state.locations[inv.locationId].cultists;
  return cultistsHere >= 2 && inv.defeatedCultistAtLocationThisTurn !== inv.locationId;
}

export function isNyarlathotepBlockingGates(state: GameState): boolean {
  return isOldOneActive(state, 'nyarlathotep');
}

export function isYigActive(state: GameState): boolean {
  return isOldOneActive(state, 'yig');
}

export function isYogSothothActive(state: GameState): boolean {
  return isOldOneActive(state, 'yog_sothoth');
}

/**
 * Atlach-Nacha rule: an investigator who is already Insane or has only 1 Sanity
 * token left cannot choose to lose Sanity and MUST place 1 Cultist.
 */
export function canChooseLoseSanityForAtlachNacha(inv: InvestigatorState): boolean {
  return !inv.isInsane && inv.sanity >= 2;
}

export function getTotalTeamSanity(state: GameState): number {
  return state.investigators.reduce((sum, inv) => sum + inv.sanity, 0);
}

export function getTotalTeamHandCards(state: GameState): number {
  return state.investigators.reduce((sum, inv) => sum + inv.hand.length, 0);
}

/**
 * Strictly validate an allocation map for Shudde M'ell's collective Sanity loss.
 * Returns null if valid, or a descriptive error string if invalid.
 */
export function validateShuddeMellAllocations(
  state: GameState,
  totalSanityToLose: number,
  allocations: Readonly<Record<string, number>>,
): string | null {
  const byId = new Map<string, InvestigatorState>();
  for (const inv of state.investigators) {
    byId.set(inv.id, inv);
  }

  let totalAllocated = 0;
  for (const [id, amount] of Object.entries(allocations)) {
    const inv = byId.get(id);
    if (!inv) {
      return `Unknown investigator "${id}" in Shudde M'ell sanity allocation.`;
    }
    if (!Number.isInteger(amount) || amount < 0) {
      return `Sanity loss for "${id}" must be a non-negative integer, got ${String(amount)}.`;
    }
    if (amount > inv.sanity) {
      return `Cannot allocate ${String(amount)} Sanity loss to "${id}" who only has ${String(inv.sanity)} Sanity.`;
    }
    totalAllocated += amount;
  }

  const required = Math.min(totalSanityToLose, getTotalTeamSanity(state));
  if (totalAllocated !== required) {
    return `Shudde M'ell requires exactly ${String(required)} total Sanity lost, got ${String(totalAllocated)}.`;
  }
  return null;
}

/**
 * Enumerate all distinct valid Sanity-loss allocations for Shudde M'ell.
 */
export function enumerateShuddeMellAllocations(
  state: GameState,
  totalSanityToLose: number,
): readonly Readonly<Record<string, number>>[] {
  const required = Math.min(totalSanityToLose, getTotalTeamSanity(state));
  const results: Record<string, number>[] = [];
  const current: Record<string, number> = {};

  function dfs(index: number, remaining: number): void {
    if (index === state.investigators.length) {
      if (remaining === 0) {
        results.push({ ...current });
      }
      return;
    }
    const inv = state.investigators[index]!;
    const maxForInv = Math.min(inv.sanity, remaining);
    let maxRest = 0;
    for (let j = index + 1; j < state.investigators.length; j += 1) {
      maxRest += state.investigators[j]!.sanity;
    }
    const minForInv = Math.max(0, remaining - maxRest);
    for (let take = minForInv; take <= maxForInv; take += 1) {
      if (take > 0) {
        current[inv.id] = take;
      } else {
        delete current[inv.id];
      }
      dfs(index + 1, remaining - take);
    }
    delete current[inv.id];
  }

  dfs(0, required);
  return results;
}

/**
 * Strictly validate a collective card discard selection for Tsathoggua.
 */
export function validateTsathogguaDiscards(
  state: GameState,
  totalCardsToDiscard: number,
  discards: readonly TsathogguaDiscardItem[],
): string | null {
  const required = Math.min(totalCardsToDiscard, getTotalTeamHandCards(state));
  if (discards.length !== required) {
    return `Tsathoggua requires discarding exactly ${String(required)} cards, got ${String(discards.length)}.`;
  }

  const seenUids = new Set<string>();
  const byId = new Map<InvestigatorId, InvestigatorState>();
  for (const inv of state.investigators) {
    byId.set(inv.id, inv);
  }

  for (const item of discards) {
    if (seenUids.has(item.cardUid)) {
      return `Duplicate card "${item.cardUid}" in Tsathoggua discard selection.`;
    }
    seenUids.add(item.cardUid);
    const inv = byId.get(item.investigatorId);
    if (!inv) {
      return `Unknown investigator "${item.investigatorId}" in Tsathoggua discard.`;
    }
    if (!inv.hand.some((card) => card.uid === item.cardUid)) {
      return `Card "${item.cardUid}" is not in ${inv.id}'s hand.`;
    }
  }
  return null;
}

interface CardEquivalenceBucket {
  readonly investigatorId: InvestigatorId;
  readonly key: string;
  readonly uids: readonly string[];
}

/**
 * Enumerate canonical deduplicated discard choices for Tsathoggua (collapsing
 * identical Clue cards of the same town in the same hand) to keep `getLegalActions`
 * compact and fast while `applyAction` still accepts any valid combination.
 */
export function enumerateTsathogguaDiscardOptions(
  state: GameState,
  totalCardsToDiscard: number,
  maxOptions = 128,
): readonly (readonly TsathogguaDiscardItem[])[] {
  const required = Math.min(totalCardsToDiscard, getTotalTeamHandCards(state));
  if (required === 0) {
    return [[]];
  }

  const buckets: CardEquivalenceBucket[] = [];
  for (const inv of state.investigators) {
    const grouped = new Map<string, string[]>();
    for (const card of inv.hand) {
      const key = card.kind === 'clue' ? `clue:${card.town}` : `relic:${card.relicId}:${card.uid}`;
      const list = grouped.get(key);
      if (list) {
        list.push(card.uid);
      } else {
        grouped.set(key, [card.uid]);
      }
    }
    for (const [key, uids] of grouped.entries()) {
      buckets.push({ investigatorId: inv.id, key, uids });
    }
  }

  // Suffix capacity for pruning
  const suffixCap = new Array<number>(buckets.length + 1).fill(0);
  for (let i = buckets.length - 1; i >= 0; i -= 1) {
    suffixCap[i] = suffixCap[i + 1]! + buckets[i]!.uids.length;
  }

  const results: TsathogguaDiscardItem[][] = [];
  const chosen: TsathogguaDiscardItem[] = [];

  function dfs(index: number, remaining: number): void {
    if (results.length >= maxOptions) {
      return;
    }
    if (remaining === 0) {
      results.push([...chosen]);
      return;
    }
    if (index >= buckets.length || suffixCap[index]! < remaining) {
      return;
    }
    const bucket = buckets[index]!;
    const maxTake = Math.min(bucket.uids.length, remaining);
    const minTake = Math.max(0, remaining - suffixCap[index + 1]!);
    for (let take = maxTake; take >= minTake; take -= 1) {
      for (let k = 0; k < take; k += 1) {
        chosen.push({
          investigatorId: bucket.investigatorId,
          cardUid: bucket.uids[k]!,
        });
      }
      dfs(index + 1, remaining - take);
      chosen.length -= take;
      if (results.length >= maxOptions) {
        return;
      }
    }
  }

  dfs(0, required);
  return results;
}
