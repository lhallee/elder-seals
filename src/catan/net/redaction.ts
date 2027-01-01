/**
 * Per-Viewer Hidden-Information Redaction Boundary for Isles of Casco.
 *
 * Guarantees STRICT zero hidden-hand / hidden-VP / devDeck / seed / rngState
 * leakage to opponents and spectators across all WebRTC messages and guest
 * snapshots:
 * - Host retains full authoritative `CatanGameState`.
 * - Every seated player receives ONLY their own `resources` and `unplayedDevCards`
 *   (plus any seat they explicitly proxy, or all seats if authenticated GM enabled
 *   `gmControlAll`). Opponents have `resources` zeroed, `unplayedDevCards` stripped,
 *   and `isHandHidden: true` while retaining public `resourceCount`,
 *   `unplayedDevCount`, and `unplayedDevBoughtTurns` (publicly observable buy turns).
 * - Every spectator receives counts-only for ALL seats (`viewerSeats: []`).
 * - `devDeck` is always `[]` (only `devDeckRemaining` is public), `rngState` is
 *   always `0`, and `seed` is redacted to `0` while `outcome.status !== 'won'`
 *   (preventing guests from replaying `createCatanGame({ seed })` to predict the
 *   25-card Dev deck or future dice rolls).
 * - On `outcome.status === 'won'`, ALL seats' `maritime_charter` VP cards are
 *   revealed publicly for the final scoreboard (per official 5e Almanac p. 14).
 * - Private event fields (`robber_stole.stolenResource`, `dev_card_bought.cardType`,
 *   and `game_started.seed` while ongoing) are redacted per viewer.
 */

import {
  addSingleResource,
  BANK_SUPPLY_PER_RESOURCE,
  DEV_CARD_DECK_COUNTS,
  EMPTY_RESOURCES,
  totalResources,
} from '../engine/catalog';
import { computeTotalVictoryPoints, countPlayerVpDevCards } from '../engine/invariants';
import { DEV_CARD_TYPES, RESOURCE_IDS } from '../engine/persistentIds';
import { normalizeSeed, shuffle } from '../engine/rng';
import type {
  CatanDevCard,
  CatanEvent,
  CatanGameState,
  CatanPlayerState,
  DevCardType,
  PlayerIndex,
  ResourceCounts,
  ResourceId,
} from '../engine/types';

export interface CatanViewerPlayerState extends CatanPlayerState {
  /** True when this player's exact resource hand and unplayed Dev cards are hidden from the viewer. */
  readonly isHandHidden: boolean;
  /** Exact hidden Maritime Charter VP count when visible to viewer (or after game end), else `null`. */
  readonly hiddenVpCount: number | null;
  /** Exact total VP (public + hidden VP cards) when visible to viewer (or after game end), else `null`. */
  readonly totalVictoryPoints: number | null;
  /** Publicly known turn numbers when each currently unplayed Dev card was bought (sorted ascending). */
  readonly unplayedDevBoughtTurns: readonly number[];
}

export interface CatanViewerState extends CatanGameState {
  readonly players: readonly CatanViewerPlayerState[];
  readonly isRedacted: boolean;
  readonly viewerSeats: readonly PlayerIndex[];
}

/**
 * Generates an unpredictable 32-bit seed using CSPRNG (`crypto.getRandomValues`)
 * for fallback host recovery so post-failover shuffles/rolls are never derivable
 * from public state.
 */
export function generateCsprngSeed(): number {
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const arr = new Uint32Array(1);
    globalThis.crypto.getRandomValues(arr);
    return normalizeSeed(arr[0]!);
  }
  const fallback = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
  return normalizeSeed(fallback);
}

function dedupeViewerSeats(
  viewerSeats: readonly PlayerIndex[],
  playerCount: number,
): readonly PlayerIndex[] {
  const seen = new Set<PlayerIndex>();
  const out: PlayerIndex[] = [];
  for (const seat of viewerSeats) {
    if (seat >= 0 && seat < playerCount && !seen.has(seat)) {
      seen.add(seat);
      out.push(seat);
    }
  }
  return out;
}

/**
 * Produces a strictly redacted `CatanViewerState` tailored to `viewerSeats`.
 * Pass `viewerSeats = []` for spectators (counts-only for every seat).
 */
export function redactGameStateForViewer(
  state: CatanGameState,
  viewerSeats: readonly PlayerIndex[],
): CatanViewerState {
  const allowed = dedupeViewerSeats(viewerSeats, state.playerCount);
  const allowedSet = new Set<PlayerIndex>(allowed);
  const isWon = state.outcome.status === 'won';

  const redactedPlayers: CatanViewerPlayerState[] = state.players.map((player) => {
    const boughtTurns = player.unplayedDevCards
      .map((c) => c.boughtTurn)
      .sort((a, b) => a - b);
    const canSeePrivate = allowedSet.has(player.seatIndex);
    if (canSeePrivate) {
      const hiddenVp = countPlayerVpDevCards(state, player.seatIndex);
      return {
        ...player,
        resources: { ...player.resources },
        unplayedDevCards: player.unplayedDevCards.map((c) => ({ ...c })),
        isHandHidden: false,
        hiddenVpCount: hiddenVp,
        totalVictoryPoints: computeTotalVictoryPoints(state, player.seatIndex),
        unplayedDevBoughtTurns: boughtTurns,
      };
    }

    // Official 5e Almanac p. 14: ALL players reveal their Maritime Charter VP cards
    // once someone wins the game; non-VP Dev cards and resources stay hidden.
    const revealedVpCards: readonly CatanDevCard[] = isWon
      ? player.unplayedDevCards
          .filter((c) => c.type === 'maritime_charter')
          .map((c) => ({ ...c }))
      : [];
    const revealedVpCount = isWon ? revealedVpCards.length : null;

    return {
      ...player,
      resources: { ...EMPTY_RESOURCES },
      unplayedDevCards: revealedVpCards,
      isHandHidden: true,
      hiddenVpCount: revealedVpCount,
      totalVictoryPoints:
        revealedVpCount !== null ? player.publicVictoryPoints + revealedVpCount : null,
      unplayedDevBoughtTurns: boughtTurns,
    };
  });

  return {
    ...state,
    seed: isWon ? state.seed : 0,
    rngState: 0,
    devDeck: [],
    devDeckRemaining: state.devDeckRemaining,
    players: redactedPlayers,
    isRedacted: true,
    viewerSeats: allowed,
  };
}

/**
 * Wraps an already-unredacted authoritative state as a full `CatanViewerState`
 * (used exclusively by host-local omniscient views / GM-control-all).
 */
export function wrapFullStateAsViewer(state: CatanGameState): CatanViewerState {
  const allSeats = state.players.map((p) => p.seatIndex);
  return {
    ...state,
    players: state.players.map((player) => ({
      ...player,
      isHandHidden: false,
      hiddenVpCount: countPlayerVpDevCards(state, player.seatIndex),
      totalVictoryPoints: computeTotalVictoryPoints(state, player.seatIndex),
      unplayedDevBoughtTurns: player.unplayedDevCards
        .map((c) => c.boughtTurn)
        .sort((a, b) => a - b),
    })),
    isRedacted: false,
    viewerSeats: allSeats,
  };
}

export interface RedactEventOptions {
  /** Reveal `game_started.seed` only once the match is finished (`outcome.status === 'won'`). */
  readonly revealSeed?: boolean;
}

/**
 * Redacts private event fields per Section 8 of `CATAN_RULES_SPEC.md`:
 * - `game_started.seed`: redacted to `0` while ongoing (`revealSeed !== true`).
 * - `robber_stole.stolenResource`: visible ONLY to `thiefIndex` or `victimIndex`.
 * - `dev_card_bought.cardType`: visible ONLY to `playerIndex`.
 * - All other events (including 7-discards returned to Bank) are strictly public.
 */
export function redactEventForViewer(
  event: CatanEvent,
  viewerSeats: readonly PlayerIndex[],
  options?: RedactEventOptions,
): CatanEvent {
  if (event.type === 'game_started') {
    return options?.revealSeed === true ? event : { ...event, seed: 0 };
  }
  if (event.type === 'robber_stole') {
    const allowed =
      viewerSeats.includes(event.thiefIndex) || viewerSeats.includes(event.victimIndex);
    return allowed ? event : { ...event, stolenResource: null };
  }
  if (event.type === 'dev_card_bought') {
    const allowed = viewerSeats.includes(event.playerIndex);
    return allowed ? event : { ...event, cardType: null };
  }
  return event;
}

export function redactEventsForViewer(
  events: readonly CatanEvent[],
  viewerSeats: readonly PlayerIndex[],
  options?: RedactEventOptions,
): readonly CatanEvent[] {
  return events.map((ev) => redactEventForViewer(ev, viewerSeats, options));
}

/**
 * Strips `CatanViewerState` wrapper flags back into a plain `CatanGameState`
 * object (only valid for unredacted host states).
 */
export function stripViewerMetadata(state: CatanGameState | CatanViewerState): CatanGameState {
  const raw = state as CatanViewerState;
  const players: CatanPlayerState[] = raw.players.map((p) => {
    const {
      isHandHidden: _hidden,
      hiddenVpCount: _hvp,
      totalVictoryPoints: _tvp,
      unplayedDevBoughtTurns: _bt,
      ...base
    } = p as CatanViewerPlayerState;
    return base;
  });
  const { isRedacted: _redacted, viewerSeats: _seats, ...baseState } = raw;
  return {
    ...baseState,
    players,
  };
}

/**
 * Fallback reconstruction of a valid full `CatanGameState` from a redacted
 * guest mirror when the original Host vanished without sharing the recovery
 * key or full JSON save.
 *
 * Uses CSPRNG entropy (`generateCsprngSeed()`) when `reseed` is omitted and
 * preserves publicly observed `unplayedDevBoughtTurns` (defaulting to
 * `redacted.turnNumber` if absent, NEVER backdating to `turnNumber - 1`) so
 * newly bought Development Cards cannot be illegally played on the same turn.
 */
export function reconstructFullStateFromRedacted(
  redacted: CatanViewerState,
  reseed?: number,
): CatanGameState {
  if (!redacted.isRedacted && redacted.devDeck.length === redacted.devDeckRemaining) {
    return stripViewerMetadata(redacted);
  }

  let rngState = normalizeSeed(reseed ?? generateCsprngSeed());

  // 1. Reconstruct hidden resource pool conserving exact 19 cards per resource.
  const remainingPool: ResourceId[] = [];
  for (const r of RESOURCE_IDS) {
    let accounted = redacted.bank[r];
    for (const p of redacted.players) {
      if (!p.isHandHidden) {
        accounted += p.resources[r];
      }
    }
    const missing = Math.max(0, BANK_SUPPLY_PER_RESOURCE - accounted);
    for (let i = 0; i < missing; i += 1) {
      remainingPool.push(r);
    }
  }
  const shuffledRes = shuffle(remainingPool, rngState);
  rngState = shuffledRes.rngState;

  let resCursor = 0;
  const reconstructedResourcesBySeat: ResourceCounts[] = redacted.players.map((p) => {
    if (!p.isHandHidden) {
      return { ...p.resources };
    }
    let hand: ResourceCounts = { ...EMPTY_RESOURCES };
    for (let i = 0; i < p.resourceCount && resCursor < shuffledRes.items.length; i += 1) {
      hand = addSingleResource(hand, shuffledRes.items[resCursor]!, 1);
      resCursor += 1;
    }
    return hand;
  });

  // 2. Reconstruct hidden Dev cards + remaining devDeck conserving exact 25 cards.
  const remainingDevCounts: Record<DevCardType, number> = { ...DEV_CARD_DECK_COUNTS };
  for (const p of redacted.players) {
    for (const played of p.playedDevCards) {
      remainingDevCounts[played] = Math.max(0, remainingDevCounts[played] - 1);
    }
    if (!p.isHandHidden || p.unplayedDevCards.length > 0) {
      for (const card of p.unplayedDevCards) {
        remainingDevCounts[card.type] = Math.max(0, remainingDevCounts[card.type] - 1);
      }
    }
  }

  const hiddenDevPool: DevCardType[] = [];
  for (const dt of DEV_CARD_TYPES) {
    for (let i = 0; i < remainingDevCounts[dt]; i += 1) {
      hiddenDevPool.push(dt);
    }
  }
  const shuffledDevs = shuffle(hiddenDevPool, rngState);
  rngState = shuffledDevs.rngState;

  let devCursor = 0;
  let serial = redacted.nextDevCardSerial;
  const reconstructedPlayers: CatanPlayerState[] = redacted.players.map((p, idx) => {
    const {
      isHandHidden: _hidden,
      hiddenVpCount: _hvp,
      totalVictoryPoints: _tvp,
      unplayedDevBoughtTurns,
      ...base
    } = p;
    const resources = reconstructedResourcesBySeat[idx]!;
    if (!p.isHandHidden) {
      return {
        ...base,
        resources,
        resourceCount: totalResources(resources),
      };
    }

    // Compute remaining bought turns after excluding any already-revealed VP cards
    const remainingTurns: number[] = Array.isArray(unplayedDevBoughtTurns)
      ? [...unplayedDevBoughtTurns]
      : [];
    for (const revealed of p.unplayedDevCards) {
      const matchIdx = remainingTurns.indexOf(revealed.boughtTurn);
      if (matchIdx >= 0) {
        remainingTurns.splice(matchIdx, 1);
      }
    }

    const cards: CatanDevCard[] = [...p.unplayedDevCards];
    const needed = Math.max(0, p.unplayedDevCount - cards.length);
    for (let i = 0; i < needed && devCursor < shuffledDevs.items.length; i += 1) {
      const cardType = shuffledDevs.items[devCursor]!;
      devCursor += 1;
      serial += 1;
      const boughtTurn = remainingTurns[i] ?? redacted.turnNumber;
      cards.push({
        id: `dev_rec_${String(serial)}`,
        type: cardType,
        boughtTurn,
      });
    }
    return {
      ...base,
      resources,
      resourceCount: totalResources(resources),
      unplayedDevCards: cards,
      unplayedDevCount: cards.length,
    };
  });

  const reconstructedDevDeck = shuffledDevs.items.slice(
    devCursor,
    devCursor + redacted.devDeckRemaining,
  );

  const { isRedacted: _r, viewerSeats: _v, ...baseState } = redacted;
  return {
    ...baseState,
    seed: baseState.seed || rngState,
    rngState,
    devDeck: reconstructedDevDeck,
    devDeckRemaining: reconstructedDevDeck.length,
    nextDevCardSerial: serial,
    players: reconstructedPlayers,
  };
}
