/**
 * Pure, immutable, deterministic state transition resolver for Isles of Casco.
 *
 * Every transition returns `{ state, events }` without mutating input state,
 * preserving bit-exact Mulberry32 PRNG determinism, rich visual event beats,
 * zero-leakage `publicHistory`, and 100% Base 3-4 Player 5th Edition compliance.
 */

import { validateAction } from './actions';
import {
  CATAN_BOARD_TOPOLOGY,
  evaluateLongestRoadAward,
  generateBoardLayout,
} from './board';
import {
  addResources,
  addSingleResource,
  BUILD_COSTS,
  createResourceCounts,
  DEFAULT_PLAYER_COLORS,
  EMPTY_RESOURCES,
  FULL_BANK_RESOURCES,
  FULL_DEV_CARD_POOL,
  LARGEST_ARMY_MIN_KNIGHTS,
  MAX_PUBLIC_HISTORY_ENTRIES,
  MAX_ROADS_PER_PLAYER,
  SEVEN_DISCARD_THRESHOLD,
  subtractResources,
  totalResources,
  VICTORY_POINTS_TO_WIN,
} from './catalog';
import {
  computePublicVictoryPoints,
  computeTotalVictoryPoints,
  countPlayerVpDevCards,
  getEligibleRobberVictims,
  getLegalRoadEdges,
  getMaritimeTradeRate,
  getPlayerHarbors,
} from './invariants';
import {
  EDGE_COUNT,
  PLAYER_PERSISTENT_IDS,
  RESOURCE_IDS,
  VERTEX_COUNT,
} from './persistentIds';
import { nextInt, normalizeSeed, roll2d6, shuffle } from './rng';
import type {
  BankShortageRecord,
  CatanAction,
  CatanEvent,
  CatanGameState,
  CatanPendingPrompt,
  CatanPlayerState,
  CatanPublicHistoryEntry,
  CatanSetupConfig,
  CatanTradeOffer,
  CatanTradeResponse,
  CatanTransitionResult,
  DevCardType,
  HexProductionPayout,
  HexProductionRecord,
  PlayableDevCardType,
  PlayerIndex,
  ResourceCounts,
  ResourceId,
  VertexBuilding,
} from './types';

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
type CatanEventDraft = DistributiveOmit<CatanEvent, 'seq' | 'turnNumber'>;
type CatanPublicHistoryDraft = DistributiveOmit<CatanPublicHistoryEntry, 'seq' | 'turnNumber'>;

// ---------------------------------------------------------------------------
// Internal Pure State Helpers
// ---------------------------------------------------------------------------

function appendPublicHistory(
  history: readonly CatanPublicHistoryEntry[],
  entries: readonly CatanPublicHistoryEntry[],
): readonly CatanPublicHistoryEntry[] {
  if (entries.length === 0) {
    return history;
  }
  const combined = [...history, ...entries];
  if (combined.length <= MAX_PUBLIC_HISTORY_ENTRIES) {
    return combined;
  }
  return combined.slice(combined.length - MAX_PUBLIC_HISTORY_ENTRIES);
}

function updatePlayerAt(
  players: readonly CatanPlayerState[],
  index: PlayerIndex,
  updater: (p: CatanPlayerState) => CatanPlayerState,
): readonly CatanPlayerState[] {
  return players.map((p, i) => (i === index ? updater(p) : p));
}

function syncPlayerResources(player: CatanPlayerState, resources: ResourceCounts): CatanPlayerState {
  return {
    ...player,
    resources,
    resourceCount: totalResources(resources),
  };
}

function syncPlayerPublicVp(player: CatanPlayerState): CatanPlayerState {
  return {
    ...player,
    publicVictoryPoints: computePublicVictoryPoints(
      player.outpostsBuilt,
      player.citiesBuilt,
      player.hasLongestRoad,
      player.hasLargestArmy,
    ),
  };
}

/**
 * Canonical steal RNG walk in `RES0..RES4` order (100% bit-exact TS <-> Numba).
 */
function sampleStealResource(
  victimHand: ResourceCounts,
  rngState: number,
): { readonly resource: ResourceId; readonly rngState: number } {
  const total = totalResources(victimHand);
  if (total <= 0) {
    throw new Error('Internal steal error: attempted to steal from empty hand.');
  }
  const draw = nextInt(rngState, total);
  let cursor = draw.value;
  for (const res of RESOURCE_IDS) {
    const count = victimHand[res];
    if (cursor < count) {
      return { resource: res, rngState: draw.rngState };
    }
    cursor -= count;
  }
  throw new Error('Internal steal error: canonical prefix-sum walk exhausted.');
}

function applyLongestRoadUpdate(
  state: CatanGameState,
  pushEvent: (evt: CatanEventDraft) => void,
): CatanGameState {
  const prevOwner = state.longestRoadOwner;
  const evalResult = evaluateLongestRoadAward(
    state.vertices,
    state.edges,
    state.playerCount,
    prevOwner,
  );
  const nextPlayers = state.players.map((pl, idx) => {
    const hasLongestRoad = evalResult.owner === idx;
    return syncPlayerPublicVp({
      ...pl,
      longestRoadLength: evalResult.lengthsByPlayer[idx]!,
      hasLongestRoad,
    });
  });

  if (evalResult.owner !== prevOwner) {
    pushEvent({
      type: 'longest_road_changed',
      previousOwner: prevOwner,
      newOwner: evalResult.owner,
      newLength: evalResult.length,
    });
  }

  return {
    ...state,
    players: nextPlayers,
    longestRoadOwner: evalResult.owner,
    longestRoadLength: evalResult.length,
  };
}

function applyLargestArmyUpdate(
  state: CatanGameState,
  actorIndex: PlayerIndex,
  pushEvent: (evt: CatanEventDraft) => void,
): CatanGameState {
  const actor = state.players[actorIndex]!;
  const prevOwner = state.largestArmyOwner;
  let nextOwner = prevOwner;
  let nextSize = state.largestArmySize;

  if (prevOwner === null) {
    if (actor.playedKnights >= LARGEST_ARMY_MIN_KNIGHTS) {
      nextOwner = actorIndex;
      nextSize = actor.playedKnights;
    }
  } else if (prevOwner === actorIndex) {
    nextSize = actor.playedKnights;
  } else if (actor.playedKnights > state.largestArmySize) {
    nextOwner = actorIndex;
    nextSize = actor.playedKnights;
  }

  if (nextOwner === prevOwner && nextSize === state.largestArmySize) {
    return state;
  }

  const nextPlayers = state.players.map((pl, idx) =>
    syncPlayerPublicVp({
      ...pl,
      hasLargestArmy: nextOwner === idx,
    }),
  );

  if (nextOwner !== prevOwner) {
    pushEvent({
      type: 'largest_army_changed',
      previousOwner: prevOwner,
      newOwner: nextOwner,
      newSize: nextSize,
    });
  }

  return {
    ...state,
    players: nextPlayers,
    largestArmyOwner: nextOwner,
    largestArmySize: nextSize,
  };
}

/**
 * Own-Turn-Only Victory Check (Official 5e Almanac):
 * Evaluates ONLY `state.activePlayerIndex`. If `totalVictoryPoints >= victoryPointsToWin`,
 * clears `promptQueue`, transitions to `'finished'`, reveals VP cards, and emits `victory`.
 */
function checkActivePlayerVictory(
  state: CatanGameState,
  pushEvent: (evt: CatanEventDraft) => void,
  pushHistory: (entry: CatanPublicHistoryDraft) => void,
): CatanGameState {
  if (state.phase === 'finished') {
    return state;
  }
  const active = state.activePlayerIndex;
  const totalVp = computeTotalVictoryPoints(state, active);
  if (totalVp < state.victoryPointsToWin) {
    return state;
  }
  const revealedVpCards = countPlayerVpDevCards(state, active);
  pushEvent({
    type: 'victory',
    winnerIndex: active,
    totalVictoryPoints: totalVp,
    revealedVpCards,
  });
  pushHistory({
    kind: 'victory',
    actorIndex: active,
    totalVictoryPoints: totalVp,
  });
  return {
    ...state,
    phase: 'finished',
    promptQueue: [],
    outcome: {
      status: 'won',
      winnerIndex: active,
      reason: 'victory_points',
      revealedVpCards,
    },
  };
}

function consumePlayableDevCard(
  state: CatanGameState,
  playerIndex: PlayerIndex,
  cardType: PlayableDevCardType,
): CatanGameState {
  const player = state.players[playerIndex]!;
  const cardIdx = player.unplayedDevCards.findIndex(
    (c) => c.type === cardType && c.boughtTurn < state.turnNumber,
  );
  if (cardIdx < 0) {
    throw new Error(`Internal dev card error: no playable ${cardType} found for PL${String(playerIndex)}.`);
  }
  const nextUnplayed = [
    ...player.unplayedDevCards.slice(0, cardIdx),
    ...player.unplayedDevCards.slice(cardIdx + 1),
  ];
  const nextPlayed: readonly PlayableDevCardType[] = [...player.playedDevCards, cardType];
  const nextKnights = cardType === 'coast_guard' ? player.playedKnights + 1 : player.playedKnights;

  const nextPlayers = updatePlayerAt(state.players, playerIndex, (pl) => ({
    ...pl,
    unplayedDevCards: nextUnplayed,
    unplayedDevCount: nextUnplayed.length,
    playedDevCards: nextPlayed,
    playedKnights: nextKnights,
  }));

  return {
    ...state,
    players: nextPlayers,
    devCardPlayedThisTurn: true,
  };
}

// ---------------------------------------------------------------------------
// Game Creation
// ---------------------------------------------------------------------------

export function createCatanGame(config: CatanSetupConfig): CatanTransitionResult {
  const playerCount = config.playerCount;
  if (playerCount !== 2 && playerCount !== 3 && playerCount !== 4) {
    throw new Error(`Unsupported playerCount: ${String(playerCount)}`);
  }
  const boardLayout = config.boardLayout ?? 'beginner';
  const victoryPointsToWin = config.victoryPointsToWin ?? VICTORY_POINTS_TO_WIN;
  const initialRng = normalizeSeed(config.seed);

  // 1. Generate board layout
  const board = generateBoardLayout(boardLayout, initialRng);
  let rngState = board.rngState;

  // 2. Shuffle 25-card Development Deck
  const devShuffle = shuffle(FULL_DEV_CARD_POOL, rngState);
  rngState = devShuffle.rngState;
  const devDeck: readonly DevCardType[] = devShuffle.items;

  // 3. Build player states
  const players: CatanPlayerState[] = [];
  for (let i = 0; i < playerCount; i += 1) {
    const seat = i as PlayerIndex;
    const setupSpec = config.players?.find((p) => p.seatIndex === seat) ?? config.players?.[i];
    players.push({
      seatIndex: seat,
      persistentId: PLAYER_PERSISTENT_IDS[seat]!,
      displayName: setupSpec?.displayName ?? `Captain ${String(i + 1)}`,
      color: setupSpec?.color ?? DEFAULT_PLAYER_COLORS[i]!,
      resources: createResourceCounts(),
      resourceCount: 0,
      unplayedDevCards: [],
      unplayedDevCount: 0,
      playedDevCards: [],
      playedKnights: 0,
      roadsBuilt: 0,
      outpostsBuilt: 0,
      citiesBuilt: 0,
      longestRoadLength: 0,
      hasLongestRoad: false,
      hasLargestArmy: false,
      harbors: [],
      publicVictoryPoints: 0,
    });
  }

  const startEvent: CatanEvent = {
    seq: 1,
    turnNumber: 0,
    type: 'game_started',
    seed: config.seed,
    playerCount,
    boardLayout,
    robberHexIndex: board.robberHexIndex,
  };

  const state: CatanGameState = {
    version: 1,
    seed: config.seed,
    rngState,
    boardLayout,
    playerCount,
    victoryPointsToWin,
    turnNumber: 0,
    phase: 'setup_round_1',
    activePlayerIndex: 0,
    hexes: board.hexes,
    harbors: board.harbors,
    vertices: Array.from({ length: VERTEX_COUNT }, () => null),
    edges: Array.from({ length: EDGE_COUNT }, () => null),
    robberHexIndex: board.robberHexIndex,
    bank: createResourceCounts(FULL_BANK_RESOURCES),
    devDeck,
    devDeckRemaining: devDeck.length,
    nextDevCardSerial: 1,
    players,
    longestRoadOwner: null,
    longestRoadLength: 0,
    largestArmyOwner: null,
    largestArmySize: 0,
    devCardPlayedThisTurn: false,
    domesticTradeOffersThisTurn: 0,
    lastRoll: null,
    promptQueue: [{ kind: 'setup_outpost', playerIndex: 0 }],
    outcome: { status: 'ongoing' },
    eventSeq: 1,
    publicHistory: [],
  };

  return { state, events: [startEvent] };
}

// ---------------------------------------------------------------------------
// State Transition Resolver (`applyAction`)
// ---------------------------------------------------------------------------

export function applyAction(
  state: CatanGameState,
  action: CatanAction,
  actorIndex?: PlayerIndex,
): CatanTransitionResult {
  const err = validateAction(state, action, actorIndex);
  if (err !== null) {
    throw new Error(`Illegal Catan action (${action.type}): ${err}`);
  }

  let nextSeq = state.eventSeq;
  let currentTurnForEvents = state.turnNumber;
  const events: CatanEvent[] = [];
  const historyAdditions: CatanPublicHistoryEntry[] = [];

  const pushEvent = (evt: CatanEventDraft): void => {
    nextSeq += 1;
    events.push({
      ...evt,
      seq: nextSeq,
      turnNumber: currentTurnForEvents,
    } as CatanEvent);
  };

  const pushHistory = (entry: CatanPublicHistoryDraft): void => {
    historyAdditions.push({
      ...entry,
      seq: nextSeq,
      turnNumber: currentTurnForEvents,
    } as CatanPublicHistoryEntry);
  };

  const finalize = (nextState: CatanGameState): CatanTransitionResult => ({
    state: {
      ...nextState,
      eventSeq: nextSeq,
      publicHistory: appendPublicHistory(nextState.publicHistory, historyAdditions),
    },
    events,
  });

  const topPrompt = state.promptQueue[0];
  const restPrompts = state.promptQueue.slice(1);

  switch (action.type) {
    // -----------------------------------------------------------------------
    // Setup Snake Draft
    // -----------------------------------------------------------------------
    case 'place_setup_outpost': {
      const p = state.activePlayerIndex;
      const round: 1 | 2 = state.phase === 'setup_round_1' ? 1 : 2;
      const nextVertices: (VertexBuilding | null)[] = [...state.vertices];
      nextVertices[action.vertexIndex] = { owner: p, kind: 'outpost' };

      let startingResources: ResourceCounts = EMPTY_RESOURCES;
      let nextBank = state.bank;

      if (round === 2) {
        const vTopo = CATAN_BOARD_TOPOLOGY.vertices[action.vertexIndex]!;
        let gained = createResourceCounts();
        for (const hIdx of vTopo.adjacentHexIndices) {
          const hex = state.hexes[hIdx]!;
          if (hex.terrain !== 'barren' && nextBank[hex.terrain] >= 1) {
            gained = addSingleResource(gained, hex.terrain, 1);
            nextBank = addSingleResource(nextBank, hex.terrain, -1);
          }
        }
        startingResources = gained;
      }

      const nextHarbors = getPlayerHarbors(nextVertices, state.harbors, p);
      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerPublicVp(
          syncPlayerResources(
            {
              ...pl,
              outpostsBuilt: pl.outpostsBuilt + 1,
              harbors: nextHarbors,
            },
            addResources(pl.resources, startingResources),
          ),
        ),
      );

      pushEvent({
        type: 'setup_outpost_placed',
        playerIndex: p,
        vertexIndex: action.vertexIndex,
        round,
        startingResources,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'outpost',
        targetIndex: action.vertexIndex,
        free: true,
      });

      return finalize({
        ...state,
        vertices: nextVertices,
        bank: nextBank,
        players: nextPlayers,
        promptQueue: [
          { kind: 'setup_road', playerIndex: p, anchorVertex: action.vertexIndex },
          ...restPrompts,
        ],
      });
    }

    case 'place_setup_road': {
      const p = state.activePlayerIndex;
      const round: 1 | 2 = state.phase === 'setup_round_1' ? 1 : 2;
      const nextEdges: (PlayerIndex | null)[] = [...state.edges];
      nextEdges[action.edgeIndex] = p;

      const nextPlayers = updatePlayerAt(state.players, p, (pl) => ({
        ...pl,
        roadsBuilt: pl.roadsBuilt + 1,
      }));

      pushEvent({
        type: 'setup_road_placed',
        playerIndex: p,
        edgeIndex: action.edgeIndex,
        round,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'road',
        targetIndex: action.edgeIndex,
        free: true,
      });

      let nextState: CatanGameState = {
        ...state,
        edges: nextEdges,
        players: nextPlayers,
      };
      nextState = applyLongestRoadUpdate(nextState, pushEvent);

      // Advance snake draft
      if (state.phase === 'setup_round_1') {
        if (p < state.playerCount - 1) {
          const nextSeat = (p + 1) as PlayerIndex;
          return finalize({
            ...nextState,
            activePlayerIndex: nextSeat,
            promptQueue: [{ kind: 'setup_outpost', playerIndex: nextSeat }],
          });
        }
        // Last player starts setup_round_2 immediately
        return finalize({
          ...nextState,
          phase: 'setup_round_2',
          activePlayerIndex: p,
          promptQueue: [{ kind: 'setup_outpost', playerIndex: p }],
        });
      }

      // setup_round_2
      if (p > 0) {
        const nextSeat = (p - 1) as PlayerIndex;
        return finalize({
          ...nextState,
          activePlayerIndex: nextSeat,
          promptQueue: [{ kind: 'setup_outpost', playerIndex: nextSeat }],
        });
      }

      // Setup complete -> Turn 1 pre_roll for seat 0
      currentTurnForEvents = 1;
      nextState = {
        ...nextState,
        phase: 'pre_roll',
        activePlayerIndex: 0,
        turnNumber: 1,
        promptQueue: [],
        devCardPlayedThisTurn: false,
        domesticTradeOffersThisTurn: 0,
      };
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }

    // -----------------------------------------------------------------------
    // Dice Roll & Resource Production / 7-Roll Brigand Raid
    // -----------------------------------------------------------------------
    case 'roll_dice': {
      const roller = state.activePlayerIndex;
      const roll = roll2d6(state.rngState);

      pushEvent({
        type: 'dice_rolled',
        playerIndex: roller,
        die1: roll.die1,
        die2: roll.die2,
        sum: roll.sum,
      });
      pushHistory({
        kind: 'roll',
        actorIndex: roller,
        die1: roll.die1,
        die2: roll.die2,
        sum: roll.sum,
      });

      // Case B: Sum === 7 (Brigand Raid)
      if (roll.sum === 7) {
        const discardPrompts: CatanPendingPrompt[] = [];
        const discardQueueSummary: { readonly playerIndex: PlayerIndex; readonly count: number }[] =
          [];
        for (let offset = 0; offset < state.playerCount; offset += 1) {
          const seat = ((roller + offset) % state.playerCount) as PlayerIndex;
          const handSize = state.players[seat]!.resourceCount;
          if (handSize > SEVEN_DISCARD_THRESHOLD) {
            const count = Math.floor(handSize / 2);
            discardPrompts.push({
              kind: 'discard_seven',
              playerIndex: seat,
              remaining: count,
              requiredTotal: count,
            });
            discardQueueSummary.push({ playerIndex: seat, count });
          }
        }
        const movePrompt: CatanPendingPrompt = {
          kind: 'move_robber',
          playerIndex: roller,
          returnPhase: 'main',
          reason: 'seven',
        };
        pushEvent({
          type: 'seven_rolled',
          playerIndex: roller,
          discardQueue: discardQueueSummary,
        });

        return finalize({
          ...state,
          rngState: roll.rngState,
          lastRoll: { die1: roll.die1, die2: roll.die2, sum: roll.sum },
          phase: 'main',
          promptQueue: [...discardPrompts, movePrompt],
        });
      }

      // Case A: Sum !== 7 (Resource Production & Official Bank Shortage Rule)
      const owedByPlayer: Record<ResourceId, number[]> = {
        timber: Array.from({ length: state.playerCount }, () => 0),
        granite: Array.from({ length: state.playerCount }, () => 0),
        wool: Array.from({ length: state.playerCount }, () => 0),
        wheat: Array.from({ length: state.playerCount }, () => 0),
        iron: Array.from({ length: state.playerCount }, () => 0),
      };
      const rawPerHex: {
        readonly hexIndex: number;
        readonly resource: ResourceId;
        readonly payouts: HexProductionPayout[];
      }[] = [];

      for (const hex of state.hexes) {
        if (
          hex.terrain === 'barren' ||
          hex.numberToken !== roll.sum ||
          hex.index === state.robberHexIndex
        ) {
          continue;
        }
        const hexTopo = CATAN_BOARD_TOPOLOGY.hexes[hex.index]!;
        const payouts: HexProductionPayout[] = [];
        for (const vIdx of hexTopo.vertexIndices) {
          const bld = state.vertices[vIdx];
          if (bld !== null && bld !== undefined) {
            const amount = bld.kind === 'port_city' ? 2 : 1;
            owedByPlayer[hex.terrain][bld.owner]! += amount;
            payouts.push({
              playerIndex: bld.owner,
              vertexIndex: vIdx,
              buildingKind: bld.kind,
              amount,
            });
          }
        }
        if (payouts.length > 0) {
          rawPerHex.push({ hexIndex: hex.index, resource: hex.terrain, payouts });
        }
      }

      let nextBank = state.bank;
      const grantedByPlayer: ResourceCounts[] = Array.from({ length: state.playerCount }, () =>
        createResourceCounts(),
      );
      const shortages: BankShortageRecord[] = [];
      const blockedResources = new Set<ResourceId>();
      const soleGrantRemaining = new Map<ResourceId, number>();

      for (const res of RESOURCE_IDS) {
        const owedArr = owedByPlayer[res];
        let totalOwed = 0;
        const recipients: PlayerIndex[] = [];
        for (let p = 0; p < state.playerCount; p += 1) {
          const amt = owedArr[p]!;
          if (amt > 0) {
            totalOwed += amt;
            recipients.push(p as PlayerIndex);
          }
        }
        if (totalOwed === 0) {
          continue;
        }
        const available = nextBank[res];
        if (available >= totalOwed) {
          for (const p of recipients) {
            grantedByPlayer[p] = addSingleResource(grantedByPlayer[p]!, res, owedArr[p]!);
          }
          nextBank = addSingleResource(nextBank, res, -totalOwed);
        } else if (recipients.length === 1) {
          // Official 5e Almanac p. 10: single owed player takes whatever remains in Bank
          const sole = recipients[0]!;
          if (available > 0) {
            grantedByPlayer[sole] = addSingleResource(grantedByPlayer[sole]!, res, available);
            nextBank = addSingleResource(nextBank, res, -available);
          }
          soleGrantRemaining.set(res, available);
          shortages.push({
            resource: res,
            totalOwed,
            bankAvailable: available,
            recipientCount: 1,
            soleRecipientIndex: sole,
            soleRecipientGrant: available,
          });
        } else {
          // Official 5e Almanac p. 10: >= 2 owed players and insufficient Bank -> nobody gets `res`
          blockedResources.add(res);
          shortages.push({
            resource: res,
            totalOwed,
            bankAvailable: available,
            recipientCount: recipients.length,
            soleRecipientIndex: null,
            soleRecipientGrant: 0,
          });
        }
      }

      const perHex: HexProductionRecord[] = [];
      for (const entry of rawPerHex) {
        if (blockedResources.has(entry.resource)) {
          continue;
        }
        const cap = soleGrantRemaining.get(entry.resource);
        if (cap === undefined) {
          perHex.push({
            hexIndex: entry.hexIndex,
            resource: entry.resource,
            payouts: entry.payouts,
          });
        } else {
          let rem = cap;
          const clampedPayouts: HexProductionPayout[] = [];
          for (const payout of entry.payouts) {
            const granted = Math.min(payout.amount, rem);
            if (granted > 0) {
              clampedPayouts.push({ ...payout, amount: granted });
              rem -= granted;
            }
          }
          soleGrantRemaining.set(entry.resource, rem);
          if (clampedPayouts.length > 0) {
            perHex.push({
              hexIndex: entry.hexIndex,
              resource: entry.resource,
              payouts: clampedPayouts,
            });
          }
        }
      }

      const nextPlayers = state.players.map((pl, idx) =>
        syncPlayerResources(pl, addResources(pl.resources, grantedByPlayer[idx]!)),
      );

      pushEvent({
        type: 'resources_produced',
        sum: roll.sum,
        perHex,
        totalsByPlayer: grantedByPlayer,
        shortages,
      });
      pushHistory({
        kind: 'production',
        actorIndex: roller,
        sum: roll.sum,
        gainedByPlayer: grantedByPlayer,
      });

      return finalize({
        ...state,
        rngState: roll.rngState,
        lastRoll: { die1: roll.die1, die2: roll.die2, sum: roll.sum },
        bank: nextBank,
        players: nextPlayers,
        phase: 'main',
      });
    }

    // -----------------------------------------------------------------------
    // 7-Discard, Move Brigand & Mandatory Steal
    // -----------------------------------------------------------------------
    case 'discard_resource': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'discard_seven' }>;
      const p = prompt.playerIndex;
      const nextRemaining = prompt.remaining - 1;

      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerResources(pl, addSingleResource(pl.resources, action.resource, -1)),
      );
      const nextBank = addSingleResource(state.bank, action.resource, 1);

      pushEvent({
        type: 'resource_discarded',
        playerIndex: p,
        resource: action.resource,
        remaining: nextRemaining,
      });
      pushHistory({
        kind: 'discard',
        actorIndex: p,
        resource: action.resource,
      });

      const nextPrompts =
        nextRemaining > 0
          ? [{ ...prompt, remaining: nextRemaining }, ...restPrompts]
          : restPrompts;

      return finalize({
        ...state,
        bank: nextBank,
        players: nextPlayers,
        promptQueue: nextPrompts,
      });
    }

    case 'move_robber': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'move_robber' }>;
      const thief = prompt.playerIndex;
      const fromHexIndex = state.robberHexIndex;
      const toHexIndex = action.hexIndex;

      pushEvent({
        type: 'robber_moved',
        playerIndex: thief,
        fromHexIndex,
        toHexIndex,
        reason: prompt.reason,
      });
      pushHistory({
        kind: 'robber_move',
        actorIndex: thief,
        toHexIndex,
      });

      const victims = getEligibleRobberVictims(state, toHexIndex, thief);

      if (victims.length === 0) {
        return finalize({
          ...state,
          robberHexIndex: toHexIndex,
          phase: prompt.returnPhase,
          promptQueue: restPrompts,
        });
      }

      if (victims.length === 1) {
        const victimIndex = victims[0]!;
        const victim = state.players[victimIndex]!;
        const steal = sampleStealResource(victim.resources, state.rngState);

        let nextPlayers = updatePlayerAt(state.players, victimIndex, (pl) =>
          syncPlayerResources(pl, addSingleResource(pl.resources, steal.resource, -1)),
        );
        nextPlayers = updatePlayerAt(nextPlayers, thief, (pl) =>
          syncPlayerResources(pl, addSingleResource(pl.resources, steal.resource, 1)),
        );

        pushEvent({
          type: 'robber_stole',
          thiefIndex: thief,
          victimIndex,
          hexIndex: toHexIndex,
          stolenResource: steal.resource,
        });
        pushHistory({
          kind: 'robber_steal',
          actorIndex: thief,
          victimIndex,
        });

        return finalize({
          ...state,
          robberHexIndex: toHexIndex,
          rngState: steal.rngState,
          players: nextPlayers,
          phase: prompt.returnPhase,
          promptQueue: restPrompts,
        });
      }

      // >= 2 eligible victims -> prompt player to choose victim
      const stealPrompt: CatanPendingPrompt = {
        kind: 'steal_resource',
        playerIndex: thief,
        hexIndex: toHexIndex,
        victims,
        returnPhase: prompt.returnPhase,
      };
      return finalize({
        ...state,
        robberHexIndex: toHexIndex,
        promptQueue: [stealPrompt, ...restPrompts],
      });
    }

    case 'steal_resource': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'steal_resource' }>;
      const thief = prompt.playerIndex;
      const victimIndex = action.victimIndex;
      const victim = state.players[victimIndex]!;

      // Official 5e Almanac p. 8: player may choose an adjacent opponent with
      // 0 cards, in which case nothing is stolen and PRNG does not advance.
      if (victim.resourceCount === 0) {
        pushEvent({
          type: 'robber_stole',
          thiefIndex: thief,
          victimIndex,
          hexIndex: prompt.hexIndex,
          stolenResource: null,
        });
        return finalize({
          ...state,
          phase: prompt.returnPhase,
          promptQueue: restPrompts,
        });
      }

      const steal = sampleStealResource(victim.resources, state.rngState);

      let nextPlayers = updatePlayerAt(state.players, victimIndex, (pl) =>
        syncPlayerResources(pl, addSingleResource(pl.resources, steal.resource, -1)),
      );
      nextPlayers = updatePlayerAt(nextPlayers, thief, (pl) =>
        syncPlayerResources(pl, addSingleResource(pl.resources, steal.resource, 1)),
      );

      pushEvent({
        type: 'robber_stole',
        thiefIndex: thief,
        victimIndex,
        hexIndex: prompt.hexIndex,
        stolenResource: steal.resource,
      });
      pushHistory({
        kind: 'robber_steal',
        actorIndex: thief,
        victimIndex,
      });

      return finalize({
        ...state,
        rngState: steal.rngState,
        players: nextPlayers,
        phase: prompt.returnPhase,
        promptQueue: restPrompts,
      });
    }

    // -----------------------------------------------------------------------
    // Maritime Trade
    // -----------------------------------------------------------------------
    case 'maritime_trade': {
      const p = state.activePlayerIndex;
      const rate = getMaritimeTradeRate(state, p, action.giveResource);

      let nextBank = addSingleResource(state.bank, action.giveResource, rate);
      nextBank = addSingleResource(nextBank, action.receiveResource, -1);

      const nextPlayers = updatePlayerAt(state.players, p, (pl) => {
        const afterGive = addSingleResource(pl.resources, action.giveResource, -rate);
        return syncPlayerResources(pl, addSingleResource(afterGive, action.receiveResource, 1));
      });

      pushEvent({
        type: 'maritime_trade_completed',
        playerIndex: p,
        giveResource: action.giveResource,
        giveAmount: rate,
        receiveResource: action.receiveResource,
        receiveAmount: 1,
      });
      pushHistory({
        kind: 'maritime_trade',
        actorIndex: p,
        giveResource: action.giveResource,
        giveAmount: rate,
        receiveResource: action.receiveResource,
      });

      return finalize({
        ...state,
        bank: nextBank,
        players: nextPlayers,
      });
    }

    // -----------------------------------------------------------------------
    // Domestic Trade
    // -----------------------------------------------------------------------
    case 'propose_trade': {
      const proposer = state.activePlayerIndex;
      const target = action.targetPlayerIndex ?? null;
      const responders: PlayerIndex[] = [];

      if (target !== null) {
        responders.push(target);
      } else {
        for (let offset = 1; offset < state.playerCount; offset += 1) {
          responders.push(((proposer + offset) % state.playerCount) as PlayerIndex);
        }
      }

      const firstResponder = responders[0]!;
      const offer: CatanTradeOffer = {
        proposerIndex: proposer,
        give: createResourceCounts(action.give),
        want: createResourceCounts(action.want),
        targetPlayerIndex: target,
        pendingResponders: responders.slice(1),
        responses: [],
      };

      pushEvent({
        type: 'trade_proposed',
        proposerIndex: proposer,
        give: offer.give,
        want: offer.want,
        targetPlayerIndex: target,
      });

      return finalize({
        ...state,
        domesticTradeOffersThisTurn: state.domesticTradeOffersThisTurn + 1,
        promptQueue: [
          { kind: 'trade_response', playerIndex: firstResponder, offer },
          ...restPrompts,
        ],
      });
    }

    case 'accept_trade':
    case 'decline_trade':
    case 'counter_trade': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'trade_response' }>;
      const responder = prompt.playerIndex;
      const offer = prompt.offer;

      const responseRecord: CatanTradeResponse =
        action.type === 'accept_trade'
          ? { playerIndex: responder, status: 'accepted', give: offer.give, want: offer.want }
          : action.type === 'decline_trade'
            ? { playerIndex: responder, status: 'declined', give: offer.give, want: offer.want }
            : {
                playerIndex: responder,
                status: 'countered',
                give: createResourceCounts(action.give),
                want: createResourceCounts(action.want),
              };

      pushEvent({
        type: 'trade_responded',
        responderIndex: responder,
        status: responseRecord.status,
        give: responseRecord.give,
        want: responseRecord.want,
      });

      const updatedResponses = [...offer.responses, responseRecord];
      if (offer.pendingResponders.length > 0) {
        const nextResponder = offer.pendingResponders[0]!;
        const nextOffer: CatanTradeOffer = {
          ...offer,
          pendingResponders: offer.pendingResponders.slice(1),
          responses: updatedResponses,
        };
        return finalize({
          ...state,
          promptQueue: [
            { kind: 'trade_response', playerIndex: nextResponder, offer: nextOffer },
            ...restPrompts,
          ],
        });
      }

      const consenting = updatedResponses.filter(
        (r) => r.status === 'accepted' || r.status === 'countered',
      );
      if (consenting.length === 0) {
        pushEvent({
          type: 'trade_cancelled',
          proposerIndex: offer.proposerIndex,
          reason: 'all_declined',
        });
        return finalize({
          ...state,
          promptQueue: restPrompts,
        });
      }

      const finalOffer: CatanTradeOffer = {
        ...offer,
        pendingResponders: [],
        responses: updatedResponses,
      };
      return finalize({
        ...state,
        promptQueue: [
          { kind: 'trade_confirm', playerIndex: offer.proposerIndex, offer: finalOffer },
          ...restPrompts,
        ],
      });
    }

    case 'confirm_trade': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'trade_confirm' }>;
      const proposer = prompt.offer.proposerIndex;
      const partner = action.partnerIndex;
      const agreed = prompt.offer.responses.find(
        (r) => r.playerIndex === partner && (r.status === 'accepted' || r.status === 'countered'),
      )!;

      let nextPlayers = updatePlayerAt(state.players, proposer, (pl) =>
        syncPlayerResources(pl, addResources(subtractResources(pl.resources, agreed.give), agreed.want)),
      );
      nextPlayers = updatePlayerAt(nextPlayers, partner, (pl) =>
        syncPlayerResources(pl, addResources(subtractResources(pl.resources, agreed.want), agreed.give)),
      );

      pushEvent({
        type: 'trade_completed',
        proposerIndex: proposer,
        partnerIndex: partner,
        give: agreed.give,
        want: agreed.want,
      });
      pushHistory({
        kind: 'domestic_trade',
        actorIndex: proposer,
        partnerIndex: partner,
        give: agreed.give,
        want: agreed.want,
      });

      return finalize({
        ...state,
        players: nextPlayers,
        promptQueue: restPrompts,
      });
    }

    case 'cancel_trade': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'trade_confirm' }>;
      pushEvent({
        type: 'trade_cancelled',
        proposerIndex: prompt.offer.proposerIndex,
        reason: 'cancelled_by_proposer',
      });
      return finalize({
        ...state,
        promptQueue: restPrompts,
      });
    }

    // -----------------------------------------------------------------------
    // Building (Road, Outpost, Port City)
    // -----------------------------------------------------------------------
    case 'build_road': {
      const p = state.activePlayerIndex;
      const nextBank = addResources(state.bank, BUILD_COSTS.road);
      const nextEdges: (PlayerIndex | null)[] = [...state.edges];
      nextEdges[action.edgeIndex] = p;

      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerResources(
          {
            ...pl,
            roadsBuilt: pl.roadsBuilt + 1,
          },
          subtractResources(pl.resources, BUILD_COSTS.road),
        ),
      );

      pushEvent({
        type: 'road_built',
        playerIndex: p,
        edgeIndex: action.edgeIndex,
        free: false,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'road',
        targetIndex: action.edgeIndex,
        free: false,
      });

      let nextState: CatanGameState = {
        ...state,
        bank: nextBank,
        edges: nextEdges,
        players: nextPlayers,
      };
      nextState = applyLongestRoadUpdate(nextState, pushEvent);
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }

    case 'build_outpost': {
      const p = state.activePlayerIndex;
      const nextBank = addResources(state.bank, BUILD_COSTS.outpost);
      const nextVertices: (VertexBuilding | null)[] = [...state.vertices];
      nextVertices[action.vertexIndex] = { owner: p, kind: 'outpost' };

      const vTopo = CATAN_BOARD_TOPOLOGY.vertices[action.vertexIndex]!;
      const harborGained =
        vTopo.harborIndex !== null ? state.harbors[vTopo.harborIndex]!.type : null;
      const nextHarbors = getPlayerHarbors(nextVertices, state.harbors, p);

      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerPublicVp(
          syncPlayerResources(
            {
              ...pl,
              outpostsBuilt: pl.outpostsBuilt + 1,
              harbors: nextHarbors,
            },
            subtractResources(pl.resources, BUILD_COSTS.outpost),
          ),
        ),
      );

      pushEvent({
        type: 'outpost_built',
        playerIndex: p,
        vertexIndex: action.vertexIndex,
        harborGained,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'outpost',
        targetIndex: action.vertexIndex,
        free: false,
      });

      let nextState: CatanGameState = {
        ...state,
        bank: nextBank,
        vertices: nextVertices,
        players: nextPlayers,
      };
      // Building on an opponent's road splits their road network!
      nextState = applyLongestRoadUpdate(nextState, pushEvent);
      // Victory is checked ONLY for activePlayerIndex (off-turn award transfers wait)
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }

    case 'build_city': {
      const p = state.activePlayerIndex;
      const nextBank = addResources(state.bank, BUILD_COSTS.port_city);
      const nextVertices: (VertexBuilding | null)[] = [...state.vertices];
      nextVertices[action.vertexIndex] = { owner: p, kind: 'port_city' };

      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerPublicVp(
          syncPlayerResources(
            {
              ...pl,
              outpostsBuilt: pl.outpostsBuilt - 1,
              citiesBuilt: pl.citiesBuilt + 1,
            },
            subtractResources(pl.resources, BUILD_COSTS.port_city),
          ),
        ),
      );

      pushEvent({
        type: 'city_built',
        playerIndex: p,
        vertexIndex: action.vertexIndex,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'port_city',
        targetIndex: action.vertexIndex,
        free: false,
      });

      let nextState: CatanGameState = {
        ...state,
        bank: nextBank,
        vertices: nextVertices,
        players: nextPlayers,
      };
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }

    // -----------------------------------------------------------------------
    // Development Cards (Buy & Play)
    // -----------------------------------------------------------------------
    case 'buy_dev_card': {
      const p = state.activePlayerIndex;
      const drawnType = state.devDeck[0]!;
      const nextDeck = state.devDeck.slice(1);
      const nextBank = addResources(state.bank, BUILD_COSTS.dev_card);
      const cardId = `dev_${String(state.nextDevCardSerial)}`;

      const nextPlayers = updatePlayerAt(state.players, p, (pl) => {
        const nextUnplayed = [
          ...pl.unplayedDevCards,
          { id: cardId, type: drawnType, boughtTurn: state.turnNumber },
        ];
        return syncPlayerResources(
          {
            ...pl,
            unplayedDevCards: nextUnplayed,
            unplayedDevCount: nextUnplayed.length,
          },
          subtractResources(pl.resources, BUILD_COSTS.dev_card),
        );
      });

      pushEvent({
        type: 'dev_card_bought',
        playerIndex: p,
        cardType: drawnType,
        devDeckRemaining: nextDeck.length,
      });
      pushHistory({
        kind: 'buy_dev_card',
        actorIndex: p,
      });

      let nextState: CatanGameState = {
        ...state,
        bank: nextBank,
        devDeck: nextDeck,
        devDeckRemaining: nextDeck.length,
        nextDevCardSerial: state.nextDevCardSerial + 1,
        players: nextPlayers,
      };
      // Newly bought Maritime Charter (+1 VP) can win immediately on the same turn!
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }

    case 'play_coast_guard': {
      const p = state.activePlayerIndex;
      const returnPhase = state.phase as 'pre_roll' | 'main';
      let nextState = consumePlayableDevCard(state, p, 'coast_guard');

      pushEvent({
        type: 'dev_card_played',
        playerIndex: p,
        cardType: 'coast_guard',
      });
      pushHistory({
        kind: 'play_dev_card',
        actorIndex: p,
        cardType: 'coast_guard',
      });

      nextState = applyLargestArmyUpdate(nextState, p, pushEvent);
      // Claiming Largest Watch to >= 10 VP wins immediately without moving Brigand!
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      if (nextState.phase === 'finished') {
        return finalize(nextState);
      }

      return finalize({
        ...nextState,
        promptQueue: [
          {
            kind: 'move_robber',
            playerIndex: p,
            returnPhase,
            reason: 'coast_guard',
          },
          ...restPrompts,
        ],
      });
    }

    case 'play_road_works': {
      const p = state.activePlayerIndex;
      const returnPhase = state.phase as 'pre_roll' | 'main';
      const nextState = consumePlayableDevCard(state, p, 'road_works');

      pushEvent({
        type: 'dev_card_played',
        playerIndex: p,
        cardType: 'road_works',
      });
      pushHistory({
        kind: 'play_dev_card',
        actorIndex: p,
        cardType: 'road_works',
      });

      const player = nextState.players[p]!;
      const canPlaceAny =
        player.roadsBuilt < MAX_ROADS_PER_PLAYER && getLegalRoadEdges(nextState, p).length > 0;
      if (!canPlaceAny) {
        return finalize(nextState);
      }

      return finalize({
        ...nextState,
        promptQueue: [
          {
            kind: 'road_building',
            playerIndex: p,
            roadsRemaining: 2,
            returnPhase,
          },
          ...restPrompts,
        ],
      });
    }

    case 'place_road_building_road': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'road_building' }>;
      const p = prompt.playerIndex;
      const nextEdges: (PlayerIndex | null)[] = [...state.edges];
      nextEdges[action.edgeIndex] = p;

      const nextPlayers = updatePlayerAt(state.players, p, (pl) => ({
        ...pl,
        roadsBuilt: pl.roadsBuilt + 1,
      }));

      pushEvent({
        type: 'road_built',
        playerIndex: p,
        edgeIndex: action.edgeIndex,
        free: true,
      });
      pushHistory({
        kind: 'build',
        actorIndex: p,
        structure: 'road',
        targetIndex: action.edgeIndex,
        free: true,
      });

      let nextState: CatanGameState = {
        ...state,
        edges: nextEdges,
        players: nextPlayers,
      };
      nextState = applyLongestRoadUpdate(nextState, pushEvent);
      // Can win on the 1st of 2 free roads!
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      if (nextState.phase === 'finished') {
        return finalize(nextState);
      }

      const nextRemaining = prompt.roadsRemaining - 1;
      const updatedPlayer = nextState.players[p]!;
      const canContinue =
        nextRemaining > 0 &&
        updatedPlayer.roadsBuilt < MAX_ROADS_PER_PLAYER &&
        getLegalRoadEdges(nextState, p).length > 0;

      if (canContinue) {
        return finalize({
          ...nextState,
          promptQueue: [{ ...prompt, roadsRemaining: nextRemaining }, ...restPrompts],
        });
      }

      return finalize({
        ...nextState,
        phase: prompt.returnPhase,
        promptQueue: restPrompts,
      });
    }

    case 'play_bountiful_catch': {
      const p = state.activePlayerIndex;
      const returnPhase = state.phase as 'pre_roll' | 'main';
      const nextState = consumePlayableDevCard(state, p, 'bountiful_catch');

      pushEvent({
        type: 'dev_card_played',
        playerIndex: p,
        cardType: 'bountiful_catch',
      });
      pushHistory({
        kind: 'play_dev_card',
        actorIndex: p,
        cardType: 'bountiful_catch',
      });

      if (totalResources(nextState.bank) < 1) {
        return finalize(nextState);
      }

      return finalize({
        ...nextState,
        promptQueue: [
          {
            kind: 'year_of_plenty',
            playerIndex: p,
            picksRemaining: 2,
            returnPhase,
          },
          ...restPrompts,
        ],
      });
    }

    case 'take_year_of_plenty_resource': {
      const prompt = topPrompt as Extract<CatanPendingPrompt, { readonly kind: 'year_of_plenty' }>;
      const p = prompt.playerIndex;
      const nextBank = addSingleResource(state.bank, action.resource, -1);
      const nextPlayers = updatePlayerAt(state.players, p, (pl) =>
        syncPlayerResources(pl, addSingleResource(pl.resources, action.resource, 1)),
      );
      const nextRemaining = prompt.picksRemaining - 1;

      pushEvent({
        type: 'year_of_plenty_taken',
        playerIndex: p,
        resource: action.resource,
        picksRemaining: nextRemaining,
      });
      pushHistory({
        kind: 'year_of_plenty',
        actorIndex: p,
        resource: action.resource,
      });

      if (nextRemaining > 0 && totalResources(nextBank) > 0) {
        return finalize({
          ...state,
          bank: nextBank,
          players: nextPlayers,
          promptQueue: [{ ...prompt, picksRemaining: nextRemaining }, ...restPrompts],
        });
      }

      return finalize({
        ...state,
        bank: nextBank,
        players: nextPlayers,
        phase: prompt.returnPhase,
        promptQueue: restPrompts,
      });
    }

    case 'play_harbor_monopoly': {
      const p = state.activePlayerIndex;
      const nextState = consumePlayableDevCard(state, p, 'harbor_monopoly');

      pushEvent({
        type: 'dev_card_played',
        playerIndex: p,
        cardType: 'harbor_monopoly',
      });
      pushHistory({
        kind: 'play_dev_card',
        actorIndex: p,
        cardType: 'harbor_monopoly',
      });

      let totalStolen = 0;
      const fromPlayers: { readonly playerIndex: PlayerIndex; readonly count: number }[] = [];

      const nextPlayers = nextState.players.map((pl, idx) => {
        if (idx === p) {
          return pl;
        }
        const held = pl.resources[action.resource];
        if (held > 0) {
          totalStolen += held;
          fromPlayers.push({ playerIndex: idx as PlayerIndex, count: held });
          return syncPlayerResources(pl, addSingleResource(pl.resources, action.resource, -held));
        }
        return pl;
      });

      const finalPlayers =
        totalStolen > 0
          ? updatePlayerAt(nextPlayers, p, (pl) =>
              syncPlayerResources(
                pl,
                addSingleResource(pl.resources, action.resource, totalStolen),
              ),
            )
          : nextPlayers;

      pushEvent({
        type: 'harbor_monopoly_resolved',
        playerIndex: p,
        resource: action.resource,
        totalStolen,
        fromPlayers,
      });
      pushHistory({
        kind: 'harbor_monopoly',
        actorIndex: p,
        resource: action.resource,
        totalStolen,
      });

      return finalize({
        ...nextState,
        players: finalPlayers,
      });
    }

    // -----------------------------------------------------------------------
    // End Turn & Start-of-Turn Victory Check
    // -----------------------------------------------------------------------
    case 'end_turn': {
      const prevPlayer = state.activePlayerIndex;
      const nextPlayer = ((prevPlayer + 1) % state.playerCount) as PlayerIndex;
      const nextTurnNumber = state.turnNumber + 1;

      pushEvent({
        type: 'turn_ended',
        previousPlayerIndex: prevPlayer,
        nextPlayerIndex: nextPlayer,
        nextTurnNumber,
      });

      currentTurnForEvents = nextTurnNumber;
      let nextState: CatanGameState = {
        ...state,
        activePlayerIndex: nextPlayer,
        turnNumber: nextTurnNumber,
        phase: 'pre_roll',
        devCardPlayedThisTurn: false,
        domesticTradeOffersThisTurn: 0,
        promptQueue: [],
      };
      // Start-of-turn check resolves any off-turn >= 10 VP gain (e.g. Longest Road transfer)
      nextState = checkActivePlayerVictory(nextState, pushEvent, pushHistory);
      return finalize(nextState);
    }
  }
}

// ---------------------------------------------------------------------------
// Safe Deserialization / Normalization for Saves & Network Snapshots
// ---------------------------------------------------------------------------

/**
 * Re-normalizes derived cached fields (`resourceCount`, `unplayedDevCount`,
 * `devDeckRemaining`, `harbors`, `longestRoadLength`, `publicVictoryPoints`)
 * on a deserialized `CatanGameState` without mutating the input object.
 */
export function normalizeCatanGameState(state: CatanGameState): CatanGameState {
  const lrEval = evaluateLongestRoadAward(
    state.vertices,
    state.edges,
    state.playerCount,
    state.longestRoadOwner,
  );
  const players = state.players.map((pl, idx) => {
    const seat = idx as PlayerIndex;
    const resources = createResourceCounts(pl.resources);
    const harbors = getPlayerHarbors(state.vertices, state.harbors, seat);
    const hasLongestRoad = lrEval.owner === seat;
    const hasLargestArmy = state.largestArmyOwner === seat;
    const computedResCount = totalResources(resources);
    const resourceCount =
      computedResCount > 0 ? computedResCount : Math.max(0, pl.resourceCount);
    const unplayedDevCount =
      pl.unplayedDevCards.length > 0
        ? pl.unplayedDevCards.length
        : Math.max(0, pl.unplayedDevCount);
    return {
      ...pl,
      seatIndex: seat,
      persistentId: PLAYER_PERSISTENT_IDS[seat]!,
      resources,
      resourceCount,
      unplayedDevCount,
      harbors,
      longestRoadLength: lrEval.lengthsByPlayer[idx]!,
      hasLongestRoad,
      hasLargestArmy,
      publicVictoryPoints: computePublicVictoryPoints(
        pl.outpostsBuilt,
        pl.citiesBuilt,
        hasLongestRoad,
        hasLargestArmy,
      ),
    };
  });

  const devDeckRemaining =
    state.devDeck.length > 0 ? state.devDeck.length : Math.max(0, state.devDeckRemaining);

  return {
    ...state,
    rngState: state.rngState >>> 0,
    bank: createResourceCounts(state.bank),
    devDeckRemaining,
    longestRoadOwner: lrEval.owner,
    longestRoadLength: lrEval.length,
    players,
    publicHistory: state.publicHistory ?? [],
  };
}
