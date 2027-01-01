/**
 * Fast, fair, zero-DOM heuristic bot and Day-1 AI Coach baseline for
 * Isles of Casco.
 *
 * Strictly obeys the information boundary: inspects ONLY public board state
 * plus the acting seat's own hand/unplayed Dev cards (never peeks at opponent
 * hands, opponent hidden Dev cards, or `devDeck`).
 */

import { getActingPlayerIndex, getLegalActions } from './actions';
import {
  CATAN_BOARD_TOPOLOGY,
  computePlayerLongestRoad,
  evaluateLongestRoadAward,
} from './board';
import {
  BUILD_COSTS,
  getNumberTokenPips,
  hasResources,
  LARGEST_ARMY_MIN_KNIGHTS,
  LONGEST_ROAD_MIN_LENGTH,
  subtractResources,
  totalResources,
} from './catalog';
import {
  computeTotalVictoryPoints,
  getMaritimeTradeRate,
  obeysDistanceRule,
} from './invariants';
import { RESOURCE_IDS } from './persistentIds';
import { nextInt } from './rng';
import type {
  CatanAction,
  CatanGameState,
  PlayerIndex,
  ResourceCounts,
  ResourceId,
} from './types';

export interface HeuristicActionRecommendation {
  readonly action: CatanAction;
  readonly score: number;
  readonly reason: string;
}

// ---------------------------------------------------------------------------
// Internal Tactical Evaluators (Public Info + Own Seat Only)
// ---------------------------------------------------------------------------

function vertexProductionProfile(
  state: CatanGameState,
  vertexIndex: number,
): {
  readonly totalPips: number;
  readonly byResource: ResourceCounts;
  readonly distinctResources: number;
  readonly distinctNumbers: number;
  readonly harborBonus: number;
} {
  const vTopo = CATAN_BOARD_TOPOLOGY.vertices[vertexIndex]!;
  let totalPips = 0;
  const counts: Record<ResourceId, number> = {
    timber: 0,
    granite: 0,
    wool: 0,
    wheat: 0,
    iron: 0,
  };
  const nums = new Set<number>();
  for (const hIdx of vTopo.adjacentHexIndices) {
    const hex = state.hexes[hIdx]!;
    if (hex.terrain === 'barren') continue;
    const pips = getNumberTokenPips(hex.numberToken);
    totalPips += pips;
    counts[hex.terrain] += pips;
    if (hex.numberToken !== null) {
      nums.add(hex.numberToken);
    }
  }
  let distinctResources = 0;
  for (const r of RESOURCE_IDS) {
    if (counts[r] > 0) distinctResources += 1;
  }
  let harborBonus = 0;
  if (vTopo.harborIndex !== null) {
    const harbor = state.harbors[vTopo.harborIndex]!;
    harborBonus = harbor.type === 'generic' ? 2.6 : 2.1;
  }
  return {
    totalPips,
    byResource: counts,
    distinctResources,
    distinctNumbers: nums.size,
    harborBonus,
  };
}

function playerPipProfile(
  state: CatanGameState,
  playerIndex: PlayerIndex,
): { readonly totalPips: number; readonly byResource: ResourceCounts } {
  const counts: Record<ResourceId, number> = {
    timber: 0,
    granite: 0,
    wool: 0,
    wheat: 0,
    iron: 0,
  };
  let totalPips = 0;
  for (let v = 0; v < state.vertices.length; v += 1) {
    const bld = state.vertices[v];
    if (bld === null || bld === undefined || bld.owner !== playerIndex) continue;
    const mult = bld.kind === 'port_city' ? 2 : 1;
    const vTopo = CATAN_BOARD_TOPOLOGY.vertices[v]!;
    for (const hIdx of vTopo.adjacentHexIndices) {
      const hex = state.hexes[hIdx]!;
      if (hex.terrain === 'barren') continue;
      const pips = getNumberTokenPips(hex.numberToken) * mult;
      counts[hex.terrain] += pips;
      totalPips += pips;
    }
  }
  return { totalPips, byResource: counts };
}

function scoreResourceNeed(
  hand: ResourceCounts,
  pips: ResourceCounts,
  resource: ResourceId,
  hasOutpostsLeft: boolean,
  hasCitiesLeft: boolean,
): number {
  let need = 1.0;
  if (hand[resource] === 0) need += 1.4;
  else if (hand[resource] >= 3) need -= 0.7;

  // Favor wheat/iron when upgrading cities; timber/granite when expanding
  if (hasCitiesLeft && (resource === 'wheat' || resource === 'iron')) {
    need += 0.9;
  }
  if (hasOutpostsLeft && (resource === 'timber' || resource === 'granite')) {
    need += 0.7;
  }
  if (pips[resource] === 0) {
    need += 0.8;
  }
  return need;
}

function countImmediateBuildsAffordable(hand: ResourceCounts): number {
  let score = 0;
  if (hasResources(hand, BUILD_COSTS.port_city)) score += 6.0;
  if (hasResources(hand, BUILD_COSTS.outpost)) score += 4.5;
  if (hasResources(hand, BUILD_COSTS.dev_card)) score += 2.2;
  if (hasResources(hand, BUILD_COSTS.road)) score += 1.5;
  return score;
}

function evaluateHexRobberThreat(
  state: CatanGameState,
  hexIndex: number,
  actorIndex: PlayerIndex,
): { readonly score: number; readonly blocksOwn: boolean; readonly hitsLeader: boolean } {
  const hex = state.hexes[hexIndex]!;
  const pips = getNumberTokenPips(hex.numberToken);
  if (hex.terrain === 'barren' || pips === 0) {
    return { score: -2.0, blocksOwn: false, hitsLeader: false };
  }

  let maxOppVp = 0;
  for (let p = 0; p < state.playerCount; p += 1) {
    if (p !== actorIndex) {
      maxOppVp = Math.max(maxOppVp, state.players[p]!.publicVictoryPoints);
    }
  }

  const hTopo = CATAN_BOARD_TOPOLOGY.hexes[hexIndex]!;
  let ownPenalty = 0;
  let oppGain = 0;
  let blocksOwn = false;
  let hitsLeader = false;
  let stealableOpps = 0;
  const seenOpps = new Set<PlayerIndex>();

  for (const vIdx of hTopo.vertexIndices) {
    const bld = state.vertices[vIdx];
    if (bld === null || bld === undefined) continue;
    const weight = bld.kind === 'port_city' ? 2 : 1;
    if (bld.owner === actorIndex) {
      blocksOwn = true;
      ownPenalty += pips * weight * 3.5;
    } else {
      const opp = state.players[bld.owner]!;
      const leaderMult = opp.publicVictoryPoints >= maxOppVp && maxOppVp >= 4 ? 1.5 : 1.0;
      if (leaderMult > 1.0) hitsLeader = true;
      oppGain += pips * weight * leaderMult;
      if (!seenOpps.has(bld.owner) && opp.resourceCount > 0) {
        seenOpps.add(bld.owner);
        stealableOpps += 1;
      }
    }
  }

  return {
    score: oppGain + stealableOpps * 3.5 - ownPenalty,
    blocksOwn,
    hitsLeader,
  };
}

function estimatePublicProducedResource(state: CatanGameState, actorIndex: PlayerIndex): Record<ResourceId, number> {
  // Public-only card-counting estimate from recent `publicHistory` production entries
  const est: Record<ResourceId, number> = {
    timber: 0,
    granite: 0,
    wool: 0,
    wheat: 0,
    iron: 0,
  };
  for (const entry of state.publicHistory) {
    if (entry.kind === 'production') {
      for (let p = 0; p < state.playerCount; p += 1) {
        if (p === actorIndex) continue;
        const g = entry.gainedByPlayer[p];
        if (g === undefined) continue;
        for (const r of RESOURCE_IDS) {
          est[r] += g[r];
        }
      }
    } else if (entry.kind === 'harbor_monopoly') {
      est[entry.resource] = Math.max(0, est[entry.resource] - entry.totalStolen);
    } else if (entry.kind === 'discard' && entry.actorIndex !== actorIndex) {
      est[entry.resource] = Math.max(0, est[entry.resource] - 1);
    } else if (entry.kind === 'build' && !entry.free && entry.actorIndex !== actorIndex) {
      const cost = BUILD_COSTS[entry.structure];
      for (const r of RESOURCE_IDS) {
        est[r] = Math.max(0, est[r] - cost[r]);
      }
    }
  }
  return est;
}

// ---------------------------------------------------------------------------
// Action Scoring & Ranking
// ---------------------------------------------------------------------------

export function rankHeuristicActions(
  state: CatanGameState,
  seatIndex?: PlayerIndex,
): readonly HeuristicActionRecommendation[] {
  const actor = seatIndex ?? getActingPlayerIndex(state);
  const legal = getLegalActions(state, { includeDomesticTrades: false });
  if (legal.length === 0) {
    return [];
  }

  const player = state.players[actor]!;
  const myTotalVp = computeTotalVictoryPoints(state, actor);
  let cachedMyPips: { readonly totalPips: number; readonly byResource: ResourceCounts } | null = null;
  const getMyPips = (): { readonly totalPips: number; readonly byResource: ResourceCounts } => {
    if (cachedMyPips === null) {
      cachedMyPips = playerPipProfile(state, actor);
    }
    return cachedMyPips;
  };

  const scored: HeuristicActionRecommendation[] = legal.map((action) => {
    switch (action.type) {
      case 'place_setup_outpost': {
        const prof = vertexProductionProfile(state, action.vertexIndex);
        let diversityBonus = prof.distinctResources * 2.2 + prof.distinctNumbers * 0.9;
        // In Round 2, reward filling missing resource types!
        const myPips = getMyPips();
        let missingFill = 0;
        for (const r of RESOURCE_IDS) {
          if (myPips.byResource[r] === 0 && prof.byResource[r] > 0) {
            missingFill += r === 'wheat' || r === 'granite' || r === 'timber' ? 2.4 : 1.6;
          }
        }
        const score = prof.totalPips * 1.45 + diversityBonus + missingFill + prof.harborBonus;
        return {
          action,
          score,
          reason: `${String(prof.totalPips)} pips across ${String(prof.distinctResources)} resources`,
        };
      }

      case 'place_setup_road': {
        // Point road toward open high-pip expansion vertices
        const [v0, v1] = CATAN_BOARD_TOPOLOGY.edges[action.edgeIndex]!.vertices;
        const prompt = state.promptQueue[0];
        const anchor = prompt?.kind === 'setup_road' ? prompt.anchorVertex : v0;
        const target = v0 === anchor ? v1 : v0;
        let bestNext = 0;
        const targetTopo = CATAN_BOARD_TOPOLOGY.vertices[target]!;
        for (const nextV of targetTopo.adjacentVertexIndices) {
          if (nextV !== anchor && obeysDistanceRule(state.vertices, nextV)) {
            const prof = vertexProductionProfile(state, nextV);
            bestNext = Math.max(bestNext, prof.totalPips + prof.harborBonus);
          }
        }
        const isInterior = !CATAN_BOARD_TOPOLOGY.edges[action.edgeIndex]!.isCoastal ? 0.6 : 0;
        return {
          action,
          score: bestNext + isInterior,
          reason: 'Points toward high-yield expansion site',
        };
      }

      case 'roll_dice':
        return { action, score: 10.0, reason: 'Roll 2d6 to harvest resources' };

      case 'discard_resource': {
        // Discard least-needed resource while preserving closest build
        const after = { ...player.resources, [action.resource]: player.resources[action.resource] - 1 };
        const keepBuilds = countImmediateBuildsAffordable(after);
        const need = scoreResourceNeed(
          player.resources,
          getMyPips().byResource,
          action.resource,
          player.outpostsBuilt < 5,
          player.citiesBuilt < 4,
        );
        const excessBonus = player.resources[action.resource] >= 3 ? 2.0 : 0;
        return {
          action,
          score: keepBuilds * 2.0 - need * 1.6 + excessBonus,
          reason: `Preserve build equity by dropping surplus ${action.resource}`,
        };
      }

      case 'move_robber': {
        const evalHex = evaluateHexRobberThreat(state, action.hexIndex, actor);
        return {
          action,
          score: evalHex.score,
          reason: evalHex.hitsLeader
            ? 'Blocks leader high-pip hex and enables steal'
            : evalHex.blocksOwn
              ? 'Avoid blocking own production'
              : 'Disrupts rival resource production',
        };
      }

      case 'steal_resource': {
        const victim = state.players[action.victimIndex]!;
        if (victim.resourceCount === 0) {
          return {
            action,
            score: -100,
            reason: `${victim.displayName} holds 0 resource cards`,
          };
        }
        const score = victim.publicVictoryPoints * 3.0 + Math.min(victim.resourceCount, 7) * 0.5;
        return {
          action,
          score,
          reason: `Steal from ${victim.displayName} (${String(victim.publicVictoryPoints)} public VP)`,
        };
      }

      case 'build_city': {
        const prof = vertexProductionProfile(state, action.vertexIndex);
        const winsNow = myTotalVp + 1 >= state.victoryPointsToWin ? 1000 : 0;
        return {
          action,
          score: winsNow + 65 + prof.totalPips * 2.1,
          reason:
            winsNow > 0
              ? 'Upgrades Port City for immediate 10 VP victory'
              : `Upgrades to Port City (+1 VP, +${String(prof.totalPips)} pips)`,
        };
      }

      case 'build_outpost': {
        const prof = vertexProductionProfile(state, action.vertexIndex);
        // Check if this outpost also splits an opponent's Longest Trade Route!
        const nextVerts = [...state.vertices];
        nextVerts[action.vertexIndex] = { owner: actor, kind: 'outpost' };
        const lrAfter = evaluateLongestRoadAward(
          nextVerts,
          state.edges,
          state.playerCount,
          state.longestRoadOwner,
        );
        const lrSwing =
          (lrAfter.owner === actor ? 2 : 0) - (player.hasLongestRoad ? 2 : 0);
        const splitOppBonus =
          state.longestRoadOwner !== null &&
          state.longestRoadOwner !== actor &&
          lrAfter.owner !== state.longestRoadOwner
            ? 14
            : 0;
        const vpGain = 1 + lrSwing;
        const winsNow = myTotalVp + vpGain >= state.victoryPointsToWin ? 1000 : 0;
        return {
          action,
          score: winsNow + 55 + prof.totalPips * 1.9 + prof.harborBonus * 2.5 + splitOppBonus,
          reason:
            winsNow > 0
              ? 'Builds Outpost for immediate victory'
              : `Expands Outpost (+1 VP, +${String(prof.totalPips)} pips)`,
        };
      }

      case 'build_road':
      case 'place_road_building_road': {
        const isFree = action.type === 'place_road_building_road';
        let newActorRoadLen = player.longestRoadLength;
        if (player.roadsBuilt >= 3) {
          const nextEdges = [...state.edges];
          nextEdges[action.edgeIndex] = actor;
          newActorRoadLen = computePlayerLongestRoad(state.vertices, nextEdges, actor);
        } else {
          newActorRoadLen = player.longestRoadLength + 1;
        }
        const gainsLr =
          !player.hasLongestRoad &&
          newActorRoadLen >= LONGEST_ROAD_MIN_LENGTH &&
          newActorRoadLen > state.longestRoadLength;
        const winsNow = gainsLr && myTotalVp + 2 >= state.victoryPointsToWin ? 1000 : 0;

        const [v0, v1] = CATAN_BOARD_TOPOLOGY.edges[action.edgeIndex]!.vertices;
        let unlocksOutpostBonus = 0;
        for (const v of [v0, v1]) {
          if (obeysDistanceRule(state.vertices, v)) {
            const prof = vertexProductionProfile(state, v);
            unlocksOutpostBonus = Math.max(unlocksOutpostBonus, prof.totalPips * 1.4 + prof.harborBonus * 2.0);
          }
        }
        const lengthGain = Math.max(0, newActorRoadLen - player.longestRoadLength);
        const lrRaceBonus =
          gainsLr
            ? 48
            : newActorRoadLen >= LONGEST_ROAD_MIN_LENGTH - 1
              ? lengthGain * 8
              : lengthGain * 3;
        const base = isFree ? 25 : 12;
        return {
          action,
          score: winsNow + base + lrRaceBonus + unlocksOutpostBonus,
          reason:
            winsNow > 0
              ? 'Claims Longest Trade Route for immediate victory'
              : gainsLr
                ? 'Claims Longest Trade Route (+2 VP)'
                : 'Extends trade route toward open Outpost spot',
        };
      }

      case 'buy_dev_card': {
        const bonus = myTotalVp >= 7 ? 38 : 26;
        return {
          action,
          score: bonus,
          reason: 'Buys Development Card for VP / Coast Guard pressure',
        };
      }

      case 'play_coast_guard': {
        const wouldClaimArmy =
          !player.hasLargestArmy &&
          player.playedKnights + 1 >= LARGEST_ARMY_MIN_KNIGHTS &&
          player.playedKnights + 1 > state.largestArmySize;
        const winsNow = wouldClaimArmy && myTotalVp + 2 >= state.victoryPointsToWin ? 1000 : 0;
        // High priority pre-roll if Brigand is blocking our own hex!
        const robberBlocksMe = CATAN_BOARD_TOPOLOGY.hexes[state.robberHexIndex]!.vertexIndices.some(
          (v) => state.vertices[v]?.owner === actor,
        );
        const score =
          winsNow +
          (wouldClaimArmy ? 52 : 0) +
          (robberBlocksMe && state.phase === 'pre_roll' ? 35 : 18);
        return {
          action,
          score,
          reason:
            winsNow > 0
              ? 'Claims Largest Watch for immediate victory'
              : robberBlocksMe
                ? 'Clears Brigand off own producing hex'
                : 'Advances toward Largest Watch and disrupts leader',
        };
      }

      case 'play_road_works':
        return {
          action,
          score: player.roadsBuilt <= 13 ? 34 : 15,
          reason: 'Builds 2 free Timber Roads for expansion or Longest Trade Route',
        };

      case 'play_bountiful_catch':
        return {
          action,
          score: 36,
          reason: 'Draws 2 chosen resources from Bank to complete next build',
        };

      case 'take_year_of_plenty_resource': {
        const after = { ...player.resources, [action.resource]: player.resources[action.resource] + 1 };
        const buildScore = countImmediateBuildsAffordable(after);
        const need = scoreResourceNeed(
          player.resources,
          getMyPips().byResource,
          action.resource,
          player.outpostsBuilt < 5,
          player.citiesBuilt < 4,
        );
        return {
          action,
          score: buildScore * 4.0 + need * 2.0,
          reason: `Takes ${action.resource} toward immediate build`,
        };
      }

      case 'play_harbor_monopoly': {
        const est = estimatePublicProducedResource(state, actor);
        const estGain = est[action.resource];
        const score = estGain >= 2 ? 32 + estGain * 5.0 : 8 + estGain * 2.0;
        return {
          action,
          score,
          reason: `Monopolizes ${action.resource} (est. ~${String(estGain)} in rival hands)`,
        };
      }

      case 'maritime_trade': {
        const rate = getMaritimeTradeRate(state, actor, action.giveResource);
        const after = {
          ...player.resources,
          [action.giveResource]: player.resources[action.giveResource] - rate,
          [action.receiveResource]: player.resources[action.receiveResource] + 1,
        };
        const beforeBuild = countImmediateBuildsAffordable(player.resources);
        const afterBuild = countImmediateBuildsAffordable(after);
        const unlocksBuild = afterBuild > beforeBuild;
        const dropDanger = player.resourceCount > 7 ? 6 : 0;
        const score = unlocksBuild
          ? 24 + (afterBuild - beforeBuild) * 5.0 - rate * 1.5 + dropDanger
          : dropDanger - rate * 2.0;
        return {
          action,
          score,
          reason: unlocksBuild
            ? `${String(rate)}:1 maritime trade unlocks immediate build`
            : `${String(rate)}:1 maritime trade converts excess ${action.giveResource}`,
        };
      }

      case 'accept_trade': {
        const prompt = state.promptQueue[0];
        if (prompt?.kind !== 'trade_response') {
          return { action, score: -10, reason: 'No active trade' };
        }
        const proposer = state.players[prompt.offer.proposerIndex]!;
        if (proposer.publicVictoryPoints >= state.victoryPointsToWin - 2) {
          return { action, score: -25, reason: 'Avoid feeding a player near victory' };
        }
        const after = subtractResources(
          {
            timber: player.resources.timber + prompt.offer.give.timber,
            granite: player.resources.granite + prompt.offer.give.granite,
            wool: player.resources.wool + prompt.offer.give.wool,
            wheat: player.resources.wheat + prompt.offer.give.wheat,
            iron: player.resources.iron + prompt.offer.give.iron,
          },
          prompt.offer.want,
        );
        const gain = countImmediateBuildsAffordable(after) - countImmediateBuildsAffordable(player.resources);
        const cardDelta = totalResources(prompt.offer.give) - totalResources(prompt.offer.want);
        return {
          action,
          score: gain * 5.0 + cardDelta * 3.0,
          reason: gain > 0 ? 'Trade unlocks an immediate build' : 'Evaluates trade equity',
        };
      }

      case 'decline_trade':
        return { action, score: 1.5, reason: 'Hold resources unless trade is clearly favorable' };

      case 'confirm_trade':
        return { action, score: 8.0, reason: 'Complete agreed domestic trade' };

      case 'cancel_trade':
        return { action, score: 0.0, reason: 'Cancel domestic trade' };

      case 'end_turn':
        return { action, score: 4.0, reason: 'End turn cleanly and preserve hand' };

      default:
        return { action, score: -5.0, reason: 'Fallback action' };
    }
  });

  scored.sort((a, b) => b.score - a.score);
  return scored;
}

/**
 * Choose the strongest deterministic heuristic action for the acting player.
 * If `rngState` is provided, breaks near-ties (`within 0.15 score`) uniformly
 * using Mulberry32 so bot games stay varied without sacrificing strength.
 */
export function chooseHeuristicAction(
  state: CatanGameState,
  seatIndex?: PlayerIndex,
  rngState?: number,
): CatanAction {
  const ranked = rankHeuristicActions(state, seatIndex);
  if (ranked.length === 0) {
    throw new Error(`No legal actions available in phase ${state.phase}`);
  }
  const bestScore = ranked[0]!.score;
  if (rngState === undefined) {
    return ranked[0]!.action;
  }
  const nearTies = ranked.filter((item) => bestScore - item.score <= 0.15);
  if (nearTies.length <= 1) {
    return ranked[0]!.action;
  }
  const pick = nextInt(rngState, nearTies.length);
  return nearTies[pick.value]!.action;
}

/**
 * Estimate fair public-info win probabilities across all seats (sums to 1.0)
 * for the Day-1 AI Coach HUD until GH200 neural value heads are exported.
 */
export function estimateWinProbabilities(state: CatanGameState): readonly number[] {
  if (state.outcome.status === 'won') {
    const winnerIndex = state.outcome.winnerIndex;
    return state.players.map((_, i) => (i === winnerIndex ? 1 : 0));
  }

  const logits: number[] = [];
  for (let p = 0; p < state.playerCount; p += 1) {
    const pl = state.players[p]!;
    const pips = playerPipProfile(state, p as PlayerIndex).totalPips;
    const score =
      pl.publicVictoryPoints * 0.55 +
      pips * 0.045 +
      pl.unplayedDevCount * 0.22 +
      Math.min(pl.resourceCount, 7) * 0.06 +
      pl.harbors.length * 0.15 +
      (p === state.activePlayerIndex ? 0.12 : 0);
    logits.push(score);
  }

  const maxLogit = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}
