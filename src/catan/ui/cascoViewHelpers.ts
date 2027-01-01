/**
 * The bridge between the rules engine and everything that is drawn. It turns a game state into board props, legal
 * actions into places to press, and events into words and effects. Nothing here changes a game.
 *
 * What a seat holds in secret is read in one way only: through the viewer's own seat.
 */
import { totalResources } from '../engine/catalog';
import { CATAN_BOARD_TOPOLOGY } from '../engine/board';
import { countPlayerVpDevCards } from '../engine/invariants';
import { DEV_CARD_DISPLAY, HARBOR_DISPLAY_NAMES, RESOURCE_DISPLAY, RESOURCE_IDS, TERRAIN_DISPLAY_NAMES } from '../engine/persistentIds';
import type {
  CatanAction, CatanDevCard, CatanEvent, CatanGameState, CatanPlayerState, CatanPublicHistoryEntry, HarborType, PlayerColorId, PlayerIndex, ResourceCounts,
} from '../engine/types';
import type { CascoPlayerColor } from '../assets/cascoArtwork';
import {
  CASCO_EDGE_GEOMETRY, CASCO_HEX_GEOMETRY, CASCO_VERTEX_GEOMETRY,
  type CascoBoardEdge, type CascoBoardHarbor, type CascoBoardHex, type CascoBoardVertex, type CascoBuildPreviewKind, type CascoCoachHighlight,
} from './CascoBoard';
import type { CascoVfxCue } from './CascoVfx';

/* ------------------------------------ View types ------------------------------------ */

export type CascoBuildMode = null | 'road' | 'outpost' | 'port_city' | 'monopoly';
export type CascoPlaybackSpeed = 'slow' | 'normal' | 'fast';
export type CascoTone = 'gold' | 'crimson' | 'emerald' | 'sea';
export interface CascoNotice { readonly title: string; readonly detail: string; readonly tone: CascoTone }

/** The inks of each tone: a bright one for dark iron, and a deep one for parchment. */
export const CASCO_TONE_INK: Readonly<Record<CascoTone, { readonly light: string; readonly deep: string; readonly ground: string }>> = {
  gold: { light: '#ffe08a', deep: '#7a5410', ground: 'linear-gradient(180deg,#45341a,#1c140a)' },
  crimson: { light: '#ff9ba3', deep: '#8d1f31', ground: 'linear-gradient(180deg,#4a1a24,#1d0a0f)' },
  emerald: { light: '#7fe0b4', deep: '#17604a', ground: 'linear-gradient(180deg,#173f31,#0a1a14)' },
  sea: { light: '#9fd6ec', deep: '#1f5d78', ground: 'linear-gradient(180deg,#173a4c,#0a1820)' },
};

export const PLAYER_COLOR_TO_ART: Readonly<Record<PlayerColorId, CascoPlayerColor>> = { crimson: 'crimson', navy: 'cobalt', ochre: 'amber', ivory: 'emerald' };

export function toArtColor(color: PlayerColorId): CascoPlayerColor {
  return PLAYER_COLOR_TO_ART[color];
}

/* ------------------------------------ Seats ------------------------------------ */

export const seatName = (state: CatanGameState, seat: PlayerIndex): string => state.players[seat]?.displayName ?? `Seat ${seat + 1}`;

export const seatColor = (state: CatanGameState, seat: PlayerIndex): CascoPlayerColor => toArtColor(state.players[seat]?.color ?? 'crimson');

export interface CascoOwnHand { readonly resources: ResourceCounts; readonly devCards: readonly CatanDevCard[]; readonly player: CatanPlayerState }

/** The one door to a private hand. It opens for the viewer's own seat, and for a watcher it stays shut. */
export function getOwnHand(state: CatanGameState, viewerSeat: PlayerIndex | null): CascoOwnHand | null {
  const player = viewerSeat === null ? undefined : state.players[viewerSeat];
  return player ? { resources: player.resources, devCards: player.unplayedDevCards, player } : null;
}

export interface CascoScore {
  /** What the whole table may know. Once the game is won it includes the winner's revealed Maritime Charters. */
  readonly shown: number;
  /** The viewer's own Maritime Charters, still secret. Zero on every other seat. */
  readonly hidden: number;
  readonly label: string;
}

export function getVisibleScore(state: CatanGameState, seat: PlayerIndex, viewerSeat: PlayerIndex | null): CascoScore {
  const open = state.players[seat]?.publicVictoryPoints ?? 0;
  const gameOver = state.outcome.status === 'won';
  const winner = gameOver && state.outcome.winnerIndex === seat;
  // On game end (5e Almanac p. 14), all seats' Maritime Charters are revealed publicly.
  const revealed = gameOver ? (winner ? state.outcome.revealedVpCards : countPlayerVpDevCards(state, seat)) : 0;
  const shown = open + revealed;
  const hidden = !gameOver && seat === viewerSeat ? countPlayerVpDevCards(state, seat) : 0;
  return { shown, hidden, label: hidden > 0 ? `${shown} (+${hidden} hidden)` : String(shown) };
}

export function phaseLabel(state: CatanGameState): string {
  switch (state.phase) {
    case 'setup_round_1': return 'Setup, Round 1';
    case 'setup_round_2': return 'Setup, Round 2';
    case 'pre_roll': return 'Roll the Dice';
    case 'main': return 'Trade & Build';
    case 'finished': return 'Game Over';
  }
}

/* ------------------------------------ Words ------------------------------------ */

const plural = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;

/** "2 Wheat, 1 Iron". An empty bundle reads as "nothing". */
export function formatBundle(bundle: ResourceCounts): string {
  const parts = RESOURCE_IDS.filter((r) => bundle[r] > 0).map((r) => `${bundle[r]} ${RESOURCE_DISPLAY[r].displayName}`);
  return parts.length ? parts.join(', ') : 'nothing';
}

export const harborPillLabel = (type: HarborType): string => (type === 'generic' ? '3:1' : `2:1 ${RESOURCE_DISPLAY[type].displayName}`);

function hexLabel(state: CatanGameState, index: number): string {
  const hex = state.hexes[index];
  if (!hex) return 'open sea';
  if (hex.terrain === 'barren') return TERRAIN_DISPLAY_NAMES.barren;
  const goods = RESOURCE_DISPLAY[hex.terrain].displayName;
  return hex.numberToken === null ? goods : `${goods} ${hex.numberToken}`;
}

const beside = (state: CatanGameState, hexes: readonly number[] | undefined): string => (hexes?.length ? hexes.map((h) => hexLabel(state, h)).join(', ') : 'open sea');
const atVertex = (state: CatanGameState, vertex: number): string => beside(state, CATAN_BOARD_TOPOLOGY.vertices[vertex]?.adjacentHexIndices);
const atEdge = (state: CatanGameState, edge: number): string => beside(state, CATAN_BOARD_TOPOLOGY.edges[edge]?.adjacentHexIndices);

export function describeCatanAction(action: CatanAction, state: CatanGameState): string {
  switch (action.type) {
    case 'place_setup_outpost': return `Found an Outpost by ${atVertex(state, action.vertexIndex)}`;
    case 'place_setup_road': return `Lay a Timber Road by ${atEdge(state, action.edgeIndex)}`;
    case 'roll_dice': return 'Roll the dice';
    case 'discard_resource': return `Discard 1 ${RESOURCE_DISPLAY[action.resource].displayName}`;
    case 'move_robber': return `Send the Brigand to ${hexLabel(state, action.hexIndex)}`;
    case 'steal_resource': return `Steal from ${seatName(state, action.victimIndex)}`;
    case 'maritime_trade': return `Trade ${RESOURCE_DISPLAY[action.giveResource].displayName} to the Bank for ${RESOURCE_DISPLAY[action.receiveResource].displayName}`;
    case 'propose_trade': {
      const target = action.targetPlayerIndex ?? null;
      return `Offer ${formatBundle(action.give)} for ${formatBundle(action.want)}${target === null ? '' : ` to ${seatName(state, target)}`}`;
    }
    case 'accept_trade': return 'Accept the trade';
    case 'decline_trade': return 'Decline the trade';
    // The engine keeps a counter in the proposer's terms, so what the responder hands over is `want`.
    case 'counter_trade': return `Counter: give ${formatBundle(action.want)} for ${formatBundle(action.give)}`;
    case 'confirm_trade': return `Trade with ${seatName(state, action.partnerIndex)}`;
    case 'cancel_trade': return 'Cancel the offer';
    case 'build_road': return `Build a Timber Road by ${atEdge(state, action.edgeIndex)}`;
    case 'build_outpost': return `Build an Outpost by ${atVertex(state, action.vertexIndex)}`;
    case 'build_city': return `Raise a Port City by ${atVertex(state, action.vertexIndex)}`;
    case 'buy_dev_card': return 'Buy a Development Card';
    case 'play_coast_guard': return 'Play Coast Guard';
    case 'play_road_works': return 'Play Road Works';
    case 'place_road_building_road': return `Lay a free Timber Road by ${atEdge(state, action.edgeIndex)}`;
    case 'play_bountiful_catch': return 'Play Bountiful Catch';
    case 'take_year_of_plenty_resource': return `Take 1 ${RESOURCE_DISPLAY[action.resource].displayName} from the Bank`;
    case 'play_harbor_monopoly': return `Play Harbor Monopoly on ${RESOURCE_DISPLAY[action.resource].displayName}`;
    case 'end_turn': return 'End the turn';
  }
}

const notice = (tone: CascoTone, title: string, detail: string): CascoNotice => ({ title, detail, tone });

function describeHarvest(state: CatanGameState, sum: number, totals: readonly ResourceCounts[]): CascoNotice {
  const gains = state.players.flatMap((p) => {
    const won = totals[p.seatIndex];
    return won && totalResources(won) > 0 ? [`${p.displayName}: ${formatBundle(won)}`] : [];
  });
  return gains.length ? notice('emerald', `The ${sum} hexes pay out`, gains.join(' · ')) : notice('sea', `The ${sum} hexes pay nobody`, 'No Outpost or Port City stands beside a producing hex.');
}

const PIECE_NAME = { road: 'a Timber Road', outpost: 'an Outpost', port_city: 'a Port City' } as const;

/**
 * Two events carry a secret: which card was stolen, and which Development Card was bought. Each is told only to a
 * `viewerSeat` that is party to it, so a state that was never redacted still gives nothing away.
 */
export function describeCatanEvent(event: CatanEvent, state: CatanGameState, viewerSeat: PlayerIndex | null = null): CascoNotice {
  const name = (seat: PlayerIndex): string => seatName(state, seat);
  switch (event.type) {
    case 'game_started': return notice('gold', 'The Isles of Casco await', `${event.playerCount} captains set out. The first to ${state.victoryPointsToWin} Victory Points wins.`);
    case 'setup_outpost_placed': return notice('gold', `${name(event.playerIndex)} founds an Outpost`, totalResources(event.startingResources) > 0 ? `It starts with ${formatBundle(event.startingResources)}.` : `It stands by ${atVertex(state, event.vertexIndex)}.`);
    case 'setup_road_placed': return notice('gold', `${name(event.playerIndex)} lays a first Timber Road`, `It runs by ${atEdge(state, event.edgeIndex)}.`);
    case 'dice_rolled': return notice(event.sum === 7 ? 'crimson' : 'gold', `${name(event.playerIndex)} rolls ${event.sum}`, event.sum === 7 ? 'The Brigand stirs, and no hex produces.' : `${event.die1} and ${event.die2}. Every ${event.sum} hex now produces.`);
    case 'resources_produced': {
      const told = describeHarvest(state, event.sum, event.totalsByPlayer);
      const short = event.shortages.map((s) => RESOURCE_DISPLAY[s.resource].displayName);
      return short.length ? { ...told, detail: `${told.detail} The Bank ran short of ${short.join(' and ')}.` } : told;
    }
    case 'seven_rolled': return notice('crimson', 'Seven! The Brigand stalks the isles', event.discardQueue.length ? `Over the limit: ${event.discardQueue.map((d) => `${name(d.playerIndex)} discards ${d.count}`).join(', ')}.` : 'No hand is over 7 cards, so nobody discards.');
    case 'resource_discarded': return notice('crimson', `${name(event.playerIndex)} discards 1 ${RESOURCE_DISPLAY[event.resource].displayName}`, event.remaining > 0 ? `${event.remaining} more to go.` : 'That settles the debt.');
    case 'robber_moved': return notice('crimson', `${name(event.playerIndex)} moves the Brigand`, `${hexLabel(state, event.toHexIndex)} now produces nothing.`);
    case 'robber_stole': {
      const party = viewerSeat !== null && (viewerSeat === event.thiefIndex || viewerSeat === event.victimIndex);
      const loot = party && event.stolenResource !== null ? `1 ${RESOURCE_DISPLAY[event.stolenResource].displayName} changed hands.` : 'One card changed hands, unseen.';
      return notice('crimson', `${name(event.thiefIndex)} steals from ${name(event.victimIndex)}`, loot);
    }
    case 'maritime_trade_completed': return notice('sea', `${name(event.playerIndex)} trades with the Bank`, `${event.giveAmount} ${RESOURCE_DISPLAY[event.giveResource].displayName} for ${event.receiveAmount} ${RESOURCE_DISPLAY[event.receiveResource].displayName}.`);
    case 'trade_proposed': return notice('sea', `${name(event.proposerIndex)} offers a trade`, `${formatBundle(event.give)} for ${formatBundle(event.want)}, ${event.targetPlayerIndex === null ? 'open to all' : `to ${name(event.targetPlayerIndex)}`}.`);
    case 'trade_responded':
      if (event.status === 'accepted') return notice('emerald', `${name(event.responderIndex)} accepts`, `Ready to give ${formatBundle(event.want)} for ${formatBundle(event.give)}.`);
      if (event.status === 'declined') return notice('sea', `${name(event.responderIndex)} declines`, 'No deal from that harbor.');
      return notice('gold', `${name(event.responderIndex)} counters`, `Would give ${formatBundle(event.want)} for ${formatBundle(event.give)}.`);
    case 'trade_completed': return notice('emerald', `${name(event.proposerIndex)} and ${name(event.partnerIndex)} trade`, `${formatBundle(event.give)} for ${formatBundle(event.want)}.`);
    case 'trade_cancelled': return notice('sea', 'The trade falls through', event.reason === 'all_declined' ? 'Nobody took the offer.' : `${name(event.proposerIndex)} withdrew it.`);
    case 'road_built': return notice('gold', `${name(event.playerIndex)} builds a Timber Road`, event.free ? 'Laid free by Road Works.' : `It runs by ${atEdge(state, event.edgeIndex)}.`);
    case 'outpost_built': return notice('gold', `${name(event.playerIndex)} builds an Outpost`, event.harborGained === null ? `+1 Victory Point, by ${atVertex(state, event.vertexIndex)}.` : `+1 Victory Point, and the ${HARBOR_DISPLAY_NAMES[event.harborGained]}.`);
    case 'city_built': return notice('gold', `${name(event.playerIndex)} raises a Port City`, `Worth 2 Victory Points, by ${atVertex(state, event.vertexIndex)}. It collects double.`);
    case 'dev_card_bought': {
      const mine = event.playerIndex === viewerSeat && event.cardType !== null ? `You drew ${DEV_CARD_DISPLAY[event.cardType].displayName}. ` : '';
      return notice('sea', `${name(event.playerIndex)} buys a Development Card`, `${mine}${plural(event.devDeckRemaining, 'card')} left in the deck.`);
    }
    case 'dev_card_played': return notice('gold', `${name(event.playerIndex)} plays ${DEV_CARD_DISPLAY[event.cardType].displayName}`, DEV_CARD_DISPLAY[event.cardType].shortDescription);
    case 'year_of_plenty_taken': return notice('emerald', `${name(event.playerIndex)} takes 1 ${RESOURCE_DISPLAY[event.resource].displayName}`, event.picksRemaining > 0 ? `${event.picksRemaining} more from the Bank.` : 'The catch is landed.');
    case 'harbor_monopoly_resolved': return notice('crimson', `${name(event.playerIndex)} claims all ${RESOURCE_DISPLAY[event.resource].displayName}`, event.totalStolen > 0 ? `${event.fromPlayers.filter((f) => f.count > 0).map((f) => `${name(f.playerIndex)} gives ${f.count}`).join(', ')}.` : 'No rival held any.');
    case 'longest_road_changed': return event.newOwner === null ? notice('sea', 'The Longest Trade Route is unclaimed', 'No captain holds a clear lead of 5 roads or more.') : notice('gold', `${name(event.newOwner)} holds the Longest Trade Route`, `${event.newLength} roads in a row. +2 Victory Points.`);
    case 'largest_army_changed': return event.newOwner === null ? notice('sea', 'The Largest Watch is unclaimed', 'No captain has played 3 Coast Guard cards.') : notice('gold', `${name(event.newOwner)} commands the Largest Watch`, `${event.newSize} Coast Guard cards played. +2 Victory Points.`);
    case 'turn_ended': return notice('sea', `${name(event.nextPlayerIndex)} takes the helm`, `Turn ${event.nextTurnNumber} begins.`);
    case 'victory': return notice('gold', `${name(event.winnerIndex)} wins the Isles of Casco`, `${event.totalVictoryPoints} Victory Points${event.revealedVpCards > 0 ? `, ${plural(event.revealedVpCards, 'Maritime Charter')} revealed` : ''}.`);
  }
}

export function describePublicHistoryEntry(entry: CatanPublicHistoryEntry, state: CatanGameState): CascoNotice {
  const actor = seatName(state, entry.actorIndex);
  switch (entry.kind) {
    case 'roll': return notice(entry.sum === 7 ? 'crimson' : 'gold', `${actor} rolled ${entry.sum}`, entry.sum === 7 ? 'The Brigand was loosed.' : `${entry.die1} and ${entry.die2}.`);
    case 'production': return describeHarvest(state, entry.sum, entry.gainedByPlayer);
    case 'discard': return notice('crimson', `${actor} discarded`, `1 ${RESOURCE_DISPLAY[entry.resource].displayName} back to the Bank.`);
    case 'robber_move': return notice('crimson', `${actor} moved the Brigand`, `To ${hexLabel(state, entry.toHexIndex)}.`);
    case 'robber_steal': return notice('crimson', `${actor} stole a card`, `From ${seatName(state, entry.victimIndex)}.`);
    case 'maritime_trade': return notice('sea', `${actor} traded with the Bank`, `${entry.giveAmount} ${RESOURCE_DISPLAY[entry.giveResource].displayName} for 1 ${RESOURCE_DISPLAY[entry.receiveResource].displayName}.`);
    case 'domestic_trade': return notice('emerald', `${actor} traded with ${seatName(state, entry.partnerIndex)}`, `${formatBundle(entry.give)} for ${formatBundle(entry.want)}.`);
    case 'build': return notice('gold', `${actor} built ${PIECE_NAME[entry.structure]}`, `${entry.free ? 'Free, by' : 'By'} ${entry.structure === 'road' ? atEdge(state, entry.targetIndex) : atVertex(state, entry.targetIndex)}.`);
    case 'buy_dev_card': return notice('sea', `${actor} bought a Development Card`, 'Its face stays hidden.');
    case 'play_dev_card': return notice('gold', `${actor} played ${DEV_CARD_DISPLAY[entry.cardType].displayName}`, DEV_CARD_DISPLAY[entry.cardType].shortDescription);
    case 'year_of_plenty': return notice('emerald', `${actor} took 1 ${RESOURCE_DISPLAY[entry.resource].displayName}`, 'Bountiful Catch, from the Bank.');
    case 'harbor_monopoly': return notice('crimson', `${actor} claimed all ${RESOURCE_DISPLAY[entry.resource].displayName}`, `${plural(entry.totalStolen, 'card')} taken from rivals.`);
    case 'victory': return notice('gold', `${actor} won the game`, `${entry.totalVictoryPoints} Victory Points.`);
  }
}

/* ------------------------------------ The board ------------------------------------ */

/**
 * One longest trail of a seat's roads, by the same rules as the engine's own count: no road twice, corners may repeat,
 * and a rival's building ends the trail. It stops at the first trail of the length the engine has already settled.
 */
function longestTrail(state: CatanGameState, seat: PlayerIndex, length: number): ReadonlySet<number> {
  const trail: number[] = [];
  const walk = (vertex: number): boolean => {
    if (trail.length >= length) return true;
    const building = state.vertices[vertex];
    if (trail.length > 0 && building && building.owner !== seat) return false;
    for (const edge of CATAN_BOARD_TOPOLOGY.vertices[vertex]!.incidentEdgeIndices) {
      if (state.edges[edge] !== seat || trail.includes(edge)) continue;
      const [a, b] = CATAN_BOARD_TOPOLOGY.edges[edge]!.vertices;
      trail.push(edge);
      if (walk(a === vertex ? b : a)) return true;
      trail.pop();
    }
    return false;
  };
  return new Set(length > 0 && CATAN_BOARD_TOPOLOGY.vertices.some((v) => walk(v.index)) ? trail : []);
}

export interface CascoMappedBoard {
  readonly hexes: readonly CascoBoardHex[];
  readonly robberHexIndex: number;
  readonly harbors: readonly CascoBoardHarbor[];
  readonly vertices: readonly CascoBoardVertex[];
  readonly edges: readonly CascoBoardEdge[];
}

export function mapStateToBoardProps(state: CatanGameState, viewerSeat: PlayerIndex | null): CascoMappedBoard {
  const own = viewerSeat === null ? null : seatColor(state, viewerSeat);
  const holder = state.longestRoadOwner;
  const route = holder === null ? null : longestTrail(state, holder, state.longestRoadLength);
  return {
    hexes: state.hexes.map(({ index, terrain, numberToken }) => ({ index, terrain, numberToken })),
    robberHexIndex: state.robberHexIndex,
    harbors: state.harbors.map((h) => ({ index: h.index, kind: h.type, ownedColor: own !== null && h.vertices.some((v) => state.vertices[v]?.owner === viewerSeat) ? own : null })),
    vertices: state.vertices.map((b, index) => ({ index, ownerColor: b ? seatColor(state, b.owner) : null, building: b ? b.kind : 'none' })),
    edges: state.edges.map((owner, index) => ({ index, ownerColor: owner === null ? null : seatColor(state, owner), isLongestRoute: route?.has(index) ?? false })),
  };
}

export interface CascoInteractiveTargets {
  readonly clickableVertices: Set<number>;
  readonly clickableEdges: Set<number>;
  readonly clickableHexes: Set<number>;
  readonly buildPreviewKind: CascoBuildPreviewKind;
  /** The exact legal action behind a lit place, or null where nothing is lit. */
  readonly onPickVertexAction: (vertexIndex: number) => CatanAction | null;
  readonly onPickEdgeAction: (edgeIndex: number) => CatanAction | null;
  readonly onPickHexAction: (hexIndex: number) => CatanAction | null;
}

/** Setup, Road Works and the Brigand light the board by themselves. Building waits for its own mode. */
export function extractInteractiveTargets(state: CatanGameState, legalActions: readonly CatanAction[], buildMode: CascoBuildMode, canAct: boolean): CascoInteractiveTargets {
  const vertices = new Map<number, CatanAction>();
  const edges = new Map<number, CatanAction>();
  const hexes = new Map<number, CatanAction>();
  if (canAct && state.outcome.status === 'ongoing') {
    for (const action of legalActions) {
      switch (action.type) {
        case 'place_setup_outpost': vertices.set(action.vertexIndex, action); break;
        case 'build_outpost': if (buildMode === 'outpost') vertices.set(action.vertexIndex, action); break;
        case 'build_city': if (buildMode === 'port_city') vertices.set(action.vertexIndex, action); break;
        case 'place_setup_road':
        case 'place_road_building_road': edges.set(action.edgeIndex, action); break;
        case 'build_road': if (buildMode === 'road') edges.set(action.edgeIndex, action); break;
        case 'move_robber': hexes.set(action.hexIndex, action); break;
        default: break;
      }
    }
  }
  return {
    clickableVertices: new Set(vertices.keys()),
    clickableEdges: new Set(edges.keys()),
    clickableHexes: new Set(hexes.keys()),
    buildPreviewKind: hexes.size > 0 ? 'robber' : edges.size > 0 ? 'road' : vertices.size > 0 && buildMode === 'port_city' ? 'port_city' : 'outpost',
    onPickVertexAction: (v) => vertices.get(v) ?? null,
    onPickEdgeAction: (e) => edges.get(e) ?? null,
    onPickHexAction: (h) => hexes.get(h) ?? null,
  };
}

export function getCoachHighlightTarget(action: CatanAction | null): CascoCoachHighlight | null {
  if (action === null) return null;
  switch (action.type) {
    case 'place_setup_outpost':
    case 'build_outpost':
    case 'build_city': return { kind: 'vertex', index: action.vertexIndex };
    case 'place_setup_road':
    case 'build_road':
    case 'place_road_building_road': return { kind: 'edge', index: action.edgeIndex };
    case 'move_robber': return { kind: 'hex', index: action.hexIndex };
    default: return null;
  }
}

/* ------------------------------------ Effects ------------------------------------ */

export function mapEventToVfxCue(event: CatanEvent, state: CatanGameState): CascoVfxCue | null {
  const id = String(event.seq);
  const built = (piece: 'road' | 'outpost' | 'city', seat: PlayerIndex, at: { readonly x: number; readonly y: number } | undefined): CascoVfxCue | null => (at ? { id, kind: 'build', piece, x: at.x, y: at.y, color: seatColor(state, seat) } : null);
  const midway = (edge: number) => { const e = CASCO_EDGE_GEOMETRY[edge]; return e && { x: (e.x1 + e.x2) / 2, y: (e.y1 + e.y2) / 2 }; };
  switch (event.type) {
    case 'dice_rolled': return { id, kind: 'dice_roll', d1: event.die1, d2: event.die2, total: event.sum };
    case 'resources_produced': {
      // The record lists what each hex owes. Where the Bank ran short for a lone captain, only what it held is shown.
      const held = new Map(event.shortages.map((s) => [s.resource, s.soleRecipientGrant] as const));
      const paying = event.perHex.map((h) => ({
        ...h,
        payouts: h.payouts.map((p) => {
          const left = held.get(h.resource);
          if (left === undefined) return p;
          const amount = Math.min(p.amount, left);
          held.set(h.resource, left - amount);
          return { ...p, amount };
        }),
      })).filter((h) => h.payouts.some((p) => p.amount > 0));
      if (!paying.length) return null;
      return {
        id, kind: 'harvest',
        hexCoords: paying.flatMap((h) => { const at = CASCO_HEX_GEOMETRY[h.hexIndex]; return at ? [{ x: at.x, y: at.y, resource: h.resource }] : []; }),
        payouts: paying.flatMap((h) => h.payouts.flatMap((p) => {
          const at = CASCO_VERTEX_GEOMETRY[p.vertexIndex];
          return at && p.amount > 0 ? [{ x: at.x, y: at.y, resource: h.resource, amount: p.amount, color: seatColor(state, p.playerIndex) }] : [];
        })),
      };
    }
    case 'seven_rolled': {
      const den = CASCO_HEX_GEOMETRY[state.robberHexIndex];
      const subtitle = event.discardQueue.length ? `${plural(event.discardQueue.length, 'captain')} must discard half` : `${seatName(state, event.playerIndex)} sends him out`;
      return den ? { id, kind: 'seven_raid', targetHex: { x: den.x, y: den.y }, subtitle } : { id, kind: 'seven_raid', subtitle };
    }
    case 'setup_outpost_placed':
    case 'outpost_built': return built('outpost', event.playerIndex, CASCO_VERTEX_GEOMETRY[event.vertexIndex]);
    case 'city_built': return built('city', event.playerIndex, CASCO_VERTEX_GEOMETRY[event.vertexIndex]);
    case 'setup_road_placed':
    case 'road_built': return built('road', event.playerIndex, midway(event.edgeIndex));
    case 'longest_road_changed': return event.newOwner === null ? null : { id, kind: 'award', award: 'longest_route', playerName: seatName(state, event.newOwner), color: seatColor(state, event.newOwner) };
    case 'largest_army_changed': return event.newOwner === null ? null : { id, kind: 'award', award: 'largest_watch', playerName: seatName(state, event.newOwner), color: seatColor(state, event.newOwner) };
    case 'dev_card_played': return { id, kind: 'dev_card', card: event.cardType, playerName: seatName(state, event.playerIndex) };
    case 'victory': return { id, kind: 'victory', winnerName: seatName(state, event.winnerIndex), winnerColor: seatColor(state, event.winnerIndex), vp: event.totalVictoryPoints };
    default: return null;
  }
}
