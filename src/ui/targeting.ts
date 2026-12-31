/**
 * Map-guided targeting. Every highlight and every dispatched action comes from
 * the engine's own legal list, so the board can never offer an illegal move.
 */
import { BOARD_ADJACENCY, LOCATION_IDS } from '../engine/catalog';
import { validateAction } from '../engine/actions';
import type { GameAction, GameState, InvestigatorId, LegalAction, LocationId } from '../engine/types';
import type { TravelMode } from './BoardMap';

export interface CultistMove { readonly from: LocationId; readonly to: LocationId }

/** The card uid standing in for the Correspondent's discard-free hop. */
export const FREE_HOP = 'free-hop';

export type Targeting =
  | { readonly kind: 'walk' }
  | { readonly kind: 'bus'; readonly uid: string }
  | { readonly kind: 'gate' }
  | { readonly kind: 'shift'; readonly what: 'cultist' | 'shoggoth'; readonly from: LocationId | null }
  | { readonly kind: 'loose'; readonly moves: readonly CultistMove[]; readonly from: LocationId | null }
  | { readonly kind: 'key'; readonly actorId: InvestigatorId; readonly uid: string };

export interface TargetingView {
  readonly reachable: readonly LocationId[];
  readonly travelMode: TravelMode | null;
  readonly travelFrom: LocationId | null;
  readonly via: Readonly<Partial<Record<LocationId, LocationId>>>;
}

export function actionsOf<T extends GameAction['type']>(legal: readonly LegalAction[], type: T): readonly Extract<GameAction, { type: T }>[] {
  return legal.flatMap(({ action }) => (action.type === type ? [action as Extract<GameAction, { type: T }>] : []));
}

const unique = <T,>(items: readonly T[]): readonly T[] => [...new Set(items)];

/** Single steps that keep `[...moves, step]` legal for the Insane Lighthouse Keeper. */
export function nextLooseMoves(state: GameState, moves: readonly CultistMove[]): readonly CultistMove[] {
  if (moves.length >= 2) return [];
  return LOCATION_IDS.filter((from) => state.locations[from].cultists > 0).flatMap((from) =>
    BOARD_ADJACENCY[from]
      .map((to) => ({ from, to }))
      .filter((step) => validateAction(state, { type: 'esotericist_insane_move_cultists', moves: [...moves, step] }) === null),
  );
}

/** Destinations the armed action can reach, with the board style to draw them in. */
export function targetingView(t: Targeting | null, legal: readonly LegalAction[], state: GameState, here: LocationId): TargetingView {
  const none = { travelFrom: null, via: {} };
  if (t === null || t.kind === 'walk') {
    const walks = actionsOf(legal, 'walk');
    return {
      reachable: walks.map((a) => a.to),
      travelMode: t ? 'walk' : null,
      travelFrom: t ? here : null,
      via: Object.fromEntries(walks.flatMap((a) => (a.via ? [[a.to, a.via]] : []))),
    };
  }
  switch (t.kind) {
    case 'bus': {
      const reachable = t.uid === FREE_HOP
        ? actionsOf(legal, 'correspondent_bus_hop').map((a) => a.to)
        : actionsOf(legal, 'take_bus').filter((a) => a.discardCardUid === t.uid).map((a) => a.to);
      return { reachable, travelMode: 'bus', travelFrom: here, via: {} };
    }
    case 'gate':
      return { reachable: actionsOf(legal, 'use_gate').map((a) => a.to), travelMode: 'gate', travelFrom: here, via: {} };
    case 'shift': {
      const moves = actionsOf(legal, t.what === 'cultist' ? 'esotericist_move_cultist' : 'esotericist_move_shoggoth');
      return t.from === null
        ? { reachable: unique(moves.map((a) => a.from)), travelMode: 'target', ...none }
        : { reachable: moves.filter((a) => a.from === t.from).map((a) => a.to), travelMode: 'target', travelFrom: t.from, via: {} };
    }
    case 'loose': {
      const steps = nextLooseMoves(state, t.moves);
      return t.from === null
        ? { reachable: unique(steps.map((s) => s.from)), travelMode: 'target', ...none }
        : { reachable: steps.filter((s) => s.from === t.from).map((s) => s.to), travelMode: 'target', travelFrom: t.from, via: {} };
    }
    case 'key':
      return {
        reachable: actionsOf(legal, 'play_relic').flatMap((a) => (a.cardUid === t.uid && a.payload.relicId === 'silver_harbor_key' ? [a.payload.to] : [])),
        travelMode: 'target', ...none,
      };
  }
}

/** The legal action a click on `id` completes, or null when the click only selects or inspects. */
export function actionForClick(t: Targeting | null, legal: readonly LegalAction[], id: LocationId): GameAction | null {
  if (t === null || t.kind === 'walk') return actionsOf(legal, 'walk').find((a) => a.to === id) ?? null;
  switch (t.kind) {
    case 'bus':
      return (t.uid === FREE_HOP
        ? actionsOf(legal, 'correspondent_bus_hop').find((a) => a.to === id)
        : actionsOf(legal, 'take_bus').find((a) => a.to === id && a.discardCardUid === t.uid)) ?? null;
    case 'gate':
      return actionsOf(legal, 'use_gate').find((a) => a.to === id) ?? null;
    case 'shift':
      return actionsOf(legal, t.what === 'cultist' ? 'esotericist_move_cultist' : 'esotericist_move_shoggoth').find((a) => a.from === t.from && a.to === id) ?? null;
    case 'loose':
    case 'key':
      return null;
  }
}
