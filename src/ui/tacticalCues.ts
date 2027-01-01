/**
 * Planning cues worked out from what every player at the table can already see:
 * the board, the discard piles, the hands, the setup rules and the Chronicle.
 *
 * Nothing here accepts a deck. Callers pass the event history, the public piles and a card
 * count, so the order of the Summoning and Player decks cannot leak into a hint.
 */
import { computeDistancesToOpenGates, getAdjacentLocations, getShoggothNextSteps, getWalkOptions } from '../engine/board';
import { DIFFICULTIES, LOCATION_IDS, PLAYER_COUNTS, SUMMONING_CARDS, TOWN_IDS } from '../engine/catalog';
import { getWalkStepMode } from '../engine/investigators';
import type { Difficulty, GameState, GateState, InvestigatorState, LocationId, LocationState, PlayerCount, ResolutionEvent, TownId } from '../engine/types';

/* ------------------------------- Summoning deck ------------------------------- */

export type SummoningPlace =
  /** In a reshuffled wave on top of the deck. Wave 1 is drawn first. */
  | { readonly kind: 'hot'; readonly wave: number }
  | { readonly kind: 'discard' }
  | { readonly kind: 'deep' };

export interface MoveOdds {
  /** Cards carrying the Shoggoth-move icon among those the next draw can be. */
  readonly icons: number;
  readonly size: number;
  readonly source: 'hot' | 'deep' | 'reshuffle';
}

export interface SummoningLedger {
  /** Waves from the top of the deck down. Cards stand in map order, since their drawn order is unknown. */
  readonly waves: readonly (readonly LocationId[])[];
  readonly discard: readonly LocationId[];
  readonly deep: readonly LocationId[];
  readonly places: Readonly<Record<LocationId, SummoningPlace>>;
  readonly nextDraw: MoveOdds;
  /** False when the Chronicle starts mid-game, so reshuffles before it cannot be traced. */
  readonly traced: boolean;
}

const hasIcon = (id: LocationId): boolean => SUMMONING_CARDS[id].hasShoggothMove;
const inMapOrder = (ids: ReadonlySet<LocationId>): readonly LocationId[] => LOCATION_IDS.filter((id) => ids.has(id));

/** The Summoning step draws from the top. Dread Rising, Hastur and Shub-Niggurath draw from the bottom. */
const isTopDraw = (e: ResolutionEvent): boolean => e.affectedOldOne === undefined && e.after?.turnPhase === 'summon';

/**
 * Replays the public draws and reshuffles to find which cards can sit where.
 * `publicDiscard` is the pile on the table. Pass null while events are still playing, when the
 * pile already runs ahead of what the players have been shown.
 */
export function readSummoningLedger(history: readonly ResolutionEvent[], publicDiscard: readonly LocationId[] | null): SummoningLedger {
  const deep = new Set<LocationId>(LOCATION_IDS);
  const discard = new Set<LocationId>();
  /** Revealed this Summoning step, so held back if the deck runs dry during it. */
  const thisStep = new Set<LocationId>();
  let waves: Set<LocationId>[] = [];
  let traced = false;

  const draw = (id: LocationId) => {
    deep.delete(id);
    for (const wave of waves) wave.delete(id);
    waves = waves.filter((wave) => wave.size > 0);
    discard.add(id);
  };
  const stack = (ids: readonly LocationId[]) => {
    if (ids.length === 0) return;
    for (const id of ids) { discard.delete(id); deep.delete(id); }
    waves = [new Set(ids), ...waves];
  };

  for (const e of history) {
    if (e.kind === 'game_setup') {
      // Setup puts a token on each of its 7 cards, so the opening board names them.
      traced = true;
      for (const id of LOCATION_IDS) {
        const opened = e.after?.locations?.[id];
        if (opened && opened.cultists + opened.shoggoths > 0) draw(id);
      }
    } else if (e.kind === 'turn_started') {
      thisStep.clear();
    } else if (e.kind === 'summoning_card_revealed' && e.cardRevealed?.locationId) {
      draw(e.cardRevealed.locationId);
      if (isTopDraw(e)) thisStep.add(e.cardRevealed.locationId);
    } else if (e.kind === 'summoning_discard_reshuffled') {
      const ranDry = deep.size === 0 && waves.length === 0;
      const fresh = [...discard].filter((id) => !ranDry || !thisStep.has(id));
      stack(fresh.length > 0 ? fresh : [...discard]);
    }
  }

  if (publicDiscard !== null) {
    const pile = new Set(publicDiscard);
    for (const id of pile) if (!discard.has(id)) draw(id);
    // Seen drawn, yet no longer in the pile: a reshuffle before the Chronicle began put it back on top.
    stack([...discard].filter((id) => !pile.has(id)));
  }

  const places = {} as Record<LocationId, SummoningPlace>;
  for (const id of LOCATION_IDS) {
    const wave = waves.findIndex((w) => w.has(id));
    places[id] = wave >= 0 ? { kind: 'hot', wave: wave + 1 } : discard.has(id) ? { kind: 'discard' } : { kind: 'deep' };
  }
  const [source, pool] = waves[0] ? (['hot', waves[0]] as const) : deep.size > 0 ? (['deep', deep] as const) : (['reshuffle', discard] as const);
  return {
    waves: waves.map(inMapOrder), discard: inMapOrder(discard), deep: inMapOrder(deep), places, traced,
    nextDraw: { source, size: pool.size, icons: [...pool].filter(hasIcon).length },
  };
}

/* -------------------------------- Player deck --------------------------------- */

export interface ClueAccount {
  readonly town: TownId;
  readonly total: number;
  readonly inHands: number;
  readonly discarded: number;
  /** Still face down in the Player deck. */
  readonly unseen: number;
}

export function clueAccounts(table: Pick<GameState, 'difficulty' | 'investigators' | 'playerDiscard'>): readonly ClueAccount[] {
  const total = DIFFICULTIES[table.difficulty].totalClueCards / TOWN_IDS.length;
  return TOWN_IDS.map((town) => {
    const inHands = table.investigators.reduce((sum, i) => sum + i.hand.filter((c) => c.kind === 'clue' && c.town === town).length, 0);
    const discarded = table.playerDiscard.filter((c) => c.kind === 'clue' && c.town === town).length;
    return { town, total, inHands, discarded, unseen: Math.max(0, total - inHands - discarded) };
  });
}

/** Cards in each of the 4 stacked piles, top first, each counting its own Dread Rising card. */
export function dreadPileSizes(difficulty: Difficulty, playerCount: PlayerCount): readonly number[] {
  const { totalClueCards, dreadRisingCount } = DIFFICULTIES[difficulty];
  const { relicsInPlayerDeck, startingHandSize } = PLAYER_COUNTS[playerCount];
  const undealt = totalClueCards + relicsInPlayerDeck - startingHandSize * playerCount;
  return Array.from({ length: dreadRisingCount }, (_, i) => Math.floor(undealt / dreadRisingCount) + (i < undealt % dreadRisingCount ? 1 : 0) + 1);
}

export interface DreadOutlook {
  /** Draw steps the deck can still supply. */
  readonly turnsLeft: number;
  readonly drawn: number;
  /** The 4 piles, top first, with the cards already taken from each. */
  readonly piles: readonly { readonly size: number; readonly taken: number }[];
  /** Cards that cannot be a Dread Rising card. */
  readonly safe: number;
  /** After those, `count` Dread Rising cards lie somewhere in the next `window` cards. */
  readonly window: number;
  readonly count: number;
  /** Chance that the next 2 cards hold at least one. */
  readonly nextDraw: number;
}

export interface DreadQuestion {
  readonly difficulty: Difficulty;
  readonly playerCount: PlayerCount;
  readonly deckCount: number;
  readonly drawn: number;
  /** Cards drawn when the Bowdoin Folio last reordered the top 4, if it has been played. */
  readonly folioAt?: number | null;
}

const FOLIO_REACH = 4;

/** Where the next Dread Rising card can be, from the setup rules and the count of cards drawn. */
export function dreadOutlook({ difficulty, playerCount, deckCount, drawn, folioAt = null }: DreadQuestion): DreadOutlook {
  const sizes = dreadPileSizes(difficulty, playerCount);
  const ends = sizes.map((_, i) => sizes.slice(0, i + 1).reduce((a, b) => a + b, 0));
  const start = (pile: number) => ends[pile]! - sizes[pile]!;
  const whole = ends[ends.length - 1]!;
  const taken = Math.max(0, Math.min(whole, whole - deckCount));
  const pileOf = (card: number) => ends.findIndex((end) => card < end);
  const common = {
    turnsLeft: Math.floor(deckCount / 2), drawn,
    piles: sizes.map((size, i) => ({ size, taken: Math.max(0, Math.min(size, taken - start(i))) })),
  };
  if (drawn >= sizes.length || taken >= whole) return { ...common, safe: deckCount, window: 0, count: 0, nextDraw: 0 };

  // The Folio can carry a card over a pile edge, so until its 4 cards are gone only the far pile's end is certain.
  const reach = folioAt === null ? -1 : Math.min(folioAt + FOLIO_REACH, whole) - 1;
  const here = folioAt !== null && taken <= reach ? pileOf(reach) : pileOf(taken);
  const due = Math.max(here, drawn);
  const safe = due > here ? start(due) - taken : 0;
  const window = ends[due]! - taken - safe;
  const count = due + 1 - drawn;
  let none = 1;
  for (let i = 0; i < Math.min(window, 2 - safe); i += 1) none *= Math.max(0, window - count - i) / (window - i);
  return { ...common, safe, window, count, nextDraw: 1 - none };
}

/** Player-deck cards drawn when the Folio last reordered it, or null if that is not on record. */
export function folioDrawCount(history: readonly ResolutionEvent[]): number | null {
  if (history[0]?.kind !== 'game_setup') return null;
  // Drawing the Folio, or handing it on, names it too. Only playing it reorders the deck.
  const played = history.map((e) => e.kind === 'relic_played' && e.affectedRelic === 'bowdoin_folio').lastIndexOf(true);
  return played < 0 ? null : 2 * history.slice(0, played).filter((e) => e.kind === 'cards_drawn' && e.cardRevealed?.deck === 'player').length;
}

const cards = (n: number): string => `${n} card${n === 1 ? '' : 's'}`;

/** The outlook in words, nearest certainty first. */
export function dreadForecast(o: DreadOutlook): readonly string[] {
  if (o.count === 0) return ['All 4 are drawn. No Dread Rising card remains.'];
  const odds = `${o.count} Dread Rising in ${o.safe > 0 ? 'the' : 'next'} ${cards(o.window)}${o.safe > 0 ? ' after that' : ''}`;
  return o.safe > 0 ? [`Next ${cards(o.safe)} 100% safe`, odds] : [odds];
}

/* ------------------------------ Shoggoths and roads ---------------------------- */

type Gates = Readonly<Record<TownId, GateState>>;

export interface RouteStep { readonly from: LocationId; readonly to: LocationId; /** 0 for the very next move. */ readonly depth: number }

export interface ShoggothRoute {
  readonly from: LocationId;
  /** Already on an open Gate, so its next move awakens an Old One. */
  readonly onGate: boolean;
  /** Steps to the nearest open Gate. Infinity when every Gate is sealed. */
  readonly distance: number;
  readonly next: readonly LocationId[];
  /** Every road on any shortest path, so ties fork. */
  readonly steps: readonly RouteStep[];
  readonly gates: readonly LocationId[];
}

export function shoggothRoute(from: LocationId, gates: Gates): ShoggothRoute {
  const { onOpenGate: onGate, distance, optimalNextLocations: next } = getShoggothNextSteps(from, gates);
  if (onGate || !Number.isFinite(distance)) return { from, onGate, distance, next, steps: [], gates: onGate ? [from] : [] };
  const toGate = computeDistancesToOpenGates(gates);
  const steps: RouteStep[] = [];
  let front: readonly LocationId[] = [from];
  for (let depth = 0; depth < distance; depth += 1) {
    const reached = new Set<LocationId>();
    for (const at of front) {
      for (const to of depth === 0 ? next : getAdjacentLocations(at).filter((id) => toGate[id] === toGate[at] - 1)) {
        steps.push({ from: at, to, depth });
        reached.add(to);
      }
    }
    front = inMapOrder(reached);
  }
  return { from, onGate, distance, next, steps, gates: front };
}

/** What walking onto a location would risk for this investigator. */
export type EntryRisk = 'none' | 'immune' | 'roll' | 'insanity';

export function entryRisk(to: LocationId, locations: Readonly<Record<LocationId, LocationState>>, mover: Pick<InvestigatorState, 'sanity' | 'isInsane'>, immune: boolean): EntryRisk {
  if (locations[to].shoggoths === 0) return 'none';
  if (immune) return 'immune';
  return !mover.isInsane && mover.sanity === 1 ? 'insanity' : 'roll';
}

/** Walk actions needed to reach a location, or null when this investigator's stride never lands there. */
export function walkActions(from: LocationId, to: LocationId, mover: InvestigatorState): number | null {
  const mode = getWalkStepMode(mover);
  const seen = new Set<LocationId>([from]);
  let front: readonly LocationId[] = [from];
  for (let walks = 0; front.length > 0; walks += 1) {
    if (front.includes(to)) return walks;
    const reached = front.flatMap((at) => getWalkOptions(at, mode).map((o) => o.to)).filter((id) => !seen.has(id));
    for (const id of reached) seen.add(id);
    front = [...new Set(reached)];
  }
  return null;
}

/* --------------------------------- Threat Lens --------------------------------- */

export interface ThreatLens {
  /** Cards in a reshuffled wave, with the wave each one sits in. */
  readonly hot: ReadonlyMap<LocationId, number>;
  readonly waves: number;
  /** Hot cards that would also set every Shoggoth moving. */
  readonly movers: ReadonlySet<LocationId>;
  /** 3 Cultists: the next one awakens an Old One. */
  readonly flashpoints: ReadonlySet<LocationId>;
  readonly routes: readonly ShoggothRoute[];
  /** Everything above, Shoggoths and their next steps included. The rest of the map may dim. */
  readonly marked: ReadonlySet<LocationId>;
}

export function threatLens(ledger: SummoningLedger, locations: Readonly<Record<LocationId, LocationState>>, gates: Gates): ThreatLens {
  const hot = new Map(ledger.waves.flatMap((wave, i) => wave.map((id) => [id, i + 1] as const)));
  const flashpoints = new Set(LOCATION_IDS.filter((id) => locations[id].cultists === 3));
  const routes = LOCATION_IDS.filter((id) => locations[id].shoggoths > 0).map((id) => shoggothRoute(id, gates));
  return {
    hot, flashpoints, routes, waves: ledger.waves.length, movers: new Set([...hot.keys()].filter(hasIcon)),
    marked: new Set([...hot.keys(), ...flashpoints, ...routes.flatMap((r) => [r.from, ...r.next])]),
  };
}
