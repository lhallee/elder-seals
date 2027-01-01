/**
 * What the whole party holds, read for planning: hands grouped for scanning,
 * hand-limit pressure, and how close each Gate is to being sealed.
 */
import { RELICS, TOWN_IDS, TOWNS } from '../engine/catalog';
import { getBaseSealGateClueCost } from '../engine/investigators';
import { isYigActive } from '../engine/oldOnes';
import type { ClueCard, GameState, HandCard, InvestigatorId, InvestigatorState, RelicCard, RelicId, TownId } from '../engine/types';

/** Reading order of the seal-readiness pills. */
export const SEAL_STRIP_ORDER: readonly TownId[] = ['portland', 'bangor', 'bar_harbor', 'eastport'];

export const TOWN_ABBR: Readonly<Record<TownId, string>> = { portland: 'P', bangor: 'Bn', eastport: 'E', bar_harbor: 'BH' };
export const TOWN_SHORT: Readonly<Record<TownId, string>> = { portland: 'Port', bangor: 'Bang', eastport: 'East', bar_harbor: 'BarH' };

export const RELIC_SHORT: Readonly<Record<RelicId, string>> = {
  beacon_lamp: 'Beacon', scrimshaw_idol: 'Idol', granite_fetish: 'Fetish', bowdoin_folio: 'Folio', granite_ward_stone: 'Ward', mariners_sandglass: 'Glass',
  fresnel_lens: 'Lens', sigil_of_leng: 'Sigil', silver_harbor_key: 'Key', fog_bell_chime: 'Chime', caulked_iron_box: 'Box', binnacle_mirror: 'Mirror',
};

export interface ClueGroup { readonly town: TownId; readonly cards: readonly ClueCard[] }

/** Clues in canonical town order. Towns with none are left out. */
export function clueGroups(hand: readonly HandCard[]): readonly ClueGroup[] {
  return TOWN_IDS.map((town) => ({ town, cards: hand.filter((c): c is ClueCard => c.kind === 'clue' && c.town === town) })).filter((g) => g.cards.length > 0);
}

export const relicsIn = (hand: readonly HandCard[]): readonly RelicCard[] => hand.filter((c): c is RelicCard => c.kind === 'relic');

export type LimitTone = 'clear' | 'near' | 'full';
export const limitTone = (held: number, limit: number): LimitTone => (held >= limit ? 'full' : held === limit - 1 ? 'near' : 'clear');
export const limitNote = (held: number, limit: number): string =>
  held > limit ? `${held} cards held, ${held - limit} over the limit of ${limit}` : held === limit ? `At the hand limit of ${limit}. The next card forces a discard.` : held === limit - 1 ? `1 card below the hand limit of ${limit}` : `${held} of ${limit} cards held`;

/** Player names, falling back to the role when two seats kept the same name. */
export const calledName = (inv: InvestigatorState, party: readonly InvestigatorState[], roleName: string): string =>
  (party.some((i) => i.id !== inv.id && i.displayName === inv.displayName) ? roleName : inv.displayName);

export interface SealReadiness {
  readonly town: TownId;
  readonly status: 'warded' | 'sealed' | 'ready' | 'open';
  /** Clues of this town across every hand. */
  readonly held: number;
  /** Matching Clues the cheapest sealer in the party must discard. */
  readonly needed: number;
  /** Yig's extra Clue from a connected town still applies. */
  readonly needsConnected: boolean;
  /** Clues the party still has to find, Yig's included. */
  readonly missing: number;
  /** Largest holding first. */
  readonly holders: readonly { readonly id: InvestigatorId; readonly count: number }[];
  /** Someone who could pay for this seal from their own hand. */
  readonly soloId: InvestigatorId | null;
}

interface SealPrice { readonly matching: number; readonly connected: 0 | 1 }

/** With Yig awake, the Fresnel Lens may waive either the connected-town Clue or one matching Clue. */
function sealPrices(base: number, yig: boolean, lens: number): readonly SealPrice[] {
  const plain: SealPrice = { matching: Math.max(0, base - lens), connected: yig ? 1 : 0 };
  return yig && lens > 0 ? [{ matching: Math.max(0, base - lens + 1), connected: 0 }, plain] : [plain];
}

const cluesOf = (hand: readonly HandCard[], town: TownId): number => hand.filter((c) => c.kind === 'clue' && c.town === town).length;

function shortfall(price: SealPrice, town: TownId, hand: readonly HandCard[]): number {
  const connectedHeld = TOWNS[town].connectedTowns.some((t) => cluesOf(hand, t) > 0);
  return Math.max(0, price.matching - cluesOf(hand, town)) + (price.connected === 1 && !connectedHeld ? 1 : 0);
}

export function sealReadiness(table: GameState, town: TownId): SealReadiness {
  const gate = table.gates[town];
  const party = table.investigators;
  const yig = isYigActive(table);
  const lens = table.activeRelicEffects.nextGateSealCostReduction;
  const pooled = party.flatMap((i) => i.hand);
  const prices = sealPrices(Math.min(...party.map(getBaseSealGateClueCost)), yig, lens);
  const price = prices.reduce((best, p) => (shortfall(p, town, pooled) < shortfall(best, town, pooled) ? p : best));
  const missing = shortfall(price, town, pooled);
  const solo = party.find((i) => sealPrices(getBaseSealGateClueCost(i), yig, lens).some((p) => shortfall(p, town, i.hand) === 0));
  return {
    town,
    status: gate.warded ? 'warded' : gate.sealed ? 'sealed' : missing === 0 ? 'ready' : 'open',
    held: cluesOf(pooled, town),
    needed: price.matching,
    needsConnected: price.connected === 1,
    missing,
    holders: party.map((i) => ({ id: i.id, count: cluesOf(i.hand, town) })).filter((h) => h.count > 0).sort((a, b) => b.count - a.count),
    soloId: solo?.id ?? null,
  };
}

/** What is bending the price of a seal right now, in the players' words. */
export function sealModifiers(table: GameState, town?: TownId): readonly string[] {
  const lens = table.activeRelicEffects.nextGateSealCostReduction;
  return [
    table.investigators.some((i) => i.id === 'investigator') && 'Harbor Detective seals with 4 Clues, anyone else with 5',
    isYigActive(table) && `Yig is awake: +1 Clue from ${town ? TOWNS[town].connectedTowns.map((t) => TOWNS[t].name).join(' or ') : 'a connected town'}`,
    lens > 0 && `${RELICS.fresnel_lens.name}: next seal costs ${lens} fewer`,
  ].filter((m): m is string => m !== false);
}
