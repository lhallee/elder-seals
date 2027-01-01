/**
 * What wins and what loses, measured. The published deck is fetched when it exists. Until then this first one stands
 * in, and every figure in it comes from the first GH200 model's 5,400 held-out games.
 */
import type { TutorialDrillKind } from '../engine/tutorialScenarios';
import type { StrategyCard, StrategyCardDeckV2, StrategyVerdict } from './types';

export const STRATEGY_DECK_URL = './ai/strategy_cards.json';
export const VERDICTS: readonly StrategyVerdict[] = ['wins', 'risky', 'dooms'];

const card = (playerCount: 2 | 3 | 4, verdict: StrategyVerdict, slug: string, headline: string, takeaway: string, statBadge: string, evidenceNote: string, practiceDrillId: TutorialDrillKind): StrategyCard => ({
  id: `v1_${playerCount}p_${verdict}_${slug}`, playerCount, verdict, headline, takeaway, statBadge, evidenceNote, practiceDrillId,
});

export const FALLBACK_STRATEGY_DECK: StrategyCardDeckV2 = {
  schemaVersion: 1,
  generatedFrom: 'v1 GH200 model, 5,400 held-out games',
  generatedAt: '2027-01-01T06:40:00Z',
  cards: [
    card(2, 'wins', 'big_hands', 'Turn big opening hands into Gate 1', 'Two players open with 4 cards each, so 1 or 2 early trades can nearly finish a 5-Clue set.', '19.8% vs 11.1%', '2P against 4P win rate, 1,800 games each', 'opening'),
    card(2, 'wins', 'detective', 'Seat the Harbor Detective', 'Sealing with 4 Clues instead of 5 saves a whole trade at every Gate.', '19.6% vs 16.7%', 'Detective’s 2,279 games against all games, every party size', 'endgame'),
    card(2, 'wins', 'ward', 'Ward the first town you seal', 'Granite Ward Stone turns Cultists and Shoggoths away from a sealed town for good, which leaves two of you less coast to hold.', '23.2% when played', '2,450 games that played it, every party size', 'endgame'),
    card(2, 'risky', 'bus', 'Riding the bus on Turn 1', 'The ride is quick, but it burns a Clue that a seal will want later.', '16.2% vs 21.9%', 'Turn-1 bus rides against Turn-1 Clue gifts, every party size', 'opening'),
    card(2, 'risky', 'shoggoth_entry', 'Entering a Shoggoth’s space at 2 Sanity', 'One die face in 6 costs 2 Sanity, and one Insane investigator is already half of a 2-player party.', '1 face in 6', 'Sanity Die. Shared Insanity ends 39.8% of lost 2P games', 'triage'),
    card(2, 'risky', 'walk_first', 'Walking off before you trade', 'You start together, and every later meeting costs actions you could have spent in Portland on Turn 1.', '15.1% vs 20.0%', 'Turn-1 walks against Turn-1 Clue takes, every party size', 'opening'),
    card(2, 'dooms', 'both_insane', 'Letting both minds fray at once', 'With two investigators, the second to go Insane ends the game on the spot.', '39.8% of losses', '1,444 lost 2P games. Their most common ending', 'triage'),
    card(2, 'dooms', 'old_ones', 'Ignoring the Old Ones track', 'Each Dread Rising and each fourth Cultist wakes another Old One, and the seventh is Cthulhu.', '32.9% of losses', '1,444 lost 2P games', 'triage'),
    card(2, 'dooms', 'supply', 'Letting the Cultist supply run down', 'Every Summoning card takes 1 more from the box, and the first one that finds it empty ends the game.', '22.2% of losses', '1,444 lost 2P games', 'triage'),

    card(3, 'wins', 'give', 'Give a Clue on Turn 1', 'One gift at Union Station builds a real Portland hand before anyone has to travel.', '21.9% vs 15.1%', 'Turn-1 Clue gifts against Turn-1 walks, every party size', 'opening'),
    card(3, 'wins', 'hunter', 'Keep one dedicated Shoggoth hunter', 'The Harpooner kills for 1 action, so the other two can carry Clues instead of fighting.', '17.3% vs 16.7%', 'Harpooner’s games against all games, every party size', 'triage'),
    card(3, 'wins', 'lens', 'Time the Fresnel Lens to a seal', 'Played on the Gate itself, the Lens makes a 5-Clue seal cost 4 for no extra action.', '20.5% when played', 'Games that played it, every party size', 'endgame'),
    card(3, 'risky', 'late_kill', 'Leaving a Shoggoth for next turn', 'Each move icon brings it 1 step nearer a Gate, and a Shoggoth that moves while on a Gate wakes an Old One.', '45.2% of losses', 'Cthulhu’s share of 1,453 lost 3P games', 'triage'),
    card(3, 'risky', 'gate_hops', 'Crossing Gates before sealing one', 'Each crossing saves steps and rolls the Sanity Die, and 4 faces in 6 hurt.', '4 faces in 6', 'Sanity Die. Insanity ends 16.3% of lost 3P games', 'endgame'),
    card(3, 'risky', 'folio', 'Planning around the Bowdoin Folio', 'Knowing what comes helps, yet it clears no Cultist and closes no Gate.', '17.2% vs 23.2%', 'Folio against Granite Ward Stone, when played, every party size', 'endgame'),
    card(3, 'dooms', 'hot_stack', 'Chasing strays past a hot 3-stack', 'After Cultists Regroup, a 3-Cultist place on top of the deck wakes an Old One the moment it is drawn.', '45.2% of losses', 'Cthulhu’s share of 1,453 lost 3P games', 'triage'),
    card(3, 'dooms', 'drift', 'Reaching Turn 10 without a Gate plan', 'By Turn 10 the winning and losing tables have already parted ways.', '14.1% vs 42.3%', 'Predicted odds at Turn 10, lost against won games, every party size', 'triage'),
    card(3, 'dooms', 'supply', 'Spending the Cultist supply', 'Every Cultist left on the chart is one fewer in the box, and an empty box ends the game.', '31.0% of losses', '1,453 lost 3P games', 'triage'),

    card(4, 'wins', 'roster', 'Pair the Detective and the Harpooner', 'One seals for 4 Clues and one kills for 1 action, while the Keeper and Correspondent hold the chart.', '22.0% vs 1.9%', 'Best against worst 4P roster, 50 and 54 games', 'opening'),
    card(4, 'wins', 'keeper', 'Bring the Lighthouse Keeper along', 'Moving Cultists off a flashpoint buys the Detective time to finish a set.', '19.0% vs 11.1%', '12 of 63 games with Detective, Physician, and Harpooner, against all 4P', 'triage'),
    card(4, 'wins', 'meet', 'Meet to trade before Turn 4', 'Four players open with only 2 cards each, so no one can finish a set alone.', '21.9% vs 15.1%', 'Turn-1 Clue gifts against Turn-1 walks, every party size', 'opening'),
    card(4, 'risky', 'full_hand', 'Holding 7 cards as Dread Rising nears', 'Your next draw goes over the limit, and the card you drop may be the Clue a friend needed.', '7.0% of late moves', 'Forced discards from Turn 13 on, every party size', 'endgame'),
    card(4, 'risky', 'driver', 'Seating the Driver without the Detective', 'Long walks are welcome, but the Driver neither seals nor fights any cheaper.', '14.0% vs 19.6%', 'Driver’s games against the Detective’s, every party size', 'opening'),
    card(4, 'risky', 'sigil', 'Counting on the Sigil of Leng', 'It silences one Old One, and the track climbs on without it.', '17.2% vs 23.2%', 'Sigil against Granite Ward Stone, when played, every party size', 'endgame'),
    card(4, 'dooms', 'no_core', 'Drafting no Detective and no Harpooner', 'Every seal costs 5 Clues and every Shoggoth costs 3 actions, and the chart fills first.', '1.9% win rate', '1 win in 54 games, the worst 4P roster', 'opening'),
    card(4, 'dooms', 'scatter', 'Scattering to four corners', 'Clues split four ways never become a set, while four Summonings pass between your turns.', '11.1% vs 19.8%', '4P against 2P win rate, 1,800 games each', 'opening'),
    card(4, 'dooms', 'supply', 'Letting Cultists pile up between turns', 'With four turns to a round the coast fills faster, and this is how most 4-player games end.', '43.5% of losses', '1,601 lost 4P games. Their most common ending', 'triage'),
  ],
};

const isText = (value: unknown, limit: number): value is string => typeof value === 'string' && value.trim() !== '' && value.length <= limit;

function isCard(value: unknown): value is StrategyCard {
  if (typeof value !== 'object' || value === null) return false;
  const c = value as Partial<Record<keyof StrategyCard, unknown>>;
  return isText(c.id, 120) && [2, 3, 4].includes(c.playerCount as number) && VERDICTS.includes(c.verdict as StrategyVerdict)
    && isText(c.headline, 80) && isText(c.takeaway, 400) && isText(c.statBadge, 60) && isText(c.evidenceNote, 240)
    && (c.practiceDrillId === undefined || ['opening', 'triage', 'endgame'].includes(c.practiceDrillId as string));
}

/** A deck is taken whole or not at all, and only if every party size has something to read under every verdict. */
export function parseStrategyDeck(value: unknown): StrategyCardDeckV2 | null {
  if (typeof value !== 'object' || value === null) return null;
  const deck = value as Partial<Record<keyof StrategyCardDeckV2, unknown>>;
  if (deck.schemaVersion !== 1 || !isText(deck.generatedFrom, 200) || typeof deck.generatedAt !== 'string' || !Array.isArray(deck.cards) || !deck.cards.every(isCard)) return null;
  const cards = deck.cards as readonly StrategyCard[];
  const covered = ([2, 3, 4] as const).every((n) => VERDICTS.every((v) => cards.some((c) => c.playerCount === n && c.verdict === v)));
  return covered && new Set(cards.map((c) => c.id)).size === cards.length ? (value as StrategyCardDeckV2) : null;
}

let fetched: Promise<StrategyCardDeckV2> | null = null;

/** Asks for the published deck once a visit. A missing, unreachable or malformed one gives way to the first deck. */
export function loadStrategyDeck(): Promise<StrategyCardDeckV2> {
  fetched ??= fetch(STRATEGY_DECK_URL)
    .then(async (res) => (res.ok && (res.headers.get('content-type') ?? '').includes('json') ? parseStrategyDeck(await res.json()) : null))
    .catch(() => null)
    .then((deck) => deck ?? FALLBACK_STRATEGY_DECK);
  return fetched;
}
