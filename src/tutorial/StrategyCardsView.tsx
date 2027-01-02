import { BookOpen, Play, ShieldCheck, Skull, TriangleAlert, type LucideIcon } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { TutorialDrillKind } from '../engine/tutorialScenarios';
import type { PlayerCount } from '../engine/types';
import { FALLBACK_STRATEGY_DECK, VERDICTS, loadStrategyDeck } from './strategyDeck';
import type { StrategyCard, StrategyVerdict } from './types';

export interface StrategyCardsViewProps {
  readonly initialPlayers?: PlayerCount;
  /** Opens the drill a card points to. Without it the cards are only for reading. */
  readonly onPractice?: (players: PlayerCount, drill: TutorialDrillKind) => void;
}

const LOOK: Readonly<Record<StrategyVerdict, { readonly title: string; readonly ink: string; readonly wash: string; readonly Icon: LucideIcon }>> = {
  wins: { title: 'Wins Games', ink: '#1f6a55', wash: 'rgb(31 106 85 / .13)', Icon: ShieldCheck },
  risky: { title: 'Okay But Risky', ink: '#9a5b12', wash: 'rgb(154 91 18 / .14)', Icon: TriangleAlert },
  dooms: { title: 'Dooms You', ink: '#9c1530', wash: 'rgb(156 21 48 / .12)', Icon: Skull },
};

/** Two, three or four players, struck as one brass key. */
export function PartyToggle({ value, onChange, slim = false }: { value: PlayerCount; onChange: (players: PlayerCount) => void; slim?: boolean }) {
  return (
    <div className={`flex flex-none overflow-hidden rounded-[3px] ${slim ? 'h-[22px]' : 'h-9 phone:h-11'}`} style={{ boxShadow: '0 0 0 1px #45340f, inset 0 0 0 1px rgb(217 181 99 / .38)', background: '#1f1a11' }} role="radiogroup" aria-label="Party size">
      {([2, 3, 4] as const).map((n) => <button key={n} type="button" role="radio" aria-checked={value === n} aria-label={`${n} players`} data-tutorial-players={n} onClick={() => onChange(n)} className={`num font-semibold transition-colors ${slim ? 'px-2 text-[12px]' : 'px-4 text-[14.5px] phone:min-w-[54px]'}`} style={value === n ? { background: 'linear-gradient(180deg,#f6e0a0,#c39a45)', color: '#221706' } : { color: '#dcc899' }}>{n}P</button>)}
    </div>
  );
}

function Card({ card, onPractice }: { card: StrategyCard; onPractice?: StrategyCardsViewProps['onPractice'] }) {
  const { ink, wash } = LOOK[card.verdict];
  const drill = card.practiceDrillId;
  return (
    <li data-strategy-card={card.id} data-verdict={card.verdict} className="relative flex flex-col overflow-hidden rounded-[4px] py-2.5 pl-[17px] pr-3" style={{ background: `linear-gradient(100deg, ${wash}, rgb(255 250 235 / .5) 55%)`, boxShadow: 'inset 0 0 0 1px rgb(90 62 28 / .42), 0 2px 5px rgb(60 36 10 / .22)' }}>
      <span className="absolute inset-y-0 left-0 w-[6px]" style={{ background: ink, boxShadow: '1px 0 0 rgb(36 27 19 / .45)' }} aria-hidden />
      <p className="num text-[16px] font-bold leading-[19px]" style={{ color: ink }} data-stat>{card.statBadge}</p>
      <h4 className="mt-[3px] font-display text-[14.5px] font-bold leading-[18px]">{card.headline}</h4>
      <p className="mt-1 text-[15px] leading-[18.5px]">{card.takeaway}</p>
      <div className="mt-auto flex items-end justify-between gap-2.5 pt-2">
        <p className="min-w-0 flex-1 text-[13px] italic leading-[15.5px] text-[#55432f]">{card.evidenceNote}</p>
        {onPractice && drill && <button type="button" data-practice-drill={drill} onClick={() => onPractice(card.playerCount, drill)} aria-label={`Practice Drill: ${card.headline}`} className="brass-btn flex h-[28px] flex-none items-center gap-1 whitespace-nowrap px-2 text-[13px] font-semibold phone:h-11 phone:px-3"><Play size={12} fill="currentColor" />Practice Drill</button>}
      </div>
    </li>
  );
}

/** What wins, what might, and what does not, for one party size at a time. */
export function StrategyCardsView({ initialPlayers = 2, onPractice }: StrategyCardsViewProps) {
  const [players, setPlayers] = useState<PlayerCount>(initialPlayers);
  const [deck, setDeck] = useState(FALLBACK_STRATEGY_DECK);
  useEffect(() => {
    let open = true;
    void loadStrategyDeck().then((found) => { if (open) setDeck(found); });
    return () => { open = false; };
  }, []);
  return (
    <div data-strategy-cards={players} className="flex min-h-0 flex-1 flex-col text-[#241b13]">
      <div className="flex flex-none flex-wrap items-center gap-3 pb-3 phone:gap-2 phone:pb-2">
        <PartyToggle value={players} onChange={setPlayers} />
        <p className="min-w-0 flex-1 text-[14.5px] italic leading-[17px] text-[#55432f] phone:text-[13px] phone:leading-[15px]" data-deck-source>Measured, not guessed: {deck.generatedFrom}.</p>
        <a href="./guide/" target="_blank" rel="noopener noreferrer" data-strategy-report-link className="brass-btn flex h-9 flex-none items-center gap-1.5 whitespace-nowrap px-3 font-display text-[13.5px] font-bold text-[#eadfc8] no-underline phone:h-11 phone:px-2.5 phone:text-[13px]"><BookOpen size={15} aria-hidden />Full Report &amp; PDF</a>
      </div>
      <div className="scroll-brass grid min-h-0 flex-1 grid-cols-3 content-start gap-x-4 overflow-y-auto pb-1 pr-2 phone:grid-cols-1 phone:gap-y-3 phone:overscroll-contain phone:pr-0 lying:grid-cols-3 lying:gap-x-2.5">
        {VERDICTS.map((verdict) => {
          const { title, ink, Icon } = LOOK[verdict];
          return (
            <section key={verdict} aria-label={title} className="flex min-w-0 flex-col">
              <h3 className="sticky top-0 z-10 mb-2 flex h-[32px] flex-none items-center gap-2 rounded-[3px] px-2.5 font-display text-[14.5px] font-bold text-[#fff6dd]" style={{ background: ink, boxShadow: 'inset 0 1px 0 rgb(255 255 255 / .22), 0 2px 4px rgb(60 36 10 / .35)' }}><Icon size={16} />{title}</h3>
              <ul className="flex flex-1 flex-col gap-2 [&>li]:flex-auto">{deck.cards.filter((c) => c.playerCount === players && c.verdict === verdict).map((c) => <Card key={c.id} card={c} onPractice={onPractice} />)}</ul>
            </section>
          );
        })}
      </div>
    </div>
  );
}
