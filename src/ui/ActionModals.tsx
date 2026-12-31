import { ArrowLeft, ArrowRight } from 'lucide-react';
import { useState } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import { LOCATIONS, TOWNS } from '../engine/catalog';
import type { GameAction, GameState, HandCard, InvestigatorId, LegalAction } from '../engine/types';
import { CostPill, Dialog, cardName } from './Dialog';
import { HandCardView } from './InvestigatorSheet';
import { actionsOf } from './targeting';

interface ActionModalProps {
  readonly state: GameState;
  readonly legal: readonly LegalAction[];
  readonly onAct: (action: GameAction) => void;
  readonly onClose: () => void;
}

interface Trade { readonly entry: LegalAction; readonly giving: boolean; readonly mateId: InvestigatorId; readonly actorId: InvestigatorId; readonly card: HandCard }

function tradesOf(state: GameState, legal: readonly LegalAction[]): readonly Trade[] {
  const activeId = state.investigators[state.activePlayerIndex]!.id;
  const handOf = (id: InvestigatorId) => state.investigators.find((i) => i.id === id)?.hand ?? [];
  return legal.flatMap((entry): Trade[] => {
    const a = entry.action;
    if (a.type !== 'give_clue' && a.type !== 'take_clue' && a.type !== 'give_relic' && a.type !== 'take_relic') return [];
    const actorId = 'actorId' in a ? a.actorId : activeId;
    const giving = 'toInvestigatorId' in a;
    const mateId = giving ? a.toInvestigatorId : a.fromInvestigatorId;
    const card = handOf(giving ? actorId : mateId).find((c) => c.uid === a.cardUid);
    return card ? [{ entry, giving, mateId, actorId, card }] : [];
  });
}

/** Every legal Clue and Relic trade, grouped by the teammate standing at the same location. */
export function ShareModal({ state, legal, onAct, onClose }: ActionModalProps) {
  const trades = tradesOf(state, legal);
  const mates = [...new Set(trades.map((t) => t.mateId))];
  const nameOf = (id: InvestigatorId) => state.investigators.find((i) => i.id === id)!;
  const here = LOCATIONS[nameOf(trades[0]?.actorId ?? state.investigators[0]!.id).locationId];
  return (
    <Dialog title="Share a Card" width={820} onClose={onClose} note={`At ${here.name}. Only ${TOWNS[here.town].name} Clues may change hands here. Relics may change hands anywhere two investigators meet.`}>
      <div className="space-y-5">
        {mates.map((id) => (
          <section key={id}>
            <h3 className="flex items-center gap-2 font-display text-[17px] font-bold"><InvestigatorPawnSvg id={id} isInsane={nameOf(id).isInsane} size={38} />{nameOf(id).displayName}</h3>
            <div className="mt-2 flex flex-wrap gap-4">
              {trades.filter((t) => t.mateId === id).map((t) => (
                <button key={`${t.giving}-${t.card.uid}-${t.actorId}`} type="button" onClick={() => onAct(t.entry.action)} aria-label={t.entry.label} className="group flex w-[128px] flex-col items-center gap-1.5 rounded-[4px] border border-[#241b13]/35 bg-white/25 p-2.5 hover:bg-white/60">
                  <span className="flex items-center gap-1.5 text-[15px] font-semibold">{t.giving ? <ArrowRight size={16} className="text-[#7a2c24]" /> : <ArrowLeft size={16} className="text-[#1f5557]" />}{t.giving ? 'Give' : 'Take'}</span>
                  <HandCardView card={t.card} scale="hand" />
                  <CostPill cost={t.entry.actionCost} />
                </button>
              ))}
            </div>
          </section>
        ))}
      </div>
    </Dialog>
  );
}

export function SealModal({ state, legal, onAct, onClose }: ActionModalProps) {
  const options = legal.filter((l) => l.action.type === 'seal_gate');
  const [chosen, setChosen] = useState(0);
  const active = state.investigators[state.activePlayerIndex]!;
  const town = TOWNS[LOCATIONS[active.locationId].town];
  const option = options[chosen];
  const cards = (o: LegalAction) => (o.action.type === 'seal_gate' ? o.action.discardCardUids.flatMap((uid) => active.hand.filter((c) => c.uid === uid)) : []);
  return (
    <Dialog
      title={`Seal the ${town.name} Gate`} width={800} onClose={onClose} note={option?.summary}
      footer={<><button type="button" className="brass-btn h-11 px-5 text-[15.5px] font-semibold" onClick={onClose}>Not Yet</button><button type="button" className="gilt-btn h-11 px-7 font-display text-[16px] font-bold" onClick={() => { if (option) onAct(option.action); }}>Seal the Gate</button></>}
    >
      <div className="space-y-3" role="radiogroup" aria-label="Clue cards to discard">
        {options.map((o, i) => (
          <button key={o.label + String(i)} type="button" role="radio" aria-checked={i === chosen} onClick={() => setChosen(i)} className="block w-full rounded-[4px] p-3 text-left" style={{ background: i === chosen ? 'rgb(44 140 110 / .2)' : 'rgb(255 250 235 / .3)', boxShadow: `inset 0 0 0 ${i === chosen ? '2.5px #1f6a55' : '1px rgb(36 27 19 / .4)'}` }}>
            <span className="flex items-center justify-between text-[15.5px] font-semibold">{o.label}<CostPill cost={o.actionCost} /></span>
            <span className="mt-2 flex flex-wrap gap-2">{cards(o).map((c) => <HandCardView key={c.uid} card={c} scale="hand" />)}</span>
          </button>
        ))}
      </div>
    </Dialog>
  );
}

export function RecoverClueModal({ state, legal, onAct, onClose }: ActionModalProps) {
  const options = actionsOf(legal, 'correspondent_insane_recover_clue');
  return (
    <Dialog title="Reclaim a Clue" width={520} onClose={onClose} note="Once each turn, the Insane Correspondent takes a Clue of this town back from the Player discard pile. It costs no action.">
      <div className="flex justify-center gap-4">
        {options.map((a) => {
          const card = state.playerDiscard.find((c) => c.uid === a.cardUid);
          return card && <button key={a.cardUid} type="button" onClick={() => onAct(a)} className="flex flex-col items-center gap-2 rounded-[4px] border border-[#241b13]/35 bg-white/25 p-3 text-[15px] font-semibold hover:bg-white/60"><HandCardView card={card} scale="hand" />Take {cardName(card)}</button>;
        })}
      </div>
    </Dialog>
  );
}
