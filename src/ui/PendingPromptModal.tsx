import { ArrowDown, ArrowUp, Hourglass } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { CultistTokenSvg, DreadEyeSvg, InvestigatorPawnSvg, OldOneArtworkSvg, SanctuaryBadgeSvg, SanityOrbSvg, ShoggothTokenSvg } from '../assets/svgArtwork';
import { INVESTIGATORS, LOCATIONS, RELICS, SANCTUARY_LOCATIONS } from '../engine/catalog';
import { validateAction } from '../engine/actions';
import type { GameAction, GameState, HandCard, InvestigatorId, LegalAction, PendingInteraction, PlayerCard } from '../engine/types';
import { DreadRisingCardView } from './Cards';
import { CardChip, Dialog, Stepper, cardName } from './Dialog';
import { HandCardView, SanityRow } from './InvestigatorSheet';
import { actionsOf } from './targeting';

export interface PendingPromptProps {
  readonly state: GameState;
  readonly prompt: PendingInteraction;
  readonly legal: readonly LegalAction[];
  /** False when an online teammate holds this decision. */
  readonly isMine: boolean;
  readonly ownerName: string;
  /** Set for a spectator, who can only look on while someone decides. */
  readonly watching?: boolean;
  readonly onAct: (action: GameAction) => void;
  readonly onPlayRelic: (actorId: InvestigatorId, cardUid: string) => void;
  readonly onPeek: () => void;
}

/** Prompts answered on the board or in one click stay in a banner, so the map remains in view. */
const BANNER_KINDS: readonly PendingInteraction['kind'][] = ['shoggoth_tie_break', 'insane_seal_sanctuary', 'atlach_nacha_choice', 'between_dread_rising', 'between_summoning_cards', 'post_summoning_window'];
export const isBannerPrompt = (prompt: PendingInteraction, isMine: boolean): boolean => !isMine || BANNER_KINDS.includes(prompt.kind);

export const PROMPT_TITLE: Readonly<Record<PendingInteraction['kind'], string>> = {
  hand_limit_discard: 'Too Many Cards to Carry',
  shoggoth_tie_break: 'The Shoggoth Hesitates',
  insane_seal_sanctuary: 'A Mind Restored',
  atlach_nacha_choice: 'Atlach-Nacha Spins',
  shudde_mell_loss: 'Shudde M’ell Undermines You',
  tsathoggua_discard: 'Tsathoggua Demands Tribute',
  bowdoin_folio_order: 'The Bowdoin Folio Lies Open',
  between_dread_rising: 'Another Dread Rising Looms',
  between_summoning_cards: 'Between Summoning Cards',
  post_summoning_window: 'End of Summoning Phase',
  insane_illusionist_must_play_relic: 'The Curios Will Not Be Still',
};

const big = 'gilt-btn h-[42px] whitespace-nowrap px-4 text-[15px] font-semibold';
/** Stage buttons may fold a long place name onto a second line. */
const staged = 'gilt-btn flex min-h-[44px] max-w-[212px] items-center justify-center gap-2 px-3.5 py-1 text-[15px] font-semibold leading-[17px] narrow:max-w-[176px] narrow:px-2.5 narrow:text-[14px]';

function Banner({ art, title, text, children }: { art: ReactNode; title: string; text: ReactNode; children?: ReactNode }) {
  return (
    <section className="a-stage absolute inset-0 flex items-center gap-4 px-5 narrow:gap-3 narrow:px-3" style={{ background: 'linear-gradient(180deg,#40261a,#1a0f0a)', boxShadow: 'inset 0 -3px 0 #f0a44c' }} aria-label={title} role="region">
      <div className="flex w-[76px] flex-none justify-center">{art}</div>
      <div className="min-w-0 flex-1"><h2 className="truncate font-display text-[19px] font-bold leading-[22px] text-[#ffe0a8]">{title}</h2><div className="mt-0.5 line-clamp-3 max-w-[78ch] text-[15.5px] leading-[18px] text-[#f1e6cc] narrow:text-[14.5px] narrow:leading-[16.5px]">{text}</div></div>
      {children && <div className="flex flex-none items-center gap-2.5">{children}</div>}
    </section>
  );
}

export interface PromptChoice { readonly key: string; readonly label: string; readonly note?: string; readonly icon?: ReactNode; /** Null when the rules forbid it now. */ readonly run: (() => void) | null }
export interface PromptBrief { readonly art: ReactNode; readonly title: string; readonly text: string; readonly choices: readonly PromptChoice[] }

/** A banner prompt as a phone tells it: a line for the stage, and its answers for the thumb row. */
export function promptBrief({ state, prompt, legal, isMine, ownerName, watching = false, onAct }: Pick<PendingPromptProps, 'state' | 'prompt' | 'legal' | 'isMine' | 'ownerName' | 'watching' | 'onAct'>): PromptBrief | null {
  const title = PROMPT_TITLE[prompt.kind];
  const find = (id: InvestigatorId) => state.investigators.find((i) => i.id === id)!;
  const relics = actionsOf(legal, 'play_relic').length > 0;
  const answer = (action: GameAction | undefined) => (action ? () => onAct(action) : null);
  if (watching) return { art: <Hourglass size={34} className="text-[#f0a44c]" />, title: `${ownerName} is deciding...`, text: title, choices: [] };
  if (!isMine) return { art: <Hourglass size={34} className="text-[#f0a44c]" />, title, text: `Waiting for ${ownerName} to resolve it.${relics ? ' You may still play a Relic.' : ''}`, choices: [] };
  switch (prompt.kind) {
    case 'shoggoth_tie_break':
      return {
        art: <ShoggothTokenSvg size={46} />, title, text: `From ${LOCATIONS[prompt.shoggothFrom].name}, two roads are equally short. Choose below or on the map.`,
        choices: actionsOf(legal, 'resolve_shoggoth_tie_break').map((a) => ({ key: a.chosenNextLocation, label: LOCATIONS[a.chosenNextLocation].name, run: answer(a) })),
      };
    case 'insane_seal_sanctuary':
      return {
        art: <InvestigatorPawnSvg id={prompt.investigatorId} size={46} />, title, text: `The seal cures ${find(prompt.investigatorId).displayName}. Choose where they wake.`,
        choices: SANCTUARY_LOCATIONS.map((id) => {
          const shoggoth = state.locations[id].shoggoths > 0;
          return { key: id, label: LOCATIONS[id].name, note: shoggoth ? 'A Shoggoth is here' : 'Quiet for now', icon: shoggoth ? <ShoggothTokenSvg size={28} /> : <SanctuaryBadgeSvg size={24} />, run: answer(actionsOf(legal, 'resolve_insane_sanctuary').find((a) => a.sanctuary === id)) };
        }),
      };
    case 'atlach_nacha_choice': {
      const inv = find(prompt.pendingInvestigatorIds[0]!);
      const options = actionsOf(legal, 'resolve_atlach_nacha');
      return {
        art: <OldOneArtworkSvg oldOneId="atlach_nacha" size={48} />, title, text: `${inv.displayName} must pay in Sanity or let a Cultist come.`,
        choices: [
          { key: 'lose_sanity', label: 'Lose 1 Sanity', icon: <SanityOrbSvg filled size={20} />, run: answer(options.find((a) => a.choice === 'lose_sanity')) },
          { key: 'place_cultist', label: 'Place 1 Cultist', note: `at ${LOCATIONS[inv.locationId].name}`, icon: <CultistTokenSvg size={26} />, run: answer(options.find((a) => a.choice === 'place_cultist')) },
        ],
      };
    }
    case 'between_dread_rising':
      return {
        art: <DreadEyeSvg size={48} />, title, text: `${prompt.remainingDreadRisingCount === 1 ? 'One more card' : `${prompt.remainingDreadRisingCount} more cards`} must resolve. ${relics ? 'A glowing Relic may be played first.' : 'No Relic can be played now.'}`,
        choices: actionsOf(legal, 'continue_after_dread_rising').map((a) => ({ key: a.type, label: 'Resolve Next Dread Rising', run: answer(a) })),
      };
    case 'between_summoning_cards':
      return {
        art: <DreadEyeSvg size={48} />, title, text: `${prompt.cardsRemainingToDraw === 1 ? 'One Summoning card remains.' : `${prompt.cardsRemainingToDraw} Summoning cards remain.`} ${relics ? 'Any investigator may play a Relic first.' : 'Continue when ready.'}`,
        choices: actionsOf(legal, 'advance_summon').map((a) => ({ key: a.type, label: 'Draw Next Card', run: answer(a) })),
      };
    case 'post_summoning_window':
      return {
        art: <DreadEyeSvg size={48} />, title, text: `Summoning cards finished. ${relics ? 'Play a Relic before turn handoff, or end the turn.' : 'Ready to pass the turn.'}`,
        choices: actionsOf(legal, 'advance_summon').map((a) => ({ key: a.type, label: 'End Turn', run: answer(a) })),
      };
    default:
      return null;
  }
}

function ShuddeMell({ state, total, onAct, onPeek }: { state: GameState; total: number; onAct: PendingPromptProps['onAct']; onPeek: () => void }) {
  const [loss, setLoss] = useState<Readonly<Record<string, number>>>({});
  const need = Math.min(total, state.investigators.reduce((s, i) => s + i.sanity, 0));
  const spent = Object.values(loss).reduce((s, v) => s + v, 0);
  const action: GameAction = { type: 'resolve_shudde_mell', allocations: Object.fromEntries(Object.entries(loss).filter(([, v]) => v > 0)) };
  const ready = spent === need && validateAction(state, action) === null;
  return (
    <Dialog title={PROMPT_TITLE.shudde_mell_loss} width={640} onPeek={onPeek} note={<>Together the expedition loses <b>{need} Sanity</b>. Decide who bears it.</>}
      footer={<><span className="mr-auto text-[16px]"><span className="num text-[19px] font-semibold">{spent}</span> of <span className="num">{need}</span> assigned</span><button type="button" disabled={!ready} className={big} onClick={() => onAct(action)}>Accept the Loss</button></>}>
      <ul className="space-y-2">
        {state.investigators.map((i) => {
          const v = loss[i.id] ?? 0;
          return (
            <li key={i.id} className="flex items-center gap-3 rounded-[3px] border border-[#241b13]/30 bg-white/25 px-3 py-2 phone:flex-wrap phone:justify-end phone:gap-x-2 phone:gap-y-1 phone:px-2">
              <InvestigatorPawnSvg id={i.id} isInsane={i.isInsane} size={42} />
              <div className="min-w-0 flex-1 leading-tight"><div className="truncate text-[16.5px] font-semibold">{i.displayName}</div><div className="text-[14px] italic">{i.isInsane ? 'Already Insane' : i.sanity - v <= 0 ? 'Will go Insane' : INVESTIGATORS[i.id].name}</div></div>
              <SanityRow sanity={i.sanity - v} max={i.maxSanity} size={19} />
              <Stepper label={i.displayName} value={v} max={i.sanity} canAdd={spent < need} onChange={(n) => setLoss((all) => ({ ...all, [i.id]: n }))} />
            </li>
          );
        })}
      </ul>
    </Dialog>
  );
}

function Tsathoggua({ state, total, onAct, onPeek }: { state: GameState; total: number; onAct: PendingPromptProps['onAct']; onPeek: () => void }) {
  const [picked, setPicked] = useState<readonly string[]>([]);
  const need = Math.min(total, state.investigators.reduce((s, i) => s + i.hand.length, 0));
  const action: GameAction = { type: 'resolve_tsathoggua', discards: state.investigators.flatMap((i) => i.hand.filter((c) => picked.includes(c.uid)).map((c) => ({ investigatorId: i.id, cardUid: c.uid }))) };
  const ready = picked.length === need && validateAction(state, action) === null;
  return (
    <Dialog title={PROMPT_TITLE.tsathoggua_discard} width={920} onPeek={onPeek} note={<>Together the expedition discards <b>{need} card{need === 1 ? '' : 's'}</b> from any hands.</>}
      footer={<><span className="mr-auto text-[16px]"><span className="num text-[19px] font-semibold">{picked.length}</span> of <span className="num">{need}</span> chosen</span><button type="button" disabled={!ready} className={big} onClick={() => onAct(action)}>Surrender the Cards</button></>}>
      <div className="space-y-3">
        {state.investigators.map((i) => (
          <section key={i.id} className="flex items-start gap-3 border-b border-[#241b13]/25 pb-3 phone:flex-col phone:gap-1.5">
            <div className="flex w-[204px] flex-none items-center gap-2"><InvestigatorPawnSvg id={i.id} isInsane={i.isInsane} size={36} /><span className="truncate text-[16px] font-semibold">{i.displayName}</span></div>
            <div className="flex flex-wrap gap-2 pt-1">{i.hand.map((c) => { const on = picked.includes(c.uid); return <CardChip key={c.uid} card={c} selected={on} disabled={!on && picked.length >= need} onClick={() => setPicked((all) => (on ? all.filter((u) => u !== c.uid) : [...all, c.uid]))} />; })}{i.hand.length === 0 && <span className="italic">No cards</span>}</div>
          </section>
        ))}
      </div>
    </Dialog>
  );
}

const ORDINALS = ['1st (Next Drawn)', '2nd', '3rd', '4th'] as const;

function FolioOrder({ cards, onAct, onPeek }: { cards: readonly PlayerCard[]; onAct: PendingPromptProps['onAct']; onPeek: () => void }) {
  const [order, setOrder] = useState(cards);
  const swap = (i: number, j: number) => setOrder((all) => all.map((c, k) => (k === i ? all[j]! : k === j ? all[i]! : c)));
  const move = 'brass-btn flex h-8 flex-1 items-center justify-center gap-1 text-[13px] font-semibold disabled:opacity-35';
  return (
    <Dialog title={PROMPT_TITLE.bowdoin_folio_order} width={720} onPeek={onPeek} note="These cards return to the top of the Player deck in the order you set. The leftmost is drawn first."
      footer={<button type="button" className={big} onClick={() => onAct({ type: 'resolve_folio_order', orderedCardUids: order.map((c) => c.uid) })}>Close the Folio</button>}>
      <ol className="flex justify-center gap-4 pt-2 phone:grid phone:grid-cols-2 phone:justify-items-center phone:gap-x-2 phone:gap-y-3 lying:grid-cols-4">
        {order.map((c, i) => (
          <li key={c.uid} className="flex w-[142px] flex-col items-center gap-2">
            <span className="whitespace-nowrap font-display text-[13px] font-bold text-[#7a2c24]">{ORDINALS[i]}</span>
            {c.kind === 'dread_rising' ? <DreadRisingCardView scale="hand" /> : <HandCardView card={c} scale="hand" />}
            <span className="flex w-full gap-1"><button type="button" className={move} disabled={i === 0} aria-label={`Move Up, card ${i + 1}`} onClick={() => swap(i, i - 1)}><ArrowUp size={13} className="-rotate-90" />Up</button><button type="button" className={move} disabled={i === order.length - 1} aria-label={`Move Down, card ${i + 1}`} onClick={() => swap(i, i + 1)}>Down<ArrowDown size={13} className="-rotate-90" /></button></span>
          </li>
        ))}
      </ol>
    </Dialog>
  );
}

export function PendingPromptModal({ state, prompt, legal, isMine, ownerName, watching = false, onAct, onPlayRelic, onPeek }: PendingPromptProps) {
  const find = (id: InvestigatorId) => state.investigators.find((i) => i.id === id)!;
  const playable = new Set(actionsOf(legal, 'play_relic').map((a) => a.cardUid));
  if (watching) return <Banner art={<Hourglass size={52} className="text-[#f0a44c]" />} title={`${ownerName} is deciding...`} text={<><b className="font-semibold text-[#ffe0a8]">{PROMPT_TITLE[prompt.kind]}.</b> Play goes on once the choice is made.</>} />;
  if (!isMine) {
    return <Banner art={<Hourglass size={52} className="text-[#f0a44c]" />} title={PROMPT_TITLE[prompt.kind]} text={<>Waiting for {ownerName} to resolve...{playable.size > 0 && ' You may still play a Relic from your hand.'}</>} />;
  }
  switch (prompt.kind) {
    case 'hand_limit_discard': {
      const inv = find(prompt.investigatorId);
      // The engine lists one discard per Clue town, so any copy of that town maps to it.
      const discardFor = (card: HandCard) => actionsOf(legal, 'resolve_hand_limit_discard').find((a) => a.cardUid === card.uid || inv.hand.some((c) => c.uid === a.cardUid && c.kind === 'clue' && card.kind === 'clue' && c.town === card.town));
      const extra = inv.hand.length - prompt.mustReduceTo;
      return (
        <Dialog title={PROMPT_TITLE.hand_limit_discard} width={1190} onPeek={onPeek} note={<><b>{inv.displayName}</b> holds <span className="num">{inv.hand.length}</span> cards and may keep <span className="num">{prompt.mustReduceTo}</span>. Discard {extra} more, or play a Relic instead.</>}>
          <div className="flex flex-wrap justify-center gap-3 pt-1 phone:gap-x-1.5">
            {inv.hand.map((c) => {
              const discard = discardFor(c);
              return (
                <div key={c.uid} className="flex w-[112px] flex-col items-center gap-1.5 phone:w-[104px]">
                  <HandCardView card={c} scale="hand" />
                  <button type="button" disabled={!discard} aria-label={`Discard ${cardName(c)}`} onClick={() => { if (discard) onAct(discard); }} className="brass-btn h-8 w-full text-[14px] font-semibold">Discard</button>
                  {c.kind === 'relic' && <button type="button" disabled={!playable.has(c.uid)} aria-label={`Play ${cardName(c)}`} title={RELICS[c.relicId].rulesText} onClick={() => onPlayRelic(inv.id, c.uid)} className="gilt-btn h-8 w-full text-[14px] font-semibold">Play</button>}
                </div>
              );
            })}
          </div>
        </Dialog>
      );
    }
    case 'shoggoth_tie_break':
      return (
        <Banner art={<ShoggothTokenSvg size={72} />} title={PROMPT_TITLE.shoggoth_tie_break} text={<>From {LOCATIONS[prompt.shoggothFrom].name}, two roads to an open Gate are equally short. Choose here or on the map.</>}>
          {actionsOf(legal, 'resolve_shoggoth_tie_break').map((a) => <button key={a.chosenNextLocation} type="button" className={staged} onClick={() => onAct(a)}>{LOCATIONS[a.chosenNextLocation].name}</button>)}
        </Banner>
      );
    case 'insane_seal_sanctuary':
      return (
        <Banner art={<InvestigatorPawnSvg id={prompt.investigatorId} size={70} />} title={PROMPT_TITLE.insane_seal_sanctuary} text={<>Sealing the Gate cures {find(prompt.investigatorId).displayName}. Choose where they wake, at full Sanity and with 1 extra action.</>}>
          {SANCTUARY_LOCATIONS.map((id) => {
            const shoggoth = state.locations[id].shoggoths > 0;
            const action = actionsOf(legal, 'resolve_insane_sanctuary').find((a) => a.sanctuary === id);
            return <button key={id} type="button" disabled={!action} onClick={() => { if (action) onAct(action); }} className="gilt-btn flex h-[56px] items-center gap-2 px-4 text-left text-[15px] font-semibold leading-tight narrow:px-2.5 narrow:text-[14px]">{shoggoth ? <ShoggothTokenSvg size={32} /> : <SanctuaryBadgeSvg size={26} />}<span>{LOCATIONS[id].name}<span className="block text-[13px] font-medium" style={{ color: shoggoth ? '#7a1020' : '#24523f' }}>{shoggoth ? 'A Shoggoth is here' : 'Quiet for now'}</span></span></button>;
          })}
        </Banner>
      );
    case 'atlach_nacha_choice': {
      const inv = find(prompt.pendingInvestigatorIds[0]!);
      const options = actionsOf(legal, 'resolve_atlach_nacha');
      const lose = options.find((a) => a.choice === 'lose_sanity');
      const place = options.find((a) => a.choice === 'place_cultist');
      return (
        <Banner art={<OldOneArtworkSvg oldOneId="atlach_nacha" size={72} />} title={PROMPT_TITLE.atlach_nacha_choice} text={<>{inv.displayName} must pay in Sanity or let a Cultist come.{!lose && <span className="italic text-[#ffc9a0]"> {inv.isInsane ? 'An Insane investigator has no Sanity to give.' : 'The last Sanity cannot be given up here.'}</span>}{prompt.pendingInvestigatorIds.length > 1 && <span className="italic opacity-80"> {prompt.pendingInvestigatorIds.length - 1} more to choose after this.</span>}</>}>
          <button type="button" disabled={!lose} className={staged} onClick={() => { if (lose) onAct(lose); }}><SanityOrbSvg filled size={20} />Lose 1 Sanity</button>
          <button type="button" disabled={!place} className={`${staged} text-left`} onClick={() => { if (place) onAct(place); }}><CultistTokenSvg size={26} className="flex-none" /><span>Place 1 Cultist at {LOCATIONS[inv.locationId].name}</span></button>
        </Banner>
      );
    }
    case 'shudde_mell_loss':
      return <ShuddeMell state={state} total={prompt.totalSanityToLose} onAct={onAct} onPeek={onPeek} />;
    case 'tsathoggua_discard':
      return <Tsathoggua state={state} total={prompt.totalCardsToDiscard} onAct={onAct} onPeek={onPeek} />;
    case 'bowdoin_folio_order':
      return <FolioOrder key={prompt.peekedCards.map((c) => c.uid).join()} cards={prompt.peekedCards} onAct={onAct} onPeek={onPeek} />;
    case 'between_dread_rising':
      return (
        <Banner art={<DreadEyeSvg size={74} />} title={PROMPT_TITLE.between_dread_rising} text={<>The coast draws one breath. {prompt.remainingDreadRisingCount === 1 ? 'One more card' : `${prompt.remainingDreadRisingCount} more cards`} must resolve. {playable.size > 0 ? 'Any investigator may play a glowing Relic first.' : 'No Relic can be played now.'}</>}>
          {actionsOf(legal, 'continue_after_dread_rising').map((a) => <button key={a.type} type="button" className="gilt-btn h-[48px] px-6 font-display text-[16px] font-bold" onClick={() => onAct(a)}>Resolve Next Dread Rising</button>)}
        </Banner>
      );
    case 'between_summoning_cards':
      return (
        <Banner art={<DreadEyeSvg size={74} />} title={PROMPT_TITLE.between_summoning_cards} text={<>{prompt.cardsRemainingToDraw === 1 ? 'One Summoning card remains.' : `${prompt.cardsRemainingToDraw} Summoning cards remain.`} {playable.size > 0 ? 'Any eligible investigator may play a glowing Relic or trade before the next card.' : 'Ready for the next Summoning card.'}</>}>
          {actionsOf(legal, 'advance_summon').map((a) => <button key={a.type} type="button" className="gilt-btn h-[48px] px-6 font-display text-[16px] font-bold" onClick={() => onAct(a)}>Draw Next Summoning Card</button>)}
        </Banner>
      );
    case 'post_summoning_window':
      return (
        <Banner art={<DreadEyeSvg size={74} />} title={PROMPT_TITLE.post_summoning_window} text={<>Summoning resolved. {playable.size > 0 ? 'Any eligible investigator may play a glowing Relic before the turn passes.' : 'Ready to pass the turn.'}</>}>
          {actionsOf(legal, 'advance_summon').map((a) => <button key={a.type} type="button" className="gilt-btn h-[48px] px-6 font-display text-[16px] font-bold" onClick={() => onAct(a)}>End Turn</button>)}
        </Banner>
      );
    case 'insane_illusionist_must_play_relic': {
      const inv = find(prompt.investigatorId);
      return (
        <Dialog title={PROMPT_TITLE.insane_illusionist_must_play_relic} width={680} onPeek={onPeek} note={<><b>{inv.displayName}</b> is Insane and must play one Relic before the turn can end, even if it does nothing. No Sanity roll follows.</>}>
          <div className="flex flex-wrap justify-center gap-4">
            {inv.hand.map((c) => c.kind === 'relic' && <button key={c.uid} type="button" disabled={!playable.has(c.uid)} onClick={() => onPlayRelic(inv.id, c.uid)} className="flex w-[132px] flex-col items-center gap-2 rounded-[4px] border border-[#241b13]/35 bg-white/25 p-3 text-[15px] font-semibold hover:bg-white/60 disabled:opacity-45"><HandCardView card={c} scale="hand" />Play</button>)}
          </div>
        </Dialog>
      );
    }
  }
}
