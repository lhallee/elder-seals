import { Bus, X } from 'lucide-react';
import type { ReactNode } from 'react';
import { CultistTokenSvg, GateSigilSvg, ShoggothTokenSvg } from '../assets/svgArtwork';
import { LOCATIONS, RELICS, TOWN_IDS, TOWNS } from '../engine/catalog';
import type { GameAction, GameState, HandCard, LegalAction, LocationId } from '../engine/types';
import { HandCardView } from './InvestigatorSheet';
import { FREE_HOP, actionsOf, nextLooseMoves, type Targeting, type TargetingView } from './targeting';

export interface TargetingTrayProps {
  readonly mode: Targeting;
  readonly view: TargetingView;
  readonly state: GameState;
  readonly legal: readonly LegalAction[];
  readonly hand: readonly HandCard[];
  readonly onMode: (mode: Targeting | null) => void;
  readonly onLocation: (id: LocationId) => void;
  readonly onAct: (action: GameAction) => void;
}

const tab = 'brass-btn flex h-9 items-center gap-2 whitespace-nowrap px-3 text-[14.5px] font-semibold';

function DestinationList({ view, onPick }: { view: TargetingView; onPick: (id: LocationId) => void }) {
  return (
    <select aria-label="Destination" value="" onChange={(e) => { if (e.target.value) onPick(e.target.value as LocationId); }} className="field h-9 w-[200px] text-[14.5px] font-semibold" style={{ backgroundColor: '#e9dcbb' }}>
      <option value="">Or pick from a list</option>
      {TOWN_IDS.map((t) => {
        const own = view.reachable.filter((id) => LOCATIONS[id].town === t);
        return own.length > 0 && <optgroup key={t} label={TOWNS[t].name}>{own.map((id) => <option key={id} value={id}>{LOCATIONS[id].name}</option>)}</optgroup>;
      })}
    </select>
  );
}

function Tray({ art, title, hint, children, onCancel }: { art: ReactNode; title: string; hint: string; children?: ReactNode; onCancel: () => void }) {
  return (
    <div className="a-rise mt-1.5 flex min-h-0 flex-1 items-center gap-4 rounded-[4px] px-4" style={{ background: 'linear-gradient(180deg,#3a2f18,#1c160c)', boxShadow: 'inset 0 0 0 1.5px #b89347' }} role="region" aria-label={title}>
      <div className="flex-none">{art}</div>
      <div className="w-[250px] flex-none"><h2 className="font-display text-[17px] font-bold leading-tight text-[#ffe9b8]">{title}</h2><p className="mt-0.5 text-[14.5px] italic leading-[17px] text-[#dcc899]">{hint}</p></div>
      <div className="flex min-w-0 flex-1 items-center gap-2.5">{children}</div>
      <button type="button" onClick={onCancel} className={tab}><X size={15} />Cancel</button>
    </div>
  );
}

/** Takes the hand's place in the ledger while an action waits for a location, so the map stays clear. */
export function TargetingTray({ mode, view, state, legal, hand, onMode, onLocation, onAct }: TargetingTrayProps) {
  const cancel = () => onMode(null);
  const list = <DestinationList view={view} onPick={onLocation} />;
  switch (mode.kind) {
    case 'walk':
      return null;
    case 'bus': {
      const uids = new Set(actionsOf(legal, 'take_bus').map((a) => a.discardCardUid));
      const free = actionsOf(legal, 'correspondent_bus_hop').length > 0;
      return (
        <Tray art={<Bus size={44} className="text-[#ffc24d]" />} title="Take the Bus" hint={mode.uid === FREE_HOP ? 'No Clue is spent. Choose another Bus Stop.' : 'Choose the Clue to spend, then a lit location.'} onCancel={cancel}>
          {hand.filter((c) => uids.has(c.uid)).map((c) => <span key={c.uid} style={{ zoom: 0.78 }}><HandCardView card={c} scale="hand" selected={mode.uid === c.uid} onClick={() => onMode({ kind: 'bus', uid: c.uid })} /></span>)}
          {free && <button type="button" aria-pressed={mode.uid === FREE_HOP} onClick={() => onMode({ kind: 'bus', uid: FREE_HOP })} className={`${tab} ${mode.uid === FREE_HOP ? 'is-on' : ''}`}><Bus size={16} />Free Bus Hop</button>}
          <span className="ml-auto">{list}</span>
        </Tray>
      );
    }
    case 'gate':
      return <Tray art={<GateSigilSvg status="open" size={72} />} title="Traverse the Gate" hint="Follow a ley line to another open Gate. You roll the Sanity Die on arrival." onCancel={cancel}>{view.reachable.map((id) => <button key={id} type="button" className="gilt-btn h-10 whitespace-nowrap px-3.5 text-[14.5px] font-semibold" onClick={() => onLocation(id)}>{LOCATIONS[id].name}</button>)}</Tray>;
    case 'key':
      return <Tray art={<GateSigilSvg status="sealed" size={64} />} title={RELICS.silver_harbor_key.name} hint="Choose any location on the map." onCancel={cancel}>{list}</Tray>;
    case 'shift': {
      const has = (t: 'esotericist_move_cultist' | 'esotericist_move_shoggoth') => actionsOf(legal, t).length > 0;
      const noun = mode.what === 'cultist' ? 'Cultist' : 'Shoggoth';
      return (
        <Tray art={mode.what === 'cultist' ? <CultistTokenSvg size={58} /> : <ShoggothTokenSvg size={64} />} title="Turn the Lantern" hint={mode.from ? `Drive the ${noun} from ${LOCATIONS[mode.from].name} to a lit location.` : `Choose the ${noun} to drive.`} onCancel={cancel}>
          <button type="button" disabled={!has('esotericist_move_cultist')} className={`${tab} ${mode.what === 'cultist' ? 'is-on' : ''} disabled:opacity-45`} onClick={() => onMode({ kind: 'shift', what: 'cultist', from: null })}>Cultist, 1 action</button>
          <button type="button" disabled={!has('esotericist_move_shoggoth')} className={`${tab} ${mode.what === 'shoggoth' ? 'is-on' : ''} disabled:opacity-45`} onClick={() => onMode({ kind: 'shift', what: 'shoggoth', from: null })}>Shoggoth, 2 actions</button>
          {mode.from && <button type="button" className={tab} onClick={() => onMode({ ...mode, from: null })}>Choose another</button>}
          <span className="ml-auto">{list}</span>
        </Tray>
      );
    }
    case 'loose': {
      const more = nextLooseMoves(state, mode.moves).length > 0;
      const hint = mode.from ? `One step from ${LOCATIONS[mode.from].name}.` : mode.moves.length === 0 ? 'Choose the first Cultist.' : more ? 'Choose a second Cultist, or confirm.' : 'Confirm the moves.';
      return (
        <Tray art={<CultistTokenSvg count={2} size={60} />} title="Loose the Lantern" hint={hint} onCancel={cancel}>
          {mode.moves.map((m, i) => <span key={`${m.from}-${m.to}-${i}`} className="parchment rounded-[3px] px-2.5 py-1.5 text-[14px] font-semibold leading-tight">{LOCATIONS[m.from].name}<br />to {LOCATIONS[m.to].name}</span>)}
          {mode.moves.length > 0 && <button type="button" className={tab} onClick={() => onMode({ kind: 'loose', moves: mode.moves.slice(0, -1), from: null })}>Undo</button>}
          <span className="ml-auto flex items-center gap-2.5">{more && list}<button type="button" disabled={mode.moves.length === 0} className="gilt-btn h-10 whitespace-nowrap px-4 text-[14.5px] font-semibold" onClick={() => onAct({ type: 'esotericist_insane_move_cultists', moves: mode.moves })}>Move {mode.moves.length === 2 ? 'Both' : '1 Cultist'}</button></span>
        </Tray>
      );
    }
  }
}
