import { Dices, MapPin, ShieldCheck } from 'lucide-react';
import { useMemo, useState, type ReactNode } from 'react';
import { CultistTokenSvg, GateSigilSvg, InvestigatorPawnSvg, OldOneArtworkSvg, ShoggothTokenSvg, TownEmblemSvg } from '../assets/svgArtwork';
import { validateAction } from '../engine/actions';
import { INVESTIGATORS, LOCATION_IDS, LOCATIONS, OLD_ONES, RELICS, TOWN_IDS, TOWNS } from '../engine/catalog';
import { isExemptFromRelicSanityRoll } from '../engine/investigators';
import { checkRelicTiming } from '../engine/relics';
import type { ClueCard, GameAction, GameState, HandCard, InvestigatorId, LegalAction, LocationId, OldOneId, RelicCard, RelicId, RelicPlayPayload, TownId } from '../engine/types';
import { RelicCardView, RelicPills } from './Cards';
import { CardChip, Dialog, Stepper } from './Dialog';
import { SanityRow } from './InvestigatorSheet';
import { usePhoneLayout } from './mobileViewport';
import { actionsOf } from './targeting';

export interface RelicModalProps {
  readonly state: GameState;
  readonly legal: readonly LegalAction[];
  readonly actorId: InvestigatorId;
  readonly card: RelicCard;
  /** Destination already chosen on the map for the Silver Harbor Key. */
  readonly initialTo?: LocationId | null;
  readonly onPickOnMap: () => void;
  readonly onPlay: (action: GameAction) => void;
  readonly onClose: () => void;
  /** Shows the card to be read, with nothing offered. */
  readonly readOnly?: boolean;
}

type Payload<R extends RelicId> = Extract<RelicPlayPayload, { relicId: R }>;

const BEACON_LIMIT = 4;
const row = 'flex w-full items-center gap-2.5 rounded-[3px] border px-3 py-2 text-left text-[15.5px] font-semibold transition-colors';
const pickStyle = (on: boolean) => (on ? { background: '#241b13', color: '#ffe9b8', borderColor: '#241b13' } : { background: 'rgb(255 250 235 / .4)', borderColor: 'rgb(36 27 19 / .4)' });

function Pick({ on, onClick, children, label }: { on: boolean; onClick: () => void; children: ReactNode; label?: string }) {
  return <button type="button" role="radio" aria-checked={on} aria-label={label} onClick={onClick} className={`${row} hover:brightness-105`} style={pickStyle(on)}>{children}</button>;
}

const H = ({ children }: { children: ReactNode }) => <h3 className="mb-1.5 font-display text-[14px] font-bold">{children}</h3>;

/** First card of each distinct Clue town, since Clues of one town are interchangeable. */
function clueKinds(hand: readonly HandCard[]): readonly ClueCard[] {
  return TOWN_IDS.flatMap((town) => hand.filter((c): c is ClueCard => c.kind === 'clue' && c.town === town).slice(0, 1));
}

export function RelicModal({ state, legal, actorId, card, initialTo = null, onPickOnMap, onPlay, onClose, readOnly = false }: RelicModalProps) {
  const { isPhone } = usePhoneLayout();
  const actor = state.investigators.find((i) => i.id === actorId)!;
  const active = state.investigators[state.activePlayerIndex]!;
  const relic = RELICS[card.relicId];
  const options = useMemo(() => actionsOf(legal, 'play_relic').filter((a) => a.cardUid === card.uid).map((a) => a.payload), [legal, card.uid]);
  const first = options[0];
  const only = <R extends RelicId>(id: R) => options.filter((p): p is Payload<R> => p.relicId === id);

  const shoggothSpots = LOCATION_IDS.filter((id) => state.locations[id].shoggoths > 0);
  const cultistSpots = LOCATION_IDS.filter((id) => state.locations[id].cultists > 0).sort((a, b) => state.locations[b].cultists - state.locations[a].cultists);
  const wardTowns = only('granite_ward_stone').flatMap((p) => (p.town ? [p.town] : []));
  const discarded = only('mariners_sandglass').flatMap((p) => state.playerDiscard.filter((c) => c.uid === p.cardUid));
  const sleepers = only('sigil_of_leng').flatMap((p) => (p.targetOldOneId ? [p.targetOldOneId] : []));
  const teammates = state.investigators.filter((i) => i.id !== actorId && clueKinds(i.hand).length > 0);

  const [beaconMode, setBeaconMode] = useState<'cultists' | 'shoggoth'>(cultistSpots.length ? 'cultists' : 'shoggoth');
  const [purge, setPurge] = useState<Readonly<Partial<Record<LocationId, number>>>>({});
  const [spot, setSpot] = useState<LocationId | null>(shoggothSpots.length === 1 ? shoggothSpots[0]! : null);
  const [town, setTown] = useState<TownId | null>(wardTowns.length === 1 ? wardTowns[0]! : null);
  const [uid, setUid] = useState<string | null>(discarded.length === 1 ? discarded[0]!.uid : null);
  const [oldOne, setOldOne] = useState<OldOneId | null>(sleepers.length === 1 ? sleepers[0]! : null);
  const [to, setTo] = useState<LocationId | null>(initialTo);
  const [bell, setBell] = useState<'all' | InvestigatorId>('all');
  const [mine, setMine] = useState<string | null>(null);
  const [theirs, setTheirs] = useState<{ readonly id: InvestigatorId; readonly uid: string } | null>(null);
  const purged = Object.values(purge).reduce((s, v) => s + v, 0);

  // The engine offers a no-op payload only when a forced play has no target at all.
  const noTarget = first !== undefined && (('mode' in first && first.mode === 'noop') || ('town' in first && first.town === null) || ('cardUid' in first && first.cardUid === null) || ('targetOldOneId' in first && first.targetOldOneId === null));

  const payload = ((): RelicPlayPayload | null => {
    if (!first) return null;
    if (noTarget) return first;
    switch (card.relicId) {
      case 'beacon_lamp':
        if (beaconMode === 'shoggoth') return spot && { relicId: 'beacon_lamp', mode: 'shoggoth', targetLocation: spot };
        return purged > 0 ? { relicId: 'beacon_lamp', mode: 'cultists', targets: cultistSpots.flatMap((id) => Array.from({ length: purge[id] ?? 0 }, () => id)) } : null;
      case 'granite_ward_stone': return town && { relicId: 'granite_ward_stone', town };
      case 'mariners_sandglass': return uid === null ? null : { relicId: 'mariners_sandglass', cardUid: uid };
      case 'sigil_of_leng': return oldOne && { relicId: 'sigil_of_leng', targetOldOneId: oldOne };
      case 'silver_harbor_key': return to && { relicId: 'silver_harbor_key', to };
      case 'fog_bell_chime': return bell === 'all' ? { relicId: 'fog_bell_chime', mode: 'all_plus_one' } : { relicId: 'fog_bell_chime', mode: 'one_full', targetInvestigatorId: bell };
      case 'binnacle_mirror': return mine === null || theirs === null ? null : { relicId: 'binnacle_mirror', myClueUid: mine, otherInvestigatorId: theirs.id, theirClueUid: theirs.uid };
      default: return first;
    }
  })();
  const action: GameAction | null = payload && { type: 'play_relic', actorId, cardUid: card.uid, payload };
  const problem = action ? validateAction(state, action) : null;

  const timing = checkRelicTiming(state, actorId, card.relicId);
  const blocked = options.length > 0 ? null
    : !timing.allowed ? timing.explanation
      : legal.length > 0 ? 'This Relic has no valid target right now.' : `Only ${actor.displayName} may play this Relic, once the table is ready.`;

  const exempt = isExemptFromRelicSanityRoll(actor);
  const shielded = state.activeRelicEffects.strongboxImmunity !== null;
  const rolls = relic.requiresSanityRoll && !exempt && !shielded;
  const rollText = rolls ? `${actor.displayName} rolls the Sanity Die` : !relic.requiresSanityRoll ? 'No Sanity roll' : exempt ? 'No roll, the Insane Illusionist is exempt' : `No roll, the ${RELICS.caulked_iron_box.name} holds`;

  const chooser = ((): ReactNode => {
    if (blocked || noTarget) return null;
    switch (card.relicId) {
      case 'beacon_lamp':
        return (
          <>
            <div className="mb-2.5 grid grid-cols-2 gap-2" role="radiogroup" aria-label="Beacon target">
              <Pick on={beaconMode === 'cultists'} onClick={() => setBeaconMode('cultists')}><CultistTokenSvg size={26} />Up to 4 Cultists</Pick>
              <Pick on={beaconMode === 'shoggoth'} onClick={() => setBeaconMode('shoggoth')}><ShoggothTokenSvg size={28} />1 Shoggoth</Pick>
            </div>
            {beaconMode === 'cultists' ? (
              <>
                <H>Chosen <span className="num">{purged}</span> of {BEACON_LIMIT}</H>
                <ul className="grid grid-cols-2 gap-x-4 gap-y-1.5 phone:grid-cols-1 lying:grid-cols-2">
                  {cultistSpots.map((id) => (
                    <li key={id} className="flex items-center gap-2 border-b border-[#241b13]/20 pb-1.5 text-[15px]">
                      <TownEmblemSvg town={LOCATIONS[id].town} size={22} /><span className="min-w-0 flex-1 truncate font-semibold" title={`${state.locations[id].cultists} Cultists here`}>{LOCATIONS[id].name}<span className="num ml-1.5 text-[13px] font-normal text-[#7a2c24]">×{state.locations[id].cultists}</span></span>
                      <Stepper label={LOCATIONS[id].name} value={purge[id] ?? 0} max={state.locations[id].cultists} canAdd={purged < BEACON_LIMIT} onChange={(v) => setPurge((all) => ({ ...all, [id]: v }))} />
                    </li>
                  ))}
                  {cultistSpots.length === 0 && <li className="col-span-2 italic">No Cultists stand on the board.</li>}
                </ul>
              </>
            ) : (
              <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="Shoggoth">
                {shoggothSpots.map((id) => <Pick key={id} on={spot === id} onClick={() => setSpot(id)}><ShoggothTokenSvg size={28} />{LOCATIONS[id].name}</Pick>)}
                {shoggothSpots.length === 0 && <p className="col-span-2 italic">No Shoggoth stands on the board.</p>}
              </div>
            )}
          </>
        );
      case 'granite_ward_stone':
        return <><H>Ward one sealed Gate</H><div className="grid grid-cols-2 gap-2" role="radiogroup">{wardTowns.map((t) => <Pick key={t} on={town === t} onClick={() => setTown(t)}><GateSigilSvg status="sealed" size={30} />{TOWNS[t].name}</Pick>)}</div></>;
      case 'mariners_sandglass':
        return <><H>Clues in the discard pile, for {active.displayName}</H><div className="flex flex-wrap gap-2">{discarded.map((c) => <CardChip key={c.uid} card={c} selected={uid === c.uid} onClick={() => setUid(c.uid)} />)}</div></>;
      case 'sigil_of_leng':
        return <><H>Cancel one Permanent Old One</H><div className="space-y-2" role="radiogroup">{sleepers.map((id) => <Pick key={id} on={oldOne === id} onClick={() => setOldOne(id)}><span className="flex h-11 w-11 flex-none items-center justify-center rounded-[3px] bg-[#38101a]"><OldOneArtworkSvg oldOneId={id} size={38} /></span><span className="leading-tight">{OLD_ONES[id].name}<span className="block text-[14px] font-normal italic">{OLD_ONES[id].rulesText}</span></span></Pick>)}</div></>;
      case 'silver_harbor_key':
        return (
          <>
            <div className="mb-2 flex items-center justify-between"><H>{to ? `Bound for ${LOCATIONS[to].name}` : `Send ${active.displayName} anywhere`}</H><button type="button" onClick={onPickOnMap} className="brass-btn flex items-center gap-1.5 px-2.5 py-1 text-[14px] font-semibold"><MapPin size={14} />Choose on the map</button></div>
            <div className="grid grid-cols-4 gap-2 phone:grid-cols-2 lying:grid-cols-4">
              {TOWN_IDS.map((t) => (
                <div key={t}><div className="mb-1 flex items-center gap-1 font-display text-[13px] font-bold"><TownEmblemSvg town={t} size={22} />{TOWNS[t].name}</div>
                  {LOCATION_IDS.filter((id) => LOCATIONS[id].town === t).map((id) => <button key={id} type="button" disabled={id === active.locationId} aria-pressed={to === id} onClick={() => setTo(id)} className="mb-1 block w-full rounded-[2px] border px-1.5 py-[3px] text-left text-[13px] font-semibold leading-tight disabled:opacity-40" style={pickStyle(to === id)}>{LOCATIONS[id].name}</button>)}
                </div>
              ))}
            </div>
          </>
        );
      case 'fog_bell_chime':
        return (
          <div className="space-y-2" role="radiogroup" aria-label="Fog bell">
            <Pick on={bell === 'all'} onClick={() => setBell('all')}>All investigators +1 Sanity</Pick>
            <H>Or one investigator to full Sanity</H>
            <div className="grid grid-cols-2 gap-2">{state.investigators.map((i) => <Pick key={i.id} on={bell === i.id} onClick={() => setBell(i.id)}><InvestigatorPawnSvg id={i.id} isInsane={i.isInsane} size={34} /><span className="min-w-0 leading-tight"><span className="block truncate">{i.displayName}</span><SanityRow sanity={i.sanity} max={i.maxSanity} size={13} /></span></Pick>)}</div>
          </div>
        );
      case 'binnacle_mirror':
        return (
          <>
            <H>{actor.displayName} gives</H>
            <div className="mb-3 flex flex-wrap gap-2">{clueKinds(actor.hand).map((c) => <CardChip key={c.uid} card={c} selected={mine === c.uid} onClick={() => setMine(c.uid)} />)}</div>
            <H>And receives</H>
            {teammates.map((i) => <div key={i.id} className="mb-2 flex items-center gap-2"><InvestigatorPawnSvg id={i.id} isInsane={i.isInsane} size={30} /><span className="w-[148px] truncate text-[15px] font-semibold phone:w-[84px]">{i.displayName}</span><span className="flex flex-wrap gap-1.5">{clueKinds(i.hand).map((c) => <CardChip key={c.uid} card={c} selected={theirs?.uid === c.uid} onClick={() => setTheirs({ id: i.id, uid: c.uid })} />)}</span></div>)}
          </>
        );
      default:
        return null;
    }
  })();

  return (
    <Dialog
      title={relic.name} width={860} onClose={onClose}
      note={<span className="italic text-[#55432f]">Held by {actor.displayName}, {INVESTIGATORS[actorId].name}</span>}
      footer={readOnly ? <button type="button" className="brass-btn h-11 px-7 text-[15.5px] font-semibold" onClick={onClose}>Close</button> : (
        <>
          <span className="mr-auto flex items-center gap-2 rounded-[3px] px-3 py-1.5 text-[15px] font-semibold phone:mr-0 phone:w-full phone:justify-center phone:text-[14px]" style={rolls ? { background: '#3a2558', color: '#f1e2ff' } : { background: '#1f5a47', color: '#dcffef' }}>{rolls ? <Dices size={17} /> : <ShieldCheck size={17} />}{rollText}</span>
          <button type="button" className="brass-btn h-11 px-5 text-[15.5px] font-semibold" onClick={onClose}>Keep It</button>
          <button type="button" className="gilt-btn h-11 px-7 font-display text-[16px] font-bold" disabled={!action || problem !== null || blocked !== null} onClick={() => { if (action && problem === null) onPlay(action); }}>{noTarget ? 'Play for No Effect' : 'Play Relic'}</button>
        </>
      )}
    >
      <div className="flex gap-6 phone:flex-col phone:gap-3">
        {/* A phone keeps the card small beside its rule, so the choices below stay in view. */}
        {isPhone ? <div className="flex gap-3"><RelicCardView relicId={card.relicId} scale="hand" /><div className="min-w-0 flex-1"><div className="flex justify-start"><RelicPills relicId={card.relicId} /></div><p className="mt-1.5 text-[15px] font-medium leading-[18px]">{relic.rulesText}</p></div></div> : <RelicCardView relicId={card.relicId} scale="full" />}
        <div className="min-w-0 flex-1">
          {readOnly && <>{!isPhone && <p className="text-[18px] leading-[24px]">{relic.rulesText}</p>}{relic.clarification && <p className="mt-2.5 text-[15.5px] italic leading-[20px] text-[#55432f]">{relic.clarification}</p>}</>}
          {!readOnly && <>
          {blocked && <p className="rounded-[3px] border-2 border-[#7a2c24]/60 bg-[#7a2c24]/10 p-3 text-[16px] font-medium leading-[21px] text-[#6a1f1a]">{blocked}</p>}
          {noTarget && <p className="text-[16.5px] leading-[22px]">There is nothing for this Relic to act on. The Insane Antiquarian Illusionist must still play one each turn, so it can be spent for no effect.</p>}
          {!blocked && !noTarget && (chooser ?? <>{!isPhone && <p className="text-[18px] leading-[24px]">{relic.rulesText}</p>}{relic.clarification && <p className="mt-2.5 text-[15.5px] italic leading-[20px] text-[#55432f]">{relic.clarification}</p>}</>)}
          {!blocked && problem && <p className="mt-2 text-[14.5px] font-medium text-[#8d1f31]">{problem}</p>}
          </>}
        </div>
      </div>
    </Dialog>
  );
}
