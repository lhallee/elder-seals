/**
 * The Keeper Console: whoever holds the Keeper's passphrase may move any player to any seat, play for anyone, and
 * take over as host. It opens on what the controller says is unlocked and on nothing else.
 */
import { ArrowLeftRight, Crown, KeyRound, LockKeyhole, Undo2, Users, X } from 'lucide-react';
import { useState, type CSSProperties, type FormEvent, type ReactNode } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import type { GmUnlockResult } from '../auth/wardGate';
import { INVESTIGATOR_IDS, INVESTIGATORS } from '../engine/catalog';
import type { InvestigatorId } from '../engine/types';
import { isSeatOpenForClaim, type LobbyPlayer, type LobbyState, type SpectatorPeer } from '../net';
import type { GameControllerViewModel } from '../state/useGameController';
import { BotCrestSvg } from './BotBadge';
import { Filigree } from './Cards';
import { useEscape } from './useEscape';
import { KeeperLamp, SeatStatus, isOnline } from './SessionMenu';

const REFUSAL: Readonly<Record<NonNullable<GmUnlockResult['reason']>, string>> = {
  empty_passphrase: 'Enter the passphrase first.',
  incorrect_passphrase: 'That is not the Keeper passphrase. Check it and try again.',
};

const picker = 'field h-[36px] min-w-0 text-[14.5px] font-semibold phone:h-11';
/** Opaque, because some of these stand on iron. */
const PICKER: CSSProperties = { padding: '2px 6px', background: '#efe4c9' };
const small = 'h-[36px] whitespace-nowrap px-3 text-[14px] font-semibold disabled:opacity-55 phone:h-11';

function H({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return <div className="mb-1.5 mt-4 flex items-baseline justify-between gap-3 phone:mt-3.5"><h3 className="flex-none font-display text-[15px] font-bold leading-tight">{children}</h3>{aside && <span className="text-right text-[13.5px] italic leading-[16px] text-[#55432f]">{aside}</span>}</div>;
}

function Shell({ locked, title, width, onClose, children }: { locked: boolean; title: ReactNode; width: number; onClose: () => void; children: ReactNode }) {
  useEscape(onClose);
  return (
    <div className="absolute inset-0 z-[78] flex items-center justify-center bg-[#050302]/75 p-5 phone:px-1.5 phone:py-1.5" onClick={onClose} data-keeper-backdrop>
      <div
        role="dialog" aria-modal="true" aria-label="Keeper Console" data-keeper-modal={locked ? 'locked' : 'unlocked'} onClick={(e) => e.stopPropagation()}
        className="parchment a-rise relative flex max-h-[88dvh] w-full flex-col rounded-[4px] phone:max-h-[min(100%,94dvh)]" style={{ maxWidth: width, border: '3px solid #8d6d30', outline: '1px solid #241b13', boxShadow: '0 30px 80px rgb(0 0 0 / .8), inset 0 0 40px rgb(110 72 28 / .3)' }}
      >
        <Filigree size={17} />
        <header className="flex flex-none items-center gap-2.5 px-5 pb-2 pt-3.5 phone:px-3.5 phone:pb-1 phone:pt-2">
          <h2 className="flex min-w-0 flex-1 items-center gap-2.5 font-display text-[21px] font-bold leading-tight phone:text-[17px]"><KeyRound size={20} className={`flex-none text-[#7a2c24] ${locked ? '' : 'phone:hidden lying:block'}`} />{title}</h2>
          <button type="button" onClick={onClose} aria-label="Close" className="flex flex-none items-center justify-center rounded p-1.5 hover:bg-black/10 phone:h-11 phone:w-11"><X size={21} /></button>
        </header>
        <div className="rule-ink mx-5 flex-none phone:mx-3.5" />
        <div className="scroll-brass min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain px-5 pb-5 pt-3 phone:px-3.5 phone:pb-3.5">{children}</div>
      </div>
    </div>
  );
}

function LockedView({ gm }: { gm: GameControllerViewModel['gm'] }) {
  const [passphrase, setPassphrase] = useState('');
  const [refusal, setRefusal] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    const result = await gm.unlock(passphrase);
    setBusy(false);
    if (result.ok) return;
    setRefusal(REFUSAL[result.reason ?? 'incorrect_passphrase']);
    setPassphrase('');
  };
  return (
    <form onSubmit={submit} className="flex flex-col gap-3">
      <p className="text-[16px] leading-[20px] phone:text-[15px] phone:leading-[19px]">The Keeper may move any player, play any seat, and take over as host. This tab stays unlocked until it is closed or locked again.</p>
      <input type="password" autoFocus autoComplete="off" data-keeper-passphrase aria-label="Keeper passphrase" aria-invalid={refusal !== null} aria-describedby={refusal ? 'keeper-refusal' : undefined} placeholder="Enter Keeper passphrase" value={passphrase} onChange={(e) => { setPassphrase(e.target.value); setRefusal(null); }} className="field h-11 text-[17px]" />
      {refusal && <p id="keeper-refusal" role="alert" data-keeper-refusal className="text-[15px] font-semibold leading-[18px] text-[#8d1f31]">{refusal}</p>}
      <button type="submit" data-keeper-unlock disabled={busy} className="gilt-btn flex h-[48px] items-center justify-center gap-2 font-display text-[16px] font-bold"><KeyRound size={18} />Unlock Keeper Override</button>
    </form>
  );
}

function Switch({ on, label, note, icon, disabled, name, onToggle }: { on: boolean; label: string; note: string; icon: ReactNode; disabled?: boolean; name: 'control-all' | 'allow-undo'; onToggle: () => void }) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label={label} disabled={disabled} {...{ [`data-keeper-${name}`]: on }} onClick={onToggle} className="brass-btn flex min-h-[50px] w-full items-center gap-2.5 px-3 py-1.5 text-left disabled:opacity-55">
      <span className="flex-none text-[#f3dda0]">{icon}</span>
      <span className="min-w-0 flex-1 leading-tight"><span className="block text-[15px] font-semibold">{label}</span><span className="block text-[13px] leading-[15px] opacity-85">{note}</span></span>
      <span className="relative h-[20px] w-[38px] flex-none rounded-full transition-colors" style={{ background: on ? '#2c8c6e' : '#17130c', boxShadow: 'inset 0 0 0 1px #b89347' }}><span className="absolute top-[3px] h-[14px] w-[14px] rounded-full transition-[left]" style={{ left: on ? 21 : 3, background: 'radial-gradient(circle at 35% 30%,#fbeec5,#b8893a)' }} /></span>
    </button>
  );
}

/** One seat as the Keeper sees it, before launch and after. */
interface Seat {
  readonly key: string;
  /** Null while its player has chosen no one yet. */
  readonly id: InvestigatorId | null;
  readonly player: LobbyPlayer | undefined;
}

function SpectatorRow({ spectator: s, isMe, seats, labelOf, onSeat }: { spectator: SpectatorPeer; isMe: boolean; /** Open seats first. */ seats: readonly InvestigatorId[]; labelOf: (id: InvestigatorId) => string; onSeat: (id: InvestigatorId) => void }) {
  const [picked, setPicked] = useState<InvestigatorId | null>(null);
  const target = picked && seats.includes(picked) ? picked : seats[0];
  return (
    <li className="flex min-w-0 items-center gap-2 rounded-[3px] bg-white/35 px-2.5 py-1.5 phone:flex-wrap" style={{ boxShadow: 'inset 0 0 0 1px rgb(90 62 28 / .45)' }} data-keeper-spectator={s.playerId}>
      <span className="flex min-w-0 flex-1 items-center gap-2 phone:basis-full lying:basis-0">
        <i className="h-[9px] w-[9px] flex-none rounded-full" role="img" aria-label={s.connected ? 'Connected' : 'Disconnected'} style={{ background: s.connected ? '#2f8a65' : '#c07a1e', boxShadow: '0 0 0 1px #241b13' }} />
        <span className="truncate text-[15.5px] font-semibold">{s.name}</span>{isMe ? <i className="flex-none text-[14px]">you</i> : s.isHost && <i className="flex-none text-[14px]">host</i>}
      </span>
      <select aria-label={`Move ${s.name} to seat`} data-keeper-promote-select={s.playerId} value={target ?? ''} onChange={(e) => setPicked(e.target.value as InvestigatorId)} className={`${picker} !w-[228px] phone:!w-auto phone:flex-1`} style={PICKER}>{seats.map((id) => <option key={id} value={id}>{labelOf(id)}</option>)}</select>
      <button type="button" data-keeper-promote={s.playerId} disabled={!target} onClick={() => { if (target) onSeat(target); }} className={`brass-btn ${small}`}>Seat</button>
    </li>
  );
}

function RoomControls({ controller: c, lobby }: { controller: GameControllerViewModel; lobby: LobbyState }) {
  const { gm, liveState, spectators, localPlayerId } = c;
  const [swapA, setSwapA] = useState<InvestigatorId | null>(null);
  const [swapB, setSwapB] = useState<InvestigatorId | null>(null);
  const [handoff, setHandoff] = useState<{ readonly ok: boolean; readonly text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const isHost = c.mode === 'online_host';
  // Only the host can move anyone, so a guest whose line is down may still take the room over, and nothing else.
  const cut = c.roomStatus.status !== 'connected';

  const seats: readonly Seat[] = liveState
    ? liveState.investigators.map(({ id }) => ({ key: id, id, player: lobby.players.find((p) => p.assignedInvestigatorIds.includes(id)) }))
    : lobby.players.map((player) => ({ key: player.playerId, id: player.selectedInvestigatorId, player }));
  const holderOf = (id: InvestigatorId) => seats.find((s) => s.id === id)?.player;
  const labelOf = (id: InvestigatorId) => { const p = holderOf(id); return `${INVESTIGATORS[id].name}${p ? ` (${p.name}${liveState && isSeatOpenForClaim(p) ? ', away' : ''})` : ''}`; };
  const taken = seats.flatMap((s) => (s.id ? [s.id] : []));
  const roster: readonly InvestigatorId[] = liveState ? taken : [...taken, ...INVESTIGATOR_IDS.filter((id) => !taken.includes(id))];
  // Derived on every pass, so the two stay distinct and in play however the roster changes beneath them.
  const a = swapA && roster.includes(swapA) ? swapA : roster.find((id) => id !== swapB);
  const b = swapB && swapB !== a && roster.includes(swapB) ? swapB : roster.find((id) => id !== a);
  const canSwap = a !== undefined && b !== undefined && !cut && (holderOf(a) !== undefined || holderOf(b) !== undefined);
  const free = (id: InvestigatorId) => { const p = holderOf(id); return !p || (liveState !== null && isSeatOpenForClaim(p)); };
  const seatable = [...roster.filter(free), ...roster.filter((id) => !free(id))];
  const present = [...lobby.players.filter((p) => !isSeatOpenForClaim(p)), ...spectators.filter((s) => s.connected)];

  const becomeHost = async () => {
    setBusy(true);
    setHandoff(null);
    const result = await gm.becomeHost();
    setBusy(false);
    setHandoff(result.ok ? { ok: true, text: `You are the host now. Room ${result.roomCode} keeps its code.` } : { ok: false, text: result.reason });
  };
  const hostNote = handoff ?? (isHost ? { ok: true, text: 'This browser keeps the table.' } : liveState ? { ok: true, text: c.isSpectator ? 'Same room code. You also take the host’s seat.' : 'Same room code, and you keep your seat.' } : { ok: true, text: 'Available once the expedition sets out.' });

  return (
    <>
      <div className="grid grid-cols-3 gap-2 phone:grid-cols-1 lying:grid-cols-3" role="group" aria-label="Table">
        <button type="button" data-keeper-become-host disabled={isHost || busy || liveState === null} onClick={() => void becomeHost()} className="gilt-btn flex min-h-[50px] items-center gap-2.5 px-3 py-1.5 text-left">
          <Crown size={18} className="flex-none" /><span className="min-w-0 leading-tight"><span className="block text-[15px] font-semibold">{isHost ? 'Already Host' : busy ? 'Taking Over' : 'Become Host'}</span><span className="block text-[13px] leading-[15px]" role={handoff ? (handoff.ok ? 'status' : 'alert') : undefined} data-keeper-host-note>{hostNote.text}</span></span>
        </button>
        <Switch name="control-all" on={gm.controlAllSeats} disabled={cut} icon={<Users size={18} />} label="Control All Seats" note="Act for whoever holds the turn" onToggle={() => gm.setControlAllSeats(!gm.controlAllSeats)} />
        <Switch name="allow-undo" on={c.allowUndo} disabled={cut} icon={<Undo2 size={18} />} label="Safe Undo" note="Until a die or card is turned" onToggle={() => gm.setAllowUndo(!c.allowUndo)} />
      </div>

      <H>Swap Two Seats</H>
      <div className="grid grid-cols-[1fr_auto_1fr_auto] items-center gap-2 phone:grid-cols-2 lying:grid-cols-[1fr_auto_1fr_auto]">
        <select aria-label="First seat to swap" data-keeper-swap-a value={a ?? ''} onChange={(e) => { const next = e.target.value as InvestigatorId; if (next === b) setSwapB(a ?? null); setSwapA(next); }} className={picker} style={PICKER}>{roster.map((id) => <option key={id} value={id}>{labelOf(id)}</option>)}</select>
        <ArrowLeftRight size={17} className="flex-none phone:hidden lying:block" aria-hidden />
        <select aria-label="Second seat to swap" data-keeper-swap-b value={b ?? ''} onChange={(e) => { const next = e.target.value as InvestigatorId; if (next === a) setSwapA(b ?? null); else setSwapA(a ?? null); setSwapB(next); }} className={picker} style={PICKER}>{roster.map((id) => <option key={id} value={id}>{labelOf(id)}</option>)}</select>
        <button type="button" data-keeper-swap disabled={!canSwap} onClick={() => { if (a && b) gm.swapSeats(a, b); }} className={`gilt-btn ${small} phone:col-span-2 lying:col-span-1`}>Swap Seats</button>
      </div>

      <H aside={liveState ? undefined : 'Before launch'}>Seats</H>
      <ul className="grid grid-cols-2 gap-2 phone:grid-cols-1 lying:grid-cols-2">
        {seats.map(({ key, id, player }) => {
          const open = !player || (liveState !== null && isSeatOpenForClaim(player));
          const proxies = present.filter((p) => p.playerId !== player?.playerId);
          const proxy = player?.proxyByPlayerId ?? '';
          return (
            <li key={key} data-keeper-seat={id ?? 'undecided'} className="iron min-w-0 rounded-[4px] p-2.5 text-[#eadfc8]" style={{ boxShadow: `inset 0 0 0 1.5px ${liveState && open ? '#a8741f' : '#8d6d30'}` }}>
              <div className="flex items-center gap-2.5">
                {id ? <InvestigatorPawnSvg id={id} size={42} className="flex-none" /> : <span className="h-[42px] w-[42px] flex-none rounded-full border-2 border-dashed border-[#785c26]" />}
                <div className="min-w-0 flex-1">
                  <div className="truncate font-display text-[13.5px] font-bold leading-[17px] text-[#f8e9c4]">{id ? INVESTIGATORS[id].name : 'No investigator chosen'}</div>
                  <div className="truncate text-[14.5px] italic leading-[18px] text-[#dcc899]">{player?.name ?? 'No one'}{player?.playerId === localPlayerId ? ', you' : player?.isHost ? ', host' : ''}</div>
                  <div className="mt-1 flex flex-wrap gap-1"><SeatStatus seat={player} lobby={lobby} localPlayerId={localPlayerId} /></div>
                </div>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-1.5">
                <button type="button" data-keeper-demote={id ?? undefined} disabled={!id || open || cut} title={id ? undefined : 'This player must choose an investigator first'} onClick={() => { if (id) gm.moveSeatToSpectator(id); }} className={`brass-btn ${small} !px-1.5`}>Move to Spectator</button>
                {liveState && id && <button type="button" data-keeper-bot={id} aria-pressed={Boolean(player?.isBot)} disabled={cut} onClick={() => gm.setSeatBot(id, !player?.isBot)} title={player?.isBot ? 'The seat stands open again' : 'An AI plays this seat until someone claims it'} className={`brass-btn ${small} flex items-center justify-center gap-1.5 !px-1.5 ${player?.isBot ? 'is-on' : ''}`}><BotCrestSvg size={17} />{player?.isBot ? 'Release Bot' : 'Assign Bot'}</button>}
                {liveState && id && (
                  <label className={`min-w-0 ${spectators.length > 0 ? '' : 'col-span-2'}`}><span className="mb-0.5 block text-[12.5px] leading-[14px] text-[#dcc899]">Set Proxy</span>
                    <select data-keeper-proxy={id} disabled={cut} value={proxy} onChange={(e) => gm.setSeatProxy(id, e.target.value || null)} className={picker} style={PICKER}>
                      <option value="">No Proxy</option>
                      {proxy && !proxies.some((p) => p.playerId === proxy) && <option value={proxy}>Someone away</option>}
                      {proxies.map((p) => <option key={p.playerId} value={p.playerId}>{p.name}{p.playerId === localPlayerId ? ' (you)' : ''}</option>)}
                    </select>
                  </label>
                )}
                {id && spectators.length > 0 && (
                  <label className="min-w-0"><span className={`mb-0.5 block text-[12.5px] leading-[14px] text-[#dcc899] ${liveState ? '' : 'sr-only'}`}>Seat Spectator</span>
                    <select data-keeper-seat-spec={id} disabled={cut} value="" onChange={(e) => { if (e.target.value) gm.assignSpectatorToSeat(e.target.value, id); }} className={picker} style={PICKER}>
                      <option value="">{liveState ? 'Choose' : 'Seat Spectator'}</option>
                      {spectators.map((s) => <option key={s.playerId} value={s.playerId}>{s.name}{s.playerId === localPlayerId ? ' (you)' : ''}</option>)}
                    </select>
                  </label>
                )}
              </div>
            </li>
          );
        })}
      </ul>

      <H aside={spectators.length > 0 && liveState ? 'Whoever holds the seat looks on' : undefined}>Spectators ({spectators.length})</H>
      {spectators.length === 0 ? <p className="text-[15px] italic text-[#55432f]">No one is looking on.</p> : (
        <ul className="grid grid-cols-1 gap-1.5" data-keeper-spectators>{spectators.map((s) => <SpectatorRow key={s.playerId} spectator={s} isMe={s.playerId === localPlayerId} seats={cut ? [] : seatable} labelOf={labelOf} onSeat={(id) => gm.assignSpectatorToSeat(s.playerId, id)} />)}</ul>
      )}
    </>
  );
}

export function KeeperModal({ controller: c, onClose }: { controller: GameControllerViewModel; onClose: () => void }) {
  const { gm, lobby } = c;
  if (!gm.unlocked) return <Shell key="locked" locked title="Keeper Console" width={460} onClose={onClose}><LockedView gm={gm} /></Shell>;
  const room = isOnline(c) && lobby;
  return (
    <Shell
      key="unlocked" locked={false} width={room ? 760 : 460} onClose={onClose}
      title={<><span className="min-w-0 truncate">Keeper Console</span><KeeperLamp gm={gm} /><button type="button" data-keeper-lock onClick={gm.lock} className={`brass-btn ml-auto flex flex-none items-center gap-1.5 font-body text-[#eadfc8] ${small}`}><LockKeyhole size={15} />Lock</button></>}
    >
      {room ? <RoomControls controller={c} lobby={lobby} /> : <p data-keeper-offline className="text-[16px] leading-[20px] phone:text-[15px] phone:leading-[19px]"><b>Unlocked.</b> Seat swaps, proxies, and host handoff work in an Online Room. Host or join one, and they will be here.</p>}
    </Shell>
  );
}
