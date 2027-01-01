/**
 * The table's two back rooms: the session menu, which every captain may open, and the GM console, which asks for its
 * passphrase first. The small parts both share with the lobby and the table stand at the top.
 */
import { ArrowLeft, ArrowLeftRight, BookOpen, Check, Compass, Copy, Crown, Download, Eye, GraduationCap, KeyRound, LockKeyhole, LogOut, MoonStar, ScrollText, Sparkles, TriangleAlert, Undo2, Users, Vibrate, Volume2, X, Bot } from 'lucide-react';
import { useEffect, useRef, useState, type CSSProperties, type FormEvent, type ReactNode } from 'react';
import { PlayerEmblemSvg } from '../assets/cascoArtwork';
import type { PlayerColorId, PlayerIndex } from '../engine/types';
import { buildCatanWatchInviteUrl, isCatanSeatOpenForClaim, type CatanConnectionStatus, type CatanLobbyPlayer, type CatanLobbyState } from '../net';
import type { CatanControllerViewModel } from '../state/useCatanController';
import { CascoDialog, CascoSheet } from './CascoTradePanel';
import { toArtColor, type CascoPlaybackSpeed } from './cascoViewHelpers';

/* ------------------------------------ Shared parts ------------------------------------ */

export const CATAN_CONNECTION: Readonly<Record<CatanConnectionStatus, { readonly label: string; readonly ink: string }>> = {
  idle: { label: 'Not connected', ink: '#cdb98c' },
  connecting: { label: 'Connecting', ink: '#ffd98a' },
  connected: { label: 'Connected', ink: '#9fe0c2' },
  reconnecting: { label: 'Reconnecting', ink: '#ffb765' },
  offline: { label: 'Offline', ink: '#ff9ba3' },
  error: { label: 'Connection error', ink: '#ff9ba3' },
};

type Wire = Pick<CatanControllerViewModel, 'mode' | 'roomStatus'>;

export const catanIsOnline = (c: Pick<Wire, 'mode'>): boolean => c.mode === 'online_host' || c.mode === 'online_guest';

/** A guest whose host has gone quiet can carry the game on from the mirrored save. */
export const catanHostIsLost = ({ mode, roomStatus: { status } }: Wire): boolean => mode === 'online_guest' && (status === 'offline' || status === 'reconnecting' || status === 'error');

/** Past this, a tap is felt to wait. */
const SLOW_LINE_MS = 400;
export const catanLineIsPoor = (c: Wire): boolean => catanIsOnline(c) && (c.roomStatus.status === 'reconnecting' || (c.roomStatus.latencyMs ?? 0) > SLOW_LINE_MS);

export const catanWatchUrl = ({ roomStatus: { roomCode, watchInviteUrl } }: Pick<Wire, 'roomStatus'>): string | null => watchInviteUrl ?? (roomCode ? buildCatanWatchInviteUrl(roomCode) : null);

/** Falls back to a hidden field where the clipboard is withheld, as it is inside some chat apps' browsers. */
export async function copyCatanText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const field = document.createElement('textarea');
    field.value = text;
    field.style.cssText = 'position:fixed;top:0;opacity:0;font-size:16px';
    document.body.append(field);
    field.select();
    const done = document.execCommand('copy');
    field.remove();
    return done;
  }
}

export function downloadCatanText(name: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface CatanInvite { readonly outcome: 'copied' | 'shared' | 'failed' | null; readonly copy: () => void; readonly share: () => void }

export function useCatanInvite(roomCode: string | null, url: string | null): CatanInvite {
  const [outcome, setOutcome] = useState<CatanInvite['outcome']>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const tell = (next: CatanInvite['outcome']) => {
    setOutcome(next);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setOutcome(null), 2600);
  };
  const copy = async () => { if (url) tell((await copyCatanText(url)) ? 'copied' : 'failed'); };
  const share = async () => {
    if (!url) return;
    const data = { title: 'Isles of Casco: Join My Table', text: `Join my Isles of Casco table${roomCode ? `, room ${roomCode}` : ''}. You will need the Ward passphrase.`, url };
    if (!navigator.share || navigator.canShare?.(data) === false) { await copy(); return; }
    try {
      await navigator.share(data);
      tell('shared');
    } catch (error) {
      // Closing the share sheet is a choice. Anything else still leaves the player needing the link.
      if (!(error instanceof DOMException && error.name === 'AbortError')) await copy();
    }
  };
  return { outcome, copy: () => void copy(), share: () => void share() };
}

type DataAttributes = Readonly<Partial<Record<`data-${string}`, string | boolean>>>;

/** One setting as a whole-row switch. */
export function CascoSwitch({ on, label, note, icon, disabled = false, onToggle, ...data }: { readonly on: boolean; readonly label: string; readonly note: string; readonly icon: ReactNode; readonly disabled?: boolean; readonly onToggle: () => void } & DataAttributes) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label={label} disabled={disabled} {...data} onClick={onToggle} className="brass-btn flex min-h-[46px] w-full items-center gap-2.5 px-3 py-1 text-left disabled:opacity-55 short:min-h-[42px]">
      <span className="flex-none text-[#f3dda0]">{icon}</span>
      <span className="min-w-0 flex-1 leading-tight"><span className="block text-[15px] font-semibold">{label}</span><span className="block text-[13px] leading-[15px] opacity-85">{note}</span></span>
      <span className="relative h-[20px] w-[38px] flex-none rounded-full" style={{ background: on ? '#2c8c6e' : '#17130c', boxShadow: 'inset 0 0 0 1px #b89347' }}><span className="absolute left-[3px] top-[3px] h-[14px] w-[14px] rounded-full transition-transform" style={{ transform: on ? 'translateX(18px)' : undefined, background: 'radial-gradient(circle at 35% 30%,#fbeec5,#b8893a)' }} /></span>
    </button>
  );
}

/** Lies over the table and takes no room of its own. */
export function CatanErrorToast({ message, onDismiss, className = 'bottom-5' }: { readonly message: string; readonly onDismiss: () => void; readonly className?: string }) {
  return (
    <div className={`pointer-events-none absolute inset-x-0 z-[80] flex justify-center px-3 ${className}`}>
      <div role="alert" data-catan-error className="a-rise pointer-events-auto flex max-w-[560px] items-center gap-2.5 rounded-[6px] py-1 pl-3.5 pr-1 text-[15px] font-semibold leading-[18px] text-[#ffe3e0]" style={{ background: 'linear-gradient(180deg,#6a1f2b,#2e0c13)', boxShadow: 'inset 0 0 0 1.5px #ff9ba3, 0 10px 28px rgb(0 0 0 / .7)' }}>
        <TriangleAlert size={18} className="flex-none text-[#ffb3a8]" /><span className="min-w-0">{message}</span>
        <button type="button" onClick={onDismiss} aria-label="Dismiss" className="flex h-9 w-9 flex-none items-center justify-center rounded hover:bg-white/10"><X size={18} /></button>
      </div>
    </div>
  );
}

const PICKER: CSSProperties = { background: '#f6ecd4', color: '#241b13', border: '1px solid #8d6d30', borderRadius: 3 };
const picker = 'h-[36px] w-full min-w-0 truncate px-2 text-[14px] font-semibold disabled:opacity-55 phone:h-11 phone:text-[16px]';
const small = 'h-[36px] whitespace-nowrap px-3 text-[14px] font-semibold disabled:opacity-50 phone:h-11';
const Heading = ({ children, aside }: { children: ReactNode; aside?: ReactNode }) => <h3 className="mb-1.5 mt-4 flex items-baseline justify-between gap-2 font-display text-[15.5px] font-bold text-[#7a2c24] first:mt-0 phone:mt-3">{children}{aside && <span className="font-body text-[13.5px] font-medium italic text-[#55432f]">{aside}</span>}</h3>;

interface SeatView { readonly seat: PlayerIndex; readonly name: string; readonly color: PlayerColorId; readonly player: CatanLobbyPlayer | undefined; readonly open: boolean }

const COLOR_ORDER: readonly PlayerColorId[] = ['crimson', 'navy', 'ochre', 'ivory'];

function seatsOf(c: CatanControllerViewModel, lobby: CatanLobbyState): readonly SeatView[] {
  const view = (seat: PlayerIndex, name: string, color: PlayerColorId, player: CatanLobbyPlayer | undefined): SeatView => ({ seat, name, color, player, open: !player || (c.liveState !== null && isCatanSeatOpenForClaim(player)) });
  if (c.liveState) return c.liveState.players.map((p) => view(p.seatIndex, p.displayName, p.color, lobby.players.find((l) => l.seatIndex === p.seatIndex)));
  return lobby.players.map((p, i) => view(p.seatIndex ?? (i as PlayerIndex), p.name, p.preferredColor ?? COLOR_ORDER[i] ?? 'crimson', p));
}

const holder = ({ player, open }: SeatView, me: string): string => (player?.isBot ? 'AI playing' : open ? 'Away, open to claim' : player?.playerId === me ? 'You' : player?.isHost ? 'Host' : 'Connected');

function SeatFace({ view, me, note }: { view: SeatView; me: string; note?: string }) {
  return (
    <span className="flex min-w-0 flex-1 items-center gap-2.5">
      <PlayerEmblemSvg color={toArtColor(view.color)} size={28} className="flex-none" />
      <span className="min-w-0 leading-tight"><span className="block truncate text-[15.5px] font-bold">{view.name}</span><span className="block truncate text-[13px] italic" style={{ color: view.open && !view.player?.isBot ? '#8d4a12' : '#55432f' }}>{note ?? holder(view, me)}</span></span>
    </span>
  );
}

const ROW = { background: 'rgb(255 255 255 / .34)', boxShadow: 'inset 0 0 0 1px rgb(90 62 28 / .45)' } as const;

/* ------------------------------------ The GM console ------------------------------------ */

const REFUSAL = { empty_passphrase: 'Enter the passphrase first.', incorrect_passphrase: 'That passphrase does not open the console.' } as const;

function LockedConsole({ gm }: { gm: CatanControllerViewModel['gm'] }) {
  const [passphrase, setPassphrase] = useState('');
  const [refusal, setRefusal] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    const result = await gm.unlock(passphrase);
    setBusy(false);
    if (result.ok) return;
    setRefusal(REFUSAL[result.reason ?? 'incorrect_passphrase']);
    setPassphrase('');
  };
  return (
    <form onSubmit={(e) => void submit(e)} className="flex flex-col gap-3">
      <p className="text-[16px] leading-[20px] phone:text-[15px]">The Game Master may move any captain, play any seat, and take over as host. It stays unlocked until this tab is closed or locked again.</p>
      <input type="password" autoFocus autoComplete="off" data-catan-gm-passphrase aria-label="GM passphrase" aria-invalid={refusal !== null} aria-describedby={refusal ? 'catan-gm-refusal' : undefined} placeholder="Enter GM passphrase" value={passphrase} onChange={(e) => { setPassphrase(e.target.value); setRefusal(null); }} className="field h-11 text-[17px]" />
      {refusal && <p id="catan-gm-refusal" role="alert" className="text-[15px] font-semibold text-[#8d1f31]">{refusal}</p>}
      <button type="submit" data-catan-gm-unlock disabled={busy} className="gilt-btn flex h-[48px] items-center justify-center gap-2 font-display text-[16px] font-bold"><KeyRound size={18} />Unlock GM Console</button>
    </form>
  );
}

function UnlockedConsole({ controller: c, lobby }: { controller: CatanControllerViewModel; lobby: CatanLobbyState }) {
  const { gm, spectators, localPlayerId } = c;
  const [swapA, setSwapA] = useState<PlayerIndex>(0);
  const [swapB, setSwapB] = useState<PlayerIndex>(1);
  const [promoteTo, setPromoteTo] = useState<Readonly<Record<string, PlayerIndex>>>({});
  const [handoff, setHandoff] = useState<{ readonly ok: boolean; readonly text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const online = catanIsOnline(c);
  const live = c.liveState !== null;
  const isHost = c.roomStatus.isHost;
  // Only the host can move anyone, so a guest whose line is down may still take the room over, and nothing else.
  const cut = online && c.roomStatus.status !== 'connected';
  const seats = seatsOf(c, lobby);
  const present = [...lobby.players.filter((p) => !p.isBot && !isCatanSeatOpenForClaim(p)), ...spectators.filter((s) => s.connected)];
  const becomeHost = async () => {
    setBusy(true);
    const result = await gm.becomeHost();
    setBusy(false);
    setHandoff(result.ok ? { ok: true, text: `You are the host now. Room ${result.roomCode} keeps its code.` } : { ok: false, text: result.reason });
  };
  const options = seats.map((s) => <option key={s.seat} value={s.seat}>{`Seat ${s.seat + 1}: ${s.name}`}</option>);
  const pick = (value: string) => Number(value) as PlayerIndex;
  return (
    <>
      <div className="grid grid-cols-2 gap-2 phone:grid-cols-1 lying:grid-cols-2">
        <CascoSwitch data-catan-gm-control-all={gm.controlAllSeats} on={gm.controlAllSeats} disabled={cut} icon={<Users size={18} />} label="Play Any Seat" note="Act for whoever holds the move" onToggle={() => gm.setControlAllSeats(!gm.controlAllSeats)} />
        <CascoSwitch data-catan-gm-undo={c.allowUndo} on={c.allowUndo} disabled={cut} icon={<Undo2 size={18} />} label="Allow Safe Undo" note="Until a die or card is revealed" onToggle={() => gm.setAllowUndo(!c.allowUndo)} />
      </div>

      <Heading>Swap Seats</Heading>
      <div className="grid grid-cols-[1fr_auto_1fr_auto] items-center gap-2 phone:grid-cols-2 lying:grid-cols-[1fr_auto_1fr_auto]">
        <select aria-label="First seat to swap" data-catan-gm-swap-a value={swapA} onChange={(e) => setSwapA(pick(e.target.value))} className={picker} style={PICKER}>{options}</select>
        <ArrowLeftRight size={17} className="phone:hidden lying:block" aria-hidden />
        <select aria-label="Second seat to swap" data-catan-gm-swap-b value={swapB} onChange={(e) => setSwapB(pick(e.target.value))} className={picker} style={PICKER}>{options}</select>
        <button type="button" data-catan-gm-swap disabled={cut || swapA === swapB || seats.length < 2} onClick={() => gm.swapSeats(swapA, swapB)} className={`gilt-btn ${small} phone:col-span-2 lying:col-span-1`}>Swap</button>
      </div>

      <Heading aside={live ? undefined : 'Proxies and Bots open at launch'}>Seat Roster</Heading>
      <ul className="grid grid-cols-2 gap-2 phone:grid-cols-1 lying:grid-cols-2">
        {seats.map((s) => {
          const proxy = s.player?.proxyByPlayerId ?? '';
          const isBot = Boolean(s.player?.isBot);
          const proxies = present.filter((p) => p.playerId !== s.player?.playerId);
          return (
            <li key={s.seat} data-catan-gm-seat={s.seat} className="min-w-0 rounded-[5px] p-2" style={ROW}>
              <SeatFace view={s} me={localPlayerId} />
              <div className="mt-2 grid grid-cols-2 gap-1.5">
                <button type="button" data-catan-gm-demote={s.seat} disabled={cut || s.open || isBot} onClick={() => gm.moveSeatToSpectator(s.seat)} className={`brass-btn ${small} !px-1.5 text-[#eadfc8]`}>To Spectator</button>
                <button type="button" data-catan-gm-bot={s.seat} aria-pressed={isBot} disabled={cut || !live} onClick={() => gm.setSeatBot(s.seat, !isBot)} className={`brass-btn ${small} flex items-center justify-center gap-1.5 !px-1.5 ${isBot ? 'is-on' : ''}`}><Bot size={16} />{isBot ? 'Release Bot' : 'Assign Bot'}</button>
                <select aria-label={`Proxy for ${s.name}`} data-catan-gm-proxy={s.seat} disabled={cut || !live} value={proxy} onChange={(e) => gm.setSeatProxy(s.seat, e.target.value || null)} className={`${picker} col-span-2`} style={PICKER}>
                  <option value="">No proxy</option>
                  {proxy && !proxies.some((p) => p.playerId === proxy) && <option value={proxy}>Someone away</option>}
                  {proxies.map((p) => <option key={p.playerId} value={p.playerId}>{`Played by ${p.name}${p.playerId === localPlayerId ? ' (you)' : ''}`}</option>)}
                </select>
              </div>
            </li>
          );
        })}
      </ul>

      <Heading>Spectators ({spectators.length})</Heading>
      {spectators.length === 0 ? <p className="text-[15px] italic text-[#55432f]">No one is looking on.</p> : (
        <ul className="flex flex-col gap-1.5">
          {spectators.map((s) => {
            const target = promoteTo[s.playerId] ?? seats.find((x) => x.open)?.seat ?? 0;
            return (
              <li key={s.playerId} className="flex items-center gap-2 rounded-[5px] px-2.5 py-1.5" style={ROW}>
                <Eye size={16} className="flex-none text-[#1f5d78]" /><span className="min-w-0 flex-1 truncate text-[15px] font-semibold">{s.name}{s.playerId === localPlayerId ? ' (you)' : ''}</span>
                <select aria-label={`Seat for ${s.name}`} value={target} onChange={(e) => setPromoteTo({ ...promoteTo, [s.playerId]: pick(e.target.value) })} className={`${picker} !w-[190px] phone:!w-[140px]`} style={PICKER}>{options}</select>
                <button type="button" data-catan-gm-promote={s.playerId} disabled={cut || seats.length === 0} onClick={() => gm.assignSpectatorToSeat(s.playerId, target)} className={`gilt-btn ${small}`}>Seat</button>
              </li>
            );
          })}
        </ul>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-[#5a3e1c]/35 pt-3">
        <button type="button" data-catan-gm-host disabled={isHost || busy || !live} onClick={() => void becomeHost()} className={`gilt-btn ${small} flex items-center gap-1.5`}><Crown size={16} />{isHost ? 'Already Host' : busy ? 'Taking Over' : 'Take Over as Host'}</button>
        <p className="min-w-0 flex-1 text-[14px] leading-[17px]" role={handoff && !handoff.ok ? 'alert' : 'status'} style={{ color: handoff && !handoff.ok ? '#8d1f31' : '#55432f' }}>{handoff?.text ?? (isHost ? 'This browser keeps the table.' : 'The room keeps its code.')}</p>
        <button type="button" data-catan-gm-lock onClick={gm.lock} className={`brass-btn ${small} flex items-center gap-1.5 text-[#eadfc8]`}><LockKeyhole size={15} />Lock GM Mode</button>
      </div>
    </>
  );
}

export function CatanGmConsoleModal({ controller: c, onClose }: { readonly controller: CatanControllerViewModel; readonly onClose: () => void }) {
  if (!c.gm.unlocked) return <CascoDialog name="gm-locked" title="GM Console" width={470} onClose={onClose}><LockedConsole gm={c.gm} /></CascoDialog>;
  return <CascoDialog name="gm" title="GM Console" width={740} onClose={onClose}>{c.lobby ? <UnlockedConsole controller={c} lobby={c.lobby} /> : <p className="text-[16px] leading-[20px]"><b>Unlocked.</b> Open a table first, and its seats will be listed here.</p>}</CascoDialog>;
}

/* ------------------------------------ The session menu ------------------------------------ */

function RoomCard({ controller: c }: { controller: CatanControllerViewModel }) {
  const { roomCode, inviteUrl, status, latencyMs } = c.roomStatus;
  const watchUrl = catanWatchUrl(c);
  const invite = useCatanInvite(roomCode, inviteUrl);
  const watch = useCatanInvite(roomCode, watchUrl);
  const byHand = invite.outcome === 'failed' ? inviteUrl : watch.outcome === 'failed' ? watchUrl : null;
  const link = (kind: 'invite' | 'watch', icon: ReactNode, label: string, by: CatanInvite) => <button type="button" {...{ [`data-catan-copy-${kind}`]: '' }} onClick={by.copy} className="brass-btn flex h-[38px] items-center justify-center gap-1.5 whitespace-nowrap px-2 text-[14px] font-semibold phone:h-11">{by.outcome === 'copied' ? <Check size={15} /> : icon}{by.outcome === 'copied' ? 'Link Copied' : label}</button>;
  return (
    <section aria-label="Room" className="rounded-[5px] px-3 py-2.5" style={ROW}>
      <div className="flex items-center justify-between gap-2">
        <span className="num text-[22px] font-semibold leading-[26px] tracking-wide" data-catan-room-code>{roomCode}</span>
        <span className="flex items-center gap-1.5 rounded-full bg-[#1a1814] px-2.5 text-[13px] font-semibold leading-[22px]" style={{ color: CATAN_CONNECTION[status].ink }} role="status" data-catan-latency>{CATAN_CONNECTION[status].label}{latencyMs !== null && <span className="num text-[12px]">{Math.round(latencyMs)} ms</span>}</span>
      </div>
      <p className="text-[13.5px] italic text-[#55432f]">The code stays the same through reloads and saves.</p>
      <div className="mt-2 grid grid-cols-2 gap-1.5">{link('invite', <Copy size={15} />, 'Copy Invite Link', invite)}{link('watch', <Eye size={15} />, 'Copy Watch Link', watch)}</div>
      {byHand && <p className="mt-1.5 break-all text-[13.5px]">Copy this link by hand: <span className="num select-text font-semibold">{byHand}</span></p>}
    </section>
  );
}

function SeatList({ controller: c, lobby }: { controller: CatanControllerViewModel; lobby: CatanLobbyState }) {
  const { seatControls: s, localPlayerId, mySeatIndex, spectators } = c;
  const online = catanIsOnline(c);
  return (
    <section aria-label="Seats">
      <Heading aside={online && mySeatIndex !== null ? <button type="button" data-catan-step-away onClick={s.stepAwayToSpectate} className={`brass-btn ${small} flex items-center gap-1.5 font-body not-italic text-[#eadfc8]`}><Eye size={15} />Step Away to Spectate</button> : undefined}>Seats</Heading>
      <ul className="flex flex-col gap-1.5">
        {seatsOf(c, lobby).map((view) => {
          const isBot = Boolean(view.player?.isBot);
          const mine = view.seat === mySeatIndex;
          const proxied = s.proxiedByMeSeats.includes(view.seat);
          const away = view.open && !isBot;
          return (
            <li key={view.seat} data-catan-seat={view.seat} className="flex min-w-0 flex-wrap items-center gap-1.5 rounded-[5px] px-2 py-1.5" style={ROW}>
              <SeatFace view={view} me={localPlayerId} note={proxied ? 'You play for them' : undefined} />
              {online && mySeatIndex === null && s.claimableSeats.includes(view.seat) && <button type="button" data-catan-claim={view.seat} onClick={() => s.claimSeat(view.seat)} className={`gilt-btn ${small}`}>Claim Open Seat</button>}
              {online && !mine && (away || proxied) && <button type="button" data-catan-proxy={view.seat} aria-pressed={proxied} onClick={() => s.toggleProxySeat(view.seat, !proxied)} className={`brass-btn ${small} ${proxied ? 'is-on' : ''}`}>{proxied ? 'Stop Playing' : 'Play for Away Seat'}</button>}
              {!mine && (away || (isBot && c.roomStatus.isHost)) && <button type="button" data-catan-bot={view.seat} aria-pressed={isBot} onClick={() => s.assignBotToSeat(view.seat, !isBot)} className={`brass-btn ${small} flex items-center gap-1.5 ${isBot ? 'is-on' : ''}`}><Bot size={16} />{isBot ? 'Release Bot' : 'Assign Bot'}</button>}
            </li>
          );
        })}
      </ul>
      {online && <p className="mt-1.5 flex items-center gap-1.5 text-[14px] leading-[18px] text-[#55432f]" data-catan-spectators><Eye size={15} className="flex-none" />{spectators.length === 0 ? 'No one is looking on.' : `Watching: ${spectators.map((x) => (x.playerId === localPlayerId ? 'you' : x.name)).join(', ')}`}</p>}
    </section>
  );
}

const SPEEDS: readonly CascoPlaybackSpeed[] = ['slow', 'normal', 'fast'];

export interface CatanSessionMenuProps {
  readonly controller: CatanControllerViewModel;
  readonly vfxOn: boolean;
  readonly onToggleVfx: () => void;
  readonly onOpenRules: () => void;
  readonly onOpenGm: () => void;
  readonly onOpenTutorial: () => void;
  readonly onReturnToHub: () => void;
  readonly onClose: () => void;
  /** Where the stage has no room for it, as on a phone. */
  readonly onOpenChronicle?: () => void;
  /** Lays the menu out as a bottom sheet for a phone. */
  readonly compact?: boolean;
}

export function CatanSessionMenu({ controller: c, vfxOn, onToggleVfx, onOpenRules, onOpenGm, onOpenTutorial, onReturnToHub, onClose, onOpenChronicle, compact = false }: CatanSessionMenuProps) {
  const [note, setNote] = useState<string | null>(null);
  const save = () => {
    const text = c.exportSave();
    if (!text) { setNote('There is nothing to save yet.'); return; }
    downloadCatanText(`isles-of-casco-${c.roomStatus.roomCode ?? 'table'}-turn-${c.liveState?.turnNumber ?? 0}.json`, text);
    setNote('The save is in your downloads.');
  };
  const claimHost = async () => {
    const result = await c.takeOverHost();
    setNote(result.ok ? `You host room ${result.roomCode} now.` : result.reason);
  };
  const action = 'brass-btn flex h-[40px] items-center justify-center gap-2 whitespace-nowrap px-2 text-[14.5px] font-semibold phone:h-11 phone:text-[14px]';
  const body = (
    <>
      {catanIsOnline(c) && c.roomStatus.roomCode && <RoomCard controller={c} />}
      {catanHostIsLost(c) && <button type="button" data-catan-claim-host onClick={() => void claimHost()} className="gilt-btn mt-2 flex h-[46px] w-full items-center justify-center gap-2 font-display text-[15.5px] font-bold"><Crown size={18} />Claim Host &amp; Resume</button>}
      {c.liveState && c.lobby && <SeatList controller={c} lobby={c.lobby} />}
      <Heading>Table Comforts</Heading>
      <div className="grid grid-cols-2 gap-1.5 phone:grid-cols-1 lying:grid-cols-2">
        <CascoSwitch data-catan-toggle-coach={c.coach.enabled} on={c.coach.enabled} icon={<Compass size={18} />} label="AI Strategy Coach" note="Win odds and the best 3 moves" onToggle={c.coach.toggleEnabled} />
        <CascoSwitch data-catan-toggle-vfx={vfxOn} on={vfxOn} icon={<Sparkles size={18} />} label="Low-Poly VFX" note="Dice, harvests, and banners" onToggle={onToggleVfx} />
        <CascoSwitch data-catan-toggle-sound={!c.sound.muted} on={!c.sound.muted} icon={<Volume2 size={18} />} label="Sound" note="Bells, dice, and timber" onToggle={c.sound.toggleMute} />
        <CascoSwitch data-catan-toggle-haptics={c.sound.hapticsEnabled} on={c.sound.hapticsEnabled} icon={<Vibrate size={18} />} label="Haptics" note="A nudge on your turn" onToggle={c.sound.toggleHaptics} />
        {c.wakeLockSupported && <CascoSwitch data-catan-toggle-wake={c.wakeLockEnabled} on={c.wakeLockEnabled} icon={<MoonStar size={18} />} label="Keep Screen Awake" note="While the table is open" onToggle={c.toggleWakeLock} />}
        <div className="flex items-center gap-1.5" role="group" aria-label="Event pacing">{SPEEDS.map((speed) => <button key={speed} type="button" aria-pressed={c.playback.speed === speed} onClick={() => c.playback.setSpeed(speed)} className={`brass-btn h-[46px] flex-1 text-[14px] font-semibold capitalize short:h-[42px] ${c.playback.speed === speed ? 'is-on' : ''}`}>{speed}</button>)}</div>
      </div>
      <Heading>This Table</Heading>
      <div className="grid grid-cols-2 gap-1.5">
        {onOpenChronicle && <button type="button" onClick={onOpenChronicle} className={action}><ScrollText size={16} />Chronicle</button>}
        <button type="button" data-catan-open-rules onClick={onOpenRules} className={action}><BookOpen size={16} />Rules Reference</button>
        <button type="button" data-catan-open-tutorial onClick={onOpenTutorial} className={action}><GraduationCap size={17} />Learn to Play</button>
        <button type="button" data-catan-export onClick={save} className={action}><Download size={16} />Export JSON Save</button>
        <button type="button" data-catan-open-gm onClick={onOpenGm} className={`${action} ${c.gm.controlAllSeats ? 'is-on' : ''}`}><KeyRound size={16} />GM Console</button>
        <button type="button" data-catan-leave onClick={c.leaveRoom} className={action}><LogOut size={16} />Return to Lobby</button>
        <button type="button" data-back-to-hub onClick={onReturnToHub} className={action}><ArrowLeft size={16} />Back to Parlor Hub</button>
      </div>
      {note && <p role="status" className="mt-2 text-[14.5px] font-semibold text-[#17604a]">{note}</p>}
    </>
  );
  return compact
    ? <CascoSheet name="tools" title="Table & Tools" onClose={onClose}><div className="parchment rounded-[6px] p-3">{body}</div></CascoSheet>
    : <CascoDialog name="session" title="The Harbor Table" width={600} onClose={onClose}>{body}</CascoDialog>;
}
