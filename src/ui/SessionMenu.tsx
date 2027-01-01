import { Anchor, Check, Copy, Download, Eye, GraduationCap, Info, KeyRound, LibraryBig, LockKeyhole, LogOut, RefreshCw, Share2, TriangleAlert, Users, Volume2, VolumeX, X } from 'lucide-react';
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import { INVESTIGATORS } from '../engine/catalog';
import { buildWatchInviteUrl, isSeatOpenForClaim, type LobbyPlayer, type LobbyState, type RoomConnectionInfo } from '../net';
import type { GameControllerViewModel, GameNotice, GameNoticeKind } from '../state/useGameController';
import { BotBadge, BotCrestSvg } from './BotBadge';
import { setFunCallouts, useFunCallouts } from './FunCallouts';
import { useEscape } from './useEscape';
import { WatcherNote, shortName } from './Spectators';
import { downloadText } from './telemetryUi';

export const CONNECTION: Readonly<Record<RoomConnectionInfo['status'], { label: string; ink: string }>> = {
  idle: { label: 'Not connected', ink: '#cdb98c' },
  connecting: { label: 'Connecting', ink: '#ffd98a' },
  connected: { label: 'Connected', ink: '#9fe0c2' },
  reconnecting: { label: 'Reconnecting', ink: '#ffb765' },
  offline: { label: 'Offline', ink: '#ff9ba3' },
  error: { label: 'Connection error', ink: '#ff9ba3' },
};

/** A guest whose host has gone quiet can carry the game on from the mirrored snapshot. */
export const hostIsLost = (c: Pick<GameControllerViewModel, 'mode' | 'roomStatus'>): boolean =>
  c.mode === 'online_guest' && (c.roomStatus.status === 'offline' || c.roomStatus.status === 'reconnecting' || c.roomStatus.status === 'error');

/** The room's link for someone who only means to watch. */
export const watchUrlOf = ({ roomStatus: { roomCode, watchInviteUrl } }: Pick<GameControllerViewModel, 'roomStatus'>): string | null => watchInviteUrl ?? (roomCode ? buildWatchInviteUrl(roomCode) : null);

/** Falls back to a hidden field where the clipboard is withheld, as it is inside some chat apps' browsers. */
async function toClipboard(text: string): Promise<boolean> {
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

export interface Invite {
  /** What the last press came to, shown for a moment. */
  readonly outcome: 'copied' | 'shared' | 'failed' | null;
  readonly copy: () => void;
  /** Opens the phone's own share sheet, or copies the link where there is none. */
  readonly share: () => void;
}

export function useInvite(roomCode: string | null, url: string | null): Invite {
  const [outcome, setOutcome] = useState<Invite['outcome']>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const tell = (next: Invite['outcome']) => {
    setOutcome(next);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setOutcome(null), 2600);
  };
  const copy = async () => { if (url) tell((await toClipboard(url)) ? 'copied' : 'failed'); };
  const share = async () => {
    if (!url) return;
    const data = { title: 'Elder Seals — Join My Table', text: `Join my Elder Seals table${roomCode ? `, room ${roomCode}` : ''}. You will need the Ward passphrase.`, url };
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

export const isOnline = (c: Pick<GameControllerViewModel, 'mode'>): boolean => c.mode === 'online_host' || c.mode === 'online_guest';

/** Past this, a tap is felt to wait. */
const SLOW_LINE_MS = 400;

/** Worth offering a fresh copy of the board: the line is being sought again, or has gone slow. */
export const lineIsPoor = (c: Pick<GameControllerViewModel, 'mode' | 'roomStatus'>): boolean =>
  isOnline(c) && (c.roomStatus.status === 'reconnecting' || (c.roomStatus.latencyMs !== null && c.roomStatus.latencyMs > SLOW_LINE_MS));

/** The room's code, which never changes while the expedition lasts, with both of its links beside it. */
export function RoomCard({ controller: c }: { controller: GameControllerViewModel }) {
  const { roomCode, inviteUrl, status, latencyMs } = c.roomStatus;
  const watchUrl = watchUrlOf(c);
  const invite = useInvite(roomCode, inviteUrl);
  const watch = useInvite(roomCode, watchUrl);
  const link = (icon: ReactNode, label: string, by: Invite, kind: 'invite' | 'watch') => (
    <button type="button" {...{ [`data-copy-${kind}`]: '' }} onClick={by.copy} className="flex h-[34px] items-center justify-center gap-1.5 whitespace-nowrap rounded-[3px] border border-[#241b13]/60 bg-white/35 px-1.5 text-[13.5px] font-semibold hover:bg-white/70 phone:h-11">{by.outcome === 'copied' ? <Check size={15} /> : icon}{by.outcome === 'copied' ? 'Link Copied' : label}</button>
  );
  const byHand = invite.outcome === 'failed' ? inviteUrl : watch.outcome === 'failed' ? watchUrl : null;
  return (
    <section aria-label="Room" className="parchment rounded-[3px] px-3 py-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="num text-[21px] font-semibold leading-[25px] tracking-wide" data-persistent-room-code>{roomCode}</span>
        <span className="flex flex-none items-center gap-1.5 text-[13.5px] font-semibold"><i className="h-[8px] w-[8px] rounded-full" style={{ background: status === 'connected' ? '#3f9a79' : '#c07a1e', boxShadow: '0 0 0 1px #241b13' }} />{CONNECTION[status].label}{c.mode === 'online_guest' && status === 'connected' && latencyMs !== null && <span className="num text-[12.5px] font-normal">{Math.round(latencyMs)} ms</span>}</span>
      </div>
      <p className="text-[13.5px] italic leading-[17px] text-[#55432f]">Same code persists across reloads and saves</p>
      {inviteUrl && <div className="mt-1.5 grid grid-cols-2 gap-1.5">{link(<Copy size={15} />, 'Copy Invite Link', invite, 'invite')}{link(<Eye size={15} />, 'Copy Watch Link', watch, 'watch')}</div>}
      {byHand && <p className="mt-1.5 break-all text-[13.5px] leading-[16px]">Copy this link by hand: <span className="num select-text font-semibold">{byHand}</span></p>}
    </section>
  );
}

/* -------------------------------------- Seats -------------------------------------- */

/** Whoever goes by this id in the room, seated or looking on. */
export function nameIn(lobby: LobbyState, playerId: string): string {
  return lobby.players.find((p) => p.playerId === playerId)?.name ?? lobby.spectators?.find((s) => s.playerId === playerId)?.name ?? 'someone away';
}

const tag = 'flex h-[20px] max-w-full items-center gap-1.5 whitespace-nowrap rounded-full px-2 text-[12.5px] font-semibold leading-none';
const AWAY: CSSProperties = { background: '#3d2a0e', color: '#ffc96b', boxShadow: 'inset 0 0 0 1px #a8741f' };
const HERE: CSSProperties = { background: '#12301f', color: '#a8ecc9', boxShadow: 'inset 0 0 0 1px #2f7d58' };
const PROXIED: CSSProperties = { background: 'linear-gradient(180deg,#e9cf8c,#b38a3d)', color: '#221706' };

/** Whether a seat is held, and by whom if someone else plays it for now. */
export function SeatStatus({ seat, lobby, localPlayerId }: { seat: LobbyPlayer | undefined; lobby: LobbyState; localPlayerId: string }) {
  const open = !seat || isSeatOpenForClaim(seat);
  // A Bot is always at the table, and still gives up its seat to anyone who may claim it.
  if (seat?.isBot) return <><BotBadge data-seat-bot-badge className="!h-[20px]" /><span className={tag} style={HERE} data-seat-status={open ? 'open' : 'connected'}>{open ? 'AI playing · Claimable' : 'AI playing'}</span></>;
  return (
    <>
      <span className={tag} style={open ? AWAY : HERE} data-seat-status={open ? 'open' : 'connected'}><i className="h-[7px] w-[7px] flex-none rounded-full" style={{ background: open ? '#f0a83a' : '#43c98f' }} />{open ? 'Away / Open' : 'Connected'}</span>
      {seat?.proxyByPlayerId && <span className={tag} style={PROXIED} data-seat-proxied={seat.proxyByPlayerId}><span className="truncate">Proxied by {seat.proxyByPlayerId === localPlayerId ? 'You' : nameIn(lobby, seat.proxyByPlayerId)}</span></span>}
    </>
  );
}

/** What one is playing beyond one's own seat, or null. */
export function authorityLabel(c: Pick<GameControllerViewModel, 'gm' | 'seatControls' | 'liveState'>): string | null {
  if (c.gm.controlAllSeats) return 'Keeper · All Seats';
  const party = c.liveState?.investigators ?? [];
  const played = party.filter((i) => c.seatControls.proxiedByMeInvestigators.includes(i.id));
  return played.length > 0 ? `Proxying ${played.map((i) => shortName(i, party)).join(', ')}` : null;
}

/** Every seat at an online table, and what this player may do about each. */
export function SeatsPanel({ controller: c }: { controller: GameControllerViewModel }) {
  const { lobby, liveState, seatControls, localPlayerId, isSpectator } = c;
  if (!isOnline(c) || !lobby || !liveState) return null;
  const party = liveState.investigators;
  const isHost = c.mode === 'online_host';
  // A lost line carries no request, so nothing is offered until it returns.
  const cut = c.roomStatus.status !== 'connected';
  // The room lets a seated player or the host play for an empty seat. A watcher claims it instead, unless they are the Keeper.
  const mayProxy = !isSpectator || isHost || c.gm.unlocked;
  const authority = authorityLabel(c);
  const b = 'h-[32px] min-w-0 flex-1 truncate px-2 text-[13.5px] font-semibold disabled:opacity-55 phone:h-11 phone:text-[14.5px]';
  return (
    <section data-seats-panel aria-label="Seats and handoff" className="my-2.5">
      <h3 className="mb-1.5 font-display text-[14px] font-bold text-[#f3dda0]">Seats &amp; Handoff</h3>
      {authority && <p role="status" data-seat-authority className="mb-1.5 rounded-[3px] px-2.5 py-1 text-[13.5px] font-semibold leading-[17px] text-[#221706]" style={{ background: 'linear-gradient(180deg,#f0d793,#bf9546)' }}>{c.gm.controlAllSeats ? 'As Keeper, you are playing every seat.' : `You are playing for ${authority.replace('Proxying ', '')} while they are away.`}</p>}
      <ul className="grid gap-1.5 lying:grid-cols-2">
        {party.map((inv) => {
          const seat = lobby.players.find((p) => p.assignedInvestigatorIds.includes(inv.id));
          const open = seat !== undefined && isSeatOpenForClaim(seat);
          const mine = seat?.playerId === localPlayerId;
          const bot = Boolean(seat?.isBot);
          const mayBot = !mine && (open || bot) && (isHost || c.gm.unlocked);
          const toggleBot = () => (c.gm.unlocked && !isHost ? c.gm.setSeatBot(inv.id, !bot) : seatControls.assignBotToSeat(inv.id, !bot));
          const byMe = seat?.proxyByPlayerId === localPlayerId;
          const proxy = () => (isSpectator && !isHost ? c.gm.setSeatProxy(inv.id, byMe ? null : localPlayerId) : seatControls.toggleProxySeat(inv.id));
          return (
            <li key={inv.id} data-seat-row={inv.id} className="min-w-0 rounded-[4px] p-2" style={{ background: 'linear-gradient(180deg,#2d2920,#1b1813)', boxShadow: `inset 0 0 0 1.5px ${open ? '#a8741f' : mine ? '#e2c176' : '#5d4b26'}` }}>
              <div className="flex items-center gap-2">
                <InvestigatorPawnSvg id={inv.id} isInsane={inv.isInsane} size={38} className="flex-none" />
                <div className="min-w-0 flex-1">
                  <div className="truncate font-display text-[13px] font-bold leading-[16px] text-[#f8e9c4]">{INVESTIGATORS[inv.id].name}</div>
                  <div className="flex items-center gap-1.5 text-[14px] italic leading-[17px] text-[#dcc899]"><span className="truncate">{seat?.name ?? inv.displayName}</span>{mine && <span className="rounded-[2px] bg-[#d9b563] px-1 text-[11.5px] font-bold not-italic leading-[15px] text-[#221706]">You</span>}</div>
                  <div className="mt-1 flex flex-wrap gap-1"><SeatStatus seat={seat} lobby={lobby} localPlayerId={localPlayerId} /></div>
                </div>
              </div>
              {mine && !open && <div className="mt-1.5 flex"><button type="button" data-step-away disabled={cut} onClick={seatControls.stepAwayToSpectate} className={`brass-btn ${b}`}>Step Away (Spectate)</button></div>}
              {!mine && open && (
                <div className="mt-1.5 flex gap-1.5">
                  {mayProxy && !bot && <button type="button" data-proxy-seat={inv.id} aria-pressed={byMe} disabled={cut} onClick={proxy} className={`brass-btn ${b}`}>{byMe ? 'Stop Proxying' : `Play for ${shortName(inv, party)}`}</button>}
                  <button type="button" data-claim-seat={inv.id} disabled={cut} onClick={() => seatControls.claimSeat(inv.id)} title={isSpectator ? undefined : 'Your present seat is left open'} className={`gilt-btn ${b}`}>{isSpectator ? 'Claim Seat' : 'Switch Here'}</button>
                </div>
              )}
              {mayBot && <div className="mt-1.5 flex"><button type="button" data-assign-bot={inv.id} aria-pressed={bot} disabled={cut} onClick={toggleBot} title={bot ? 'The seat stands open again' : 'An AI plays this seat until someone claims it'} className={`brass-btn ${b} flex items-center justify-center gap-1.5`}><BotCrestSvg size={17} />{bot ? 'Release Bot' : 'Assign Bot'}</button></div>}
              {isHost && seat && !mine && !open && !bot && <div className="mt-1.5 flex"><button type="button" data-release-seat={inv.id} disabled={cut} onClick={() => seatControls.releaseAfkSeat(inv.id)} title="Frees the seat and moves its player to the gallery" className={`brass-btn ${b}`}>Open Seat (AFK)</button></div>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** A lamp beside the word Keeper: lit once the override is unlocked, and brighter while every seat is the Keeper's. */
export function KeeperLamp({ gm }: { gm: GameControllerViewModel['gm'] }) {
  if (!gm.unlocked) return null;
  return <span role="img" data-keeper-lamp={gm.controlAllSeats ? 'all' : 'unlocked'} aria-label={gm.controlAllSeats ? 'Playing every seat' : 'Unlocked'} className="h-[10px] w-[10px] flex-none rounded-full" style={{ background: 'radial-gradient(circle at 35% 30%,#fff6d0,#ffc845 55%,#a8741f)', boxShadow: gm.controlAllSeats ? '0 0 0 1.5px #241b13, 0 0 0 3px #ffe08a, 0 0 12px 3px rgb(255 214 110 / .8)' : '0 0 0 1.5px #241b13' }} />;
}

/** A whole row that is one switch. */
function PreferenceSwitch({ on, label, note, state, disabled = false, onToggle, ...data }: { on: boolean; label: string; note: string; /** Said beside the switch when On or Off is not the whole story. */ state?: string; disabled?: boolean; onToggle: () => void } & Readonly<Record<`data-${string}`, string | boolean>>) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-disabled={disabled || undefined} onClick={() => { if (!disabled) onToggle(); }} {...data} className="flex w-full items-center gap-2.5 rounded-[3px] px-2 py-1 text-left hover:bg-white/[.07] phone:min-h-[48px]" style={disabled ? { opacity: 0.6, cursor: 'not-allowed' } : undefined}>
      <span className="min-w-0 flex-1 leading-tight"><span className="block text-[14.5px] font-semibold text-[#f8e9c4]">{label}</span><span className="block text-[13px] leading-[15px] text-[#cdb98c]">{note}</span></span>
      <span className="flex-none text-[12.5px] font-semibold" style={{ color: on ? '#a8ecc9' : '#b8a67d' }} aria-hidden>{state ?? (on ? 'On' : 'Off')}</span>
      <span className="relative h-[20px] w-[38px] flex-none rounded-full transition-colors" style={{ background: on ? 'linear-gradient(180deg,#1f6a55,#2c8c6e)' : '#14100a', boxShadow: `inset 0 0 0 1.5px ${on ? '#d9b563' : '#785c26'}` }} aria-hidden><span className="absolute left-[3px] top-[3px] h-[14px] w-[14px] rounded-full transition-transform" style={{ transform: on ? 'translateX(18px)' : 'none', background: on ? 'linear-gradient(180deg,#fff3c9,#d0a850)' : 'linear-gradient(180deg,#b8a67d,#785c26)' }} /></span>
    </button>
  );
}

/** How this player likes the table, on this device alone. */
export function TablePreferences({ controller: c }: { controller: GameControllerViewModel }) {
  const fun = useFunCallouts();
  const { sound } = c;
  const volume = Math.round(sound.volume * 100);
  const heard = sound.muted ? 0 : volume;
  return (
    <section data-table-preferences aria-label="Table Preferences" className="my-2.5 rounded-[4px] p-1.5" style={{ background: 'rgb(0 0 0 / .26)', boxShadow: 'inset 0 0 0 1px #5d4b26' }}>
      <h3 className="px-2 pb-0.5 pt-0.5 font-display text-[14px] font-bold text-[#f3dda0]">Table Preferences</h3>
      <div className="lying:grid lying:grid-cols-2 lying:gap-x-2">
        <PreferenceSwitch data-fun-animations={String(fun)} on={fun} label="Fun Animations" note="Combat slashes, callouts & the finale" onToggle={() => setFunCallouts(!fun)} />
        <PreferenceSwitch data-ai-coach-toggle={String(c.coach.enabled)} on={c.coach.enabled} label="AI Strategy Coach" note="Win odds & the best 3 moves" state={c.coach.enabled && c.coach.loading ? 'Loading' : undefined} onToggle={c.coach.toggleEnabled} />
        <PreferenceSwitch
          data-wake-lock={!c.wakeLockSupported ? 'unsupported' : c.wakeLockActive ? 'active' : c.wakeLockEnabled ? 'on' : 'off'} on={c.wakeLockSupported && c.wakeLockEnabled} disabled={!c.wakeLockSupported}
          label="Keep Screen Awake" note={c.wakeLockSupported ? 'While a table is open' : 'This browser cannot hold it'} state={!c.wakeLockSupported ? 'Not supported' : c.wakeLockActive ? 'Active' : c.wakeLockEnabled ? 'On' : 'Off'} onToggle={c.toggleWakeLock}
        />
        <PreferenceSwitch data-haptics-toggle={String(sound.hapticsEnabled)} on={sound.hapticsEnabled} label="Haptics" note="A tap you can feel, on a phone" onToggle={sound.toggleHaptics} />
        <label className="flex items-center gap-2.5 px-2 py-1 phone:min-h-[48px]">
          <span className="flex flex-none items-center gap-1.5 text-[14.5px] font-semibold text-[#f8e9c4]">{sound.muted ? <VolumeX size={16} className="text-[#ff9ba3]" /> : <Volume2 size={16} className="text-[#f3dda0]" />}Volume</span>
          {/* Moving the slider is asking to hear it, so it also lifts a mute. */}
          <input type="range" min={0} max={100} step={5} value={heard} data-sound-volume aria-label="Sound volume" aria-valuetext={sound.muted ? 'Muted' : `${volume}%`} onChange={(e) => { const next = Number(e.target.value); sound.setVolume(next / 100); if (sound.muted && next > 0) sound.setMuted(false); }} className="brass-range min-w-0 flex-1" style={{ '--fill': `${heard}%` } as CSSProperties} />
          <span className="num w-[42px] flex-none text-right text-[12.5px] text-[#f3e6c6]">{sound.muted ? 'Muted' : `${volume}%`}</span>
        </label>
      </div>
    </section>
  );
}

/** Everything to do with this table as a session, for the desktop menu and the phone's sheet alike. */
export function SessionItems({ controller: c, onOpenArchive, onOpenKeeper, onOpenTutorial, onLeaveLesson, onClose }: { controller: GameControllerViewModel; onOpenArchive: () => void; onOpenKeeper: () => void; onOpenTutorial?: () => void; /** Set inside a lesson, whose board has no session to keep, share or lock. */ onLeaveLesson?: () => void; onClose: () => void }) {
  const { roomCode, inviteUrl } = c.roomStatus;
  const invite = useInvite(roomCode, inviteUrl);
  const online = isOnline(c);
  const { gm } = c;
  const item = (icon: ReactNode, label: string, note: string, onClick: () => void) => (
    <button key={label} type="button" onClick={onClick} className="brass-btn flex w-full items-center gap-2.5 px-3 py-1.5 text-left"><span className="flex-none text-[#f3dda0]">{icon}</span><span className="leading-tight"><span className="block text-[15px] font-semibold">{label}</span><span className="block text-[13px] opacity-80">{note}</span></span></button>
  );
  const tutorial = onOpenTutorial && <button type="button" data-open-tutorial onClick={onOpenTutorial} className="brass-btn flex w-full items-center gap-2.5 px-3 py-1.5 text-left"><GraduationCap size={17} className="flex-none text-[#f3dda0]" /><span className="leading-tight"><span className="block text-[15px] font-semibold">Interactive Tutorial</span><span className="block text-[13px] opacity-80">{onLeaveLesson ? 'Choose another lesson or drill' : 'This game waits where you leave it'}</span></span></button>;
  if (onLeaveLesson) return <>{tutorial}{item(<LogOut size={17} />, 'Leave the Tutorial', 'Back to where you were', onLeaveLesson)}</>;
  return (
    <>
      <button type="button" data-open-keeper onClick={onOpenKeeper} className={`brass-btn ${gm.controlAllSeats ? 'is-on' : ''} flex w-full items-center gap-2.5 px-3 py-1.5 text-left`}>
        <KeyRound size={17} className={`flex-none ${gm.controlAllSeats ? '' : 'text-[#f3dda0]'}`} /><span className="min-w-0 flex-1 leading-tight"><span className="block text-[15px] font-semibold">Keeper Console</span><span className="block text-[13px] opacity-80">{gm.controlAllSeats ? 'You are playing every seat' : gm.unlocked ? 'Unlocked in this tab' : 'Seat and host overrides, by passphrase'}</span></span><KeeperLamp gm={gm} />
      </button>
      {online && inviteUrl && item(<Share2 size={17} />, invite.outcome === 'copied' ? 'Invite Link Copied' : 'Share Invite', 'Message, mail, or any app', invite.share)}
      {item(<Download size={17} />, 'Export JSON Save', 'Keep this turn as a file', () => { const json = c.exportSave(); if (json) downloadText(`elder-seals-turn-${c.liveState?.turnNumber ?? 0}.json`, json); })}
      {item(<LibraryBig size={17} />, 'Study Archive', `${c.telemetry.archive.length} recorded, ${c.telemetry.currentActionCount} actions logged this run`, onOpenArchive)}
      {tutorial}
      {c.mode === 'online_guest' && item(<RefreshCw size={17} />, 'Request Resync', 'Fetch the host’s latest board', c.requestResync)}
      {c.mode === 'online_guest' && !c.isSpectator && item(<Anchor size={17} />, 'Claim Host & Resume', 'Carry the game on with this room code', () => { onClose(); void c.takeOverHost(); })}
      {item(<LogOut size={17} />, 'Return to Lobby', 'The last board stays saved here', c.leaveRoom)}
      {item(<LockKeyhole size={17} />, 'Lock Ward', 'Ask for the passphrase again', c.lockWard)}
    </>
  );
}

export function SessionMenu({ controller: c, onOpenArchive, onOpenKeeper, onOpenTutorial, onLeaveLesson, onClose }: { controller: GameControllerViewModel; onOpenArchive: () => void; onOpenKeeper: () => void; onOpenTutorial?: () => void; onLeaveLesson?: () => void; onClose: () => void }) {
  useEscape(onClose);
  const online = isOnline(c) && c.roomStatus.roomCode !== null;
  return (
    <>
      <div className="absolute inset-0 z-[55]" onClick={onClose} />
      <section role="dialog" aria-label="Session and recovery" className="iron scroll-brass a-rise absolute right-3 top-[86px] z-[56] max-h-[calc(100%-96px)] w-[348px] overflow-y-auto rounded-[4px] p-3.5 short:p-3" style={{ boxShadow: 'inset 0 0 0 1.5px #b89347, 0 18px 44px rgb(0 0 0 / .8)' }}>
        <h2 className="mb-2.5 font-display text-[15.5px] font-bold text-[#f3dda0]">Session and Recovery</h2>
        {online ? <RoomCard controller={c} /> : (
          <div className="parchment mb-2.5 rounded-[3px] px-3 py-2">
            <div className="num text-[18px] font-semibold">{onLeaveLesson ? 'Tutorial' : c.mode === 'local' ? 'Pass-and-Play' : 'Solo'}</div>
            <div className="text-[14px]">{onLeaveLesson ? 'A practice board. Nothing here is saved.' : 'Playing on this device'}</div>
          </div>
        )}
        <SeatsPanel controller={c} />
        <WatcherNote spectators={c.spectators} localPlayerId={c.localPlayerId} />
        <TablePreferences controller={c} />
        <div className="space-y-1.5"><SessionItems controller={c} onOpenArchive={onOpenArchive} onOpenKeeper={onOpenKeeper} onOpenTutorial={onOpenTutorial} onLeaveLesson={onLeaveLesson} onClose={onClose} /></div>
      </section>
    </>
  );
}

export function HostLostRibbon({ controller: c }: { controller: GameControllerViewModel }) {
  const status = CONNECTION[c.roomStatus.status];
  return (
    <div role="alert" className="relative z-30 flex h-[44px] flex-none items-center justify-center gap-4 px-6 phone:h-auto phone:gap-2 phone:px-2.5 phone:py-1 phone:text-[13.5px] phone:leading-[16px] text-[15.5px] font-medium text-[#2b1804]" style={{ background: 'linear-gradient(180deg,#ffcf78,#d9963a)', boxShadow: '0 4px 12px rgb(0 0 0 / .5)' }}>
      <TriangleAlert size={18} className="flex-none" /><span>{status.label}. The host’s line has dropped{c.isSpectator ? '. The table returns when they do.' : ', and this browser holds the latest board.'}</span>
      {!c.isSpectator && <button type="button" className="brass-btn h-8 flex-none px-3 text-[14.5px] font-semibold" onClick={() => void c.takeOverHost()}>Claim Host & Resume</button>}
    </div>
  );
}

export function MovedRoomRibbon({ roomCode, onFollow }: { roomCode: string; onFollow: () => void }) {
  return (
    <div role="alert" className="relative z-30 flex h-[44px] flex-none items-center justify-center gap-4 px-6 phone:h-auto phone:gap-2 phone:px-2.5 phone:py-1 phone:text-[14px] phone:leading-[17px] text-[15.5px] font-medium text-[#062018]" style={{ background: 'linear-gradient(180deg,#a5f5d2,#54c8a0)' }}>
      <span>The expedition has moved to room <span className="num font-semibold">{roomCode}</span>.</span>
      <button type="button" className="brass-btn h-8 flex-none px-3 text-[14.5px] font-semibold" onClick={onFollow}>Follow to the New Room</button>
    </div>
  );
}

export function ErrorToast({ message, onDismiss, bottom }: { message: string; onDismiss: () => void; bottom: number }) {
  return (
    <div role="alert" className="a-rise absolute left-1/2 z-[95] flex max-w-[620px] -translate-x-1/2 items-center gap-3 rounded-[4px] py-2.5 pl-4 pr-2.5 phone:w-max phone:max-w-[calc(100vw-20px)] phone:gap-2 phone:py-1 phone:pl-3 phone:pr-1 phone:leading-[18px] text-[15.5px] text-[#ffe9d8]" style={{ bottom, background: 'linear-gradient(180deg,#4d1824,#260a11)', boxShadow: '0 0 0 1.5px #b89347, 0 14px 34px rgb(0 0 0 / .7)' }}>
      <TriangleAlert size={18} className="flex-none text-[#ffb765]" /><span>{message}</span>
      <button type="button" onClick={onDismiss} aria-label="Dismiss" className="flex-none rounded p-1 hover:bg-white/15"><X size={17} /></button>
    </div>
  );
}

const NOTICE_LOOK: Readonly<Record<GameNoticeKind, { readonly ink: string; readonly Icon: typeof Info }>> = {
  presence: { ink: '#d9b6ff', Icon: Users }, sync: { ink: '#8fe8c4', Icon: RefreshCw }, warning: { ink: '#ffb765', Icon: TriangleAlert }, info: { ink: '#f3dda0', Icon: Info },
};

/** The latest two comings and goings, one line each in the corner of the board. They lie over the sea and move nothing. */
export function NoticeStack({ notices, onDismiss, top, left }: { notices: readonly GameNotice[]; onDismiss: (id: string) => void; top: number; left: number }) {
  return (
    <ul role="status" aria-label="Table notices" data-notices className="pointer-events-none absolute z-[41] flex max-w-[300px] flex-col items-start gap-1.5 phone:max-w-[calc(100%-198px)] phone:gap-0 lying:max-w-[calc(100%-70px)]" style={{ top, left }}>
      {notices.slice(-2).map((n) => {
        const { ink, Icon } = NOTICE_LOOK[n.kind];
        return (
          <li key={n.id} className="a-stage max-w-full">
            <button type="button" data-notice={n.id} data-notice-kind={n.kind} title={n.text} aria-label={`${n.text}. Dismiss`} onClick={() => onDismiss(n.id)} className="pointer-events-auto flex max-w-full items-center phone:h-11">
              <span className="flex h-[28px] min-w-0 items-center gap-1.5 rounded-full pl-2 pr-3 text-[13.5px] font-semibold leading-none text-[#f8ecd0] phone:h-[30px] phone:text-[13px]" style={{ background: 'linear-gradient(180deg,rgb(58 46 24 / .9),rgb(28 22 12 / .9))', boxShadow: 'inset 0 0 0 1.5px rgb(217 181 99 / .75), 0 3px 9px rgb(0 0 0 / .5)' }}><Icon size={14} className="flex-none" style={{ color: ink }} /><span className="truncate leading-[18px]">{n.text}</span></span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
