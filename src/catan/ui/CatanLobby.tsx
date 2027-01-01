/** The harbor before the voyage: who sails, on what chart, and by which room. One lobby for the desktop and the phone. */
import { ArrowLeft, Bot, Check, Compass, Copy, DoorOpen, Eye, FileUp, GraduationCap, History, KeyRound, LockKeyhole, LogOut, Map as MapIcon, Plus, Share2, Shuffle, Undo2, Users, X } from 'lucide-react';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { usePhoneLayout } from '../../ui/mobileViewport';
import { CASCO_PLAYER_PALETTE, CascoCrestSvg, PlayerEmblemSvg } from '../assets/cascoArtwork';
import { DEFAULT_PLAYER_COLORS } from '../engine/catalog';
import { createCatanGame } from '../engine/resolver';
import type { BoardLayout, PlayerColorId, PlayerCount } from '../engine/types';
import type { CatanLobbyPlayer, CatanLocalSeatDraft } from '../net';
import type { CatanControllerViewModel } from '../state/useCatanController';
import { CascoBoard } from './CascoBoard';
import { CATAN_CONNECTION, CascoSwitch, CatanErrorToast, CatanGmConsoleModal, catanIsOnline, catanWatchUrl, useCatanInvite } from './CatanGmAndSessionModals';
import { mapStateToBoardProps, toArtColor } from './cascoViewHelpers';

/* ------------------------------------ Lessons finished ------------------------------------ */

export const CATAN_TUTORIAL_PROGRESS_KEY = 'isles_of_casco.tutorial_progress.v1';

/** Drills finished in this browser. Read from storage alone, so a lobby need not fetch the lessons to count them. */
export function loadCatanTutorialProgress(): readonly string[] {
  try {
    const kept = (JSON.parse(window.localStorage.getItem(CATAN_TUTORIAL_PROGRESS_KEY) ?? '{}') as { completed?: unknown }).completed;
    return Array.isArray(kept) ? kept.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

const MODULE_DRILLS = [['catan_tut_m1', 1], ['catan_tut_m2', 6], ['catan_tut_m3', 3]] as const;

function LessonDots({ done }: { done: readonly string[] }) {
  const full = MODULE_DRILLS.map(([id, count]) => done.filter((d) => d.startsWith(id)).length >= count);
  return <span role="img" aria-label={`${full.filter(Boolean).length} of 3 lessons done`} className="flex gap-[4px]" data-catan-lesson-dots>{full.map((on, i) => <span key={i} className="h-[7px] w-[7px] rounded-full" style={on ? { background: '#1f6a55', boxShadow: '0 0 0 1px #d5ffec' } : { background: 'rgb(34 23 6 / .14)', boxShadow: 'inset 0 0 0 1.3px #5a4214' }} />)}</span>;
}

/* ------------------------------------ Small parts ------------------------------------ */

type LobbyMode = 'solo' | 'local' | 'online';
const MODES: readonly { readonly id: LobbyMode; readonly label: string; readonly note: string }[] = [
  { id: 'solo', label: 'Solo vs Bots', note: 'You against AI captains' },
  { id: 'local', label: 'Pass & Play', note: 'One screen, passed at each turn' },
  { id: 'online', label: 'Online Room', note: 'Each captain on their own screen' },
];
const COUNTS: readonly { readonly n: PlayerCount; readonly label: string }[] = [{ n: 3, label: '3' }, { n: 4, label: '4' }, { n: 2, label: '2 (Sandbox)' }];
const LAYOUTS: readonly { readonly id: BoardLayout; readonly label: string; readonly note: string }[] = [
  { id: 'beginner', label: 'Beginner', note: 'A balanced, fixed chart' },
  { id: 'variable', label: 'Variable', note: 'Fresh every voyage' },
];
const EDGE = { boxShadow: 'inset 0 0 0 1.5px #8d6d30, 0 6px 18px rgb(0 0 0 / .4)' } as const;
const H = ({ children, aside }: { children: ReactNode; aside?: ReactNode }) => <h2 className="mb-1.5 flex items-baseline justify-between gap-2 whitespace-nowrap font-display text-[15.5px] font-bold text-[#f3dda0]">{children}{aside && <span className="font-body text-[13.5px] font-medium italic text-[#cdb98c]">{aside}</span>}</h2>;
const inkName = (color: PlayerColorId): string => CASCO_PLAYER_PALETTE[toArtColor(color)].name;

/** Commits on blur or Enter, so a name can hold spaces while it is being typed. */
function NameField({ value, label, onCommit }: { value: string; label: string; onCommit: (name: string) => void }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const commit = () => { const next = draft.trim(); if (next && next !== value) onCommit(next); else setDraft(value); };
  return <input aria-label={label} maxLength={24} value={draft} onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }} className="field h-8 min-w-0 flex-1 text-[15.5px] font-semibold" style={{ padding: '2px 8px' }} />;
}

function ColorPicker({ value, taken, onPick, name }: { value: PlayerColorId | null; taken: readonly PlayerColorId[]; onPick: (color: PlayerColorId) => void; name: string }) {
  return (
    <span className="flex gap-1" role="radiogroup" aria-label={`Colors for ${name}`}>
      {DEFAULT_PLAYER_COLORS.map((color) => (
        <button key={color} type="button" role="radio" aria-checked={value === color} aria-label={inkName(color)} title={inkName(color)} data-catan-color={color} disabled={taken.includes(color)} onClick={() => onPick(color)} className="flex h-[28px] w-[28px] items-center justify-center rounded-full disabled:opacity-30 phone:h-11 phone:w-11" style={value === color ? { background: '#fff3d6', boxShadow: '0 0 0 2px #7a2c24' } : undefined}><PlayerEmblemSvg color={toArtColor(color)} size={18} /></button>
      ))}
    </span>
  );
}

/** A captain's card: a stripe of their own color, their emblem, and what may be changed about them. */
function CaptainCard({ color, children, ...data }: { color: PlayerColorId | null; children: ReactNode } & Readonly<Partial<Record<`data-${string}`, string | number>>>) {
  const ink = CASCO_PLAYER_PALETTE[toArtColor(color ?? 'crimson')];
  return (
    <div {...data} className="parchment relative flex items-center gap-2.5 overflow-hidden rounded-[5px] py-2 pl-3.5 pr-2.5 short:py-1.5">
      <span className="absolute inset-y-0 left-0 w-[5px]" style={{ background: color ? `linear-gradient(180deg,${ink.light},${ink.base} 45%,${ink.dark})` : '#8d6d30' }} />
      <span className="flex h-[40px] w-[40px] flex-none items-center justify-center rounded-full" style={{ background: 'radial-gradient(circle at 36% 28%,#fbf0d0,#d9b563 58%,#8d6d30)', boxShadow: 'inset 0 0 0 2px #5d4216, inset 0 0 0 3.5px #ffe9ad' }}><PlayerEmblemSvg color={toArtColor(color ?? 'crimson')} size={22} /></span>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

function LocalSeat({ seat, index, seats, controller: c }: { seat: CatanLocalSeatDraft; index: number; seats: readonly CatanLocalSeatDraft[]; controller: CatanControllerViewModel }) {
  const isBot = Boolean(seat.isBot);
  const color = seat.color ?? DEFAULT_PLAYER_COLORS[index]!;
  const lit = { background: 'linear-gradient(180deg,#f6e0a0,#c39a45)', color: '#221706' };
  // Two captains never fly one color, so choosing a rival's color trades with them.
  const recolor = (next: PlayerColorId) => c.setLocalSeats(seats.map((s, i) => { const own = s.color ?? DEFAULT_PLAYER_COLORS[i]!; return { ...s, color: i === index ? next : own === next ? color : own }; }));
  return (
    <CaptainCard color={color} data-catan-lobby-seat={index}>
      <div className="flex items-center gap-1.5">
        <NameField label={`Name for seat ${index + 1}`} value={seat.name} onCommit={(name) => c.setLocalSeats(seats.map((s, i) => (i === index ? { ...s, name } : s)))} />
        <button type="button" data-catan-seat-bot={index} aria-pressed={isBot} aria-label={`Seat ${index + 1} is played by ${isBot ? 'a Bot' : 'a human'}. Switch`} onClick={() => c.setSeatBot(index, !isBot)} className="flex h-[28px] flex-none items-stretch overflow-hidden rounded-full text-[12.5px] font-semibold leading-none text-[#dcc899] phone:h-11" style={{ background: '#2b2214', boxShadow: '0 0 0 1px #45340f' }}><span className="flex items-center px-2" style={isBot ? undefined : lit}>Human</span><span className="flex items-center gap-1 px-2" style={isBot ? lit : undefined}><Bot size={14} />Bot</span></button>
      </div>
      <div className="mt-1 flex items-center justify-between gap-1"><ColorPicker name={seat.name} value={color} taken={[]} onPick={recolor} /><span className="truncate text-[13px] italic text-[#55432f] phone:hidden">{inkName(color)}</span></div>
    </CaptainCard>
  );
}

function OnlineSeat({ player: p, players, controller: c }: { player: CatanLobbyPlayer; players: readonly CatanLobbyPlayer[]; controller: CatanControllerViewModel }) {
  const mine = p.playerId === c.localPlayerId;
  const taken = players.flatMap((x) => (x.playerId !== p.playerId && x.preferredColor ? [x.preferredColor] : []));
  return (
    <CaptainCard color={p.preferredColor} data-catan-lobby-player={p.playerId}>
      <div className="flex items-center gap-1.5">
        {mine ? <NameField label="Your name" value={p.name} onCommit={(name) => c.updateLocalPlayer({ name })} /> : <span className="min-w-0 flex-1 truncate text-[16px] font-semibold">{p.name}</span>}
        {p.isBot ? <span className="flex items-center gap-1 rounded-full bg-[#b89347] px-2 text-[12.5px] font-bold leading-[20px] text-[#2a1d08]"><Bot size={14} />Bot</span>
          : <button type="button" data-catan-ready disabled={!mine || p.isHost} onClick={() => c.updateLocalPlayer({ ready: !p.ready })} className="h-[26px] flex-none rounded-[3px] px-2 text-[13px] font-semibold phone:h-11" style={p.ready || p.isHost ? { background: '#1f5a47', color: '#dcffef' } : { background: '#cbb68a', color: '#4a3517' }}>{p.isHost ? 'Host' : p.ready ? 'Ready' : 'Not ready'}</button>}
        {p.isBot && c.mode === 'online_host' && <button type="button" onClick={() => c.removeBotSeat(p.playerId)} aria-label={`Remove ${p.name}`} className="flex h-[28px] w-[28px] flex-none items-center justify-center rounded-[3px] text-[#7a2c24] hover:bg-white/50 phone:h-11 phone:w-11"><X size={17} /></button>}
      </div>
      {mine ? <div className="mt-1"><ColorPicker name={p.name} value={p.preferredColor} taken={taken} onPick={(preferredColor) => c.updateLocalPlayer({ preferredColor })} /></div> : <p className="mt-0.5 truncate text-[13.5px] italic text-[#55432f]">{p.preferredColor ? inkName(p.preferredColor) : 'Color drawn at launch'}{p.connectionStatus === 'connected' || p.isBot ? '' : ', disconnected'}</p>}
    </CaptainCard>
  );
}

/* ------------------------------------ The online table ------------------------------------ */

function OnlineTable({ controller: c, layout, count, onNotice }: { controller: CatanControllerViewModel; layout: BoardLayout; count: PlayerCount; onNotice: (text: string | null) => void }) {
  const [code, setCode] = useState(c.pendingInviteRoomCode ?? '');
  const online = catanIsOnline(c);
  const { roomCode, inviteUrl, status, errorMessage } = c.roomStatus;
  const watchUrl = catanWatchUrl(c);
  const invite = useCatanInvite(roomCode, inviteUrl);
  const watch = useCatanInvite(roomCode, watchUrl);
  const byHand = invite.outcome === 'failed' ? inviteUrl : watch.outcome === 'failed' ? watchUrl : null;
  const join = (asSpectator: boolean) => {
    const result = c.joinOnlineRoom(code, { asSpectator });
    onNotice(result.ok ? null : result.reason ?? 'That room code was not recognized.');
    c.clearError();
  };
  const button = 'flex h-[42px] items-center justify-center gap-1.5 whitespace-nowrap px-3.5 text-[14.5px] font-semibold disabled:opacity-60 phone:h-11 phone:flex-1 phone:px-2';
  return (
    <section aria-label="Online table" data-catan-online={online ? c.mode : 'none'} className="parchment flex-none rounded-[5px] px-4 py-2.5 phone:p-3" style={{ boxShadow: 'inset 0 0 0 2px #8d6d30, inset 0 0 26px rgb(110 72 28 / .3)' }}>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5">
        {online && roomCode ? (
          <>
            <div className="flex items-center gap-3"><span className="num text-[25px] font-semibold leading-[29px] tracking-wide" data-catan-room-code>{roomCode}</span><span className="rounded-full bg-[#1a1814] px-2.5 text-[13px] font-semibold leading-[22px]" style={{ color: CATAN_CONNECTION[status].ink }} role="status">{CATAN_CONNECTION[status].label}</span></div>
            <div className="flex flex-wrap gap-2 phone:w-full">
              {inviteUrl && <button type="button" data-catan-copy-invite onClick={invite.copy} className={`brass-btn ${button}`}>{invite.outcome === 'copied' ? <Check size={16} /> : <Copy size={16} />}{invite.outcome === 'copied' ? 'Copied' : 'Copy Invite'}</button>}
              {watchUrl && <button type="button" data-catan-copy-watch onClick={watch.copy} className={`brass-btn ${button}`}>{watch.outcome === 'copied' ? <Check size={16} /> : <Eye size={16} />}{watch.outcome === 'copied' ? 'Copied' : 'Copy Watch Link'}</button>}
              {inviteUrl && <button type="button" data-catan-share onClick={invite.share} className={`gilt-btn ${button}`}><Share2 size={16} />{invite.outcome === 'shared' ? 'Sent' : 'Share Invite'}</button>}
              <button type="button" data-catan-leave onClick={c.leaveRoom} className={`brass-btn ${button}`}><LogOut size={16} />Leave</button>
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center gap-2 phone:w-full"><span className="w-[180px] phone:w-auto phone:flex-1 [&>input]:h-[42px] [&>input]:w-full"><NameField label="Your captain's name" value={c.playerName} onCommit={c.setPlayerName} /></span><button type="button" data-catan-host onClick={() => { onNotice(null); c.hostOnlineRoom({ playerName: c.playerName, targetPlayerCount: count, boardLayout: layout, allowUndo: c.allowUndo }); }} className={`gilt-btn font-display ${button}`}><DoorOpen size={18} />Host New Table</button></div>
            <form onSubmit={(e) => { e.preventDefault(); join(false); }} className="flex items-center gap-2 phone:w-full"><input data-catan-join-code aria-label="Room code" placeholder="IC-4821" autoCapitalize="characters" autoCorrect="off" spellCheck={false} value={code} onChange={(e) => setCode(e.target.value.toUpperCase())} className="field num h-[42px] !w-[130px] min-w-0 text-[16px] uppercase phone:h-11" /><button type="submit" data-catan-join disabled={!code.trim()} className={`brass-btn ${button}`}>Join</button><button type="button" data-catan-watch disabled={!code.trim()} onClick={() => join(true)} className={`brass-btn ${button}`}><Eye size={16} />Watch</button></form>
          </>
        )}
      </div>
      {byHand && <p className="mt-2 break-all text-[14px]">Copy this link by hand: <span className="num select-text font-semibold">{byHand}</span></p>}
      {online && errorMessage && <p role="alert" className="mt-2 text-[14.5px] font-medium text-[#8d1f31]">{errorMessage}</p>}
    </section>
  );
}

/* ------------------------------------ The lobby ------------------------------------ */

export interface CatanLobbyProps {
  readonly controller: CatanControllerViewModel;
  readonly onReturnToHub: () => void;
  readonly onLockWard?: () => void;
  readonly onOpenTutorial: () => void;
  /** The lessons lie open over the lobby. */
  readonly learning?: boolean;
}

export function CatanLobby({ controller: c, onReturnToHub, onLockWard, onOpenTutorial, learning = false }: CatanLobbyProps) {
  const { isPhone } = usePhoneLayout();
  const lessons = useMemo(loadCatanTutorialProgress, [learning]);
  const online = catanIsOnline(c);
  const [wantsOnline, setWantsOnline] = useState(c.pendingInviteRoomCode !== null);
  const [gmOpen, setGmOpen] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => { if (online) setWantsOnline(true); }, [online]);

  const lobby = c.lobby;
  const mode: LobbyMode = online || wantsOnline ? 'online' : c.mode === 'local' ? 'local' : 'solo';
  const isHost = c.mode !== 'online_guest';
  const count: PlayerCount = lobby?.targetPlayerCount ?? 4;
  const layout: BoardLayout = lobby?.boardLayout ?? 'variable';
  const players = online ? lobby?.players ?? [] : [];
  const chart = useMemo(() => mapStateToBoardProps(createCatanGame({ seed: 1848, playerCount: 4, boardLayout: layout }).state, null), [layout]);

  const chooseMode = (next: LobbyMode) => {
    setNotice(null);
    setWantsOnline(next === 'online');
    const setup = { targetPlayerCount: count, boardLayout: layout, allowUndo: c.allowUndo };
    if (next === 'solo') c.openSoloLobby(setup);
    if (next === 'local') c.openLocalLobby(setup);
  };
  const report = (result: { readonly ok: true } | { readonly ok: false; readonly reason: string }) => { setNotice(result.ok ? null : result.reason); c.clearError(); };
  const importFile = async (file: File) => {
    const result = c.importSave(await file.text(), { mode: mode === 'online' ? 'online_host' : mode });
    setNotice(result.ok ? null : result.error);
    if (!result.ok) c.clearError();
  };

  const waitingOn = players.filter((p) => !p.isHost && !p.isBot && !p.ready).map((p) => p.name);
  const status = mode === 'local' ? 'Pass the screen to each captain in turn.'
    : mode === 'solo' ? 'Your crew is aboard. Launch when ready.'
      : !online ? 'Host a room, or join one by its code.'
        : !lobby ? 'Reaching for the host.'
          : c.isSpectator && !isHost ? 'Watching. The host will launch.'
            : players.length < 2 ? 'Invite a friend, or add a Bot.'
              : waitingOn.length ? `Waiting on ${waitingOn.join(' and ')}.` : isHost ? 'All hands are ready.' : 'The host will launch.';
  const canLaunch = mode !== 'online' || (online && isHost && players.length >= 2 && waitingOn.length === 0);

  const radio = (on: boolean) => `brass-btn px-2 font-semibold disabled:opacity-60 ${on ? 'is-on' : ''}`;
  const modes = <div className="grid grid-cols-3 gap-1.5" role="radiogroup" aria-label="Mode">{MODES.map((m) => <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} data-catan-mode={m.id} title={m.note} onClick={() => { if (m.id !== mode) chooseMode(m.id); }} className={`${radio(mode === m.id)} h-[46px] text-[14px] leading-[16px]`}>{m.label}</button>)}</div>;
  const watchBots = <button type="button" data-catan-watch-bots onClick={() => report(c.startBotSpectateLobby({ targetPlayerCount: count, boardLayout: layout, allowUndo: c.allowUndo, autoStart: true }))} className="brass-btn flex h-[42px] w-full items-center justify-center gap-2 font-display text-[15px] font-bold phone:h-11"><Bot size={19} />Watch Bots<span className="font-body text-[13.5px] font-medium opacity-80">{count} AI captains, live</span></button>;
  const settings = (
    <div className="flex flex-col gap-3 short:gap-2">
      <div><H aside={MODES.find((m) => m.id === mode)?.note}>Mode</H>{modes}<div className="mt-1.5">{watchBots}</div></div>
      <div><H aside={isHost ? undefined : 'set by the host'}>Captains</H><div className="grid grid-cols-[1fr_1fr_1.7fr] gap-1.5" role="radiogroup" aria-label="Captains in play">{COUNTS.map(({ n, label }) => <button key={n} type="button" role="radio" aria-checked={count === n} data-catan-count={n} disabled={!isHost} onClick={() => (mode === 'solo' ? c.setSoloPlayerCount(n) : c.updateLobbySettings({ targetPlayerCount: n }))} className={`${radio(count === n)} h-[40px] text-[15px] phone:h-11`}>{label}</button>)}</div></div>
      <div><H>Chart</H><div className="grid grid-cols-2 gap-1.5" role="radiogroup" aria-label="Board layout">{LAYOUTS.map((l) => <button key={l.id} type="button" role="radio" aria-checked={layout === l.id} data-catan-layout={l.id} disabled={!isHost} onClick={() => c.updateLobbySettings({ boardLayout: l.id })} className={`${radio(layout === l.id)} flex min-h-[50px] flex-col items-center justify-center`}><span className="flex items-center gap-1.5 text-[15px]">{l.id === 'beginner' ? <MapIcon size={15} /> : <Shuffle size={15} />}{l.label}</span><span className="text-[12.5px] font-medium leading-[14px] opacity-85">{l.note}</span></button>)}</div></div>
      <div className="flex flex-col gap-1.5">
        <CascoSwitch data-catan-lobby-undo={c.allowUndo} on={c.allowUndo} disabled={!isHost} icon={<Undo2 size={17} />} label="Safe Undo" note="Until a die or card is revealed" onToggle={() => c.updateLobbySettings({ allowUndo: !c.allowUndo })} />
        <CascoSwitch data-catan-lobby-coach={c.coach.enabled} on={c.coach.enabled} icon={<Compass size={17} />} label="AI Strategy Coach" note="Win odds and the best 3 moves" onToggle={c.coach.toggleEnabled} />
      </div>
      <label className="brass-btn flex h-[42px] cursor-pointer items-center justify-center gap-2 text-[14.5px] font-semibold phone:h-11"><FileUp size={16} />Import JSON Save<input type="file" data-catan-import accept="application/json,.json" className="sr-only" onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void importFile(file); }} /></label>
    </div>
  );
  const empty = online ? Math.max(0, count - players.length) : 0;
  const captains = (
    <div className="flex flex-col gap-2 short:gap-1.5">
      {mode === 'online' ? players.map((p) => <OnlineSeat key={p.playerId} player={p} players={players} controller={c} />) : c.localSeats.map((s, i) => <LocalSeat key={i} seat={s} index={i} seats={c.localSeats} controller={c} />)}
      {empty > 0 && <div className="flex h-[44px] items-center justify-center gap-2 rounded-[5px] border border-dashed border-[#8d6d30] text-[14px] italic text-[#cdb98c]"><Users size={15} />{empty} open {empty === 1 ? 'seat' : 'seats'}</div>}
      {c.mode === 'online_host' && empty > 0 && <button type="button" data-catan-add-bot onClick={() => c.addBotSeat()} className="brass-btn flex h-[40px] items-center justify-center gap-2 text-[14.5px] font-semibold phone:h-11"><Plus size={16} />Add Bot</button>}
      {online && lobby && (
        <div className="flex items-center gap-2 text-[14px] text-[#dcc899]">
          <button type="button" data-catan-role aria-pressed={c.isSpectator} onClick={() => c.setLocalRole(c.isSpectator ? 'player' : 'spectator')} className={`brass-btn flex h-[36px] flex-none items-center gap-1.5 px-3 font-semibold phone:h-11 ${c.isSpectator ? 'is-on' : ''}`}><Eye size={15} />{c.isSpectator ? 'Take a Seat' : 'Only Watch'}</button>
          <span className="min-w-0 truncate" data-catan-spectators>{c.spectators.length === 0 ? 'No one is looking on.' : `Watching: ${c.spectators.map((s) => s.name).join(', ')}`}</span>
        </div>
      )}
      {mode === 'online' && !online && <p className="py-3 text-center text-[15px] italic text-[#cdb98c]">Captains gather here once a room is open.</p>}
    </div>
  );
  const launch = <button type="button" data-catan-launch disabled={!canLaunch} onClick={() => report(c.startGame())} className="gilt-btn h-[54px] w-full flex-none font-display text-[18px] font-bold short:h-[48px]">{mode === 'online' && !isHost ? 'Host Launches' : 'Launch Voyage'}</button>;
  const statusLine = <p role="status" className="text-center text-[14.5px] italic leading-[18px]" style={{ color: notice ? '#ffb3a8' : '#e6d3a4' }}>{notice ?? status}</p>;
  const saved = c.mirroredSnapshot?.state.outcome.status === 'ongoing' ? c.mirroredSnapshot : null;
  const resume = (to: 'solo' | 'online_host') => { const result = c.resumeMirroredSnapshot(to); setNotice(result.ok ? null : result.error); };
  const recovery = saved && (
    <div role="region" aria-label="Saved voyage" data-catan-recovery className="parchment flex flex-none flex-wrap items-center gap-2 px-5 py-2 phone:rounded-[5px] phone:px-3" style={{ borderBottom: '3px solid #8d6d30' }}>
      <History size={20} className="flex-none text-[#7a2c24]" />
      <p className="min-w-0 flex-1 text-[15.5px] leading-[19px] phone:basis-[75%]"><b>A voyage is still under way.</b> Turn <span className="num">{saved.state.turnNumber}</span>, {saved.state.players.map((p) => p.displayName).join(', ')}.</p>
      <button type="button" data-catan-resume-solo onClick={() => resume('solo')} className="gilt-btn h-9 px-3.5 text-[14.5px] font-semibold phone:h-11 phone:flex-1">Resume Solo</button>
      <button type="button" data-catan-resume-host onClick={() => resume('online_host')} className="brass-btn h-9 px-3.5 text-[14.5px] font-semibold phone:h-11 phone:flex-1">Resume Online</button>
      <button type="button" data-catan-discard-save onClick={c.discardMirroredSnapshot} className="h-9 px-2 text-[14.5px] font-semibold text-[#7a2c24] underline underline-offset-2 phone:h-11">Discard</button>
    </div>
  );
  const onlineTable = mode === 'online' && <OnlineTable controller={c} layout={layout} count={count} onNotice={setNotice} />;
  const extras = <>{c.lastError && c.lastError !== c.roomStatus.errorMessage && <CatanErrorToast message={c.lastError} onDismiss={c.clearError} className={isPhone ? 'bottom-[110px]' : 'bottom-6'} />}{gmOpen && <CatanGmConsoleModal controller={c} onClose={() => setGmOpen(false)} />}</>;
  const panel = 'iron rounded-[6px] p-3.5 short:p-2.5 phone:p-3';

  if (isPhone) {
    const icon = 'brass-btn flex h-11 w-11 flex-none items-center justify-center';
    return (
      <main data-catan-lobby="phone" className="oak app-shell safe-left safe-right relative flex w-full flex-col overflow-hidden">
        <header className="iron safe-top flex-none"><div className="flex h-[54px] items-center gap-1.5 px-2">
          <button type="button" data-back-to-hub aria-label="Parlor Hub" onClick={onReturnToHub} className={icon}><ArrowLeft size={19} /></button>
          <h1 className="brass-text min-w-0 flex-1 truncate font-display text-[17px] font-bold">Isles of Casco</h1>
          <button type="button" data-catan-open-tutorial aria-label="Learn to Play" onClick={onOpenTutorial} className="gilt-btn flex h-11 flex-none flex-col items-center justify-center gap-[3px] px-2.5 text-[13.5px] font-bold leading-[15px]"><span className="flex items-center gap-1"><GraduationCap size={16} />Learn</span><LessonDots done={lessons} /></button>
          <button type="button" data-catan-open-gm aria-label="GM Console" onClick={() => setGmOpen(true)} className={icon}><KeyRound size={18} /></button>
          {onLockWard && <button type="button" data-catan-lock-ward aria-label="Lock Ward" onClick={onLockWard} className={icon}><LockKeyhole size={18} /></button>}
        </div></header>
        <div className="brass-rail flex-none" />
        <div className="scroll-brass min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain p-2.5">
          <div className="grid gap-2.5 lying:grid-cols-2 lying:items-start [&>*]:min-w-0">
            {recovery && <div className="lying:col-span-2">{recovery}</div>}
            {onlineTable && <div className="lying:col-span-2">{onlineTable}</div>}
            <section className={panel} style={EDGE}>{settings}</section>
            <div className="flex flex-col gap-2.5">
              <section className={panel} style={EDGE} aria-label="Seated captains"><H>Seated Captains</H>{captains}</section>
              <div className="pointer-events-none relative h-[300px] overflow-hidden rounded-[6px]" style={EDGE} aria-hidden><CascoBoard {...chart} /></div>
            </div>
          </div>
        </div>
        <footer className="iron safe-bottom flex-none" style={{ borderTop: '3px solid #8d6d30' }}><div className="flex flex-col gap-1.5 px-3 py-2 lying:flex-row lying:items-center lying:[&>*]:flex-1">{statusLine}{launch}</div></footer>
        {extras}
      </main>
    );
  }

  const head = 'flex h-9 flex-none items-center gap-2 whitespace-nowrap px-3.5 text-[14.5px] font-semibold';
  return (
    <main data-catan-lobby="desktop" className="oak app-shell relative flex w-full flex-col overflow-hidden">
      <header className="iron flex h-[76px] flex-none items-center gap-3 px-5">
        <button type="button" data-back-to-hub onClick={onReturnToHub} className={`brass-btn ${head}`}><ArrowLeft size={16} />Parlor Hub</button>
        <CascoCrestSvg size={56} className="flex-none" />
        <div className="mr-auto min-w-0"><h1 className="brass-text font-display text-[27px] font-bold leading-none tracking-[.03em]">Isles of Casco</h1><p className="mt-1 text-[16px] italic leading-none text-[#cdb98c]">Chart the Archipelago</p></div>
        <button type="button" data-catan-open-tutorial onClick={onOpenTutorial} className={`gilt-btn ${head}`}><GraduationCap size={18} />Learn to Play<LessonDots done={lessons} /></button>
        <button type="button" data-catan-open-gm onClick={() => setGmOpen(true)} className={`brass-btn ${head} ${c.gm.controlAllSeats ? 'is-on' : ''}`}><KeyRound size={16} />GM Console</button>
        {onLockWard && <button type="button" data-catan-lock-ward onClick={onLockWard} className={`brass-btn ${head}`}><LockKeyhole size={15} />Lock Ward</button>}
      </header>
      <div className="brass-rail flex-none" />
      {recovery}
      {onlineTable && <div className="flex-none px-4 pt-3">{onlineTable}</div>}
      <div className="grid min-h-0 flex-1 grid-cols-[340px_1fr_356px] gap-4 p-4 narrow:grid-cols-[318px_1fr_336px] narrow:gap-3 short:p-3">
        <section aria-label="Table settings" className={`${panel} scroll-brass min-h-0 overflow-y-auto`} style={EDGE}>{settings}</section>
        <section aria-label="The chart" className="relative flex min-h-0 min-w-0 flex-col overflow-hidden rounded-[6px]" style={EDGE}>
          <div className="relative flex min-h-0 flex-1 flex-col"><CascoBoard {...chart} /></div>
          <p className="iron flex-none px-3 py-1.5 text-center text-[14.5px] italic text-[#e6d3a4]">{layout === 'beginner' ? 'The Beginner chart, just as you will sail it.' : 'One Variable chart. Yours is drawn fresh at launch.'}</p>
        </section>
        <section aria-label="Seated captains" className={`${panel} flex min-h-0 flex-col`} style={EDGE}>
          <H aside="First to 10 points">Seated Captains</H>
          <div className="scroll-brass min-h-0 flex-1 overflow-y-auto">{captains}</div>
          <div className="my-2.5 flex-none short:my-1.5">{statusLine}</div>
          {launch}
        </section>
      </div>
      {extras}
    </main>
  );
}
