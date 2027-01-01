import { Check, Compass, Copy, Dices, DoorOpen, Eye, FileUp, GraduationCap, History, KeyRound, LibraryBig, LockKeyhole, LogOut, Plus, RotateCw, Scale, Share2, Shuffle, Undo2, Users, Wifi, WifiOff, X, type LucideIcon } from 'lucide-react';
import { Suspense, lazy, useEffect, useMemo, useState, type ReactNode } from 'react';
import { ElderCrestSvg, InvestigatorPawnSvg } from '../assets/svgArtwork';
import { DIFFICULTIES, INVESTIGATOR_IDS, INVESTIGATORS } from '../engine/catalog';
import type { InvestigatorId, PlayerCount } from '../engine/types';
import type { LobbyPlayer, LocalSeatDraft } from '../net';
import type { GameControllerViewModel } from '../state/useGameController';
import type { TutorialSessionRequest } from '../tutorial/types';
import { BotBadge, BotCrestSvg } from './BotBadge';
import { Filigree } from './Cards';
import { usePhoneLayout } from './mobileViewport';
import { CONNECTION, ErrorToast, KeeperLamp, useInvite, watchUrlOf } from './SessionMenu';
import { RoleToggle, SpectatorRoster, WATCH_NOTE } from './Spectators';
import { useGithubSubmit } from './telemetryUi';
import { whenIdle } from './whenIdle';

const loadArchive = () => import('./ArchiveModal');
const loadKeeper = () => import('./KeeperModal');
const ArchiveModal = lazy(() => loadArchive().then((m) => ({ default: m.ArchiveModal })));
const KeeperModal = lazy(() => loadKeeper().then((m) => ({ default: m.KeeperModal })));

type LobbyMode = 'online' | 'local' | 'solo';

const MODES: readonly { id: LobbyMode; label: string; brief: string; note: string }[] = [
  { id: 'online', label: 'Online Room (WebRTC)', brief: 'Online', note: 'Each player on their own screen' },
  { id: 'local', label: 'Local Pass-and-Play', brief: 'Pass & Play', note: 'One screen, passed at each turn' },
  { id: 'solo', label: 'Solo Multi-Hand', brief: 'Solo', note: 'One player runs every investigator' },
];

const H = ({ children }: { children: ReactNode }) => <h2 className="mb-1.5 whitespace-nowrap font-display text-[15.500px] font-bold text-[#f3dda0]">{children}</h2>;

/** Commits on blur or Enter, so a name can hold spaces while it is being typed. */
function NameField({ value, label, onCommit, className = '' }: { value: string; label: string; onCommit: (name: string) => void; className?: string }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const commit = () => { if (draft.trim() && draft.trim() !== value) onCommit(draft.trim()); else setDraft(value); };
  return <input aria-label={label} maxLength={24} value={draft} onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }} className={`field h-8 text-[15.5px] font-semibold ${className}`} style={{ padding: '2px 8px' }} />;
}

interface CardClaim { readonly label: string; readonly mine: boolean; readonly locked: boolean }

function InvestigatorCard({ id, claim, idleLabel, idleNote, onChoose }: { id: InvestigatorId; claim: CardClaim | null; /** Null when this card cannot be chosen now, for the reason in `idleNote`. */ idleLabel: string | null; idleNote: string; onChoose: () => void }) {
  const [insane, setInsane] = useState(false);
  const def = INVESTIGATORS[id];
  const side = def[insane ? 'insane' : 'sane'];
  const mine = claim?.mine ?? false;
  return (
    <article className="parchment relative flex min-h-0 min-w-0 flex-col rounded-[4px] p-3 narrow:p-2.5" style={{ ...(insane ? { background: 'var(--grain), linear-gradient(170deg,#dccff0,#ac95d2)' } : {}), boxShadow: mine ? '0 0 0 3px #ffe08a, 0 0 22px rgb(255 214 110 / .55)' : 'inset 0 0 0 1px rgb(90 62 28 / .5), 0 4px 12px rgb(0 0 0 / .5)', opacity: claim && !mine ? 0.86 : 1 }}>
      <Filigree size={15} />
      <div className="flex items-center gap-2 narrow:gap-1.5">
        <InvestigatorPawnSvg id={id} size={50} isInsane={insane} className="flex-none narrow:h-[40px] narrow:w-[40px]" />
        <div className="min-w-0"><h3 className="font-display text-[12.25px] font-bold leading-[15px] tracking-[-0.015em] narrow:text-[11.5px] narrow:leading-[14px] phone:text-[14px] phone:leading-[16px]">{def.name}</h3><p className="mt-0.5 text-[14px] italic leading-[15px] narrow:text-[13px]">{def.personaName}</p><p className="text-[11.5px] phone:text-[12.5px] leading-[13.5px] text-[#55432f] short:hidden">{def.hometown}</p></div>
      </div>
      <div className="mt-2 flex items-center justify-between whitespace-nowrap text-[13px] short:mt-1">
        <span><span className="num text-[14px] font-semibold">{side.maxActions}</span> <span className="narrow:hidden">actions</span><span className="hidden narrow:inline">acts</span>, hand <span className="num text-[14px] font-semibold">{side.handLimit}</span></span>
        <button type="button" onClick={() => setInsane((v) => !v)} aria-pressed={insane} className="flex items-center gap-1 rounded-[2px] border border-[#241b13]/60 px-1.5 py-px text-[12.500px] font-semibold hover:bg-white/50"><RotateCw size={11} />{insane ? 'Insane' : 'Sane'}</button>
      </div>
      <div className="rule-ink my-1.5 flex-none short:my-1" />
      <ul className="scroll-brass min-h-0 flex-1 space-y-1 overflow-y-auto text-[13.500px] leading-[15.500px]">{side.rulesBullets.map((b) => <li key={b}>{b}</li>)}</ul>
      <p className="mt-1.5 flex-none border-t border-[#241b13]/30 pt-1.5 text-[13px] leading-[15px] short:hidden" style={{ color: insane ? '#1f4a3a' : '#4b2a7c' }}><span className="font-semibold">{insane ? 'When sane: ' : 'When insane: '}</span>{def[insane ? 'sane' : 'insane'].summary}</p>
      <button type="button" data-choose={id} onClick={onChoose} disabled={(claim?.locked ?? false) || (!claim && idleLabel === null)} className={`${claim ? 'gilt-btn' : 'brass-btn'} mt-2 h-[30px] flex-none truncate short:mt-1.5 px-2 text-[13.500px] font-semibold`}>{claim?.label ?? idleLabel ?? idleNote}</button>
    </article>
  );
}

function RecoveryBar({ controller: c }: { controller: GameControllerViewModel }) {
  const saved = c.mirroredSnapshot!;
  const b = 'h-9 whitespace-nowrap px-3.5 text-[14.5px] font-semibold';
  return (
    <div className="parchment relative z-10 flex h-[54px] flex-none items-center gap-3 px-6 phone:h-auto phone:flex-wrap phone:gap-2 phone:rounded-[4px] phone:px-3 phone:py-2 phone:[&>p]:min-w-[70%] phone:[&>p]:flex-1" style={{ borderBottom: '3px solid #8d6d30' }} role="region" aria-label="Saved expedition">
      <History size={22} className="flex-none text-[#7a2c24]" />
      <p className="mr-auto text-[16px] leading-tight"><b>An expedition is still under way.</b> Turn <span className="num">{saved.state.turnNumber}</span>, {saved.state.investigators.map((i) => i.displayName).join(', ')}{saved.roomCode && <>, room <span className="num">{saved.roomCode}</span></>}.</p>
      <button type="button" className={`gilt-btn ${b}`} onClick={() => c.resumeMirroredSnapshot('solo')}>Resume Solo</button>
      <button type="button" className={`brass-btn ${b}`} onClick={() => c.resumeMirroredSnapshot('online_host')}>Resume as Online Host</button>
      <button type="button" className={`${b} text-[#7a2c24] underline underline-offset-2`} onClick={c.discardMirroredSnapshot}>Discard</button>
    </div>
  );
}

const REASSURANCE = 'Anyone with the Ward passphrase can host a table directly from their browser — no account needed.';

/** Host a table or join one, in a single step either way. A row on the desktop, a card on a phone. */
function OnlineTable({ controller: c, onNotice, onLeave }: { controller: GameControllerViewModel; onNotice: (text: string | null) => void; onLeave: () => void }) {
  const [code, setCode] = useState(c.pendingInviteRoomCode ?? '');
  const [name, setName] = useState(c.playerName);
  const [notice, setNotice] = useState<string | null>(null);
  const online = c.mode === 'online_host' || c.mode === 'online_guest';
  const { roomCode, inviteUrl, status, errorMessage } = c.roomStatus;
  const invite = useInvite(roomCode, inviteUrl);
  const watch = useInvite(roomCode, watchUrlOf(c));
  useEffect(() => setName(c.playerName), [c.playerName]);
  const playerName = name.trim() || c.playerName;
  const host = () => {
    setNotice(null);
    onNotice(null);
    setCode('');
    c.hostOnlineRoom({ playerName, difficulty: c.lobby?.difficulty, allowUndo: c.allowUndo, winnableDealsOnly: c.winnableDealsOnly });
  };
  const join = (asSpectator: boolean) => {
    const result = c.joinOnlineRoom(code, { playerName, asSpectator });
    setNotice(result.ok ? null : result.reason ?? 'That room code was not recognized.');
    c.clearError();
    if (result.ok) onNotice(null);
  };
  const problem = notice ?? (online ? errorMessage : null);
  const paper = 'flex h-11 items-center justify-center gap-1.5 whitespace-nowrap rounded-[3px] border border-[#241b13]/60 bg-white/35 px-3 text-[14.5px] font-semibold hover:bg-white/70 narrow:px-2.5 narrow:text-[14px] phone:flex-1';
  const lead = 'font-display text-[13.5px] font-bold leading-[17px]';
  return (
    <section aria-label="Online table" data-online-table={online ? c.mode : 'none'} className="parchment flex-none rounded-[4px] px-4 py-2.5 phone:p-3" style={{ boxShadow: 'inset 0 0 0 2px #8d6d30, inset 0 0 26px rgb(110 72 28 / .3)' }}>
      <p className="mb-2.5 hidden text-[15px] italic leading-[19px] phone:block" data-reassurance>{REASSURANCE}</p>
      <div className={`flex items-end gap-4 narrow:gap-3 phone:flex-col phone:items-stretch phone:gap-3 ${online ? 'justify-between' : 'justify-center'}`}>
        {online && roomCode ? (
          <>
            <div className="self-center whitespace-nowrap phone:flex phone:w-full phone:items-center phone:justify-between phone:gap-3 phone:self-auto">
              <div><div className={lead}>{c.isSpectator ? (c.mode === 'online_host' ? 'Hosting, and watching' : 'You are watching') : c.mode === 'online_host' ? 'You are hosting' : 'You have joined'}</div><span className="num block text-[25px] font-semibold leading-[29px] tracking-wide narrow:text-[22px] narrow:leading-[25px] phone:!text-[25px]" data-room-code>{roomCode}</span></div>
              <span className="flex w-fit flex-none items-center gap-1.5 rounded-[3px] bg-[#1a1814] px-2 text-[13px] font-semibold leading-[19px] phone:py-1" style={{ color: CONNECTION[status].ink }} role="status">{status === 'connected' ? <Wifi size={13} /> : <WifiOff size={13} />}{CONNECTION[status].label}</span>
            </div>
            {inviteUrl && (
              <div className="flex gap-2 phone:flex-wrap">
                <button type="button" data-copy-invite onClick={invite.copy} className={paper}>{invite.outcome === 'copied' ? <Check size={16} /> : <Copy size={16} />}{invite.outcome === 'copied' ? 'Link Copied' : 'Copy Invite Link'}</button>
                <button type="button" data-copy-watch onClick={watch.copy} title="A link that opens the table to watch, with no seat taken" className={`${paper} phone:order-last phone:basis-full`}>{watch.outcome === 'copied' ? <Check size={16} /> : <Eye size={16} />}{watch.outcome === 'copied' ? 'Link Copied' : 'Copy Watch Link'}</button>
                <button type="button" data-share-invite onClick={invite.share} className="gilt-btn flex h-11 items-center justify-center gap-1.5 whitespace-nowrap px-4 font-display text-[15px] font-bold phone:flex-1">{invite.outcome === 'shared' ? <Check size={16} /> : <Share2 size={16} />}{invite.outcome === 'shared' ? 'Invite Sent' : 'Share Invite'}</button>
              </div>
            )}
          </>
        ) : (
          <div className="flex items-end gap-2.5 phone:flex-col phone:items-stretch lying:flex-row lying:items-end">
            <label className="block lying:min-w-0 lying:flex-1"><span className={`${lead} mb-1 block`}>Your Nickname</span><input data-nickname className="field h-11 w-[196px] text-[16px] font-semibold phone:w-full" maxLength={24} autoComplete="nickname" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => { if (name.trim()) c.setPlayerName(name.trim()); else setName(c.playerName); }} /></label>
            <button type="button" data-host-table onClick={host} className="gilt-btn flex h-11 items-center justify-center gap-2 whitespace-nowrap px-6 font-display text-[16px] font-bold phone:h-[52px] phone:text-[18px] lying:h-11 lying:px-3.5 lying:text-[15px]"><DoorOpen size={19} />Host New Table</button>
          </div>
        )}
        <span className="h-11 w-px flex-none bg-[#241b13]/35 phone:h-px phone:w-full" />
        <form onSubmit={(e) => { e.preventDefault(); join(false); }}>
          <label htmlFor="room-code" className={`${lead} mb-1 block`}>{online ? 'Join another table' : 'Join Friend’s Table'}</label>
          <div className="flex gap-2"><input id="room-code" className={`field num h-11 text-[16px] uppercase ${online ? 'w-[142px] narrow:w-[124px] narrow:!px-2 narrow:text-[14.5px]' : 'w-[164px]'} phone:w-auto phone:min-w-0 phone:flex-1`} placeholder="CASCO-4821" autoCapitalize="characters" autoCorrect="off" spellCheck={false} aria-label="Room code" aria-invalid={notice !== null} value={code} onChange={(e) => { setCode(e.target.value.toUpperCase()); setNotice(null); }} /><button type="submit" disabled={!code.trim()} className={`brass-btn h-11 text-[15px] font-semibold disabled:opacity-60 ${online ? 'px-3.5 narrow:px-2.5' : 'px-5'}`}>Join</button><button type="button" data-watch-table disabled={!code.trim()} onClick={() => join(true)} aria-label="Watch as Spectator" title="Watch as Spectator" className={`brass-btn flex h-11 items-center gap-1.5 text-[15px] font-semibold disabled:opacity-60 ${online ? 'px-3 narrow:px-2.5' : 'px-4'}`}><Eye size={17} className="narrow:hidden phone:!block" />Watch</button></div>
        </form>
        {online && (
          <div className="flex gap-2">
            <button type="button" data-host-table onClick={host} aria-label="Host New Table" className={paper}><DoorOpen size={16} /><span><span className="narrow:hidden phone:!inline">Host </span>New Table</span></button>
            <button type="button" data-leave-table onClick={() => { setNotice(null); onLeave(); }} className={`${paper} text-[#7a2c24]`}><LogOut size={16} />Leave</button>
          </div>
        )}
      </div>
      {online && roomCode && <p data-watch-note className="mt-1.5 flex items-center justify-center gap-1.5 text-center text-[14px] italic leading-[17px] text-[#55432f] phone:mt-2.5"><Eye size={15} className="flex-none phone:hidden" />{WATCH_NOTE}</p>}
      {watch.outcome === 'failed' && <p className="mt-2 break-all text-[14px] leading-[17px]">Copy this link by hand: <span className="num select-text font-semibold">{watchUrlOf(c)}</span></p>}
      {invite.outcome === 'failed' && <p className="mt-2 break-all text-[14px] leading-[17px]">Copy this link by hand: <span className="num select-text font-semibold">{inviteUrl}</span></p>}
      {problem && <p role="alert" className="mt-2 text-[14.5px] font-medium leading-[18px] text-[#8d1f31]">{problem}</p>}
    </section>
  );
}

/** One setting as a whole-row switch. A guest reads what the host has chosen. */
function LobbySwitch({ on, label, note, Icon, canEdit = true, onToggle, ...data }: { on: boolean; label: string; note: string; Icon: LucideIcon; canEdit?: boolean; onToggle: () => void } & Readonly<Record<`data-${string}`, string | boolean>>) {
  if (!canEdit) return <div {...data} className="flex w-fit items-center gap-1.5 rounded-full px-3 py-1 text-[14px] font-semibold leading-[18px]" style={on ? { background: '#1f5a47', color: '#dcffef' } : { background: '#3a3428', color: '#dcc899' }}><Icon size={14} className="flex-none" />{label}: {on ? 'On' : 'Off'} (set by host)</div>;
  return (
    <button type="button" role="switch" aria-checked={on} {...data} onClick={onToggle} className="brass-btn flex w-full items-center gap-2.5 px-3 py-1.5 text-left narrow:gap-2 narrow:px-2.5 short:py-[3px] phone:!px-3 phone:!py-1.5">
      <Icon size={17} className="flex-none text-[#f3dda0] narrow:hidden phone:!block" />
      <span className="min-w-0 flex-1"><span className="block text-[15.5px] font-semibold leading-tight narrow:text-[14.5px] phone:!text-[15.5px]">{label}</span><span className="block text-[13px] leading-[15px] opacity-80 narrow:text-[12.5px] narrow:leading-[14px] phone:!text-[13px] phone:!leading-[15px]">{note}</span></span>
      <span className="relative h-[20px] w-[38px] flex-none rounded-full transition-colors" style={{ background: on ? '#2c8c6e' : '#17130c', boxShadow: 'inset 0 0 0 1px #b89347' }}><span className="absolute top-[3px] h-[14px] w-[14px] rounded-full transition-[left]" style={{ left: on ? 21 : 3, background: 'radial-gradient(circle at 35% 30%,#fbeec5,#b8893a)' }} /></span>
    </button>
  );
}

/** What every table is dealt by, then what this player would like beside it. */
function TableSettings({ controller: c, isHost }: { controller: GameControllerViewModel; isHost: boolean }) {
  return (
    <div className="space-y-1.5" data-lobby-settings>
      <LobbySwitch data-safe-undo={c.allowUndo} on={c.allowUndo} label="Safe Undo" note="before RNG / card reveals" Icon={Undo2} canEdit={isHost} onToggle={() => c.updateLobbySettings({ allowUndo: !c.allowUndo })} />
      <LobbySwitch data-winnable-deals={c.winnableDealsOnly} on={c.winnableDealsOnly} label="Winnable Deals Only" note="Proven-winnable & fair-start deals; off = pure raw RNG" Icon={Scale} canEdit={isHost} onToggle={() => c.updateLobbySettings({ winnableDealsOnly: !c.winnableDealsOnly })} />
      <LobbySwitch data-ai-coach-toggle={c.coach.enabled} on={c.coach.enabled} label="AI Strategy Coach" note="Win odds & the best 3 moves" Icon={Compass} onToggle={c.coach.toggleEnabled} />
    </div>
  );
}

function SeatPortrait({ id, isBot = false }: { id: InvestigatorId | null; isBot?: boolean }) {
  return (
    <span className="relative block flex-none">
      {id ? <InvestigatorPawnSvg id={id} size={44} /> : <span className="flex h-[44px] w-[44px] items-center justify-center rounded-full border-2 border-dashed border-[#785c26]" title="Drawn at random"><Dices size={18} /></span>}
      {isBot && <span data-bot-crest className="absolute -bottom-1 -right-1.5 flex h-[23px] w-[23px] items-center justify-center rounded-full bg-[#2b1f0e]" style={{ boxShadow: '0 0 0 1.5px #d9b563' }}><BotCrestSvg size={20} /></span>}
    </span>
  );
}

const seatTag = 'rounded-[2px] px-2 py-0.5 text-[13px] font-semibold';

function PlayerRow({ player: p, isMe, controller: c }: { player: LobbyPlayer; isMe: boolean; controller: GameControllerViewModel }) {
  const connected = p.connectionStatus === 'connected';
  if (p.isBot) return (
    <div className="parchment flex items-center gap-2.5 rounded-[3px] p-2.5" data-bot-player={p.playerId}>
      <SeatPortrait id={p.selectedInvestigatorId} isBot />
      <div className="min-w-0 flex-1 leading-tight">
        <div className="truncate text-[15.5px] font-semibold" title={p.name}>{p.name.replace(/^Bot · /, '')}</div>
        <div className="mt-1 flex items-center gap-1.5"><BotBadge /><span className="truncate text-[13.5px] italic text-[#55432f]">Always ready</span></div>
      </div>
      {c.mode === 'online_host' && <button type="button" data-remove-bot={p.playerId} onClick={() => c.removeBotSeat(p.playerId)} aria-label={`Remove ${p.name}`} title="Remove this Bot" className="flex h-[30px] w-[30px] flex-none items-center justify-center rounded-[3px] border border-[#241b13]/50 text-[#7a2c24] hover:bg-white/50 phone:h-11 phone:w-11"><X size={17} /></button>}
    </div>
  );
  return (
    <div className="parchment flex items-center gap-2.5 rounded-[3px] p-2.5">
      <SeatPortrait id={p.selectedInvestigatorId} />
      <div className="min-w-0 flex-1 leading-tight">
        {isMe ? <NameField label="Your name" value={p.name} onCommit={(name) => c.updateLocalPlayer({ name })} /> : <span className="flex items-center gap-1.5"><span className="truncate text-[16px] font-semibold">{p.name}</span>{connected ? <Wifi size={13} className="flex-none text-[#1f6a55]" aria-label="Connected" /> : <WifiOff size={13} className="flex-none text-[#a12b3d]" aria-label="Disconnected" />}</span>}
        <div className="mt-0.5 flex items-center justify-between gap-1 text-[13.500px] italic text-[#55432f]"><span className="truncate">{p.selectedInvestigatorId ? INVESTIGATORS[p.selectedInvestigatorId].name : 'Random investigator'}{p.isHost ? ', host' : ''}</span></div>
        <div className="mt-1 flex gap-1.5">
          <button type="button" disabled={!isMe || p.isHost} onClick={() => c.updateLocalPlayer({ ready: !p.ready })} className={seatTag} style={p.ready ? { background: '#1f5a47', color: '#dcffef' } : { background: '#cbb68a', color: '#4a3517' }}>{p.ready ? 'Ready' : 'Not ready'}</button>
          {isMe && p.selectedInvestigatorId && <button type="button" onClick={() => c.updateLocalPlayer({ selectedInvestigatorId: null })} className={`${seatTag} flex items-center gap-1 border border-[#241b13]/50 hover:bg-white/50`}><Dices size={12} />Random</button>}
        </div>
      </div>
    </div>
  );
}

function SeatRow({ seat, index, selected, onSelect, onBot, onChange }: { seat: LocalSeatDraft; index: number; selected: boolean; onSelect: () => void; onBot: () => void; onChange: (patch: Partial<LocalSeatDraft>) => void }) {
  const isBot = Boolean(seat.isBot);
  const half = 'flex h-full items-center gap-1 px-2 transition-colors';
  const lit = { background: 'linear-gradient(180deg,#f6e0a0,#c39a45)', color: '#221706' };
  return (
    <div className="parchment flex items-center gap-2.5 rounded-[3px] p-2.5 short:py-1.5" style={selected ? { boxShadow: '0 0 0 3px #ffe08a, 0 0 16px rgb(255 214 110 / .5)' } : undefined} data-seat={index}>
      <button type="button" onClick={onSelect} aria-pressed={selected} aria-label={`Choose for seat ${index + 1}`} className="flex-none rounded-full"><SeatPortrait id={seat.investigatorId} isBot={isBot} /></button>
      <div className="min-w-0 flex-1 leading-tight" onFocus={onSelect}>
        <NameField label={`Name for seat ${index + 1}`} value={seat.name} onCommit={(name) => onChange({ name })} />
        <div className="mt-1 flex flex-wrap items-center gap-x-1.5 gap-y-1 phone:flex-nowrap">
          <button type="button" onClick={onSelect} className="min-w-0 basis-full truncate text-left text-[13.5px] italic leading-[16px] text-[#55432f] phone:flex-1 phone:basis-0">{seat.investigatorId ? INVESTIGATORS[seat.investigatorId].name : 'Random investigator'}</button>
          <button type="button" data-seat-bot={index} aria-pressed={isBot} aria-label={`Seat ${index + 1} is played by ${isBot ? 'a Bot' : 'a human'}. Switch`} onClick={onBot} className="flex h-[23px] flex-none items-stretch overflow-hidden rounded-full text-[12.5px] font-semibold leading-none text-[#dcc899] hover:brightness-110 phone:h-11" style={{ background: '#2b2214', boxShadow: '0 0 0 1px #45340f' }}><span className={half} style={isBot ? undefined : lit}>Human</span><span className={half} style={isBot ? lit : undefined}><BotCrestSvg size={15} />Bot</span></button>
          {seat.investigatorId && <button type="button" onClick={() => onChange({ investigatorId: null })} title="Draw at random instead" aria-label="Random investigator" className="flex h-[21px] w-[24px] flex-none items-center justify-center rounded-[2px] border border-[#241b13]/50 hover:bg-white/50"><Dices size={13} /></button>}
        </div>
      </div>
    </div>
  );
}

/** Lessons finished in this browser. Read straight from storage, so a lobby need not fetch the tutorial to count them. */
function lessonsDone(): number {
  try {
    const kept = (JSON.parse(window.localStorage.getItem('elder_seals.tutorial_progress.v1') ?? '{}') as { completedModules?: unknown }).completedModules;
    return Array.isArray(kept) ? Math.min(3, kept.length) : 0;
  } catch {
    return 0;
  }
}

/** Three small seals, one for each part of the tutorial. */
function LessonDots({ done }: { done: number }) {
  return <span role="img" aria-label={`${done} of 3 done`} data-tutorial-dots={done} className="flex gap-[4px]">{[0, 1, 2].map((i) => <span key={i} className="h-[7px] w-[7px] rounded-full" style={i < done ? { background: '#1f6a55', boxShadow: '0 0 0 1px #d5ffec' } : { background: 'rgb(34 23 6 / .14)', boxShadow: 'inset 0 0 0 1.3px #5a4214' }} />)}</span>;
}

export function RoomLobby({ controller: c, initialArchive = false, initialKeeper = false, onOpenTutorial, learning = false }: { controller: GameControllerViewModel; initialArchive?: boolean; initialKeeper?: boolean; onOpenTutorial?: (request: TutorialSessionRequest) => void; /** The tutorial lies open over the lobby. */ learning?: boolean }) {
  const lessons = useMemo(lessonsDone, [learning]);
  const online = c.mode === 'online_host' || c.mode === 'online_guest';
  // A room the player was called to, but has not joined, opens ready to join.
  const [wantsOnline, setWantsOnline] = useState(c.mode === null && c.pendingInviteRoomCode !== null);
  const mode: LobbyMode = online || wantsOnline ? 'online' : c.mode === 'local' ? 'local' : 'solo';
  const [archive, setArchive] = useState(initialArchive);
  const [keeper, setKeeper] = useState(initialKeeper);
  useEffect(() => whenIdle(() => { void loadArchive(); void loadKeeper(); }), []);
  const github = useGithubSubmit(c.telemetry);
  const [seat, setSeat] = useState(0);
  const [notice, setNotice] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);

  const lobby = c.lobby;
  const isHost = c.mode !== 'online_guest';
  const difficulty = lobby?.difficulty ?? 'standard';
  const count = lobby?.targetPlayerCount ?? 2;
  const seatIndex = Math.min(seat, c.localSeats.length - 1);
  const players = online ? lobby?.players ?? [] : [];

  const chooseMode = (next: LobbyMode) => {
    setNotice(null);
    setWantsOnline(next === 'online');
    const setup = { difficulty, targetPlayerCount: count, allowUndo: c.allowUndo, winnableDealsOnly: c.winnableDealsOnly };
    if (next === 'local') c.openLocalLobby(setup);
    if (next === 'solo') c.openSoloLobby(setup);
  };
  const watchBots = () => {
    const result = c.startBotSpectateLobby({ targetPlayerCount: count, difficulty, allowUndo: c.allowUndo, winnableDealsOnly: c.winnableDealsOnly, autoStart: true });
    setNotice(result.ok ? null : result.reason);
    c.clearError();
  };
  const patchSeat = (index: number, patch: Partial<LocalSeatDraft>) => c.setLocalSeats(c.localSeats.map((s, i) => (i === index ? { ...s, ...patch } : patch.investigatorId && s.investigatorId === patch.investigatorId ? { ...s, investigatorId: null } : s)));
  const assign = (id: InvestigatorId) => {
    patchSeat(seatIndex, { investigatorId: id });
    // Move on to the next seat still waiting for an investigator.
    const open = c.localSeats.findIndex((s, i) => i !== seatIndex && s.investigatorId === null);
    if (open >= 0) setSeat(open);
  };
  const claimOf = (id: InvestigatorId): CardClaim | null => {
    if (mode === 'online') {
      const p = players.find((x) => x.selectedInvestigatorId === id);
      if (!p) return null;
      const mine = p.playerId === c.localPlayerId;
      return { mine, locked: !mine, label: mine ? 'Your investigator' : `Taken by ${p.name}` };
    }
    const i = c.localSeats.findIndex((s) => s.investigatorId === id);
    return i < 0 ? null : { mine: true, locked: false, label: `Seat ${i + 1}, ${c.localSeats[i]!.name}` };
  };
  const launch = () => {
    const result = c.startGame();
    setNotice(result.ok ? null : result.reason);
    c.clearError();
  };
  const importFile = async (file: File) => {
    const result = c.importSave(await file.text());
    setImportError(result.ok ? null : result.error);
    if (!result.ok) c.clearError();
  };

  // Bots are ready from the moment they sit down.
  const waitingOn = players.filter((p) => !p.isHost && !p.isBot && !p.ready).map((p) => p.name);
  const others = players.filter((p) => p.playerId !== c.localPlayerId).length;
  const status = mode !== 'online' ? 'Seats without a choice draw one at random.'
    : !online ? 'Host a room, or join one by its code.'
      : !lobby ? 'Reaching for the host.'
        : c.isSpectator && !isHost ? 'Watching as a spectator — the host will launch.'
        : players.length < 2 ? (isHost ? 'Invite a friend, or add a Bot, to fill 2 seats.' : 'An online room needs at least 2 players.')
          : waitingOn.length ? `Waiting on ${waitingOn.join(' and ')}.` : isHost ? 'All hands are ready.' : 'Ready. The host will launch.';
  const canLaunch = mode !== 'online' || (online && isHost && players.length >= 2 && waitingOn.length === 0);

  const { isPhone } = usePhoneLayout();
  const leave = () => { setNotice(null); setWantsOnline(true); c.leaveRoom(); };
  const choose = (id: InvestigatorId) => (mode === 'online' ? c.updateLocalPlayer({ selectedInvestigatorId: id }) : assign(id));
  const idleLabel = mode === 'online' ? (lobby && online && !c.isSpectator ? 'Choose' : null) : `Give to Seat ${seatIndex + 1}`;
  const idleNote = c.isSpectator ? 'Take a seat to choose' : 'Join a room first';
  const importer = <label className="brass-btn flex cursor-pointer items-center justify-center gap-2 px-3 py-2 text-[14.500px] font-semibold phone:min-h-[44px]"><FileUp size={16} />Import JSON Save<input type="file" accept="application/json,.json" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) void importFile(f); }} /></label>;
  const partySize = <div className="flex gap-1.5" role="radiogroup" aria-label="Investigators in play">{([2, 3, 4] as const satisfies readonly PlayerCount[]).map((n) => <button key={n} type="button" role="radio" aria-checked={count === n} aria-label={`${n} Investigators`} data-party={n} onClick={() => (mode === 'solo' ? c.setSoloPartyCount(n) : c.updateLobbySettings({ targetPlayerCount: n }))} className={`brass-btn num h-9 flex-1 text-[17px] font-semibold ${count === n ? 'is-on' : ''}`}>{n}</button>)}</div>;
  const seats = mode === 'online'
    ? players.map((p) => <PlayerRow key={p.playerId} player={p} isMe={p.playerId === c.localPlayerId} controller={c} />)
    : c.localSeats.map((s, i) => <SeatRow key={i} seat={s} index={i} selected={i === seatIndex} onSelect={() => setSeat(i)} onBot={() => c.setSeatBot(i, !s.isBot)} onChange={(patch) => patchSeat(i, patch)} />);
  const mayAddBot = c.mode === 'online_host' && lobby !== null && players.length < 4;
  const addBot = mayAddBot && <button type="button" data-add-bot onClick={() => c.addBotSeat()} className="brass-btn flex h-[38px] w-full items-center justify-center gap-2 text-[14.5px] font-semibold phone:h-11"><Plus size={16} /><BotCrestSvg size={19} />Add Bot</button>;
  const emptySeats = mode === 'online' ? 4 - players.length : 0;
  const watchBotsButton = <button type="button" data-watch-bots onClick={watchBots} title={`Watch ${count} AI investigators play a whole game`} className="gilt-btn flex h-11 w-full flex-none items-center justify-center gap-2 whitespace-nowrap font-display text-[15.5px] font-bold short:h-[38px] phone:!h-11"><BotCrestSvg size={22} />Watch Bots<span className="font-body text-[13.5px] font-semibold opacity-80">{count} AIs, live</span></button>;
  const saved = c.mirroredSnapshot && c.mirroredSnapshot.state.outcome.status === 'ongoing' && <RecoveryBar controller={c} />;
  // A host may leave their own seat only once two others are left to play.
  const gallery = online && lobby && (
    <>
      {(c.isSpectator || !isHost || others >= 2) && <RoleToggle isSpectator={c.isSpectator} seatsFull={players.length >= 4} onChange={c.setLocalRole} />}
      <SpectatorRoster spectators={c.spectators} localPlayerId={c.localPlayerId} />
    </>
  );
  const launchLabel = mode === 'online' && !isHost ? 'Host Launches' : 'Launch Expedition';
  const extras = (
    <>
      {c.lastError && c.lastError !== c.roomStatus.errorMessage && <ErrorToast message={c.lastError} onDismiss={c.clearError} bottom={isPhone ? 96 : 28} />}
      <Suspense fallback={null}>{archive && <ArchiveModal telemetry={c.telemetry} github={github} onClose={() => setArchive(false)} />}</Suspense>
      <Suspense fallback={null}>{keeper && <KeeperModal controller={c} onClose={() => setKeeper(false)} />}</Suspense>
    </>
  );

  if (isPhone) {
    const panel = 'iron rounded-[6px] p-3';
    const edge = { boxShadow: 'inset 0 0 0 1.500px #8d6d30' };
    const chosen = DIFFICULTIES[difficulty];
    return (
      <main data-phone-lobby className="oak app-shell safe-left safe-right relative flex w-full flex-col overflow-hidden">
        <header className="iron safe-top flex-none">
          <div className="flex h-[54px] items-center gap-2 pl-3 pr-2">
            <ElderCrestSvg size={38} className="flex-none" />
            <h1 className="brass-text min-w-0 flex-1 font-display text-[clamp(14px,4vw,17px)] font-bold leading-[18px] lying:truncate lying:text-[19px] lying:leading-[24px]">Gather the Expedition</h1>
            {onOpenTutorial && <button type="button" data-open-tutorial onClick={() => onOpenTutorial({ module: 'hub' })} aria-label="Learn to Play" className="gilt-btn flex h-11 flex-none flex-col items-center justify-center gap-[3px] px-2.5 text-[13.5px] font-bold leading-[15px]"><span className="flex items-center gap-1"><GraduationCap size={17} />Learn</span><LessonDots done={lessons} /></button>}
            <button type="button" onClick={() => setArchive(true)} aria-label="Study Archive" className="brass-btn relative flex h-11 w-11 flex-none items-center justify-center"><LibraryBig size={19} />{c.telemetry.archive.length > 0 && <span data-archive-count className="num absolute -right-1 -top-1 flex h-[18px] min-w-[18px] items-center justify-center rounded-full bg-[#d9b563] px-1 text-[12px] font-semibold text-[#221706]">{c.telemetry.archive.length}</span>}</button>
            <button type="button" onClick={c.lockWard} aria-label="Lock Ward" className="brass-btn flex h-11 w-11 flex-none items-center justify-center"><LockKeyhole size={19} /></button>
          </div>
        </header>
        <div className="brass-rail flex-none" />
        <div className="scroll-brass min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain p-2.5" data-lobby-scroll>
          <div className="grid gap-2.5 lying:grid-cols-2 lying:items-start [&>*]:min-w-0">
            {saved && <div className="lying:col-span-2">{saved}</div>}
            <div className="space-y-2.5">
              <section className={panel} style={edge}>
                <div className="grid grid-cols-3 gap-1.5" role="radiogroup" aria-label="Mode">{MODES.map((m) => <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} aria-label={m.label} data-mode={m.id} onClick={() => { if (m.id !== mode) chooseMode(m.id); }} className={`brass-btn h-11 whitespace-nowrap px-1 text-[15px] font-semibold ${mode === m.id ? 'is-on' : ''}`}>{m.brief}</button>)}</div>
                <p className="mb-1.5 mt-1.5 text-center text-[14px] italic leading-[17px] text-[#dcc899] lying:hidden">{MODES.find((m) => m.id === mode)!.note}</p>
                <div className="lying:mt-1.5">{watchBotsButton}</div>
              </section>
              <OnlineTable controller={c} onNotice={setNotice} onLeave={leave} />
            </div>
            <section className={panel} style={edge}>
              <H>Difficulty{!isHost && <span className="ml-1.5 text-[13px] font-normal text-[#cdb98c]">set by the host</span>}</H>
              <div className="grid grid-cols-3 gap-1.5" role="radiogroup" aria-label="Difficulty">{Object.values(DIFFICULTIES).map((d) => <button key={d.id} type="button" role="radio" aria-checked={difficulty === d.id} disabled={!isHost} onClick={() => c.updateLobbySettings({ difficulty: d.id })} className={`brass-btn flex h-[50px] flex-col items-center justify-center px-1 text-[15px] font-semibold leading-[17px] ${difficulty === d.id ? 'is-on' : ''}`}>{d.label}<span className="num text-[12px] font-medium leading-[14px]">{d.totalClueCards} Clues</span></button>)}</div>
              <p className="mb-2.5 mt-1.5 text-[14px] leading-[17px] text-[#dcc899]">{chosen.description}</p>
              <TableSettings controller={c} isHost={isHost} />
            </section>
            <section className={panel} style={edge}>
              <div className="flex items-center justify-between gap-2"><H>Seated party</H>{mode !== 'online' && <button type="button" onClick={c.randomizeLocalSeats} className="brass-btn mb-1.5 flex h-11 items-center gap-1.5 whitespace-nowrap px-3 text-[14px] font-semibold"><Shuffle size={15} />Randomize Party</button>}</div>
              {mode !== 'online' && <div className="mb-2.5">{partySize}</div>}
              <div className="space-y-2">
                {seats}
                {addBot}
                {emptySeats > 0 && <div className="flex h-[46px] items-center justify-center gap-2 rounded-[3px] border border-dashed border-[#8d6d30] text-[14px] italic text-[#cdb98c]"><Users size={15} />{emptySeats} empty {emptySeats === 1 ? 'seat' : 'seats'}</div>}
              </div>
              {gallery}
            </section>
            <section className="min-w-0" aria-label="Investigators">
              <div className="px-1"><H>Investigators</H></div>
              <div className="thumb-row -mx-2.5 snap-x gap-2.5 px-2.5 pb-1.5 pt-1" data-investigator-strip>
                {INVESTIGATOR_IDS.map((id) => <div key={id} className="flex h-[322px] w-[242px] flex-none snap-center flex-col [&>article]:flex-1 lying:h-[268px]"><InvestigatorCard id={id} claim={claimOf(id)} idleLabel={idleLabel} idleNote={idleNote} onChoose={() => choose(id)} /></div>)}
              </div>
            </section>
            <section className={`${panel} lying:col-span-2`} style={edge}>
              <div className="grid grid-cols-2 gap-2"><button type="button" onClick={() => setArchive(true)} className="brass-btn flex h-11 items-center justify-center gap-2 text-[14.5px] font-semibold"><LibraryBig size={16} />Study Archive</button>{importer}<button type="button" data-open-keeper onClick={() => setKeeper(true)} className={`brass-btn ${c.gm.controlAllSeats ? 'is-on' : ''} col-span-2 flex h-11 items-center justify-center gap-2 text-[14.5px] font-semibold`}><KeyRound size={16} />Keeper Console<KeeperLamp gm={c.gm} /></button></div>
              <p role={importError ? 'alert' : undefined} className="mt-2 text-center text-[14px] italic leading-snug" style={{ color: importError ? '#ffb3a8' : '#dcc899' }}>{importError ?? 'Resume an expedition from a saved file.'}</p>
            </section>
          </div>
        </div>
        <footer className="iron safe-bottom flex-none" style={{ borderTop: '3px solid #8d6d30' }}>
          <div className="flex flex-col gap-1.5 px-3 pb-2.5 pt-1.5 lying:flex-row-reverse lying:items-center lying:gap-3 lying:py-1.5">
            <p className="min-w-0 flex-1 truncate text-center text-[14px] italic leading-[18px]" style={{ color: notice ? '#ffb3a8' : '#e6d3a4' }} role="status">{notice ?? status}</p>
            <button type="button" data-launch disabled={!canLaunch} onClick={launch} className="gilt-btn h-[50px] flex-none px-8 font-display text-[18px] font-bold">{launchLabel}</button>
          </div>
        </footer>
        {extras}
      </main>
    );
  }

  return (
    <main className="oak app-shell relative flex w-full flex-col overflow-hidden">
      <header className="iron flex h-[80px] flex-none items-center gap-4 px-6 narrow:gap-2.5 narrow:px-4 narrow:[&>button]:px-2.5">
        <ElderCrestSvg size={58} />
        <div className="flex-none whitespace-nowrap"><h1 className="brass-text font-display text-[27px] font-bold leading-none tracking-[.03em] narrow:text-[23px]">Gather the Expedition</h1><p className="mt-1 text-[15.500px] italic leading-none text-[#cdb98c]">Elder Seals, The Four Thresholds of Maine</p></div>
        <p className="mx-auto min-w-0 max-w-[400px] text-center text-[15.5px] leading-[19px] text-[#eadfc8] narrow:text-[13.5px] narrow:leading-[16px]" data-reassurance>{REASSURANCE}</p>
        {onOpenTutorial && <button type="button" data-open-tutorial onClick={() => onOpenTutorial({ module: 'hub' })} className="gilt-btn flex h-9 flex-none items-center gap-2 whitespace-nowrap px-3.5 text-[14.5px] font-bold"><GraduationCap size={18} />Learn to Play<LessonDots done={lessons} /></button>}
        <button type="button" onClick={() => setArchive(true)} className="brass-btn flex h-9 flex-none items-center gap-2 whitespace-nowrap px-3.5 text-[14.5px] font-semibold"><LibraryBig size={16} />Study Archive{c.telemetry.archive.length > 0 && <span className="num rounded-[2px] bg-[#d9b563] px-1.5 text-[12.5px] font-semibold text-[#221706]" data-archive-count title="Expeditions on file">{c.telemetry.archive.length}</span>}</button>
        <button type="button" data-open-keeper onClick={() => setKeeper(true)} className={`brass-btn ${c.gm.controlAllSeats ? 'is-on' : ''} flex h-9 flex-none items-center gap-2 whitespace-nowrap px-3.5 text-[14.5px] font-semibold`}><KeyRound size={16} />Keeper Console<KeeperLamp gm={c.gm} /></button>
        <button type="button" onClick={c.lockWard} className="brass-btn h-9 flex-none whitespace-nowrap px-3.5 text-[14.5px] font-semibold">Lock Ward</button>
      </header>
      <div className="brass-rail flex-none" />
      {saved}
      {mode === 'online' && <div className="flex-none px-4 pt-4 narrow:pt-3"><OnlineTable controller={c} onNotice={setNotice} onLeave={leave} /></div>}
      <div className="grid min-h-0 flex-1 grid-cols-[292px_1fr_292px] gap-4 p-4 narrow:grid-cols-[264px_1fr_264px] narrow:gap-3 short:p-3">
        <section className="iron scroll-brass flex min-h-0 flex-col gap-3.5 overflow-y-auto rounded-[4px] p-4 short:gap-2 short:p-2.5" style={{ boxShadow: 'inset 0 0 0 1.500px #8d6d30' }}>
          <div><H>How you will play</H>
            <div className="space-y-1.5" role="radiogroup" aria-label="Mode">{MODES.map((m) => <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} data-mode={m.id} title={m.note} onClick={() => { if (m.id !== mode) chooseMode(m.id); }} className={`brass-btn block w-full px-3 py-1.5 text-left ${mode === m.id ? 'is-on' : ''}`}><span className="block text-[15.500px] font-semibold leading-tight">{m.label}</span><span className={`block text-[13.500px] leading-tight opacity-80 short:hidden ${m.id === mode ? '' : 'hidden'}`}>{m.note}</span></button>)}</div>
            <div className="mt-1.5">{watchBotsButton}</div>
          </div>
          {mode !== 'online' && <div><H>Investigators in play</H>{partySize}</div>}
          <div><H>Difficulty{!isHost && <span className="ml-1.5 text-[13px] font-normal text-[#cdb98c]">set by the host</span>}</H>
            <div className="space-y-1.5" role="radiogroup" aria-label="Difficulty">{Object.values(DIFFICULTIES).map((d) => <button key={d.id} type="button" role="radio" aria-checked={difficulty === d.id} disabled={!isHost} title={d.description} onClick={() => c.updateLobbySettings({ difficulty: d.id })} className={`brass-btn block w-full px-3 py-1.5 text-left ${difficulty === d.id ? 'is-on' : ''}`}><span className="flex justify-between text-[15.500px] font-semibold leading-tight">{d.label}<span className="num text-[13px]">{d.totalClueCards} Clues</span></span><span className={`mt-0.5 block text-[13px] leading-[15px] opacity-85 ${d.id === difficulty ? '' : 'hidden'}`}>{d.description}</span></button>)}</div>
          </div>
          <TableSettings controller={c} isHost={isHost} />
        </section>
        <section className="grid min-h-0 grid-cols-4 grid-rows-2 gap-3" aria-label="Investigators">
          {INVESTIGATOR_IDS.map((id) => <InvestigatorCard key={id} id={id} claim={claimOf(id)} idleLabel={idleLabel} idleNote={idleNote} onChoose={() => choose(id)} />)}
          <div className="flex flex-col items-center justify-center gap-2 rounded-[4px] p-4 text-center" style={{ boxShadow: 'inset 0 0 0 1.500px rgb(217 181 99 / .45)', background: 'rgb(12 8 4 / .4)' }}>
            {importer}
            {importError ? <p role="alert" className="text-[14px] font-medium leading-snug text-[#ffb3a8]">{importError}</p> : <p className="text-[14px] italic leading-snug text-[#dcc899]">Resume an expedition from a saved file.</p>}
          </div>
        </section>
        <section className="iron flex min-h-0 flex-col rounded-[4px] p-4 short:p-3" style={{ boxShadow: 'inset 0 0 0 1.500px #8d6d30' }}>
          <div className="flex items-start justify-between gap-2"><H>Seated party</H>{mode !== 'online' && <button type="button" onClick={c.randomizeLocalSeats} title="Deal a fresh team to every seat" className="brass-btn mb-2 flex h-[27px] items-center gap-1.5 whitespace-nowrap px-2 text-[13px] font-semibold"><Shuffle size={13} className="narrow:hidden" />Randomize Party</button>}</div>
          <div className="scroll-brass -m-1 min-h-0 flex-1 space-y-2.5 overflow-y-auto p-1 short:space-y-2">
            {seats}
            {addBot}
            {Array.from({ length: Math.max(0, emptySeats) }, (_, i) => <div key={i} className="flex h-[54px] items-center justify-center gap-2 rounded-[3px] border border-dashed short:h-[38px] border-[#8d6d30] text-[14px] italic text-[#cdb98c]"><Users size={15} />Empty seat</div>)}
          </div>
          {gallery}
          <p className="my-2.5 text-center short:my-2 text-[14.500px] italic leading-snug" style={{ color: notice ? '#ffb3a8' : '#e6d3a4' }} role="status">{notice ?? status}</p>
          <button type="button" disabled={!canLaunch} onClick={launch} className="gilt-btn h-[56px] flex-none font-display short:h-[50px] text-[18px] font-bold">{launchLabel}</button>
        </section>
      </div>
      {extras}
    </main>
  );
}
