/**
 * The table in play. Every bar keeps one height in every phase, and whatever comes and goes is laid over the board's own
 * slot or over the whole table, so the board itself never moves.
 */
import { Crown, TriangleAlert } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { usePhoneLayout } from '../../ui/mobileViewport';
import type { CatanAction, CatanEvent, CatanGameState, PlayerIndex } from '../engine/types';
import { isCatanSeatOpenForClaim } from '../net';
import type { CatanControllerViewModel } from '../state/useCatanController';
import { CascoBoard, type CascoNewlyBuilt } from './CascoBoard';
import { CatanErrorToast, CatanGmConsoleModal, CatanSessionMenu, catanHostIsLost, catanIsOnline, catanLineIsPoor, copyCatanText, downloadCatanText } from './CatanGmAndSessionModals';
import {
  CascoBuildSheet, CascoChronicleDrawer, CascoCoachPill, CascoEndGameModal, CascoHandDock, CascoHandSheet, CascoMobileDock, CascoMobileTopBar, CascoPlayersRail, CascoPlayersSheet, CascoRulesModal, CascoTopBar,
  type CascoPhoneSheet, type CascoSeatTags,
} from './CascoPanels';
import { CascoMobileStageBar, CascoStageBar, type CascoStageBarProps } from './CascoStageBar';
import { CascoTradePanel } from './CascoTradePanel';
import { setCascoVfx, useCascoVfx, type CascoVfxCue } from './CascoVfx';
import { extractInteractiveTargets, getCoachHighlightTarget, mapEventToVfxCue, mapStateToBoardProps, seatColor, type CascoBuildMode } from './cascoViewHelpers';

/* ------------------------------------ Effects ------------------------------------ */

const ON_THE_BOARD: ReadonlySet<CascoVfxCue['kind']> = new Set(['harvest', 'build']);
const KEPT_CUES = 4;

/** Keeps the last few cues a while, so an effect can finish after its event has left the stage. Each times itself out. */
export function useCascoCues(event: CatanEvent | null, state: CatanGameState, on: boolean): { readonly vfxCues: readonly CascoVfxCue[]; readonly activeBanner: CascoVfxCue | null } {
  const [cues, setCues] = useState<readonly CascoVfxCue[]>([]);
  const latest = useRef(state);
  latest.current = state;
  useEffect(() => {
    const cue = event && on ? mapEventToVfxCue(event, latest.current) : null;
    if (cue) setCues((kept) => [...kept.filter((k) => k.id !== cue.id), cue].slice(-KEPT_CUES));
  }, [event, on]);
  return useMemo(() => (on ? { vfxCues: cues, activeBanner: [...cues].reverse().find((c) => !ON_THE_BOARD.has(c.kind)) ?? null } : { vfxCues: [], activeBanner: null }), [cues, on]);
}

/** The last piece to be placed, so that it alone lands with a thump. */
export function newestPiece(events: readonly CatanEvent[]): CascoNewlyBuilt | null {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const e = events[i]!;
    if (e.type === 'road_built' || e.type === 'setup_road_placed') return { kind: 'road', index: e.edgeIndex, seq: e.seq };
    if (e.type === 'outpost_built' || e.type === 'setup_outpost_placed') return { kind: 'outpost', index: e.vertexIndex, seq: e.seq };
    if (e.type === 'city_built') return { kind: 'port_city', index: e.vertexIndex, seq: e.seq };
  }
  return null;
}

/** The roll that is paying out this turn. A 7 pays nobody, so it lights nothing. */
export const payingRoll = (state: CatanGameState): number | null => (state.phase === 'main' && state.lastRoll && state.lastRoll.sum !== 7 ? state.lastRoll.sum : null);

/* ------------------------------------ The table ------------------------------------ */

type Panel = 'session' | 'gm' | 'rules' | 'counter' | CascoPhoneSheet;

export interface CatanTabletopProps {
  readonly controller: CatanControllerViewModel;
  readonly onReturnToHub: () => void;
  readonly onOpenTutorial: () => void;
  readonly initialPanel?: Panel | null;
  /** The lessons lie open over the table. It keeps its line and stops listening to the keyboard. */
  readonly asleep?: boolean;
}

export function CatanTabletop({ controller: c, onReturnToHub, onOpenTutorial, initialPanel = null, asleep = false }: CatanTabletopProps) {
  const state = c.liveState!;
  const { lobby, activeEvent, playback, legalActions } = c;
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  const vfxOn = useCascoVfx();
  const [panel, setPanel] = useState<Panel | null>(initialPanel);
  const [buildMode, setBuildMode] = useState<CascoBuildMode>(null);
  const [chronicle, setChronicle] = useState(false);
  const [studying, setStudying] = useState(false);
  const [logStatus, setLogStatus] = useState<string | null>(null);
  const [claiming, setClaiming] = useState(false);

  /* Whose hand lies face up: the seat that holds the move where it is ours to play, and our own seat otherwise. */
  const acting = c.actingSeatIndex;
  const held = useRef<PlayerIndex | null>(null);
  const seated = c.isMyTurn && acting !== null && c.localSeatIndices.includes(acting) ? acting : null;
  if (seated !== null) held.current = seated;
  const viewerSeat = seated ?? (c.mode === 'local' ? held.current ?? c.mySeatIndex : c.mySeatIndex);
  const watching = viewerSeat === null;
  const canAct = c.canActNow && activeEvent === null;

  // A half-made choice does not outlive the turn it was made in.
  useEffect(() => setBuildMode(null), [state.activePlayerIndex, state.phase, state.turnNumber]);

  const act = (action: CatanAction) => { setBuildMode(null); void c.dispatchAction(action); };
  const close = () => setPanel(null);
  const toggle = (next: Panel) => setPanel((now) => (now === next ? null : next));
  const openTrade = () => { setBuildMode(null); setPanel('trade'); };
  const toggleVfx = () => setCascoVfx(!vfxOn);

  const undoable = c.canUndo && activeEvent === null;
  const undo = () => { setBuildMode(null); void c.undoLastAction(); };
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    if (asleep) return;
    if (e.key === 'Escape') {
      // Each dialog, sheet and placement closes itself. The chronicle is the one thing left that waits for this.
      if (panel === null && buildMode === null) setChronicle(false);
      return;
    }
    const typing = e.target instanceof HTMLElement && e.target.closest('input, textarea, select') !== null;
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z' && !typing && undoable) { e.preventDefault(); undo(); }
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  /* The board. */
  const board = useMemo(() => mapStateToBoardProps(state, viewerSeat), [state, viewerSeat]);
  const targets = useMemo(() => extractInteractiveTargets(state, legalActions, buildMode, canAct), [state, legalActions, buildMode, canAct]);
  const effects = useCascoCues(activeEvent, state, vfxOn);
  const newlyBuilt = useMemo(() => newestPiece(playback.eventHistory), [playback.eventHistory]);
  const best = c.coach.enabled && canAct ? c.coach.suggestions[0]?.action ?? null : null;
  const coachHighlight = useMemo(() => getCoachHighlightTarget(best), [best]);
  const press = (action: CatanAction | null) => { if (action) act(action); };

  /* The events now playing, counted from the first of the run. */
  const run = useRef({ seq: -1, beat: 0 });
  if (!activeEvent) run.current = { seq: -1, beat: 0 };
  else if (run.current.seq !== activeEvent.seq) run.current = { seq: activeEvent.seq, beat: run.current.beat + 1 };

  const stage: CascoStageBarProps = {
    state, viewerSeat, canAct, watching, buildMode, legalActions, vfxOn,
    onCancelBuildMode: () => setBuildMode(null), onAct: act, onOpenCounterTrade: () => setPanel('counter'),
    theaterEvent: activeEvent,
    theaterProgress: activeEvent && { beat: run.current.beat, total: run.current.beat + playback.queueLength, isPaused: playback.isPaused, onSkip: playback.skipRemaining, onTogglePause: playback.togglePaused },
    canUndo: undoable, undoBlockedReason: c.undoBlockedReason, onUndo: undo,
    onToggleVfx: toggleVfx, speed: playback.speed, onSpeedChange: playback.setSpeed,
    chronicleOpen: chronicle, onToggleChronicle: () => setChronicle((open) => !open),
  };
  const online = catanIsOnline(c);
  const top = {
    state, spectatorCount: c.spectatorCount, isMuted: c.sound.muted, isSessionOpen: panel === 'session' || panel === 'tools', roomLabel: online ? c.roomStatus.roomCode ?? 'Table' : 'Table',
    onBackToHub: onReturnToHub, onToggleMute: c.sound.toggleMute, onOpenRules: () => toggle('rules'), onToggleSession: () => toggle('session'), onResync: catanLineIsPoor(c) ? c.requestResync : null,
  };
  const hand = { state, viewerSeat, legalActions, canAct, buildMode, onSetBuildMode: setBuildMode, onAct: act, onOpenTrade: openTrade };
  const seatTags = useMemo(() => Object.fromEntries((lobby?.players ?? []).flatMap((p): [number, CascoSeatTags][] => (p.seatIndex === null ? [] : [[p.seatIndex, { isBot: Boolean(p.isBot), isAway: online && !p.isBot && isCatanSeatOpenForClaim(p), isHost: online && p.isHost }]]))) as Partial<Record<PlayerIndex, CascoSeatTags>>, [lobby, online]);

  const claimHost = async () => { setClaiming(true); await c.takeOverHost(); setClaiming(false); };
  const slot = (
    <div className="relative flex min-h-0 min-w-0 flex-1 flex-col" data-catan-board-slot>
      <CascoBoard
        {...board} {...effects} isPhone={isPhone} newlyBuilt={newlyBuilt} highlightedRoll={payingRoll(state)} coachHighlight={coachHighlight}
        clickableVertices={targets.clickableVertices} clickableEdges={targets.clickableEdges} clickableHexes={targets.clickableHexes} buildPreviewKind={targets.buildPreviewKind}
        activePlayerColor={seatColor(state, viewerSeat ?? state.activePlayerIndex)}
        onClickVertex={(v) => press(targets.onPickVertexAction(v))} onClickEdge={(e) => press(targets.onPickEdgeAction(e))} onClickHex={(h) => press(targets.onPickHexAction(h))}
      />
      <CascoCoachPill enabled={c.coach.enabled && !watching} winProb={c.coach.winProb} suggestions={canAct ? c.coach.suggestions : []} modelLabel={c.coach.modelSource === 'neural' ? 'Neural coach' : c.coach.modelSource === 'heuristic' ? 'Harbor heuristic' : 'Coach is waking'} canApply={canAct} onApply={act} />
      <CascoChronicleDrawer open={chronicle} state={state} onClose={() => setChronicle(false)} />
      <div className="pointer-events-none absolute left-2.5 top-2.5 z-[43] flex max-w-[70%] flex-col items-start gap-1.5" aria-live="polite">
        {c.notifications.slice(-3).map((n) => <button key={n.id} type="button" onClick={() => c.dismissNotice(n.id)} className="a-stage pointer-events-auto max-w-full truncate rounded-full px-3 text-[14px] font-semibold leading-[28px]" style={{ background: 'rgb(16 32 42 / .94)', color: n.kind === 'warning' ? '#ffcf8a' : '#dff3fb', boxShadow: 'inset 0 0 0 1px rgb(159 214 236 / .6), 0 3px 10px rgb(0 0 0 / .5)' }}>{n.text}</button>)}
      </div>
      {catanHostIsLost(c) && (
        <div role="alert" data-catan-host-lost className="parchment a-rise absolute inset-x-0 bottom-3 z-[44] mx-auto flex w-max max-w-[calc(100%-16px)] flex-wrap items-center justify-center gap-2.5 rounded-[6px] px-3.5 py-2" style={{ border: '2px solid #8d6d30', boxShadow: '0 12px 30px rgb(0 0 0 / .7)' }}>
          <TriangleAlert size={19} className="flex-none text-[#8d1f31]" /><p className="text-[15px] font-semibold">The host has gone quiet. Your copy of the game is safe.</p>
          <button type="button" data-catan-claim-host disabled={claiming} onClick={() => void claimHost()} className="gilt-btn flex h-[40px] items-center gap-1.5 px-4 font-display text-[14.5px] font-bold phone:h-11"><Crown size={17} />{claiming ? 'Taking Over' : 'Claim Host & Resume'}</button>
        </div>
      )}
      {c.lastError && <CatanErrorToast message={c.lastError} onDismiss={c.clearError} className="bottom-3" />}
    </div>
  );

  /* The end of the game. */
  const won = state.outcome.status === 'won' && activeEvent === null;
  const seats = state.players.map((p) => ({ name: p.displayName, color: p.color, isBot: Boolean(lobby?.players.find((l) => l.seatIndex === p.seatIndex)?.isBot) }));
  const playAgain = () => {
    const setup = { targetPlayerCount: state.playerCount, boardLayout: state.boardLayout, allowUndo: c.allowUndo };
    setStudying(false);
    setLogStatus(null);
    if (c.mode === 'solo') { c.startQuickSoloGame({ ...setup, seats }); return; }
    c.openLocalLobby(setup);
    c.setLocalSeats(seats);
    c.startGame({ force: true });
  };
  const downloadReplay = () => { const text = c.telemetry.exportCurrentJson() ?? c.exportSave(); if (text) downloadCatanText(`isles-of-casco-replay-${state.seed}.json`, text); };
  const logGame = async () => {
    if (!c.telemetry.hasAutoUploadToken) {
      // The tab must open within the press itself, or the browser will block it.
      const issue = c.telemetry.openGithubIssueFallback();
      if (!issue) { setLogStatus('Nothing to log'); return; }
      window.open(issue.issueUrl, '_blank', 'noopener');
      setLogStatus(issue.needsClipboardCopy ? ((await copyCatanText(issue.bodyText)) ? 'Copied, paste to finish' : 'Copy was blocked') : 'Opened on GitHub');
      return;
    }
    setLogStatus('Logging');
    const result = await c.telemetry.submitToGithub();
    setLogStatus(result.ok ? 'Logged to GitHub' : 'Could not log it');
  };

  const overlays = (
    <>
      {(panel === 'trade' || panel === 'counter') && <CascoTradePanel key={panel} state={state} viewerSeat={viewerSeat} legalActions={legalActions} canAct={canAct} initialTab={panel === 'counter' ? 'counter' : 'maritime'} compact={isPhone} onAct={act} onClose={close} />}
      {isPhone && panel === 'hand' && <CascoHandSheet {...hand} onClose={close} />}
      {isPhone && panel === 'build' && <CascoBuildSheet {...hand} onClose={close} />}
      {isPhone && panel === 'players' && <CascoPlayersSheet state={state} viewerSeat={viewerSeat} seatTags={seatTags} onClose={close} />}
      {(panel === 'session' || panel === 'tools') && <CatanSessionMenu controller={c} compact={isPhone} vfxOn={vfxOn} onToggleVfx={toggleVfx} onOpenRules={() => setPanel('rules')} onOpenGm={() => setPanel('gm')} onOpenTutorial={() => { close(); onOpenTutorial(); }} onReturnToHub={onReturnToHub} onClose={close} onOpenChronicle={isPhone ? () => { close(); setChronicle(true); } : undefined} />}
      {panel === 'gm' && <CatanGmConsoleModal controller={c} onClose={close} />}
      {panel === 'rules' && <CascoRulesModal onClose={close} />}
      {won && !studying && panel === null && <CascoEndGameModal state={state} viewerSeat={viewerSeat} onDownloadReplay={downloadReplay} onLogToGitHub={c.telemetry.lastCompletedRecord ? () => void logGame() : undefined} logStatus={logStatus} onPlayAgain={c.mode === 'solo' || c.mode === 'local' ? playAgain : undefined} onReturnToLobby={c.leaveRoom} onBackToHub={onReturnToHub} onClose={() => setStudying(true)} />}
      {won && studying && <button type="button" data-catan-reopen-end onClick={() => setStudying(false)} className="gilt-btn absolute bottom-[172px] left-1/2 z-[45] flex h-11 -translate-x-1/2 items-center gap-2 px-4 font-display text-[15px] font-bold"><Crown size={17} />Final Standings</button>}
    </>
  );

  if (isPhone) {
    const dock = <CascoMobileDock {...hand} watching={watching} landscape={isLandscapePhone} openSheet={panel === 'hand' || panel === 'trade' || panel === 'build' || panel === 'players' || panel === 'tools' ? panel : null} onOpenSheet={(sheet) => { if (sheet === 'trade') openTrade(); else toggle(sheet); }} onOpenChronicle={() => setChronicle((open) => !open)} />;
    return (
      <main data-catan-tabletop={isLandscapePhone ? 'landscape' : 'portrait'} className={`oak app-shell relative flex w-full overflow-hidden ${isLandscapePhone ? 'safe-left flex-row' : 'flex-col'}`}>
        <div className="flex min-h-0 min-w-0 flex-1 flex-col"><CascoMobileTopBar {...top} /><CascoMobileStageBar {...stage} />{slot}</div>
        {dock}
        {overlays}
      </main>
    );
  }
  return (
    <main data-catan-tabletop="desktop" className="oak app-shell relative flex w-full flex-col overflow-hidden">
      <CascoTopBar {...top} />
      <div className="brass-rail flex-none" />
      <div className="flex min-h-0 flex-1">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col"><CascoStageBar {...stage} />{slot}</div>
        <CascoPlayersRail state={state} viewerSeat={viewerSeat} seatTags={seatTags} />
      </div>
      <div className="brass-rail flex-none" />
      <CascoHandDock {...hand} watching={watching} onOpenChronicle={() => setChronicle((open) => !open)} />
      {overlays}
    </main>
  );
}
