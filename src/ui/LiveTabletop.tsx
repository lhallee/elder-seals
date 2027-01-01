import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react';
import { ShoggothTokenSvg } from '../assets/svgArtwork';
import { INVESTIGATORS, INVESTIGATOR_IDS, LOCATIONS, LOCATION_IDS, RELICS, TOWNS, TOWN_IDS } from '../engine/catalog';
import type { ActionCategory, BoardVisualSnapshot, GameAction, GameState, HandCard, InvestigatorId, InvestigatorState, LegalAction, LocationId, OldOneTrackSlot, PlayerCount, RelicCard, ResolutionEvent, TownId } from '../engine/types';
import { getPendingPromptOwner, isInvestigatorBotControlled } from '../net';
import type { GameControllerViewModel } from '../state/useGameController';
import type { TutorialSessionRequest, TutorialTable } from '../tutorial/types';
import { ActionDock, type PhaseCommand } from './ActionDock';
import { RecoverClueModal, SealModal, ShareModal, tradesOf } from './ActionModals';
import { BoardMap, type BoardPawn, type BoardSpotlight } from './BoardMap';
import { CoachPill } from './CoachPill';
import type { LedgerTab } from './DeckLedgerModal';
import { CHRONICLE_WIDTH, ChronicleDrawer, type EventTheaterProps } from './EventTheater';
import { CalloutStamp, sampleBurst, useFunCallouts, type CalloutFeed, type FunCalloutId } from './FunCallouts';
import { GameStageBar, type StageGuard } from './GameStageBar';
import { InvestigatorSheet, PartyRosterRail } from './InvestigatorSheet';
import { HandSheet, MenuSheet, OldOnesSheet, TeamSheet, ToolsSheet } from './MobileSheets';
import { MobileDock, MobileStage, MobileTopBar, type PhoneSheet } from './MobileTabletop';
import { PROMPT_TITLE, PendingPromptModal, isBannerPrompt, promptBrief, type PromptChoice } from './PendingPromptModal';
import type { RuleTab } from './RulesModal';
import { CONNECTION, ErrorToast, HostLostRibbon, MovedRoomRibbon, NoticeStack, SeatsPanel, SessionMenu, authorityLabel, hostIsLost, isOnline, lineIsPoor } from './SessionMenu';
import { ClaimRibbon, SpectatorLens, shortName, type SeatClaims, type WatchLens } from './Spectators';
import { TargetingTray, type TargetingTrayProps } from './TargetingTray';
import { TopAltarBar } from './TopAltarBar';
import { useFinale, type CinemaPreview } from './finale';
import { usePhoneLayout } from './mobileViewport';
import { placedCause } from './spawnCause';
import { SEAL_STRIP_ORDER, sealReadiness } from './teamInventory';
import { dreadOutlook, entryRisk, folioDrawCount, readSummoningLedger, threatLens } from './tacticalCues';
import { useGithubSubmit } from './telemetryUi';
import { FREE_HOP, actionForClick, actionsOf, nextLooseMoves, targetingView, type Targeting } from './targeting';
import { whenIdle } from './whenIdle';

/** Windows that most turns never open. Each is fetched on its own, and all of them in the first quiet moment at the table. */
const WINDOWS = {
  archive: () => import('./ArchiveModal'), ledger: () => import('./DeckLedgerModal'), ending: () => import('./EndGameModal'), keeper: () => import('./KeeperModal'),
  relic: () => import('./RelicModal'), rules: () => import('./RulesModal'), hands: () => import('./TeamInventoryModal'), cinema: () => import('./EndGameCinema'),
};
const EndGameCinema = lazy(() => WINDOWS.cinema().then((m) => ({ default: m.EndGameCinema })));
const ArchiveModal = lazy(() => WINDOWS.archive().then((m) => ({ default: m.ArchiveModal })));
const DeckLedgerModal = lazy(() => WINDOWS.ledger().then((m) => ({ default: m.DeckLedgerModal })));
const EndGameModal = lazy(() => WINDOWS.ending().then((m) => ({ default: m.EndGameModal })));
const KeeperModal = lazy(() => WINDOWS.keeper().then((m) => ({ default: m.KeeperModal })));
const RelicModal = lazy(() => WINDOWS.relic().then((m) => ({ default: m.RelicModal })));
const RulesModal = lazy(() => WINDOWS.rules().then((m) => ({ default: m.RulesModal })));
const TeamInventoryModal = lazy(() => WINDOWS.hands().then((m) => ({ default: m.TeamInventoryModal })));

type OpenModal =
  | { readonly kind: 'seal' | 'recover' }
  | { readonly kind: 'share'; readonly mateId: InvestigatorId | null }
  | { readonly kind: 'relic'; readonly actorId: InvestigatorId; readonly uid: string; readonly to: LocationId | null };

export interface LiveTabletopProps {
  readonly controller: GameControllerViewModel;
  /** Opens with the manual down, at its first page or at the one named. */
  readonly initialRules?: boolean | RuleTab;
  readonly initialLedger?: LedgerTab | null;
  readonly initialArchive?: boolean;
  readonly initialInventory?: boolean;
  /** Opens with the session menu, or the phone's own, already down. */
  readonly initialMenu?: boolean;
  readonly initialKeeper?: boolean;
  readonly pinnedTooltip?: ActionCategory | null;
  /** Plays one callout on arrival, for looking over, and holds it there if `freezeCallout` is set. */
  readonly initialCallout?: FunCalloutId | null;
  readonly freezeCallout?: boolean;
  /** Plays one closing cinema on arrival, for looking over. */
  readonly initialCinema?: CinemaPreview | null;
  /** Opens a finished table on its epilogue, without the cinema. */
  readonly quietEnding?: boolean;
  /** Opens with the coach's suggestions already spread out. */
  readonly initialCoachOpen?: boolean;
  /** Opens the tutorial over this table, at its hub or at one drill. */
  readonly onOpenTutorial?: (request: TutorialSessionRequest) => void;
  /** Set when this table is a lesson's own sandbox. */
  readonly lesson?: TutorialTable | null;
  /** Something lies over the whole table, so it answers to no key. */
  readonly asleep?: boolean;
}

/** Real totals for the epilogue, read from the board change each event recorded. */
function campaignStats(history: readonly ResolutionEvent[], track: readonly OldOneTrackSlot[]) {
  const of = (kind: ResolutionEvent['kind']) => history.filter((e) => e.kind === kind);
  return {
    cultists: of('cultist_defeated').reduce((sum, e) => sum + Math.max(1, (e.after?.cultistSupply ?? 0) - (e.before?.cultistSupply ?? 0)), 0),
    shoggoths: of('shoggoth_defeated').length,
    relics: of('relic_played').length,
    oldOnes: track.filter((s) => s.revealed).length,
  };
}

const TITLE = 'Elder Seals — The Four Thresholds of Maine';

/** What the stage says while an action waits for its target. */
const AIM: Readonly<Record<Targeting['kind'], readonly [string, string]>> = {
  walk: ['Walk', 'Click any highlighted location (Esc cancels)'],
  bus: ['Take Bus', 'Choose a Clue and click any highlighted destination (Esc cancels)'],
  gate: ['Traverse Gate', 'Follow a ley line to another open Gate (Esc cancels)'],
  shift: ['Turn the Lantern', 'Click what to drive, then where it goes (Esc cancels)'],
  loose: ['Loose the Lantern', 'Move up to 2 Cultists 1 step each (Esc cancels)'],
  key: [RELICS.silver_harbor_key.name, 'Click any highlighted location (Esc cancels)'],
};

/** The same, for a thumb. */
const PHONE_AIM: Readonly<Record<Targeting['kind'], readonly [string, string]>> = {
  walk: ['Walk', 'Tap a lit place on the map, or its name below.'],
  bus: ['Take Bus', 'Choose the fare, then a lit place or its name below.'],
  gate: ['Traverse Gate', 'Choose another open Gate. You roll Sanity on arrival.'],
  shift: ['Turn the Lantern', 'Choose what to drive, then where it goes.'],
  loose: ['Loose the Lantern', 'Move up to 2 Cultists 1 step each.'],
  key: [RELICS.silver_harbor_key.name, 'Tap any lit place, or its name below.'],
};

const NOWHERE: readonly LocationId[] = [];
const EMPTY_UIDS: readonly string[] = [];
const NO_LEGAL: readonly LegalAction[] = [];
const NO_CHOICES: readonly PromptChoice[] = [];

/** Hands back the last value while the new one says the same, so what is memoized on it can rest. */
function useSame<T>(value: T, same: (a: T, b: T) => boolean): T {
  const kept = useRef(value);
  if (kept.current !== value && !same(kept.current, value)) kept.current = value;
  return kept.current;
}

// Every event carries a fresh copy of the board, though most change little on it.
const sameGates = (a: BoardVisualSnapshot['gates'], b: BoardVisualSnapshot['gates']) => TOWN_IDS.every((t) => a[t].sealed === b[t].sealed && a[t].warded === b[t].warded);
const sameLocations = (a: BoardVisualSnapshot['locations'], b: BoardVisualSnapshot['locations']) => LOCATION_IDS.every((id) => a[id].cultists === b[id].cultists && a[id].shoggoths === b[id].shoggoths);
const samePeople = (a: BoardVisualSnapshot['investigators'], b: BoardVisualSnapshot['investigators']) => INVESTIGATOR_IDS.every((id) => {
  const [p, q] = [a[id], b[id]];
  return p === q || (p !== undefined && q !== undefined && p.locationId === q.locationId && p.sanity === q.sanity && p.isInsane === q.isInsane && p.handCount === q.handCount);
});

/** One callback for the life of the table that always runs its latest body, so the memoized panels it is handed to can rest. */
function useSteady<A extends unknown[]>(run: (...args: A) => void): (...args: A) => void {
  const latest = useRef(run);
  latest.current = run;
  return useRef((...args: A) => latest.current(...args)).current;
}

const typing = (target: EventTarget | null) => target instanceof HTMLElement && (target.isContentEditable || target.closest('input, textarea, select') !== null);

/** Where an action would set its investigator down, if it moves one at all. */
function landing(action: GameAction): LocationId | null {
  if (action.type === 'walk' || action.type === 'take_bus' || action.type === 'correspondent_bus_hop' || action.type === 'use_gate') return action.to;
  return action.type === 'play_relic' && action.payload.relicId === 'silver_harbor_key' ? action.payload.to : null;
}

export function LiveTabletop({ controller: c, initialRules = false, initialLedger = null, initialArchive = false, initialInventory = false, initialMenu = false, initialKeeper = false, pinnedTooltip = null, initialCallout = null, freezeCallout = false, initialCinema = null, quietEnding = false, initialCoachOpen = false, onOpenTutorial, lesson = null, asleep = false }: LiveTabletopProps) {
  const state = c.liveState!;
  const snapshot = c.displaySnapshot!;
  const gates = useSame(snapshot.gates, sameGates);
  const locations = useSame(snapshot.locations, sameLocations);
  const people = useSame(snapshot.investigators, samePeople);
  const board = useMemo(() => ({ ...snapshot, gates, locations, investigators: people }), [snapshot, gates, locations, people]);
  const { playback, activeEvent } = c;
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  /** The phone drawer now open. A desktop has none. */
  const [sheet, setSheet] = useState<PhoneSheet | null>(initialMenu && isPhone ? 'menu' : null);
  const [mode, setMode] = useState<Targeting | null>(null);
  const [modal, setModal] = useState<OpenModal | null>(null);
  /** All Hands, when open, and whose hand it was opened for. */
  const [inventory, setInventory] = useState<{ readonly focusId: InvestigatorId | null } | null>(initialInventory ? { focusId: null } : null);
  const [hoverTown, setHoverTown] = useState<TownId | null>(null);
  const [focus, setFocus] = useState<LocationId | null>(null);
  const [chronicle, setChronicle] = useState(false);
  const [rules, setRules] = useState<RuleTab | null>(initialRules === true ? 'Turn Flow' : initialRules || null);
  const [ledgerTab, setLedgerTab] = useState<LedgerTab | null>(initialLedger);
  const [session, setSession] = useState(initialMenu && !isPhone);
  const [keeper, setKeeper] = useState(initialKeeper);
  const [archive, setArchive] = useState(initialArchive);
  const github = useGithubSubmit(c.telemetry);
  const [peeking, setPeeking] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [guard, setGuard] = useState<StageGuard | null>(null);
  const [lensPinned, setLensPinned] = useState(false);
  const [altHeld, setAltHeld] = useState(false);
  const [undoNudged, setUndoNudged] = useState(false);
  /** A Keeper playing every seat, or anyone playing for a teammate who is away, acts even from the gallery. */
  const actingAsObserver = c.gm.controlAllSeats || c.seatControls.proxiedByMeInvestigators.length > 0;
  /** Looking on from the gallery: everything can be read, and nothing can be done. */
  const watching = c.isSpectator && !actingAsObserver;
  const [sample] = useState<CalloutFeed['preview']>(() => initialCallout && { burst: sampleBurst(initialCallout), frozen: freezeCallout });
  /** Whom a watcher is looking in on. Null follows the turn round the table. */
  const [watched, setWatched] = useState<InvestigatorId | null>(null);

  // Any accepted action retires whatever was being aimed or chosen against the old board.
  useEffect(() => { setMode(null); setModal(null); setPeeking(false); setGuard(null); }, [state]);
  // On a phone the card for a tapped place covers chart, so it gives way to whatever happens next.
  useEffect(() => { if (isPhone) setFocus(null); }, [state, mode, isPhone]);
  const stepId = lesson?.stepId;
  useEffect(() => { if (stepId) setFocus(null); }, [stepId]);

  const locked = playback.inputsLocked;
  /** An action is on its way to the host. What was on offer stays in sight, dimmed, and answers to nothing until word comes back. */
  const busy = c.isActionInFlight;
  const legal = useMemo(() => (c.canActNow || (busy && !locked) ? c.legalActions : NO_LEGAL), [c.canActNow, busy, locked, c.legalActions]);
  const tradeCount = useMemo(() => tradesOf(state, legal).length, [state, legal]);
  const prompt = locked ? undefined : state.pendingPromptQueue[0];
  const over = state.outcome.status !== 'ongoing';
  const ended = over && !playback.isPlayingSequence;
  const fun = useFunCallouts();
  const finale = useFinale({ runKey: c.lobby?.gameId ?? `seed-${state.seed}`, outcome: state.outcome, ended, enabled: fun && !quietEnding && !lesson, preview: initialCinema });
  const botIds = state.investigators.filter((i) => isInvestigatorBotControlled(c.lobby, i.id)).map((i) => i.id);
  const bots = useMemo<ReadonlySet<InvestigatorId>>(() => new Set(botIds), [botIds.join()]);
  /** An AI holds the next move, and nothing is being told over it. */
  const botThinking = c.activeBotInvestigatorId !== null && !locked && !over;
  // Bots rest while events are paused. Once the last one has been stepped through there is no Resume left to press, so play goes on.
  const { setPaused } = playback;
  const stalled = botThinking && playback.isPaused;
  useEffect(() => { if (stalled) setPaused(false); }, [stalled, setPaused]);
  const act =(action: GameAction) => { if (busy) return; setMode(null); setModal(null); setGuard(null); void c.dispatchAction(action); };

  // While events play, the table still belongs to whoever began the turn on screen.
  const turnEvent = useMemo(() => {
    if (activeEvent === null) return null;
    const { eventHistory } = playback;
    for (let i = eventHistory.length - 1; i >= 0; i -= 1) {
      const e = eventHistory[i]!;
      if (e.kind === 'turn_started' && e.seq <= activeEvent.seq) return e;
    }
    return undefined;
  }, [activeEvent, playback.eventHistory]);
  const nextTurnQueued = activeEvent !== null && turnEvent?.actorId !== undefined && turnEvent.actorId !== c.activeInvestigatorId;
  const shownActiveId = nextTurnQueued ? turnEvent!.actorId! : c.activeInvestigatorId!;
  const investigators = useMemo(() => state.investigators.map((inv) => {
    const s = board.investigators[inv.id];
    return s ? { ...inv, locationId: s.locationId, sanity: s.sanity, isInsane: s.isInsane, hand: inv.hand.slice(0, locked ? s.handCount : undefined) } : inv;
  }), [state.investigators, board.investigators, locked]);
  const active = investigators.find((i) => i.id === shownActiveId)!;
  // Online, each player keeps their own hand on the ledger through a teammate's turn.
  const online = isOnline(c);
  // A prompt can fall to someone other than whoever holds the turn, and the table then turns to them.
  const promptOwner = locked ? null : getPendingPromptOwner(state);
  const acting = investigators.find((i) => i.id === promptOwner) ?? active;
  const seated = watching ? investigators.find((i) => i.id === watched) ?? active : online && !c.localInvestigatorIds.includes(acting.id) ? investigators.find((i) => i.id === c.localInvestigatorIds[0]) ?? active : acting;
  const track = useMemo(() => state.oldOneTrack.map((s) => (s.slotIndex < board.revealedOldOnesCount ? s : { ...s, revealed: false })), [state.oldOneTrack, board.revealedOldOnesCount]);
  const table = useMemo<GameState>(() => ({ ...state, investigators, gates: board.gates, oldOneTrack: track }), [state, investigators, board.gates, track]);
  const pawns = useMemo<readonly BoardPawn[]>(() => investigators.map(({ id, locationId, isInsane }) => ({ id, locationId, isInsane })), [investigators]);

  const inActions = state.turnPhase === 'actions' && !prompt;
  const view = useMemo(() => targetingView(mode, legal, state, active.locationId), [mode, legal, state, active.locationId]);
  const tie = prompt?.kind === 'shoggoth_tie_break' ? prompt : null;
  const focusedEvent = playback.focusedEventSeq === null ? undefined : playback.eventHistory.find((e) => e.seq === playback.focusedEventSeq);
  const lit = activeEvent ?? focusedEvent;
  const spotlight = useMemo<BoardSpotlight | null>(() => (lit ? { locations: lit.affectedLocations, route: lit.affectedRoute, towns: lit.affectedTowns, seq: lit.seq } : tie ? { locations: [tie.shoggothFrom] }
    : hoverTown ? { locations: [TOWNS[hoverTown].gateLocationId], towns: [hoverTown], tone: 'plan' } : null), [lit, tie, hoverTown]);
  const cause = useMemo(() => placedCause(lit), [lit]);

  const playable = useMemo(() => new Set(actionsOf(legal, 'play_relic').map((a) => a.cardUid)), [legal]);
  const openRelic = (actorId: InvestigatorId, uid: string) => setModal({ kind: 'relic', actorId, uid, to: null });

  // Position of the current beat within the run of events that began when the theater opened.
  const runStart = useRef<number | null>(null);
  if (activeEvent === null) runStart.current = null;
  else if (runStart.current === null) runStart.current = activeEvent.seq;
  let beat = 0;
  if (activeEvent) for (let i = playback.eventHistory.length - 1; i >= 0 && playback.eventHistory[i]!.seq >= runStart.current!; i -= 1) beat += 1;

  const immune = state.activeRelicEffects.strongboxImmunity !== null;
  /** Dispatches at once, unless the move would stake an investigator's last Sanity on a die. Then it asks first. */
  const propose = (action: GameAction) => {
    const to = landing(action);
    const mover = action.type === 'play_relic' ? investigators.find((i) => i.id === action.actorId)! : active;
    if (to === null || to === mover.locationId || entryRisk(to, board.locations, mover, immune) !== 'insanity') { act(action); return; }
    setModal(null);
    setGuard({
      art: <ShoggothTokenSvg size={72} />, title: '1 Sanity left — entering a Shoggoth forces a Sanity roll.', text: `A bad roll at ${LOCATIONS[to].name} drives ${mover.displayName} Insane, and a roll cannot be undone.`,
      confirmLabel: 'Proceed Anyway', cancelLabel: 'Cancel', onConfirm: () => act(action),
    });
  };

  const clickLocation = (id: LocationId) => {
    setGuard(null);
    if (tie) {
      const answer = actionsOf(legal, 'resolve_shoggoth_tie_break').find((a) => a.chosenNextLocation === id);
      if (answer) { act(answer); return; }
    }
    if (view.reachable.includes(id)) {
      if (mode?.kind === 'key') { setModal({ kind: 'relic', actorId: mode.actorId, uid: mode.uid, to: id }); setMode(null); return; }
      if (mode?.kind === 'shift' && mode.from === null) { setMode({ ...mode, from: id }); return; }
      if (mode?.kind === 'loose') {
        setMode(mode.from === null ? { ...mode, from: id } : { kind: 'loose', moves: [...mode.moves, { from: mode.from, to: id }], from: null });
        return;
      }
    }
    // With nothing armed, a phone answers a tap with the place's card, which offers the walk. A thumb slips too easily to spend an action on.
    const action = prompt || (isPhone && mode === null) ? null : actionForClick(mode, legal, id);
    if (action) propose(action);
    else if (mode === null || isPhone) setFocus((f) => (f === id ? null : id));
  };
  const closePeek = () => { setFocus(null); playback.clearFocus(); };

  const armBus = (uid?: string) => {
    const cards = actionsOf(legal, 'take_bus').map((a) => a.discardCardUid);
    const hops = actionsOf(legal, 'correspondent_bus_hop').length > 0;
    setMode({ kind: 'bus', uid: uid ?? (hops ? FREE_HOP : cards[0]!) });
  };
  const selectAction = (category: ActionCategory) => {
    const direct = legal.find((l) => l.category === category)?.action;
    setGuard(null);
    switch (category) {
      case 'walk': setMode((m) => (m?.kind === 'walk' ? null : { kind: 'walk' })); return;
      case 'take_bus': if (mode?.kind === 'bus') setMode(null); else armBus(); return;
      case 'use_gate': setMode((m) => (m?.kind === 'gate' ? null : { kind: 'gate' })); return;
      case 'trade_clue': setModal({ kind: 'share', mateId: null }); return;
      case 'seal_gate': setModal({ kind: 'seal' }); return;
      case 'role_ability':
        if (mode?.kind === 'shift' || mode?.kind === 'loose') setMode(null);
        else if (direct?.type === 'correspondent_insane_recover_clue') setModal({ kind: 'recover' });
        else if (nextLooseMoves(state, []).length > 0) setMode({ kind: 'loose', moves: [], from: null });
        else setMode({ kind: 'shift', what: actionsOf(legal, 'esotericist_move_cultist').length ? 'cultist' : 'shoggoth', from: null });
        return;
      case 'end_actions':
        if (!direct) return;
        if (board.actionsRemaining === 0) { act(direct); return; }
        setMode(null);
        setGuard({
          art: <span className="num text-[44px] font-semibold text-[#ffe08a]">{board.actionsRemaining}</span>, title: `You still have ${board.actionsRemaining} action${board.actionsRemaining === 1 ? '' : 's'} left`, text: 'Ending now gives them up and moves on to drawing cards.',
          confirmLabel: 'End Actions', cancelLabel: 'Keep Acting', onConfirm: () => act(direct),
        });
        return;
      default: if (direct) act(direct);
    }
  };

  const clickCard = (card: HandCard) => {
    if (card.kind === 'relic') { openRelic(seated.id, card.uid); return; }
    // Clues of one town are interchangeable, so any copy arms the ride the engine listed for that town.
    const listed = new Set(actionsOf(legal, 'take_bus').map((a) => a.discardCardUid));
    const twin = seated.hand.find((x) => x.kind === 'clue' && x.town === card.town && listed.has(x.uid));
    if (twin) armBus(twin.uid);
  };

  const banner = prompt !== undefined && isBannerPrompt(prompt, c.isMyTurn);
  // A lesson ends on its own strip. It has no run to record, and none to send anywhere.
  const epilogue = ended && !reviewing && finale.settled && !lesson;
  // Anything that already covers the table keeps All Hands closed, and closes it on arrival.
  const covered = asleep || finale.playing !== null || modal !== null || rules !== null || ledgerTab !== null || session || keeper || archive || epilogue || (prompt !== undefined && !over && !banner && !peeking);
  useEffect(() => { if (covered) { setInventory(null); setSheet(null); } }, [covered]);
  useEffect(() => {
    if (covered) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || typing(e.target)) return;
      if (e.key.toUpperCase() === 'I') setInventory((open) => (open ? null : { focusId: null }));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [covered]);

  // Escape backs out one step at a time: first the question on the stage, then the aim beneath it.
  useEffect(() => {
    if ((!mode && !guard) || inventory || covered) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { if (guard) setGuard(null); else setMode(null); } };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mode, guard, inventory, covered]);

  // Table shortcuts. Every open window silences them.
  const quiet = covered || inventory !== null;
  const undo = () => { if (watching || busy) return; if (c.canUndo) { setMode(null); setGuard(null); void c.undoLastAction(); } else setUndoNudged(true); };
  const keys = useRef({ undo, togglePaused: playback.togglePaused, playing: false });
  const tabbing = useRef(false);
  keys.current = { undo, togglePaused: playback.togglePaused, playing: activeEvent !== null };
  useEffect(() => {
    if (quiet) { setAltHeld(false); return; }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Tab') tabbing.current = true;
      if (typing(e.target)) return;
      // Held Alt must not hand focus to the browser's own menu.
      if (e.key === 'Alt') { e.preventDefault(); setAltHeld(true); return; }
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'z') { e.preventDefault(); if (!e.repeat) keys.current.undo(); return; }
      if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
      if (e.key === '?') setRules('Hotkeys');
      else if (e.key.toUpperCase() === 'V') setLensPinned((on) => !on);
      else if (e.key === ' ' && keys.current.playing) {
        // A control reached with Tab keeps its own Space. One merely left focused by a click gives it up.
        if (tabbing.current && e.target !== document.body) return;
        e.preventDefault();
        e.stopPropagation();
        keys.current.togglePaused();
      }
    };
    const onUp = (e: KeyboardEvent) => { if (e.key === 'Alt') { e.preventDefault(); setAltHeld(false); } };
    const drop = () => setAltHeld(false);
    const onPointer = () => { tabbing.current = false; };
    window.addEventListener('pointerdown', onPointer, true);
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('keyup', onUp);
    window.addEventListener('blur', drop);
    return () => { window.removeEventListener('pointerdown', onPointer, true); window.removeEventListener('keydown', onKey, true); window.removeEventListener('keyup', onUp); window.removeEventListener('blur', drop); };
  }, [quiet]);
  useEffect(() => {
    if (!undoNudged) return;
    const timer = setTimeout(() => setUndoNudged(false), 1800);
    return () => clearTimeout(timer);
  }, [undoNudged]);

  // A background tab calls its player back.
  const call = !online || over || !c.isMyTurn ? null : state.pendingPromptQueue.length > 0 ? 'Choice Needed' : 'Your Turn';
  // A lesson laid over this table sets the title too, so it is set again once the lesson is put away.
  useEffect(() => { document.title = call ? `[${call}] Elder Seals` : TITLE; }, [call, asleep]);
  useEffect(() => () => { document.title = TITLE; }, []);

  // Deck facts wait for the events to finish, so no count gives away a card still to be shown, and the deck is read
  // once when they do rather than over again at each one. A table that opens mid-run has yet to see the pile as it lies.
  const settled = useRef({ state, history: playback.eventHistory, discard: locked ? null : state.summoningDiscard });
  if (!locked && (settled.current.state !== state || settled.current.history !== playback.eventHistory || settled.current.discard === null)) settled.current = { state, history: playback.eventHistory, discard: state.summoningDiscard };
  const { state: decks, history: told, discard: pile } = settled.current;
  const ledger = useMemo(() => readSummoningLedger(told, pile), [told, pile]);
  const folioAt = useMemo(() => folioDrawCount(told), [told]);
  const dread = useMemo(() => dreadOutlook({ difficulty: state.difficulty, playerCount: state.investigators.length as PlayerCount, deckCount: decks.playerDeck.length, drawn: decks.removedDreadRisingCount, folioAt }), [state.difficulty, state.investigators.length, decks, folioAt]);
  const lensOn = lensPinned || altHeld;
  const lens = useMemo(() => (lensOn ? threatLens(ledger, board.locations, board.gates) : null), [lensOn, ledger, board.locations, board.gates]);

  const steadyAct = useSteady(act);
  const advance = useMemo(() => legal.find((l) => l.action.type === 'advance_draw' || l.action.type === 'advance_summon'), [legal]);
  const toggleChronicle = () => { if (chronicle) { playback.clearFocus(); setFocus(null); } setChronicle(!chronicle); };
  const skips = state.activeRelicEffects.skipNextSummoningStep;
  const phaseCommand = useMemo<PhaseCommand | null>(() => (advance ? {
    label: advance.action.type === 'advance_draw' ? 'Draw 2 Player Cards' : skips ? `Skip the Summoning (${RELICS.granite_fetish.name})` : `Reveal Summoning Cards (Rate ${board.summoningRate})`,
    brief: advance.action.type === 'advance_draw' ? 'Draw 2 Cards' : skips ? 'Skip the Summoning' : 'Reveal Summoning',
    note: playable.size > 0 ? 'A glowing Relic may still be played first.' : advance.summary,
    onRun: () => steadyAct(advance.action),
  } : null), [advance, skips, board.summoningRate, playable, steadyAct]);
  // Players who kept the default name are told apart by their role.
  const callName = (inv: InvestigatorState) => (investigators.some((i) => i.id !== inv.id && i.displayName === inv.displayName) ? `the ${INVESTIGATORS[inv.id].name}` : inv.displayName);
  // Some choices fall to the whole party, and to a watcher that is who is deciding.
  const ownerName = watching && promptOwner === 'any' ? 'The party' : watching ? shortName(acting, investigators) : callName(acting);
  const waiting = locked ? 'Playing events — Pause, Step Next, or Skip All above' : over ? null
    : prompt ? (c.isMyTurn ? (isBannerPrompt(prompt, true) ? 'The table waits on the choice above' : PROMPT_TITLE[prompt.kind]) : `Waiting for ${ownerName} to resolve...`)
      : c.isMyTurn ? null : `Waiting for ${callName(active)} to act`;

  // First names read best on the stage, as long as they still tell two people apart.
  const given = (inv: InvestigatorState) => inv.displayName.replace(/^Dr\.?\s+/, '').split(' ')[0]!;
  const name = investigators.some((i) => i.id !== acting.id && given(i) === given(acting)) ? callName(acting) : given(acting);
  const left = board.actionsRemaining;
  const study = isPhone ? 'Study the board, or hold a location to ping it.' : 'Study the board, or right-click a location to ping it.';
  const ping = isPhone ? 'Long-press a place to ping it.' : 'Right-click a location to ping it.';
  const unfolding = board.turnPhase === 'draw' ? 'Draw phase. 2 Player cards come next.' : board.turnPhase === 'summon' ? `Summoning phase. ${board.summoningRate} cards will be revealed.` : `Actions phase. ${left} action${left === 1 ? '' : 's'} left.`;
  const [heading, hint]: readonly [string, string] = watching && !over ? [`Spectating · ${shortName(active, investigators)}’s Turn`, botThinking ? `Bot thinking… ${unfolding}` : `${unfolding} ${ping}`]
    : botThinking ? [`${name} · Bot thinking…`, prompt ? `The AI must choose: ${PROMPT_TITLE[prompt.kind]}.` : unfolding] : over ? ['The expedition is over', reviewing ? 'Look back through the Chronicle, then return to the epilogue.' : 'Its story is set down in the Chronicle.']
    : prompt ? (c.isMyTurn ? [PROMPT_TITLE[prompt.kind], `${name} must choose before play goes on.`] : [`Waiting for ${name} to choose`, study])
      : !c.isMyTurn ? [`Waiting for ${name} to act`, study]
        : mode ? (isPhone ? PHONE_AIM : AIM)[mode.kind]
          : advance ? (isPhone && playable.size > 0 ? [advance.action.type === 'advance_draw' ? `${name} draws 2 cards` : 'The Summoning', 'A glowing Relic may still be played first.'] : advance.action.type === 'advance_draw' ? [`${name} draws 2 cards`, 'Draw when the party is ready.'] : ['The Summoning', 'Reveal the cards when the party is ready.'])
            : [`${name}’s Turn (${left} action${left === 1 ? '' : 's'})`, left === 0 ? 'No actions left. End Actions to draw cards.' : isPhone ? 'Tap a place to study it, or pick an action below.' : view.reachable.length > 0 ? 'Click a lit neighbor to Walk, or pick an action below' : 'Pick an action below'];
  const relicCard = modal?.kind === 'relic' ? state.investigators.find((i) => i.id === modal.actorId)?.hand.find((x): x is RelicCard => x.uid === modal.uid && x.kind === 'relic') : undefined;
  const modalProps = { state, legal, onAct: propose, onClose: () => setModal(null) };
  const roleRules = INVESTIGATORS[active.id][active.isInsane ? 'insane' : 'sane'];
  const steadyClick = useSteady(clickLocation);
  const steadyPropose = useSteady(propose);
  const aim = useMemo<TargetingTrayProps | null>(() => mode && { mode, view, state, legal, hand: seated.hand, onMode: setMode, onLocation: steadyClick, onAct: steadyPropose }, [mode, view, state, legal, seated.hand, steadyClick, steadyPropose]);
  const tray = useMemo(() => (aim && aim.mode.kind !== 'walk' ? <TargetingTray {...aim} /> : null), [aim]);
  const activeMode = mode && ({ walk: 'walk', bus: 'take_bus', gate: 'use_gate', shift: 'role_ability', loose: 'role_ability', key: 'play_relic' } as const)[mode.kind];
  const roleAbilityLabel = active.id === 'esotericist' ? (active.isInsane ? 'Loose the Lantern' : 'Turn the Lantern') : active.id === 'correspondent' && active.isInsane ? 'Reclaim a Clue' : undefined;
  const turnNumber = nextTurnQueued ? state.turnNumber - 1 : state.turnNumber;
  const onBoard = (kind: 'cultists' | 'shoggoths') => LOCATION_IDS.reduce((sum, id) => sum + board.locations[id][kind], 0);
  const total = beat + playback.queueLength;
  const skipAll = useSteady(() => { playback.skipRemaining(); playback.setPaused(false); });
  const { activeEventDurationMs, speed, isPaused, setSpeed, togglePaused, stepNext } = playback;
  const theater = useMemo<EventTheaterProps | null>(() => activeEvent && {
    event: activeEvent, beat, total, durationMs: activeEventDurationMs!, speed, isPaused, onSpeedChange: setSpeed, onTogglePause: togglePaused, onStepNext: stepNext, onSkipRemaining: skipAll,
  }, [activeEvent, beat, total, activeEventDurationMs, speed, isPaused, setSpeed, togglePaused, stepNext, skipAll]);
  const toggleLens = useSteady(() => setLensPinned((on) => !on));

  const playAgain = () => {
    const seats = state.investigators.map((i) => ({ name: i.displayName, investigatorId: i.id, isBot: bots.has(i.id) }));
    const { allowUndo, winnableDealsOnly } = c;
    const setup = { difficulty: state.difficulty, targetPlayerCount: c.lobby?.targetPlayerCount, allowUndo, winnableDealsOnly };
    if (c.mode === 'online_host') c.hostOnlineRoom({ difficulty: state.difficulty, allowUndo, winnableDealsOnly });
    else if (bots.size === seats.length) c.startBotSpectateLobby({ ...setup, autoStart: true });
    else if (c.mode === 'local') { c.openLocalLobby(setup); c.setLocalSeats(seats); c.startGame(); }
    else c.startQuickSoloGame({ ...setup, seats });
  };

  const steadyPing = useSteady(c.sendBoardPing);
  const steadyClosePeek = useSteady(closePeek);
  const walkTo = useSteady((id: LocationId) => { const walk = actionForClick(null, legal, id); if (walk) propose(walk); });
  const canWalkToFocus = focus !== null && mode === null && inActions && !locked && view.reachable.includes(focus);
  const touch = useMemo(() => (isPhone ? { landscape: isLandscapePhone, onClosePeek: steadyClosePeek, walkTo: canWalkToFocus ? walkTo : null } : null), [isPhone, isLandscapePhone, steadyClosePeek, canWalkToFocus, walkTo]);
  const toggleSession = useSteady(() => setSession((v) => !v));
  const steadyChronicle = useSteady(toggleChronicle);
  const steadyMute = useSteady(c.sound.toggleMute);
  const openSummoning = useSteady(() => setLedgerTab('summoning'));
  const openPlayerDeck = useSteady(() => setLedgerTab('player'));
  const openRules = useSteady(() => setRules('Turn Flow'));
  const steadyRelic = useSteady(openRelic);
  // A watcher who picks a teammate in the rail looks in on them. All Hands still lays out the whole party.
  const openHands = useSteady((focusId: InvestigatorId | null) => { if (watching && focusId) setWatched(focusId); else setInventory({ focusId }); });
  const { canClaimAnySeat, claimableInvestigators, claimSeat } = c.seatControls;
  const claims = useMemo<SeatClaims | null>(() => (c.isSpectator && canClaimAnySeat && !over ? { seats: claimableInvestigators, onClaim: claimSeat } : null), [c.isSpectator, canClaimAnySeat, over, claimableInvestigators, claimSeat]);
  const lensOf = useMemo<WatchLens | null>(() => (watching ? { party: investigators, activeId: active.id, watched, onWatch: setWatched, claims } : null), [watching, investigators, active.id, watched, claims]);
  const atWork = useMemo(() => {
    const { strongboxImmunity, nextGateSealCostReduction: cut, skipNextSummoningStep } = state.activeRelicEffects;
    return [
      ...(strongboxImmunity ? [{ relicId: 'caulked_iron_box' as const, label: 'No Sanity rolls for now' }] : []),
      ...(cut > 0 ? [{ relicId: 'fresnel_lens' as const, label: `Next seal costs ${cut} fewer Clue` }] : []),
      ...(skipNextSummoningStep ? [{ relicId: 'granite_fetish' as const, label: 'Next Summoning is skipped' }] : []),
    ];
  }, [state.activeRelicEffects]);
  const seals = useMemo(() => SEAL_STRIP_ORDER.map((t) => sealReadiness(table, t)), [table]);
  const steadySelect = useSteady(selectAction);
  const steadyCard = useSteady(clickCard);
  const steadyUndo = useSteady(undo);
  const steadyResync = useSteady(c.requestResync);
  const cancelGuard = useSteady(() => setGuard(null));
  const openOldOnes = useSteady(() => setSheet('old_ones'));
  const openMenu = useSteady(() => setSheet('menu'));
  const pickSheet = useSteady((next: PhoneSheet) => setSheet((now) => (now === next ? null : next)));
  const layAllHands = useSteady(() => setInventory({ focusId: null }));
  /** Steps back into a window the player left to look at the board. */
  const canReopen = reviewing || (peeking && mode === null);
  const reopen = useSteady(() => { if (reviewing) setReviewing(false); else setPeeking(false); });
  const poorLine = lineIsPoor(c);
  const callouts = useMemo<CalloutFeed>(() => ({ event: activeEvent, preview: sample }), [activeEvent, sample]);

  // A modal the table has yet to need is fetched while nobody is waiting for it.
  useEffect(() => whenIdle(() => { for (const load of Object.values(WINDOWS)) void load(); }), []);

  const map = (
    <BoardMap
      locations={board.locations} gates={board.gates} pawns={pawns} activeInvestigatorId={active.id}
      reachable={tie && c.isMyTurn ? tie.candidateNextLocations : inActions || mode ? view.reachable : NOWHERE} travelMode={tie ? 'target' : view.travelMode} travelFrom={tie ? tie.shoggothFrom : view.travelFrom} travelVia={view.via}
      spotlight={spotlight} focusLocation={focus} onLocationClick={steadyClick}
      traveller={active} immune={immune} lens={lens} pings={c.activePings} onPing={steadyPing} coveredLeft={chronicle && !isPhone ? CHRONICLE_WIDTH : 0}
      touch={touch} callouts={callouts} cause={cause}
    />
  );
  // Notices lie over the board. In the flow they would push it down. An open seat is offered among the watcher's own controls.
  // An upright phone has no room there, nor has anyone playing a seat from the gallery, so theirs lies on the chart:
  // over open sea on the desktop, and on a phone at its foot, under the thumb and clear of the zoom keys, until a place's own card needs the room.
  const ribboned = claims !== null && (isPhone ? focus === null && !(isLandscapePhone && watching) : !watching);
  const authority = authorityLabel(c);
  const coached = c.coach.enabled && !over;
  const seatNotices = (
    <>
      {authority && <div role="status" data-authority={c.gm.controlAllSeats ? 'keeper' : 'proxy'} className="a-stage pointer-events-none absolute top-2 z-20 flex h-[24px] max-w-[250px] items-center rounded-full px-3 text-[13px] font-bold leading-none text-[#221706] phone:max-w-[190px]" style={{ left: chronicle && !isPhone ? CHRONICLE_WIDTH + 10 : 10, background: 'linear-gradient(180deg,#f6e0a0,#d0a850 55%,#9a7430)', boxShadow: '0 0 0 1px #3d2c0c, 0 2px 6px rgb(0 0 0 / .55)' }}><span className="truncate">{authority}</span></div>}
      {ribboned && <div className={`pointer-events-none absolute inset-x-0 z-20 flex px-2 ${isPhone ? 'bottom-2 justify-center' : coached ? 'bottom-2 justify-end' : 'top-2 justify-end'}`}><ClaimRibbon {...claims} /></div>}
    </>
  );
  const ribbon = hostIsLost(c) ? <div className="absolute inset-x-0 top-0 z-40"><HostLostRibbon controller={c} /></div>
    : c.pendingInviteRoomCode && <div className="absolute inset-x-0 top-0 z-40"><MovedRoomRibbon roomCode={c.pendingInviteRoomCode} onFollow={() => c.joinOnlineRoom(c.pendingInviteRoomCode!, { asSpectator: c.isSpectator })} /></div>;
  // Toasts keep to the corner, stepping round whatever already lies there.
  const notices = (
    <>
      {ribbon}
      {c.notifications.length > 0 && <NoticeStack notices={c.notifications} onDismiss={c.dismissNotice} top={10 + (ribbon ? (isPhone ? 56 : 40) : authority ? 30 : 0)} left={chronicle && !isPhone ? CHRONICLE_WIDTH + 10 : 10} />}
      {coached && <CoachPill coach={c.coach} canApply={c.canActNow && !busy && !locked} unfolding={locked} layout={!isPhone ? 'desktop' : isLandscapePhone ? 'landscape' : 'portrait'} initialOpen={initialCoachOpen} hideAdviceByDefault={lesson?.veilAdvice} onApply={steadyAct} />}
      <CalloutStamp feed={callouts} />
    </>
  );
  const openKeeper = () => { setSession(false); setSheet(null); setKeeper(true); };
  const windows = (
    <>
      {prompt && !over && !banner && !peeking && !keeper && <PendingPromptModal state={state} prompt={prompt} legal={legal} isMine={c.isMyTurn} ownerName={ownerName} watching={watching} onAct={act} onPlayRelic={openRelic} onPeek={() => setPeeking(true)} />}
      <Suspense fallback={null}>{inventory && !covered && <TeamInventoryModal table={table} activeId={active.id} legal={legal} playableUids={playable} focusId={inventory.focusId} onTrade={(mateId) => { setInventory(null); setModal({ kind: 'share', mateId }); }} onPlayRelic={(actorId, uid) => { setInventory(null); openRelic(actorId, uid); }} onClose={() => setInventory(null)} />}</Suspense>
      {modal?.kind === 'share' && <ShareModal {...modalProps} focusId={modal.mateId} />}
      {modal?.kind === 'seal' && <SealModal {...modalProps} />}
      {modal?.kind === 'recover' && <RecoverClueModal {...modalProps} />}
      <Suspense fallback={null}>{modal?.kind === 'relic' && relicCard && <RelicModal key={relicCard.uid} state={state} legal={legal} actorId={modal.actorId} card={relicCard} readOnly={watching} initialTo={modal.to} onPickOnMap={() => { setMode({ kind: 'key', actorId: modal.actorId, uid: modal.uid }); setModal(null); setPeeking(true); }} onPlay={propose} onClose={() => setModal(null)} />}</Suspense>
      <Suspense fallback={null}>{keeper && <KeeperModal controller={c} onClose={() => setKeeper(false)} />}</Suspense>
      {session && <SessionMenu controller={c} onOpenKeeper={openKeeper} onOpenArchive={() => { setSession(false); setArchive(true); }} onOpenTutorial={onOpenTutorial && (() => { setSession(false); onOpenTutorial({ module: 'hub' }); })} onLeaveLesson={lesson?.onLeave} onClose={() => setSession(false)} />}
      <Suspense fallback={null}>{ledgerTab && <DeckLedgerModal tab={ledgerTab} onTab={setLedgerTab} ledger={ledger} rate={board.summoningRate} table={decks} dread={dread} onClose={() => setLedgerTab(null)} />}</Suspense>
      <Suspense fallback={null}>{rules && <RulesModal initialTab={rules} players={state.investigators.length as PlayerCount} onOpenTutorial={onOpenTutorial && ((to) => { setRules(null); onOpenTutorial(to); })} onClose={() => setRules(null)} />}</Suspense>
      <Suspense fallback={null}>{state.outcome.status !== 'ongoing' && epilogue && (
        <EndGameModal
          outcome={state.outcome} gates={state.gates} tally={campaignStats(playback.eventHistory, state.oldOneTrack)} telemetry={c.telemetry} github={github} onOpenArchive={() => setArchive(true)}
          onReviewChronicle={() => { if (isPhone) setSheet('tools'); else setChronicle(true); setReviewing(true); }} onReplayCinema={finale.replay} watching={watching} onPlayAgain={c.mode === 'online_guest' || (watching && online) ? undefined : playAgain} onReturnToLobby={c.leaveRoom}
        />
      )}</Suspense>
      <Suspense fallback={null}>{finale.playing && <EndGameCinema key={finale.playing.take} kind={finale.playing.kind} subtitle={finale.playing.subtitle} frozen={finale.playing.frozen} atMs={finale.playing.atMs} onSettle={finale.settle} onFinish={finale.finish} />}</Suspense>
      <Suspense fallback={null}>{archive && <ArchiveModal telemetry={c.telemetry} github={github} inGame={!over} onClose={() => setArchive(false)} />}</Suspense>
      {c.lastError && <ErrorToast message={c.lastError} onDismiss={c.clearError} bottom={isPhone ? (isLandscapePhone ? 12 : 132) : 196} />}
    </>
  );

  const brief = useMemo(() => (isPhone && prompt && !over && banner ? promptBrief({ state, prompt, legal, isMine: c.isMyTurn, ownerName, watching, onAct: steadyAct }) : null), [isPhone, prompt, over, banner, state, legal, c.isMyTurn, ownerName, watching, steadyAct]);
  const playing = useMemo(() => theater && { beat: theater.beat, total: theater.total, isPaused: theater.isPaused, onSkip: theater.onSkipRemaining }, [theater]);
  const dock = useMemo(() => (lensOf ? <SpectatorLens lens={lensOf} onAllHands={layAllHands} onDeckLedger={openSummoning} />
    : <ActionDock legalActions={legal} blockedReasons={c.blockedReasons} activeMode={activeMode} onSelectMode={steadySelect} roleAbilityLabel={roleAbilityLabel} roleNote={roleRules.summary} phaseCommand={phaseCommand} waiting={waiting} onReopenPrompt={peeking ? reopen : undefined} suspended={quiet} pinnedTooltipCategory={pinnedTooltip} tradeCount={tradeCount} busy={busy} />),
  [lensOf, layAllHands, openSummoning, legal, c.blockedReasons, activeMode, steadySelect, roleAbilityLabel, roleRules.summary, phaseCommand, waiting, peeking, reopen, quiet, pinnedTooltip, tradeCount, busy]);

  if (isPhone) {
    const closeSheet = () => setSheet(null);
    const fares = new Set(actionsOf(legal, 'take_bus').map((a) => a.discardCardUid));
    const calm = over ? (reviewing ? 'The Chronicle waits in Tools' : 'The expedition is over') : prompt ? (c.isMyTurn ? PROMPT_TITLE[prompt.kind] : `Waiting for ${ownerName} to resolve it`) : c.isMyTurn ? null : `Waiting for ${callName(active)} to act`;
    return (
      <div data-phone={isLandscapePhone ? 'landscape' : 'portrait'} className={`oak app-shell relative flex w-full overflow-hidden ${isLandscapePhone ? 'safe-left' : 'flex-col'}`}>
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <MobileTopBar
            landscape={isLandscapePhone} turnNumber={turnNumber} phase={board.turnPhase} gates={board.gates} cultistSupply={board.cultistSupply} shoggothSupply={board.shoggothSupply} deckCount={decks.playerDeck.length}
            summoningRate={board.summoningRate} awake={track.filter((s) => s.revealed).length} lineInk={online ? CONNECTION[c.roomStatus.status].ink : null} onOpenOldOnes={openOldOnes} onOpenMenu={openMenu}
            spectators={c.spectators} spectatorCount={c.spectatorCount} onResync={poorLine ? steadyResync : null}
          />
          <MobileStage
            landscape={isLandscapePhone} theater={theater} guard={guard} onCancelGuard={cancelGuard} prompt={brief} actor={acting} heading={heading} hint={hint} canUndo={c.canUndo} onUndo={steadyUndo} lensOn={lensOn} onToggleLens={toggleLens} atWork={atWork} tutorial={lesson?.strip}
          />
          <div className="vignette relative min-h-0 flex-1 overflow-hidden bg-[#0f2330]" data-board-slot>{map}{seatNotices}{notices}</div>
        </div>
        <MobileDock
          watch={lensOf} landscape={isLandscapePhone} playing={playing} choices={brief?.choices ?? NO_CHOICES}
          phaseCommand={phaseCommand} waiting={calm} onReopenPrompt={canReopen ? reopen : null} reopenLabel={reviewing ? 'Return to the Epilogue' : 'Return to the Choice'}
          legal={legal} blockedReasons={c.blockedReasons} activeMode={activeMode} onSelectMode={steadySelect} roleName={roleAbilityLabel} roleNote={roleRules.summary} aim={aim}
          investigator={seated} actionsRemaining={seated.id === active.id ? board.actionsRemaining : 0} seals={seals} toolsLit={lensOn} sheet={sheet} onSheet={pickSheet} tradeCount={tradeCount} busy={busy}
        />
        {sheet === 'hand' && <HandSheet watching={watching} investigator={seated} playableUids={playable} fareTowns={new Set(seated.hand.flatMap((x) => (x.kind === 'clue' && fares.has(x.uid) ? [x.town] : [])))} landscape={isLandscapePhone} onCard={(card) => { closeSheet(); clickCard(card); }} onClose={closeSheet} />}
        {sheet === 'team' && <TeamSheet seats={<SeatsPanel controller={c} />} bots={bots} table={table} activeId={active.id} legal={legal} playableUids={playable} landscape={isLandscapePhone} onTrade={(mateId) => { closeSheet(); setModal({ kind: 'share', mateId }); }} onPlayRelic={(actorId, uid) => { closeSheet(); openRelic(actorId, uid); }} onOpenAll={() => { closeSheet(); setInventory({ focusId: null }); }} onClose={closeSheet} />}
        {sheet === 'tools' && (
          <ToolsSheet
            watching={watching} landscape={isLandscapePhone} canUndo={c.canUndo} undoBlockedReason={c.undoBlockedReason} onUndo={() => { closeSheet(); undo(); }} lensOn={lensOn} onToggleLens={toggleLens} speed={playback.speed} onSpeedChange={playback.setSpeed}
            history={playback.eventHistory} focusedSeq={playback.focusedEventSeq} onFocusEvent={(seq) => { if (seq === playback.focusedEventSeq) playback.focusHistoryEvent(null); else { playback.focusHistoryEvent(seq); closeSheet(); } }}
            onFocusLocation={(seq, id) => { playback.focusHistoryEvent(seq); setFocus(id); closeSheet(); }} onOpenOldOnes={() => setSheet('old_ones')} onOpenLedger={() => { closeSheet(); setLedgerTab('summoning'); }} onClose={closeSheet}
          />
        )}
        {sheet === 'old_ones' && <OldOnesSheet track={track} rate={board.summoningRate} cultists={{ supply: board.cultistSupply, board: onBoard('cultists') }} shoggoths={{ supply: board.shoggothSupply, board: onBoard('shoggoths') }} deckCount={decks.playerDeck.length} dread={dread} landscape={isLandscapePhone} onOpenLedger={(tab) => { closeSheet(); setLedgerTab(tab); }} onClose={closeSheet} />}
        {sheet === 'menu' && <MenuSheet controller={c} onOpenKeeper={openKeeper} landscape={isLandscapePhone} onOpenArchive={() => { closeSheet(); setArchive(true); }} onOpenRules={(tab) => { closeSheet(); setRules(tab); }} onOpenTutorial={onOpenTutorial && (() => { closeSheet(); onOpenTutorial({ module: 'hub' }); })} onLeaveLesson={lesson?.onLeave} onClose={closeSheet} />}
        {windows}
      </div>
    );
  }

  return (
    <div className="oak app-shell relative flex w-full flex-col overflow-hidden">
      <TopAltarBar
        turnNumber={turnNumber} phase={board.turnPhase} sealedGates={Object.values(board.gates).filter((g) => g.sealed).length} oldOneTrack={track}
        cultistSupply={board.cultistSupply} shoggothSupply={board.shoggothSupply} azathothRemoved={state.azathothRemovedCultists}
        cultistsOnBoard={onBoard('cultists')} shoggothsOnBoard={onBoard('shoggoths')}
        playerDeckCount={decks.playerDeck.length} dread={dread} summoningDiscardCount={ledger.discard.length}
        roomLabel={c.roomStatus.roomCode ?? (lesson ? 'Tutorial' : c.mode === 'local' ? 'Pass-and-Play' : 'Solo')} roomInk={CONNECTION[c.roomStatus.status].ink} isSessionOpen={session} onToggleSession={toggleSession}
        isMuted={c.sound.muted} isChronicleOpen={chronicle} onToggleMute={steadyMute} onToggleChronicle={steadyChronicle}
        onOpenSummoningDiscard={openSummoning} onOpenPlayerDeck={openPlayerDeck} onOpenRules={openRules} spectators={c.spectators} spectatorCount={c.spectatorCount} onResync={poorLine ? steadyResync : null}
      />
      <div className="brass-rail z-30 flex-none" />
      <div className="flex min-h-0 flex-1">
        {/* The stage here and the ledger below hold one height each in every phase, so the board between them never moves. */}
        <div className="flex min-w-0 flex-1 flex-col">
          <GameStageBar
            theater={theater}
            guard={guard} onCancelGuard={() => setGuard(null)}
            prompt={prompt && !over && banner && <PendingPromptModal state={state} prompt={prompt} legal={legal} isMine={c.isMyTurn} ownerName={ownerName} watching={watching} onAct={act} onPlayRelic={openRelic} onPeek={() => setPeeking(true)} />}
            actorId={acting.id} actorInsane={acting.isInsane} heading={heading} hint={hint}
            canUndo={c.canUndo} undoBlockedReason={c.undoBlockedReason} undoNudged={undoNudged} onUndo={undo}
            lensOn={lensOn} onToggleLens={toggleLens} speed={playback.speed} onSpeedChange={playback.setSpeed} chronicleOpen={chronicle} onToggleChronicle={toggleChronicle} watching={watching} tutorial={lesson?.strip}
          />
          <div className="vignette relative min-h-0 flex-1 overflow-hidden" data-board-slot>
            {map}
            {seatNotices}
            {notices}
            {chronicle && <ChronicleDrawer history={playback.eventHistory} focusedSeq={playback.focusedEventSeq} onFocusEvent={(seq) => playback.focusHistoryEvent(seq === playback.focusedEventSeq ? null : seq)} onFocusLocation={(seq, id) => { playback.focusHistoryEvent(seq); setFocus(id); }} onClose={toggleChronicle} />}
          </div>
        </div>
        <PartyRosterRail bots={bots} table={table} activeId={active.id} actingId={acting.id} playableUids={playable} onRelicClick={steadyRelic} onOpenInventory={openHands} onHoverTown={setHoverTown} />
      </div>
      <div className="brass-rail z-30 flex-none" />
      <InvestigatorSheet
        investigator={seated} actionsRemaining={seated.id === active.id ? board.actionsRemaining : 0} selectedCardUids={EMPTY_UIDS} playableUids={playable} onCardClick={steadyCard} tray={tray} watching={watching} dock={dock}
      />

      {windows}
      {reviewing &&<button type="button" className="gilt-btn absolute bottom-[196px] right-[292px] z-40 h-10 px-4 font-display text-[14.5px] font-bold" onClick={() => setReviewing(false)}>Return to the Epilogue</button>}
    </div>
  );
}
