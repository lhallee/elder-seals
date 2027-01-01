import { useEffect, useMemo, useRef, useState } from 'react';
import { INVESTIGATORS, RELICS, TOWNS } from '../engine/catalog';
import type { ActionCategory, GameAction, GameState, HandCard, InvestigatorId, InvestigatorState, LocationId, OldOneTrackSlot, RelicCard, ResolutionEvent, TownId } from '../engine/types';
import { getPendingPromptOwner } from '../net';
import type { GameControllerViewModel } from '../state/useGameController';
import { ActionDock, type PhaseCommand } from './ActionDock';
import { RecoverClueModal, SealModal, ShareModal } from './ActionModals';
import { ArchiveModal } from './ArchiveModal';
import { BoardMap, type BoardPawn, type BoardSpotlight } from './BoardMap';
import { EndGameModal } from './EndGameModal';
import { ChronicleDrawer, EventTheater, THEATER_HEIGHT } from './EventTheater';
import { InvestigatorSheet, PartyRosterRail } from './InvestigatorSheet';
import { PROMPT_BANNER_HEIGHT, PROMPT_TITLE, PendingPromptModal, isBannerPrompt } from './PendingPromptModal';
import { RelicModal } from './RelicModal';
import { RulesModal } from './RulesModal';
import { CONNECTION, ErrorToast, HostLostRibbon, MovedRoomRibbon, SessionMenu, hostIsLost } from './SessionMenu';
import { SummoningDiscardModal } from './SummoningDiscardModal';
import { TargetingTray } from './TargetingTray';
import { TeamInventoryModal } from './TeamInventoryModal';
import { TopAltarBar } from './TopAltarBar';
import { useGithubSubmit } from './telemetryUi';
import { FREE_HOP, actionForClick, actionsOf, nextLooseMoves, targetingView, type Targeting } from './targeting';

type OpenModal =
  | { readonly kind: 'seal' | 'recover' }
  | { readonly kind: 'share'; readonly mateId: InvestigatorId | null }
  | { readonly kind: 'relic'; readonly actorId: InvestigatorId; readonly uid: string; readonly to: LocationId | null };

export interface LiveTabletopProps {
  readonly controller: GameControllerViewModel;
  readonly initialRules?: boolean;
  readonly initialDiscard?: boolean;
  readonly initialArchive?: boolean;
  readonly initialInventory?: boolean;
  readonly pinnedTooltip?: ActionCategory | null;
}

/** Real totals for the epilogue, read from the board change each event recorded. */
function campaignStats(history: readonly ResolutionEvent[], track: readonly OldOneTrackSlot[]) {
  const of = (kind: ResolutionEvent['kind']) => history.filter((e) => e.kind === kind);
  return {
    cultists: of('cultist_defeated').reduce((sum, e) => sum + Math.max(1, e.after.cultistSupply - e.before.cultistSupply), 0),
    shoggoths: of('shoggoth_defeated').length,
    relics: of('relic_played').length,
    oldOnes: track.filter((s) => s.revealed).length,
  };
}

export function LiveTabletop({ controller: c, initialRules = false, initialDiscard = false, initialArchive = false, initialInventory = false, pinnedTooltip = null }: LiveTabletopProps) {
  const state = c.liveState!;
  const board = c.displaySnapshot!;
  const { playback, activeEvent } = c;
  const [mode, setMode] = useState<Targeting | null>(null);
  const [modal, setModal] = useState<OpenModal | null>(null);
  /** All Hands, when open, and whose hand it was opened for. */
  const [inventory, setInventory] = useState<{ readonly focusId: InvestigatorId | null } | null>(initialInventory ? { focusId: null } : null);
  const [hoverTown, setHoverTown] = useState<TownId | null>(null);
  const [focus, setFocus] = useState<LocationId | null>(null);
  const [chronicle, setChronicle] = useState(false);
  const [rules, setRules] = useState(initialRules);
  const [discard, setDiscard] = useState(initialDiscard);
  const [session, setSession] = useState(false);
  const [archive, setArchive] = useState(initialArchive);
  const github = useGithubSubmit(c.telemetry);
  const [peeking, setPeeking] = useState(false);
  const [reviewing, setReviewing] = useState(false);

  // Any accepted action retires whatever was being aimed or chosen against the old board.
  useEffect(() => { setMode(null); setModal(null); setPeeking(false); }, [state]);

  const locked = playback.inputsLocked;
  const legal = useMemo(() => (c.canActNow ? c.legalActions : []), [c.canActNow, c.legalActions]);
  const prompt = locked ? undefined : state.pendingPromptQueue[0];
  const over = state.outcome.status !== 'ongoing';
  const act = (action: GameAction) => { setMode(null); setModal(null); void c.dispatchAction(action); };

  // While events play, the table still belongs to whoever began the turn on screen.
  const turnEvent = activeEvent && [...playback.eventHistory].reverse().find((e) => e.kind === 'turn_started' && e.seq <= activeEvent.seq);
  const nextTurnQueued = activeEvent !== null && turnEvent?.actorId !== undefined && turnEvent.actorId !== c.activeInvestigatorId;
  const shownActiveId = nextTurnQueued ? turnEvent.actorId! : c.activeInvestigatorId!;
  const investigators = state.investigators.map((inv) => {
    const s = board.investigators[inv.id];
    return s ? { ...inv, locationId: s.locationId, sanity: s.sanity, isInsane: s.isInsane, hand: inv.hand.slice(0, locked ? s.handCount : undefined) } : inv;
  });
  const active = investigators.find((i) => i.id === shownActiveId)!;
  // Online, each player keeps their own hand on the ledger through a teammate's turn.
  const online = c.mode === 'online_host' || c.mode === 'online_guest';
  // A prompt can fall to someone other than whoever holds the turn, and the table then turns to them.
  const promptOwner = locked ? null : getPendingPromptOwner(state);
  const acting = investigators.find((i) => i.id === promptOwner) ?? active;
  const seated = online && !c.localInvestigatorIds.includes(acting.id) ? investigators.find((i) => i.id === c.localInvestigatorIds[0]) ?? active : acting;
  const track = state.oldOneTrack.map((s) => (s.slotIndex < board.revealedOldOnesCount ? s : { ...s, revealed: false }));
  const table: GameState = { ...state, investigators, gates: board.gates, oldOneTrack: track };
  const pawns: readonly BoardPawn[] = investigators.map(({ id, locationId, isInsane }) => ({ id, locationId, isInsane }));

  const inActions = state.turnPhase === 'actions' && !prompt;
  const view = targetingView(mode, legal, state, active.locationId);
  const tie = prompt?.kind === 'shoggoth_tie_break' ? prompt : null;
  const focusedEvent = playback.focusedEventSeq === null ? undefined : playback.eventHistory.find((e) => e.seq === playback.focusedEventSeq);
  const lit = activeEvent ?? focusedEvent;
  const spotlight: BoardSpotlight | null = lit ? { locations: lit.affectedLocations, route: lit.affectedRoute, towns: lit.affectedTowns } : tie ? { locations: [tie.shoggothFrom] }
    : hoverTown ? { locations: [TOWNS[hoverTown].gateLocationId], towns: [hoverTown], tone: 'plan' } : null;

  const playable = useMemo(() => new Set(actionsOf(legal, 'play_relic').map((a) => a.cardUid)), [legal]);
  const openRelic = (actorId: InvestigatorId, uid: string) => setModal({ kind: 'relic', actorId, uid, to: null });

  // Position of the current beat within the run of events that began when the theater opened.
  const runStart = useRef<number | null>(null);
  if (activeEvent === null) runStart.current = null;
  else if (runStart.current === null) runStart.current = activeEvent.seq;
  const beat = activeEvent ? playback.eventHistory.filter((e) => e.seq >= runStart.current!).length : 0;

  const clickLocation = (id: LocationId) => {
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
    const action = prompt ? null : actionForClick(mode, legal, id);
    if (action) act(action);
    else if (mode === null) setFocus((f) => (f === id ? null : id));
  };

  const armBus = (uid?: string) => {
    const cards = actionsOf(legal, 'take_bus').map((a) => a.discardCardUid);
    const hops = actionsOf(legal, 'correspondent_bus_hop').length > 0;
    setMode({ kind: 'bus', uid: uid ?? (hops ? FREE_HOP : cards[0]!) });
  };
  const selectAction = (category: ActionCategory) => {
    const direct = legal.find((l) => l.category === category)?.action;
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
  const epilogue = over && !playback.isPlayingSequence && !reviewing;
  // Anything that already covers the table keeps All Hands closed, and closes it on arrival.
  const covered = modal !== null || rules || discard || session || archive || epilogue || (prompt !== undefined && !over && !banner && !peeking);
  useEffect(() => { if (covered) setInventory(null); }, [covered]);
  useEffect(() => {
    if (covered) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toUpperCase() !== 'I' || e.repeat || e.ctrlKey || e.metaKey || e.altKey || (e.target instanceof HTMLElement && (e.target.isContentEditable || e.target.closest('input, textarea, select')))) return;
      setInventory((open) => (open ? null : { focusId: null }));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [covered]);

  useEffect(() => {
    if (!mode || inventory) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setMode(null); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mode, inventory]);

  const advance = legal.find((l) => l.action.type === 'advance_draw' || l.action.type === 'advance_summon');
  const phaseCommand: PhaseCommand | null = advance ? {
    label: advance.action.type === 'advance_draw' ? 'Draw 2 Player Cards' : state.activeRelicEffects.skipNextSummoningStep ? `Skip the Summoning (${RELICS.granite_fetish.name})` : `Reveal Summoning Cards (Rate ${board.summoningRate})`,
    note: playable.size > 0 ? 'A glowing Relic may still be played first.' : advance.summary,
    onRun: () => act(advance.action),
  } : null;
  // Players who kept the default name are told apart by their role.
  const callName = (inv: InvestigatorState) => (investigators.some((i) => i.id !== inv.id && i.displayName === inv.displayName) ? `the ${INVESTIGATORS[inv.id].name}` : inv.displayName);
  const ownerName = callName(acting);
  const waiting = over || locked ? null
    : prompt ? (c.isMyTurn ? (isBannerPrompt(prompt, true) ? 'The table waits on the choice above' : PROMPT_TITLE[prompt.kind]) : `Waiting for ${ownerName} to resolve...`)
      : c.isMyTurn ? null : `Waiting for ${callName(active)} to act`;

  const stage = activeEvent ? THEATER_HEIGHT : banner && !over ? PROMPT_BANNER_HEIGHT : 0;
  const relicCard = modal?.kind === 'relic' ? state.investigators.find((i) => i.id === modal.actorId)?.hand.find((x): x is RelicCard => x.uid === modal.uid && x.kind === 'relic') : undefined;
  const modalProps = { state, legal, onAct: act, onClose: () => setModal(null) };
  const roleRules = INVESTIGATORS[active.id][active.isInsane ? 'insane' : 'sane'];
  const tray = mode && mode.kind !== 'walk' ? <TargetingTray mode={mode} view={view} state={state} legal={legal} hand={seated.hand} onMode={setMode} onLocation={clickLocation} onAct={act} /> : null;

  const playAgain = () => {
    const seats = state.investigators.map((i) => ({ name: i.displayName, investigatorId: i.id }));
    const setup = { difficulty: state.difficulty, targetPlayerCount: c.lobby?.targetPlayerCount };
    if (c.mode === 'online_host') c.hostOnlineRoom({ difficulty: state.difficulty });
    else if (c.mode === 'local') { c.openLocalLobby(setup); c.setLocalSeats(seats); c.startGame(); }
    else c.startQuickSoloGame({ ...setup, seats });
  };

  return (
    <div className="oak relative flex h-screen w-full flex-col overflow-hidden">
      <TopAltarBar
        turnNumber={nextTurnQueued ? state.turnNumber - 1 : state.turnNumber} phase={board.turnPhase} sealedGates={Object.values(board.gates).filter((g) => g.sealed).length} oldOneTrack={track}
        cultistSupply={board.cultistSupply} shoggothSupply={board.shoggothSupply} azathothRemoved={state.azathothRemovedCultists}
        cultistsOnBoard={Object.values(board.locations).reduce((s, l) => s + l.cultists, 0)} shoggothsOnBoard={Object.values(board.locations).reduce((s, l) => s + l.shoggoths, 0)}
        playerDeckCount={state.playerDeck.length} summoningDiscardCount={state.summoningDiscard.length}
        roomLabel={c.roomStatus.roomCode ?? (c.mode === 'local' ? 'Pass-and-Play' : 'Solo')} roomInk={CONNECTION[c.roomStatus.status].ink} isSessionOpen={session} onToggleSession={() => setSession((v) => !v)}
        isMuted={c.sound.muted} isChronicleOpen={chronicle} onToggleMute={c.sound.toggleMute} onToggleChronicle={() => setChronicle((v) => !v)}
        onOpenSummoningDiscard={() => setDiscard(true)} onOpenRules={() => setRules(true)}
      />
      <div className="brass-rail z-30 flex-none" />
      {hostIsLost(c) && <HostLostRibbon controller={c} />}
      {c.pendingInviteRoomCode && !hostIsLost(c) && <MovedRoomRibbon roomCode={c.pendingInviteRoomCode} onFollow={() => c.joinOnlineRoom(c.pendingInviteRoomCode!)} />}
      <div className="flex min-h-0 flex-1">
        <div className="vignette relative min-w-0 flex-1 overflow-hidden">
          <div className="absolute inset-0 transition-[padding] duration-300" style={{ paddingTop: stage && stage - 2, paddingLeft: chronicle ? 336 : 0 }}>
            <BoardMap
              locations={board.locations} gates={board.gates} pawns={pawns} activeInvestigatorId={active.id}
              reachable={tie && c.isMyTurn ? tie.candidateNextLocations : inActions || mode ? view.reachable : []} travelMode={tie ? 'target' : view.travelMode} travelFrom={tie ? tie.shoggothFrom : view.travelFrom} travelVia={view.via}
              spotlight={spotlight} focusLocation={focus} onLocationClick={clickLocation}
            />
          </div>
          <EventTheater
            activeEvent={activeEvent} beat={beat} total={beat + playback.queueLength} speed={playback.speed} isPaused={playback.isPaused} onSpeedChange={playback.setSpeed} onTogglePause={playback.togglePaused}
            onStepNext={playback.stepNext} onSkipRemaining={() => { playback.skipRemaining(); playback.setPaused(false); }} isChronicleOpen={chronicle} onToggleChronicle={() => setChronicle((v) => !v)}
          />
          {prompt && !over && banner && <PendingPromptModal state={state} prompt={prompt} legal={legal} isMine={c.isMyTurn} ownerName={ownerName} onAct={act} onPlayRelic={openRelic} onPeek={() => setPeeking(true)} />}
          {chronicle && <ChronicleDrawer history={playback.eventHistory} focusedSeq={playback.focusedEventSeq} onFocusEvent={(seq) => playback.focusHistoryEvent(seq === playback.focusedEventSeq ? null : seq)} onFocusLocation={(seq, id) => { playback.focusHistoryEvent(seq); setFocus(id); }} onClose={() => { setChronicle(false); playback.clearFocus(); setFocus(null); }} top={stage} />}
        </div>
        <PartyRosterRail table={table} activeId={active.id} actingId={acting.id} playableUids={playable} onRelicClick={openRelic} onOpenInventory={(focusId) => setInventory({ focusId })} onHoverTown={setHoverTown} />
      </div>
      <div className="brass-rail z-30 flex-none" />
      <InvestigatorSheet
        investigator={seated} actionsRemaining={seated.id === active.id ? board.actionsRemaining : 0} selectedCardUids={[]} playableUids={playable} compact={activeEvent !== null} onCardClick={clickCard} tray={tray}
        dock={<ActionDock legalActions={legal} blockedReasons={c.blockedReasons} activeMode={mode && { walk: 'walk', bus: 'take_bus', gate: 'use_gate', shift: 'role_ability', loose: 'role_ability', key: 'play_relic' }[mode.kind] as ActionCategory | null} onSelectMode={selectAction} roleAbilityLabel={active.id === 'esotericist' ? (active.isInsane ? 'Loose the Lantern' : 'Turn the Lantern') : active.id === 'correspondent' && active.isInsane ? 'Reclaim a Clue' : undefined} roleNote={roleRules.summary} phaseCommand={phaseCommand} waiting={waiting} onReopenPrompt={peeking ? () => setPeeking(false) : undefined} suspended={modal !== null || rules || discard || session || archive || inventory !== null} pinnedTooltipCategory={pinnedTooltip} />}
      />

      {prompt && !over && !banner && !peeking && <PendingPromptModal state={state} prompt={prompt} legal={legal} isMine={c.isMyTurn} ownerName={ownerName} onAct={act} onPlayRelic={openRelic} onPeek={() => setPeeking(true)} />}
      {inventory && !covered && <TeamInventoryModal table={table} activeId={active.id} legal={legal} playableUids={playable} focusId={inventory.focusId} onTrade={(mateId) => { setInventory(null); setModal({ kind: 'share', mateId }); }} onPlayRelic={(actorId, uid) => { setInventory(null); openRelic(actorId, uid); }} onClose={() => setInventory(null)} />}
      {modal?.kind === 'share' && <ShareModal {...modalProps} focusId={modal.mateId} />}
      {modal?.kind === 'seal' && <SealModal {...modalProps} />}
      {modal?.kind === 'recover' && <RecoverClueModal {...modalProps} />}
      {modal?.kind === 'relic' && relicCard && <RelicModal key={relicCard.uid} state={state} legal={legal} actorId={modal.actorId} card={relicCard} initialTo={modal.to} onPickOnMap={() => { setMode({ kind: 'key', actorId: modal.actorId, uid: modal.uid }); setModal(null); setPeeking(true); }} onPlay={act} onClose={() => setModal(null)} />}
      {session && <SessionMenu controller={c} onOpenArchive={() => { setSession(false); setArchive(true); }} onClose={() => setSession(false)} />}
      {discard && <SummoningDiscardModal discard={state.summoningDiscard} deckCount={state.summoningDeck.length} onClose={() => setDiscard(false)} />}
      {rules && <RulesModal onClose={() => setRules(false)} />}
      {state.outcome.status !== 'ongoing' && epilogue && (
        <EndGameModal
          outcome={state.outcome} gates={state.gates} tally={campaignStats(playback.eventHistory, state.oldOneTrack)} telemetry={c.telemetry} github={github} onOpenArchive={() => setArchive(true)}
          onReviewChronicle={() => { setChronicle(true); setReviewing(true); }} onPlayAgain={c.mode === 'online_guest' ? undefined : playAgain} onReturnToLobby={c.leaveRoom}
        />
      )}
      {reviewing && <button type="button" className="gilt-btn absolute bottom-[196px] right-[292px] z-40 h-10 px-4 font-display text-[14.5px] font-bold" onClick={() => setReviewing(false)}>Return to the Epilogue</button>}
      {archive && <ArchiveModal telemetry={c.telemetry} github={github} inGame={!over} onClose={() => setArchive(false)} />}
      {c.lastError && <ErrorToast message={c.lastError} onDismiss={c.clearError} bottom={196} />}
    </div>
  );
}
