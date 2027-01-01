/**
 * The lessons: ten short drills on a board of their own. Each is played with the real engine and the real table, in
 * this tab alone. Fetched only when someone asks to learn, so nobody else pays for it.
 */
import { ArrowLeft, Check, ChevronRight, Lightbulb, RotateCcw, X } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { usePhoneLayout } from '../../ui/mobileViewport';
import { useEscape } from '../../ui/useEscape';
import { CascoCrestSvg } from '../assets/cascoArtwork';
import { canonicalActionKey, getActingPlayerIndex, getLegalActions } from '../engine/actions';
import { chooseHeuristicAction, estimateWinProbabilities, rankHeuristicActions } from '../engine/heuristicBot';
import { applyAction } from '../engine/resolver';
import { getAllCatanTutorialScenarios, type CatanTutorialModuleId, type CatanTutorialScenario, type CatanTutorialScenarioId } from '../engine/tutorialScenarios';
import type { CatanAction, CatanEvent, CatanGameState, PlayerIndex } from '../engine/types';
import { CascoBoard } from './CascoBoard';
import { CatanErrorToast } from './CatanGmAndSessionModals';
import { CATAN_TUTORIAL_PROGRESS_KEY, loadCatanTutorialProgress } from './CatanLobby';
import { newestPiece, payingRoll, useCascoCues } from './CatanTabletop';
import { CascoBuildSheet, CascoChronicleDrawer, CascoCoachPill, CascoHandDock, CascoHandSheet, CascoMobileDock, CascoPlayersRail, CascoPlayersSheet, CascoRulesModal, type CascoCoachSuggestion, type CascoPhoneSheet } from './CascoPanels';
import { CascoMobileStageBar, CascoStageBar, type CascoStageBarProps } from './CascoStageBar';
import { CascoTradePanel } from './CascoTradePanel';
import { setCascoVfx, useCascoVfx } from './CascoVfx';
import { describeCatanAction, extractInteractiveTargets, getCoachHighlightTarget, mapStateToBoardProps, seatColor, type CascoBuildMode, type CascoPlaybackSpeed } from './cascoViewHelpers';

const ME: PlayerIndex = 0;
const BEAT_MS: Readonly<Record<CascoPlaybackSpeed, number>> = { slow: 2400, normal: 1500, fast: 800 };
const RIVAL_MS = 700;

const MODULES: readonly { readonly id: CatanTutorialModuleId; readonly title: string; readonly note: string }[] = [
  { id: 'm1', title: 'Archipelago & Controls', note: 'Read the chart, your hand, and the docks.' },
  { id: 'm2', title: 'Core Rules Drills', note: 'Six drills, from the first Outpost to the awards.' },
  { id: 'm3', title: 'AI Coach Strategy Drills', note: 'Three positions, with the coach beside you.' },
];

/** The scenarios name their own module, which the page already says. */
const shortTitle = (s: CatanTutorialScenario): string => s.title.replace(/^Module [\d.]+:\s*/, '').replace(/^AI Coach Drill\s*\S\s*/, '');

function saveProgress(completed: readonly string[]): void {
  try {
    window.localStorage.setItem(CATAN_TUTORIAL_PROGRESS_KEY, JSON.stringify({ completed }));
  } catch {
    // A browser that keeps nothing still teaches. It only forgets what was finished.
  }
}

/* ------------------------------------ The sandbox ------------------------------------ */

interface Sandbox { readonly state: CatanGameState; readonly step: number; readonly queue: readonly CatanEvent[]; readonly log: readonly CatanEvent[]; readonly error: string | null }

const QUIET: ReadonlySet<CatanEvent['type']> = new Set(['turn_ended', 'game_started']);

function advance(box: Sandbox, action: CatanAction, script: readonly CatanAction[]): Sandbox {
  try {
    const next = applyAction(box.state, action);
    const expected = script[box.step];
    const onScript = expected !== undefined && canonicalActionKey(expected) === canonicalActionKey(action);
    return { state: next.state, step: onScript ? box.step + 1 : box.step, queue: [...box.queue, ...next.events.filter((e) => !QUIET.has(e.type))], log: [...box.log, ...next.events], error: null };
  } catch (error) {
    return { ...box, error: error instanceof Error ? error.message.replace(/^Illegal Catan action \([^)]*\): /, '') : 'That move is not allowed here.' };
  }
}

/** Turns the ranked scores into shares of one, so the coach can show them as odds. */
function weigh(state: CatanGameState): readonly CascoCoachSuggestion[] {
  const ranked = rankHeuristicActions(state, ME);
  if (ranked.length === 0) return [];
  const scores = ranked.map((r) => r.score);
  const [top, low] = [Math.max(...scores), Math.min(...scores)];
  const spread = Math.max(0.5, (top - low) / 4);
  const shares = scores.map((s) => Math.exp((s - top) / spread));
  const sum = shares.reduce((a, b) => a + b, 0);
  return ranked.slice(0, 3).map((r, i) => ({ action: r.action, label: describeCatanAction(r.action, state), prob: shares[i]! / sum, reason: r.reason }));
}

function Drill({ scenario, isLast, onComplete, onBack, onExit }: { scenario: CatanTutorialScenario; isLast: boolean; onComplete: () => void; onBack: () => void; onExit: () => void }) {
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  const vfxOn = useCascoVfx();
  const script = scenario.expectedScriptedActions;
  const fresh = (): Sandbox => ({ state: scenario.state, step: 0, queue: [], log: [], error: null });
  const [box, setBox] = useState<Sandbox>(fresh);
  const [past, setPast] = useState<readonly Sandbox[]>([]);
  const [buildMode, setBuildMode] = useState<CascoBuildMode>(null);
  const [panel, setPanel] = useState<CascoPhoneSheet | 'counter' | 'rules' | null>(null);
  const [chronicle, setChronicle] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState<CascoPlaybackSpeed>('normal');
  const [briefing, setBriefing] = useState(true);

  const { state, step, queue } = box;
  const event = queue[0] ?? null;
  const ongoing = state.outcome.status === 'ongoing';
  const acting = ongoing ? getActingPlayerIndex(state) : null;
  const mine = acting === ME;
  const canAct = mine && event === null;
  const done = step >= script.length;
  const legalActions = useMemo(() => (mine ? getLegalActions(state) : []), [mine, state]);
  const suggestions = useMemo(() => (mine ? weigh(state) : []), [mine, state]);
  const odds = useMemo(() => estimateWinProbabilities(state)[ME] ?? null, [state]);

  const act = (action: CatanAction) => {
    setBuildMode(null);
    const next = advance(box, action, script);
    if (next.error === null) setPast((p) => [...p, { ...box, queue: [], error: null }]);
    setBox(next);
  };
  const nextStep = script[step];
  const hint = mine ? (nextStep && legalActions.some((a) => canonicalActionKey(a) === canonicalActionKey(nextStep)) ? nextStep : suggestions[0]?.action ?? null) : null;
  const reset = () => { setBox(fresh()); setPast([]); setBuildMode(null); setPanel(null); setPaused(false); };
  const undo = () => { const last = past[past.length - 1]; if (last) { setBox(last); setPast(past.slice(0, -1)); setBuildMode(null); } };

  useEffect(() => {
    if (!event || paused) return undefined;
    const timer = setTimeout(() => setBox((b) => ({ ...b, queue: b.queue.slice(1) })), BEAT_MS[speed]);
    return () => clearTimeout(timer);
  }, [event, paused, speed]);
  // Rivals answer for themselves, by the script where it speaks for them.
  useEffect(() => {
    if (acting === null || acting === ME || event !== null || briefing) return undefined;
    const timer = setTimeout(() => setBox((b) => {
      const scripted = script[b.step];
      const legal = scripted && getLegalActions(b.state).some((a) => canonicalActionKey(a) === canonicalActionKey(scripted));
      return advance(b, legal ? scripted : chooseHeuristicAction(b.state), script);
    }), RIVAL_MS);
    return () => clearTimeout(timer);
  }, [acting, briefing, event, script, state]);

  const board = useMemo(() => mapStateToBoardProps(state, ME), [state]);
  const targets = useMemo(() => extractInteractiveTargets(state, legalActions, buildMode, canAct), [state, legalActions, buildMode, canAct]);
  const effects = useCascoCues(event, state, vfxOn);
  const newlyBuilt = useMemo(() => newestPiece(box.log), [box.log]);
  const highlight = useMemo(() => getCoachHighlightTarget(canAct ? hint : null), [canAct, hint]);
  const press = (action: CatanAction | null) => { if (action) act(action); };
  const close = () => setPanel(null);

  const progress = done ? 'Drill complete' : `Step ${step + 1} of ${script.length}`;
  const strip = <p className="line-clamp-3 text-[15.5px] leading-[19px] text-[#f1e6cc] phone:text-[13px] phone:leading-[15px]"><b className="mr-1.5 font-display text-[#ffe08a]">{progress}</b>{scenario.coachingTip}</p>;
  const stage: CascoStageBarProps = {
    state, viewerSeat: ME, canAct, watching: false, buildMode, legalActions, vfxOn, speed, tutorialStrip: strip,
    onCancelBuildMode: () => setBuildMode(null), onAct: act, onOpenCounterTrade: () => setPanel('counter'),
    theaterEvent: event, theaterProgress: event && { beat: 1, total: queue.length, isPaused: paused, onTogglePause: () => setPaused(!paused), onSkip: () => { setPaused(false); setBox((b) => ({ ...b, queue: [] })); } },
    canUndo: past.length > 0 && event === null, undoBlockedReason: 'Nothing to take back yet.', onUndo: undo,
    onToggleVfx: () => setCascoVfx(!vfxOn), onSpeedChange: setSpeed, chronicleOpen: chronicle, onToggleChronicle: () => setChronicle(!chronicle),
  };
  const hand = { state, viewerSeat: ME, legalActions, canAct, buildMode, onSetBuildMode: setBuildMode, onAct: act, onOpenTrade: () => { setBuildMode(null); setPanel('trade'); } };
  const playHint = () => { if (hint) act(hint); };

  const slot = (
    <div className="relative flex min-h-0 min-w-0 flex-1 flex-col" data-catan-board-slot>
      <CascoBoard
        {...board} {...effects} isPhone={isPhone} newlyBuilt={newlyBuilt} highlightedRoll={payingRoll(state)} coachHighlight={highlight} activePlayerColor={seatColor(state, ME)}
        clickableVertices={targets.clickableVertices} clickableEdges={targets.clickableEdges} clickableHexes={targets.clickableHexes} buildPreviewKind={targets.buildPreviewKind}
        onClickVertex={(v) => press(targets.onPickVertexAction(v))} onClickEdge={(e) => press(targets.onPickEdgeAction(e))} onClickHex={(h) => press(targets.onPickHexAction(h))}
      />
      <CascoCoachPill enabled winProb={odds} suggestions={canAct ? suggestions : []} modelLabel="Harbor heuristic" canApply={canAct} onApply={act} />
      <CascoChronicleDrawer open={chronicle} state={state} onClose={() => setChronicle(false)} />
      {box.error && <CatanErrorToast message={box.error} onDismiss={() => setBox({ ...box, error: null })} className="bottom-3" />}
    </div>
  );
  const overlays = (
    <>
      {(panel === 'trade' || panel === 'counter') && <CascoTradePanel key={panel} state={state} viewerSeat={ME} legalActions={legalActions} canAct={canAct} initialTab={panel === 'counter' ? 'counter' : 'maritime'} compact={isPhone} onAct={act} onClose={close} />}
      {panel === 'rules' && <CascoRulesModal onClose={close} />}
      {isPhone && panel === 'hand' && <CascoHandSheet {...hand} onClose={close} />}
      {isPhone && panel === 'build' && <CascoBuildSheet {...hand} onClose={close} />}
      {isPhone && panel === 'players' && <CascoPlayersSheet state={state} viewerSeat={ME} onClose={close} />}
    </>
  );
  const button = 'flex h-[42px] items-center justify-center gap-1.5 whitespace-nowrap px-3 text-[14.5px] font-semibold disabled:opacity-55 phone:h-11 phone:flex-1 phone:px-2 phone:text-[13px]';
  const brief = (
    <>
      <p className="text-[15.5px] leading-[20px]">{scenario.summary}</p>
      <p className="mt-2.5 flex gap-2 rounded-[4px] bg-[#1f5d78]/15 px-2.5 py-2 text-[15px] leading-[19px]" style={{ boxShadow: 'inset 3px 0 0 #1f5d78' }}><Lightbulb size={17} className="mt-px flex-none text-[#1f5d78]" />{scenario.coachingTip}</p>
    </>
  );

  if (isPhone) {
    return (
      <div data-catan-drill={scenario.id} className={`oak app-shell relative flex w-full overflow-hidden ${isLandscapePhone ? 'safe-left flex-row' : 'flex-col'}`}>
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <header className="iron safe-top flex-none"><div className="flex h-[50px] items-center gap-1 px-1.5">
            <button type="button" data-catan-drill-back onClick={onBack} aria-label="All lessons" className="brass-btn flex h-11 w-11 flex-none items-center justify-center"><ArrowLeft size={19} /></button>
            <button type="button" onClick={() => setBriefing(true)} className="min-w-0 flex-1 px-1 text-left leading-tight"><span className="block truncate font-display text-[13.5px] font-bold text-[#f3dda0]">{shortTitle(scenario)}</span><span className="block text-[12.5px] text-[#dcc899]">{progress}</span></button>
            <button type="button" data-catan-hint disabled={!canAct || !hint} onClick={playHint} aria-label="Show hint: play the demo step" className="gilt-btn flex h-11 w-11 flex-none items-center justify-center"><Lightbulb size={19} /></button>
            <button type="button" data-catan-drill-reset onClick={reset} aria-label="Reset drill" className="brass-btn flex h-11 w-11 flex-none items-center justify-center"><RotateCcw size={18} /></button>
            <button type="button" data-catan-drill-next onClick={onComplete} aria-label={isLast ? 'Mark complete and finish' : 'Mark complete and go to the next drill'} className={`${done ? 'gilt-btn' : 'brass-btn'} flex h-11 w-11 flex-none items-center justify-center`}><Check size={20} /></button>
            <button type="button" data-catan-tutorial-exit onClick={onExit} aria-label="Exit tutorial" className="brass-btn flex h-11 w-11 flex-none items-center justify-center"><X size={19} /></button>
          </div></header>
          <CascoMobileStageBar {...stage} />{slot}
        </div>
        <CascoMobileDock {...hand} watching={false} landscape={isLandscapePhone} openSheet={panel === 'counter' || panel === 'rules' ? null : panel} onOpenSheet={(sheet) => setPanel(sheet === 'tools' ? 'rules' : sheet)} onOpenChronicle={() => setChronicle(!chronicle)} />
        {overlays}
        {briefing && (
          <div className="absolute inset-0 z-[72] flex items-center justify-center bg-[#050302]/65 p-3"><section role="dialog" aria-modal="true" aria-label={shortTitle(scenario)} className="parchment a-rise scroll-brass max-h-full w-full max-w-[460px] overflow-y-auto rounded-[6px] p-4" style={{ border: '3px solid #8d6d30' }}><h2 className="font-display text-[18px] font-bold leading-[22px]">{shortTitle(scenario)}</h2><div className="rule-ink my-2" />{brief}<button type="button" data-catan-drill-begin onClick={() => setBriefing(false)} className="gilt-btn mt-3 h-[48px] w-full font-display text-[16px] font-bold">{step > 0 ? 'Back to the Drill' : 'Begin Drill'}</button></section></div>
        )}
      </div>
    );
  }
  return (
    <div data-catan-drill={scenario.id} className="oak app-shell relative flex w-full flex-col overflow-hidden">
      <header className="iron relative z-30 flex h-[56px] flex-none items-center gap-3 px-4">
        <button type="button" data-catan-drill-back onClick={onBack} className={`brass-btn ${button} !h-[36px]`}><ArrowLeft size={16} />All Lessons</button>
        <CascoCrestSvg size={42} className="flex-none" />
        <h1 className="min-w-0 flex-1 truncate font-display text-[18px] font-bold text-[#f3dda0]">{shortTitle(scenario)}</h1>
        <button type="button" onClick={() => setPanel('rules')} className={`brass-btn ${button} !h-[36px]`}>Rules</button>
        <button type="button" data-catan-tutorial-exit onClick={onExit} className={`brass-btn ${button} !h-[36px]`}><X size={16} />Exit Tutorial</button>
      </header>
      <div className="brass-rail flex-none" />
      <div className="flex min-h-0 flex-1">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <CascoStageBar {...stage} />
          <div className="flex min-h-0 flex-1">
            <aside aria-label="Lesson" className="parchment scroll-brass flex w-[292px] flex-none flex-col overflow-y-auto p-3.5 narrow:w-[264px] short:p-3" style={{ boxShadow: 'inset -3px 0 0 #8d6d30' }}>
              <div className="mb-2 flex items-center justify-between"><span className="font-display text-[15px] font-bold text-[#7a2c24]" role="status">{progress}</span><span className="flex gap-1" aria-hidden>{script.map((_, i) => <span key={i} className="h-[9px] w-[9px] rounded-full" style={{ background: i < step ? '#1f8f68' : i === step ? '#d9b563' : 'rgb(36 27 19 / .18)', boxShadow: '0 0 0 1px #5d4216' }} />)}</span></div>
              {brief}
              {!done && nextStep && <p className="mt-2.5 text-[14.5px] leading-[18px]"><b>Next:</b> {describeCatanAction(nextStep, state)}.</p>}
              <div className="mt-auto flex flex-col gap-1.5 pt-3">
                <button type="button" data-catan-hint disabled={!canAct || !hint} onClick={playHint} className={`brass-btn text-[#eadfc8] ${button}`}><Lightbulb size={17} />Show Hint / Play Demo Step</button>
                <button type="button" data-catan-drill-reset onClick={reset} className={`brass-btn text-[#eadfc8] ${button}`}><RotateCcw size={16} />Reset Drill</button>
                <button type="button" data-catan-drill-next onClick={onComplete} className={`${done ? 'gilt-btn' : 'brass-btn text-[#eadfc8]'} ${button} font-display`}><Check size={17} />{isLast ? 'Mark Complete & Finish' : 'Mark Complete & Next'}</button>
              </div>
            </aside>
            {slot}
          </div>
        </div>
        <CascoPlayersRail state={state} viewerSeat={ME} />
      </div>
      <div className="brass-rail flex-none" />
      <CascoHandDock {...hand} watching={false} onOpenChronicle={() => setChronicle(!chronicle)} />
      {overlays}
    </div>
  );
}

/* ------------------------------------ The list of lessons ------------------------------------ */

export default function CatanTutorialOverlay({ onExit }: { readonly onExit: () => void }) {
  const scenarios = useMemo(getAllCatanTutorialScenarios, []);
  const [completed, setCompleted] = useState<readonly string[]>(loadCatanTutorialProgress);
  const [openId, setOpenId] = useState<CatanTutorialScenarioId | null>(null);
  const index = scenarios.findIndex((s) => s.id === openId);
  const open = scenarios[index];
  useEscape(open ? () => undefined : onExit);
  const complete = () => {
    if (!open) return;
    const next = completed.includes(open.id) ? completed : [...completed, open.id];
    setCompleted(next);
    saveProgress(next);
    setOpenId(scenarios[index + 1]?.id ?? null);
  };
  const resumeAt = scenarios.find((s) => !completed.includes(s.id)) ?? scenarios[0]!;
  const finished = scenarios.filter((s) => completed.includes(s.id)).length;
  return (
    <div className="fixed inset-0 z-[95]" data-catan-tutorial={open ? 'drill' : 'hub'}>
      {open ? <Drill key={open.id} scenario={open} isLast={index === scenarios.length - 1} onComplete={complete} onBack={() => setOpenId(null)} onExit={onExit} /> : (
        <div className="oak app-shell safe-left safe-right flex w-full flex-col overflow-hidden">
          <header className="iron safe-top flex-none"><div className="flex h-[72px] items-center gap-3 px-5 phone:h-[54px] phone:px-2.5">
            <CascoCrestSvg size={46} className="flex-none phone:hidden" />
            <div className="min-w-0 flex-1"><h1 className="brass-text truncate font-display text-[25px] font-bold leading-[28px] phone:text-[17px] phone:leading-[20px]">Learn the Isles</h1><p className="text-[15.5px] italic leading-[18px] text-[#cdb98c] phone:text-[13px] phone:leading-[15px]">{finished} of {scenarios.length} drills complete</p></div>
            <button type="button" data-catan-tutorial-start onClick={() => setOpenId(resumeAt.id)} className="gilt-btn flex h-[42px] items-center gap-1 px-4 font-display text-[15px] font-bold phone:h-11 phone:px-3 phone:text-[13.5px]">{finished > 0 ? 'Continue' : 'Start'}<ChevronRight size={17} /></button>
            <button type="button" data-catan-tutorial-exit onClick={onExit} className="brass-btn flex h-[42px] items-center gap-1.5 px-3.5 text-[14.5px] font-semibold phone:h-11 phone:px-2.5"><X size={17} /><span className="phone:hidden">Exit Tutorial</span><span className="hidden phone:inline">Exit</span></button>
          </div></header>
          <div className="brass-rail flex-none" />
          <div className="scroll-brass safe-bottom min-h-0 flex-1 overflow-y-auto overscroll-contain">
            <div className="mx-auto grid max-w-[1240px] grid-cols-3 items-start gap-4 p-5 phone:grid-cols-1 phone:gap-2.5 phone:p-2.5 lying:grid-cols-2">
              {MODULES.map((m, n) => (
                <section key={m.id} aria-label={m.title} data-catan-module={m.id} className="parchment rounded-[6px] p-4 phone:p-3" style={{ border: '2.5px solid #8d6d30' }}>
                  <h2 className="flex items-center gap-2.5 font-display text-[18.5px] font-bold leading-[22px] phone:text-[16px]"><span className="num flex h-[28px] w-[34px] flex-none items-center justify-center rounded-[4px] bg-[#7a2c24] text-[14px] text-[#fff3d6]">M{n + 1}</span>{m.title}</h2>
                  <p className="mt-1.5 text-[15.5px] leading-[19px] text-[#55432f]">{m.note}</p>
                  <div className="rule-ink my-2.5" />
                  <ul className="flex flex-col gap-1.5">
                    {scenarios.filter((s) => s.module === m.id).map((s) => {
                      const on = completed.includes(s.id);
                      return <li key={s.id}><button type="button" data-catan-open-drill={s.id} onClick={() => setOpenId(s.id)} title={s.summary} className="flex min-h-[46px] w-full items-center gap-2.5 rounded-[5px] bg-white/35 px-2.5 py-1.5 text-left hover:bg-white/70" style={{ boxShadow: 'inset 0 0 0 1px rgb(90 62 28 / .5)' }}><span className="flex h-[22px] w-[22px] flex-none items-center justify-center rounded-full" style={on ? { background: '#1f6a55', color: '#dcffef' } : { boxShadow: 'inset 0 0 0 1.5px #8d6d30' }} role="img" aria-label={on ? 'Complete' : 'Not yet done'}>{on && <Check size={14} />}</span><span className="min-w-0 flex-1 text-[15.5px] font-semibold leading-[18px]">{shortTitle(s)}</span><ChevronRight size={17} className="flex-none text-[#7a2c24]" /></button></li>;
                    })}
                  </ul>
                </section>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
