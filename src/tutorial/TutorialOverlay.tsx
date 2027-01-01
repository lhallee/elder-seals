/**
 * The tutorial, whole. It lies over the lobby or a live table without touching either: its board runs on a transport
 * and a storage of its own, and records nothing. The live table stays connected beneath it throughout.
 */
import { ArrowRight, BellRing, Check, ChevronDown, Compass, Flag, LayoutList, LogOut, RotateCcw, ScrollText, SkipForward, Sparkles, StepBack, X } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react';
import { getModule3DrillScenarioId } from '../engine/tutorialScenarios';
import type { PlayerCount } from '../engine/types';
import { useGameController, type GameControllerViewModel, type UseGameControllerOptions } from '../state';
import { Dialog } from '../ui/Dialog';
import { LiveTabletop } from '../ui/LiveTabletop';
import { usePhoneLayout } from '../ui/mobileViewport';
import { PartyToggle, StrategyCardsView } from './StrategyCardsView';
import { TutorialHub } from './TutorialHub';
import { TutorialTransport, tutorialMemoryStorage, type TutorialScript } from './TutorialTransport';
import { remarkOn, type CoachReading, type CoachRemark } from './coachRemark';
import { completeModule, completeStep, loadTutorialProgress, saveTutorialProgress, visitStep } from './tutorialProgress';
import { DRILL_TURNS, LOSS_CONDITIONS, TUTORIAL_STEPS, goalsFor, nextRequest, stepOf } from './tutorialSteps';
import type { TutorialProgress, TutorialSessionRequest, TutorialStepDef } from './types';

type LessonRequest = Exclude<TutorialSessionRequest, { module: 'hub' }>;
type LiveTable = Pick<GameControllerViewModel, 'mode' | 'isMyTurn' | 'liveState' | 'roomStatus'>;

export interface TutorialOverlayProps {
  readonly request: TutorialSessionRequest;
  readonly onRequest: (request: TutorialSessionRequest) => void;
  readonly onExit: () => void;
  /** The table beneath, watched only for the moment it needs this player back. */
  readonly live: LiveTable;
}

function useProgress(): readonly [TutorialProgress, (change: (p: TutorialProgress) => TutorialProgress) => void] {
  const [progress, setProgress] = useState(loadTutorialProgress);
  const change = useCallback((make: (p: TutorialProgress) => TutorialProgress) => setProgress((p) => {
    const next = make(p);
    if (next !== p) saveTutorialProgress(next);
    return next;
  }), []);
  return [progress, change];
}

export default function TutorialOverlay({ request, onRequest, onExit, live }: TutorialOverlayProps) {
  const [progress, change] = useProgress();
  if (request.module === 'hub') return <TutorialHub progress={progress} onStart={onRequest} onClose={onExit} />;
  return <Lesson request={request} onRequest={onRequest} onExit={onExit} live={live} progress={progress} onProgress={change} />;
}

/* -------------------------------------- Watching the table -------------------------------------- */

/** What can change when a panel opens, a switch turns or the chart moves. */
const WATCHED = ['style', 'class', 'aria-pressed', 'aria-expanded', 'aria-selected', 'data-inspected', 'data-stage', 'data-ai-coach-toggle', 'title'];

/** Reads the table again after anything on it has changed, once a frame at most. Nothing runs while it is still. */
function useTableWatch(table: RefObject<HTMLElement | null>, read: () => void) {
  const latest = useRef(read);
  latest.current = read;
  useEffect(() => {
    const el = table.current!;
    let frame = 0;
    const soon = () => { if (frame === 0) frame = requestAnimationFrame(() => { frame = 0; latest.current(); }); };
    const observer = new MutationObserver(soon);
    observer.observe(el, { subtree: true, childList: true, attributes: true, attributeFilter: WATCHED });
    const settled = ['animationend', 'transitionend', 'scroll'] as const;
    for (const name of settled) el.addEventListener(name, soon, { capture: true, passive: true });
    window.addEventListener('resize', soon);
    soon();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      for (const name of settled) el.removeEventListener(name, soon, { capture: true });
      window.removeEventListener('resize', soon);
    };
  }, [table]);
  useLayoutEffect(() => { latest.current(); });
}

interface Ring { readonly x: number; readonly y: number; readonly w: number; readonly h: number }

/** The first target that is on screen with nothing lying over it. */
function findRing(table: HTMLElement, targets: readonly string[]): Ring | null {
  for (const selector of targets) {
    for (const el of table.querySelectorAll(selector)) {
      const box = el.getBoundingClientRect();
      const [cx, cy] = [box.left + box.width / 2, box.top + box.height / 2];
      if (box.width === 0 || cx < 0 || cy < 0 || cx > window.innerWidth || cy > window.innerHeight) continue;
      const hit = document.elementFromPoint(cx, cy);
      // A pawn or a token may stand on a place without hiding it. A card, a key or a window does.
      const standing = el instanceof SVGElement && hit instanceof SVGElement && el.closest('[data-board-slot]')?.contains(hit) && !hit.closest('button, [data-peek]');
      if (hit === null || !(el.contains(hit) || hit.contains(el) || standing)) continue;
      const pad = 5;
      const [left, top] = [Math.max(3, box.left - pad), Math.max(3, box.top - pad)];
      return { x: Math.round(left), y: Math.round(top), w: Math.round(Math.min(window.innerWidth - 3, box.right + pad) - left), h: Math.round(Math.min(window.innerHeight - 3, box.bottom + pad) - top) };
    }
  }
  return null;
}

const sameRing = (a: Ring | null, b: Ring | null) => a === b || (a !== null && b !== null && a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h);

/* ------------------------------------------- A lesson ------------------------------------------- */

const SANDBOX_NAME = 'Learner';
const DRILL_LETTER = ['A', 'B', 'C'];
const NO_PARTS: readonly number[] = [];

/** What the parts of a step come to so far. It belongs to one opening of one step, and the next begins afresh. */
interface Marks { readonly of: LessonRequest; readonly met: readonly number[] }

function scriptOf(step: TutorialStepDef): 'scenario' | TutorialScript {
  if (step.module === 'm3') return null;
  return step.goals.some((g) => g.until.kind === 'act') ? 'scenario' : [];
}

function Lesson({ request, onRequest, onExit, live, progress, onProgress }: { request: LessonRequest; onRequest: (request: TutorialSessionRequest) => void; onExit: () => void; live: LiveTable; progress: TutorialProgress; onProgress: (change: (p: TutorialProgress) => TutorialProgress) => void }) {
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  const step = stepOf(request);
  const scenarioId = step.scenarioId ?? (request.module === 'm3' ? getModule3DrillScenarioId(request.players, request.drill) : 'tutorial_m1_ui');
  const goals = useMemo(() => goalsFor(step, isPhone), [step, isPhone]);

  /* The sandbox. */
  const stage = useRef<TutorialTransport | null>(null);
  const [first] = useState(scenarioId);
  const options = useMemo<UseGameControllerOptions>(() => {
    const storage = tutorialMemoryStorage(browserPreferences());
    return {
      storage, disableTelemetry: true, autoJoinInvite: false, initialInviteSearch: '',
      createTransportOverride: ({ playerId }) => (stage.current = new TutorialTransport({ playerId, playerName: SANDBOX_NAME, scenarioId: first, storage: storage.local })),
    };
  }, [first]);
  const c = useGameController(options);
  const { playback, coach } = c;

  const [marks, setMarks] = useState<Marks>({ of: request, met: NO_PARTS });
  const met = marks.of === request ? marks.met : NO_PARTS;
  const asked = useRef({ request, goals, step });
  asked.current = { request, goals, step };
  const mark = useCallback((find: (met: readonly number[]) => readonly number[]) => setMarks((now) => {
    const { request: of } = asked.current;
    const before = now.of === of ? now.met : NO_PARTS;
    const after = find(before);
    return after === before && now.of === of ? now : { of, met: after };
  }), []);
  const meet = useCallback((i: number) => { if (i >= 0) mark((was) => (was.includes(i) ? was : [...was, i])); }, [mark]);

  const [exploring, setExploring] = useState(false);
  const [held, setHeld] = useState(false);
  const [hub, setHub] = useState(false);
  const [cards, setCards] = useState(false);
  const [checklist, setChecklist] = useState(false);
  const [unrolled, setUnrolled] = useState(false);
  /** The request whose board now lies on the table. Until they agree, nothing on it counts toward the new step. */
  const [laid, setLaid] = useState<LessonRequest | null>(null);

  /* The coach's word on each move. */
  const reading = useRef<CoachReading | null>(null);
  const moved = useRef<{ readonly action: Parameters<typeof remarkOn>[0]; readonly was: CoachReading } | null>(null);
  const [remark, setRemark] = useState<CoachRemark | null>(null);
  useEffect(() => {
    if (coach.winProb === null) return;
    const move = moved.current;
    moved.current = null;
    if (move) setRemark(remarkOn(move.action, move.was, coach.winProb));
    reading.current = { winProb: coach.winProb, suggestions: coach.suggestions };
  }, [coach.winProb, coach.suggestions]);

  useEffect(() => {
    c.startQuickSoloGame();
    return stage.current!.onSignal((signal) => {
      const { goals: parts, step: on } = asked.current;
      if (signal.kind !== 'pinged') setHeld(signal.kind === 'held');
      switch (signal.kind) {
        case 'acted': {
          moved.current = reading.current && { action: signal.action, was: reading.current };
          setRemark(null);
          if (signal.part === null) return;
          const acts = parts.flatMap((g, i) => (g.until.kind === 'act' ? [i] : []));
          meet(acts[signal.part] ?? -1);
          return;
        }
        case 'undone': {
          moved.current = null;
          setRemark(null);
          const taken = parts.findIndex((g) => g.until.kind === 'undo');
          // Where Undo is the lesson it counts. Elsewhere it gives back the last part played.
          if (taken >= 0) meet(taken);
          else mark((was) => { const last = [...was].reverse().find((i) => parts[i]?.until.kind === 'act'); return last === undefined || on.module === 'm3' ? was : was.filter((i) => i !== last); });
          return;
        }
        case 'previewed': meet(parts.findIndex((g) => g.until.kind === 'preview')); return;
        case 'pinged': meet(parts.findIndex((g) => g.until.kind === 'ping' && g.until.at === signal.at)); return;
        case 'loaded': case 'rewound':
          moved.current = null;
          reading.current = null;
          setRemark(null);
      }
    });
    // The sandbox opens once, and every later step is laid on the same table.
  }, []);

  useEffect(() => {
    stage.current!.present(scenarioId, scriptOf(step), { anyOrder: step.anyOrder });
    setLaid(request);
    playback.setPaused(false);
    setExploring(false);
    setHub(false);
    setCards(false);
    setChecklist(false);
    setUnrolled(false);
    onProgress((p) => visitStep(p, step.module, step.id));
  }, [request]);

  // The coach wakes for the drills and rests through the rules. In between, the switch is the player's.
  const { toggleEnabled } = coach;
  const coached = useRef(coach.enabled);
  coached.current = coach.enabled;
  useEffect(() => { if (coached.current !== (step.module === 'm3')) toggleEnabled(); }, [step.module, toggleEnabled]);

  useEffect(() => { if (!playback.isPlayingSequence) stage.current!.settlePreview(); }, [playback.isPlayingSequence]);

  /* Where the step stands. */
  const state = c.liveState;
  const over = state !== null && state.outcome.status !== 'ongoing';
  const played = state && stage.current ? state.turnNumber - stage.current.openingTurn : 0;
  const quiet = laid === request && !playback.inputsLocked && (state?.pendingPromptQueue.length ?? 0) === 0;
  const done = quiet && (step.module === 'm3' ? over || played >= DRILL_TURNS : goals.length > 0 && goals.every((_, i) => met.includes(i)));
  const current = goals.find((_, i) => !met.includes(i)) ?? null;
  useEffect(() => {
    if (!done) return;
    onProgress((p) => completeStep(p, step.id));
    if (step.module === 'm3') onProgress((p) => completeModule(p, 'm3'));
    if (step.id === 'm2.8') setChecklist(true);
  }, [done, step]);

  /* The ring, and whatever the step waits to see. */
  const table = useRef<HTMLDivElement>(null);
  const [ring, setRing] = useState<Ring | null>(null);
  const windowed = hub || cards || checklist;
  /** The part whose key was last brought into view. Once is enough, and after that the row is the player's to move. */
  const brought = useRef<unknown>(null);
  useTableWatch(table, () => {
    const el = table.current;
    if (!el || laid !== request) return;
    goals.forEach((g, i) => {
      if (met.includes(i) || (g.inOrder && goals.slice(0, i).some((_, j) => !met.includes(j)))) return;
      if (g.until.kind === 'see' && el.querySelector(isPhone ? g.until.phone : g.until.desktop)) meet(i);
      if (g.until.kind === 'gone' && !el.querySelector(g.until.selector)) meet(i);
    });
    const targets = windowed || done || current === null || playback.isPlayingSequence ? [] : isPhone ? current.phoneTargets : current.desktopTargets;
    const next = findRing(el, targets);
    if (next === null && targets.length > 0 && brought.current !== current) {
      const key = targets.map((t) => el.querySelector(`.thumb-row ${t}`)).find(Boolean);
      if (key) { brought.current = current; key.scrollIntoView({ inline: 'center', block: 'nearest' }); }
    }
    setRing((was) => (sameRing(was, next) ? was : next));
  });
  const onTap = (target: EventTarget) => goals.forEach((g, i) => { if (g.until.kind === 'tap' && target instanceof Element && target.closest(g.until.selector)) meet(i); });

  /* The strip on the stage. */
  const reset = () => { setMarks({ of: request, met: NO_PARTS }); setExploring(false); setUnrolled(false); stage.current!.resetStep(); playback.setPaused(false); };
  const next = nextRequest(request);
  const leave = () => { if (next) onRequest(next); else setHub(true); };
  const advance = () => { if (!next) onProgress((p) => completeModule(p, step.module)); setChecklist(false); leave(); };
  const explore = () => { stage.current!.setExploring(!exploring); setExploring(!exploring); setHeld(false); };
  const rewind = () => { stage.current!.rewindDrillStep(); playback.setPaused(false); };
  const waiting = (live.mode === 'online_host' || live.mode === 'online_guest') && live.liveState !== null && live.isMyTurn;

  const brief = request.module === 'm3' ? step.briefs![request.players] : null;
  const cue = over ? (state.outcome.status === 'won' ? 'The Gates hold, and the expedition is won. Play it again, or try another drill.' : 'The expedition is lost here. Rewind Drill Step and try another line.')
    : done ? step.takeaway
      : held && current ? `First, ${current.ask}. Free Explore or Skip Step lets you wander.`
        : current ? (isPhone ? current.phone : current.desktop)
          : brief ? (isPhone ? brief.phone : brief.desktop) : step.takeaway;
  const strip: StripProps = {
    badge: request.module === 'm3' ? `M3 · ${DRILL_LETTER[step.number - 1]} · ${request.players}P` : `${step.module.toUpperCase()} · ${step.number}/${TUTORIAL_STEPS[step.module].length}`,
    title: step.title, cue, takeaway: step.takeaway, tone: done ? 'done' : held && current ? 'held' : 'guide', remark: request.module === 'm3' && !over ? remark : null,
    parts: goals.length > 1 ? { met: goals.filter((_, i) => met.includes(i)).length, of: goals.length } : null,
    done, last: next === null, exploring, scripted: step.module !== 'm3',
    players: request.module === 'm3' ? request.players : null, onPlayers: (players) => { if (request.module === 'm3') onRequest({ ...request, players }); },
    preview: !done && goals.some((g) => g.until.kind === 'preview') ? () => { stage.current!.triggerPreviewBeat(); } : null,
    rewind: request.module === 'm3' ? { ready: (stage.current?.canRewind ?? false) && !playback.inputsLocked, run: rewind } : null,
    call: waiting ? live.roomStatus.roomCode ?? 'your room' : null,
    onNext: advance, onSkip: leave, onReset: reset, onExplore: explore, onModules: () => setHub(true), onCards: () => setCards(true), onExit,
  };

  const view = useMemo<GameControllerViewModel>(() => ({ ...c, lastError: c.lastError === TutorialTransport.HELD ? null : c.lastError, leaveRoom: onExit }), [c, onExit]);
  return (
    <div data-tutorial-overlay={step.id} data-tutorial-done={done || undefined} className="fixed inset-0 z-[60]" role="region" aria-label="Tutorial">
      <div ref={table} className="absolute inset-0" onClickCapture={(e) => onTap(e.target)}>
        {state && c.displaySnapshot && (
          <LiveTabletop
            controller={view} asleep={windowed} onOpenTutorial={(to) => { if (to.module === 'hub') setHub(true); else onRequest(to); }}
            lesson={{ stepId: step.id, strip: isPhone ? <PhoneStrip {...strip} landscape={isLandscapePhone} unrolled={unrolled} onUnroll={setUnrolled} /> : <DesktopStrip {...strip} />, veilAdvice: step.module === 'm3', onLeave: onExit }}
          />
        )}
      </div>
      {ring && <div data-tutorial-spotlight className="tutorial-ring" style={{ transform: `translate(${ring.x}px, ${ring.y}px)`, width: ring.w, height: ring.h }} aria-hidden />}
      {cards && request.module === 'm3' && <div className="absolute inset-0 z-[86]"><Dialog title="Strategy Cards" width={1080} height={700} onClose={() => setCards(false)}><StrategyCardsView initialPlayers={request.players} onPractice={(players, drill) => onRequest({ module: 'm3', players, drill })} /></Dialog></div>}
      {checklist && <div className="absolute inset-0 z-[86]"><LossChecklist onClose={() => setChecklist(false)} onFinish={advance} /></div>}
      {hub && <TutorialHub progress={progress} players={request.module === 'm3' ? request.players : state && state.investigators.length > 2 ? (state.investigators.length as PlayerCount) : 2} openModule={next === null && done ? undefined : step.module} onStart={onRequest} onClose={() => setHub(false)} />}
    </div>
  );
}

function browserPreferences() {
  try { return window.localStorage; } catch { return null; }
}

/** The 5 endings worth fearing, shown once the Summoning has been played. */
function LossChecklist({ onClose, onFinish }: { onClose: () => void; onFinish: () => void }) {
  return (
    <Dialog title="Five Ways to Lose" width={620} onClose={onClose} note="Any one of these ends the expedition at once." footer={<><button type="button" onClick={onClose} className="brass-btn h-11 px-5 text-[15px] font-semibold text-[#eadfc8]">Study the Board</button><button type="button" data-tutorial-finish onClick={onFinish} className="gilt-btn h-11 px-6 font-display text-[16px] font-bold">Finish Module 2</button></>}>
      <ol data-tutorial-losses className="grid gap-2">
        {LOSS_CONDITIONS.map((l, i) => (
          <li key={l.title} className="flex items-center gap-3 rounded-[4px] px-3 py-2" style={{ background: 'rgb(156 21 48 / .1)', boxShadow: 'inset 0 0 0 1px rgb(156 21 48 / .35)' }}>
            <span className="wax flex h-8 w-8 flex-none items-center justify-center rounded-full font-display text-[15px] font-bold text-[#ffe9d8]">{i + 1}</span>
            <span className="min-w-0 leading-tight"><b className="block font-display text-[16px] phone:text-[15px]">{l.title}</b><span className="block text-[15px] leading-[18px]">{l.text}</span></span>
          </li>
        ))}
      </ol>
    </Dialog>
  );
}

/* ------------------------------------------- The strip ------------------------------------------- */

interface StripProps {
  readonly badge: string;
  readonly title: string;
  readonly cue: string;
  readonly takeaway: string;
  readonly tone: 'guide' | 'held' | 'done';
  readonly remark: CoachRemark | null;
  readonly parts: { readonly met: number; readonly of: number } | null;
  readonly done: boolean;
  readonly last: boolean;
  readonly exploring: boolean;
  /** Follows a script, which Free Explore can lift. */
  readonly scripted: boolean;
  readonly players: PlayerCount | null;
  readonly onPlayers: (players: PlayerCount) => void;
  readonly preview: (() => void) | null;
  readonly rewind: { readonly ready: boolean; readonly run: () => void } | null;
  /** The live room now waiting on this player. */
  readonly call: string | null;
  readonly onNext: () => void;
  readonly onSkip: () => void;
  readonly onReset: () => void;
  readonly onExplore: () => void;
  readonly onModules: () => void;
  readonly onCards: () => void;
  readonly onExit: () => void;
}

const WASH: Readonly<Record<StripProps['tone'], string>> = {
  guide: 'linear-gradient(180deg,#33291a,#17120b)',
  held: 'linear-gradient(180deg,#4a3517,#21170a)',
  done: 'linear-gradient(180deg,#19503f,#0a1f19)',
};
const EDGE: Readonly<Record<StripProps['tone'], string>> = { guide: '#b89347', held: '#f0c060', done: '#54c8a0' };
const REMARK: Readonly<Record<CoachRemark['verdict'], { readonly background: string; readonly color: string; readonly boxShadow: string }>> = {
  strong: { background: '#123c2e', color: '#b6f5d8', boxShadow: 'inset 0 0 0 1px #3fa57f' },
  risky: { background: '#4a2c0b', color: '#ffdf9f', boxShadow: 'inset 0 0 0 1px #d18a2c' },
  fate: { background: '#2b2741', color: '#ded4ff', boxShadow: 'inset 0 0 0 1px #7a6bb5' },
};

function Badge({ text, done }: { text: string; done: boolean }) {
  return <span data-tutorial-badge className="num flex h-[22px] flex-none items-center gap-1 whitespace-nowrap rounded-[3px] px-2 text-[12.5px] font-bold phone:h-[19px] phone:px-1.5 phone:text-[11.5px]" style={done ? { background: 'linear-gradient(180deg,#a5f5d2,#3aa57f)', color: '#06251b', boxShadow: '0 0 0 1px #06251b' } : { background: 'linear-gradient(180deg,#f6e0a0,#c39a45)', color: '#221706', boxShadow: '0 0 0 1px #241706' }}>{done && <Check size={13} strokeWidth={3.4} />}{text}</span>;
}

function RemarkPill({ remark, short = false }: { remark: CoachRemark; short?: boolean }) {
  return <p data-tutorial-remark={remark.verdict} data-delta={remark.delta} title={remark.text} role="status" className={`flex min-w-0 items-start gap-1.5 rounded-[4px] font-semibold ${short ? 'px-1.5 py-px text-[12.5px] leading-[15px]' : 'px-2.5 py-[3px] text-[14.5px] leading-[18px]'}`} style={REMARK[remark.verdict]}><Compass size={short ? 13 : 15} className="mt-px flex-none" /><span className="line-clamp-2">{remark.text}</span></p>;
}

function ReturnPill({ room, onExit, tall = false }: { room: string; onExit: () => void; tall?: boolean }) {
  return <button type="button" data-tutorial-return-live onClick={onExit} className={`flex min-w-0 items-center justify-center gap-1.5 rounded-full font-bold text-[#221400] ${tall ? 'h-11 flex-1 px-2.5 text-left text-[13px] leading-[15px]' : 'h-[26px] flex-none whitespace-nowrap px-3.5 text-[14px]'}`} style={{ background: 'linear-gradient(180deg,#fff0b0,#ffc93f 55%,#d9931a)', boxShadow: '0 0 0 1.5px #241400, 0 0 0 3px #ffe9a0' }}><BellRing size={15} className="flex-none" /><span>Your turn in {room} — Return to Table</span></button>;
}

const nextLabel = (p: StripProps) => (p.last ? 'Finish Module' : p.scripted ? 'Next Step' : 'Next Drill');

/** The upper right corner of the desktop's stage keeps the table's own tools, so only the lower half of it is used. */
function DesktopStrip(p: StripProps) {
  const key = 'brass-btn flex h-[32px] flex-none items-center gap-1.5 whitespace-nowrap px-2.5 text-[13.5px] font-semibold narrow:gap-1 narrow:px-2 narrow:text-[13px]';
  const gilt = 'gilt-btn flex h-[32px] flex-none items-center gap-1.5 whitespace-nowrap px-3.5 font-display text-[14px] font-bold narrow:px-2.5 narrow:text-[13px]';
  return (
    <section data-tutorial-bar data-tone={p.tone} aria-label="Tutorial step" className="absolute inset-0 flex items-stretch gap-4 px-4 narrow:gap-3 narrow:px-3" style={{ background: WASH[p.tone], boxShadow: `inset 0 -3px 0 ${EDGE[p.tone]}` }}>
      <div className="flex min-w-0 flex-1 flex-col justify-center pb-[3px]">
        <div className="flex min-w-0 items-center gap-2.5">
          <Badge text={p.badge} done={p.done} />
          <h2 className="min-w-0 truncate font-display text-[18px] font-bold leading-[24px] text-[#f8e9c4] narrow:text-[16px]" title={p.title}>{p.title}</h2>
          {p.players !== null && <PartyToggle slim value={p.players} onChange={p.onPlayers} />}
          {p.parts && !p.done && <span data-tutorial-parts={p.parts.met} role="img" aria-label={`${p.parts.met} of ${p.parts.of} parts done`} className="flex flex-none gap-[5px]">{Array.from({ length: p.parts.of }, (_, i) => <span key={i} className="h-[9px] w-[9px] rotate-45" style={i < p.parts!.met ? { background: '#7fe0b4', boxShadow: '0 0 0 1px #0c3a2a' } : { background: '#2a2113', boxShadow: '0 0 0 1px #b89347' }} />)}</span>}
          {p.call && <ReturnPill room={p.call} onExit={p.onExit} />}
        </div>
        <div className="mt-[3px]">{p.remark ? <RemarkPill remark={p.remark} /> : <p data-tutorial-cue role="status" title={p.cue} className="line-clamp-2 text-[15.5px] leading-[19px] narrow:line-clamp-3 narrow:text-[14.5px] narrow:leading-[17px]" style={{ color: p.tone === 'done' ? '#d5ffec' : p.tone === 'held' ? '#ffe3a0' : '#eadbb4' }}>{p.cue}</p>}</div>
      </div>
      <div className={`flex flex-none items-end justify-end gap-1.5 pb-[9px] narrow:gap-1 short:pb-[8px] ${p.rewind ? 'w-[556px] narrow:w-[470px]' : 'w-[470px] narrow:w-[446px]'}`} role="group" aria-label="Lesson controls">
        {p.done ? <button type="button" data-tutorial-next onClick={p.onNext} className={`${gilt} a-beckon`}>{nextLabel(p)}{p.last ? <Flag size={14} /> : <ArrowRight size={15} />}</button>
          : p.preview ? <button type="button" data-tutorial-preview onClick={p.preview} className={gilt}><Sparkles size={14} />Preview Beat</button>
            : p.rewind ? <button type="button" data-tutorial-rewind disabled={!p.rewind.ready} onClick={p.rewind.run} title="Take back the last move, even past a roll" className={`${key} disabled:opacity-45`}><StepBack size={14} />Rewind<span className="narrow:hidden"> Drill Step</span></button>
              : <button type="button" data-tutorial-explore aria-pressed={p.exploring} onClick={p.onExplore} title="Play any legal move" className={`${key} ${p.exploring ? 'is-on' : ''}`}><Compass size={14} />Free Explore</button>}
        {p.rewind && p.done && <button type="button" data-tutorial-rewind disabled={!p.rewind.ready} onClick={p.rewind.run} aria-label="Rewind Drill Step" title="Rewind Drill Step" className={`${key} disabled:opacity-45`}><StepBack size={14} /></button>}
        {p.players !== null && <button type="button" data-tutorial-cards onClick={p.onCards} title="Strategy Cards" className={key}><ScrollText size={14} />Cards</button>}
        <button type="button" data-tutorial-reset onClick={p.onReset} aria-label="Reset Step" title="Reset Step" className={key}><RotateCcw size={14} />Reset</button>
        <button type="button" data-tutorial-skip onClick={p.onSkip} aria-label="Skip Step" title="Skip Step" className={key}><SkipForward size={14} />Skip</button>
        <button type="button" data-tutorial-hub onClick={p.onModules} className={key}><LayoutList size={14} /><span className={p.players !== null ? 'narrow:sr-only' : undefined}>Modules</span></button>
        <button type="button" data-tutorial-exit onClick={p.onExit} aria-label="Exit the tutorial" title="Exit the tutorial" className={key}><LogOut size={14} />Exit</button>
      </div>
    </section>
  );
}

/** A phone's strip says the one thing to do. Tapping the words unrolls the rest over the chart, which stays where it was. */
function PhoneStrip({ landscape, unrolled, onUnroll, ...p }: StripProps & { landscape: boolean; unrolled: boolean; onUnroll: (open: boolean) => void }) {
  const lead = 'flex h-11 flex-none flex-col items-center justify-center gap-px px-2 text-[12.5px] font-bold leading-[13px]';
  const row = 'flex h-11 items-center justify-center gap-1.5 whitespace-nowrap text-[14px] font-semibold';
  const from = (run: () => void): (() => void) => () => { onUnroll(false); run(); };
  const main: ReactNode = p.done ? <button type="button" data-tutorial-next onClick={p.onNext} className={`gilt-btn ${lead} min-w-[58px]`}>{p.last ? <Flag size={17} /> : <ArrowRight size={18} />}{p.last ? 'Finish' : 'Next'}</button>
    : p.preview ? <button type="button" data-tutorial-preview onClick={p.preview} className={`gilt-btn ${lead}`}><Sparkles size={17} />Preview</button>
      : p.rewind?.ready ? <button type="button" data-tutorial-rewind onClick={p.rewind.run} aria-label="Rewind Drill Step" className={`brass-btn ${lead}`}><StepBack size={17} />Rewind</button>
        : <button type="button" data-tutorial-skip onClick={p.onSkip} aria-label="Skip Step" className={`brass-btn ${lead}`}><SkipForward size={17} />Skip</button>;
  return (
    <section data-tutorial-bar data-tone={p.tone} aria-label="Tutorial step" className="flex min-w-0 flex-1 items-center gap-1.5 self-stretch">
      <button type="button" data-tutorial-more aria-expanded={unrolled} aria-label={`${p.title}. ${p.cue} ${unrolled ? 'Roll up' : 'Read more'}`} onClick={() => onUnroll(!unrolled)} className={`flex flex-col justify-center overflow-hidden text-left ${p.call ? 'w-11 flex-none items-center' : 'min-w-0 flex-1'} ${landscape ? 'h-[50px]' : 'h-[68px]'}`}>
        {p.call ? <><Badge text={p.badge.split(' · ')[0]!} done={p.done} /><ChevronDown size={18} className="text-[#f3dda0]" /></> : (
          <>
            <span className="flex w-full min-w-0 items-center gap-1.5"><Badge text={p.badge} done={p.done} /><span className="min-w-0 flex-1 truncate font-display text-[13.5px] font-bold leading-[18px] text-[#f8e9c4]">{p.title}</span><ChevronDown size={16} className="flex-none text-[#f3dda0] transition-transform" style={{ transform: unrolled ? 'rotate(180deg)' : undefined }} /></span>
            {p.remark ? <span className="mt-px block w-full"><RemarkPill short remark={p.remark} /></span> : <span data-tutorial-cue className={`mt-px text-[13px] leading-[15px] ${landscape ? 'line-clamp-2' : 'line-clamp-3'}`} style={{ color: p.tone === 'done' ? '#d5ffec' : p.tone === 'held' ? '#ffe3a0' : '#eadbb4' }}>{p.cue}</span>}
          </>
        )}
      </button>
      {p.call && <ReturnPill tall room={p.call} onExit={p.onExit} />}
      {main}
      {unrolled && (
        <div data-tutorial-read className="parchment a-stage scroll-brass absolute inset-x-2 top-full z-30 mt-1.5 max-h-[62dvh] overflow-y-auto overscroll-contain rounded-[6px] p-3 lying:max-h-[calc(100dvh-112px)] lying:p-2.5" style={{ border: `2px solid ${p.done ? '#2c8c6e' : '#8d6d30'}`, boxShadow: '0 12px 30px rgb(0 0 0 / .75)' }}>
          <div className="flex items-start gap-2"><h2 className="min-w-0 flex-1 font-display text-[16.5px] font-bold leading-[20px]">{p.title}</h2><button type="button" onClick={() => onUnroll(false)} aria-label="Roll up" className="-mr-1.5 -mt-2 flex h-11 w-11 flex-none items-center justify-center rounded active:bg-black/10"><X size={20} /></button></div>
          <p className="text-[15px] leading-[19px]">{p.cue}</p>
          {p.remark && <div className="mt-1.5"><RemarkPill remark={p.remark} /></div>}
          {!p.done && p.takeaway !== p.cue && <p className="mt-1.5 text-[14.5px] italic leading-[18px] text-[#5b2013]">{p.takeaway}</p>}
          {p.players !== null && <div className="mt-2 flex items-center gap-2"><PartyToggle value={p.players} onChange={p.onPlayers} /><button type="button" data-tutorial-cards onClick={from(p.onCards)} className={`brass-btn ${row} min-w-0 flex-1 px-2 text-[#eadfc8]`}><ScrollText size={16} />Strategy Cards</button></div>}
          <div className="mt-2 grid grid-cols-2 gap-1.5 text-[#eadfc8] lying:grid-cols-5">
            <button type="button" data-tutorial-reset onClick={p.onReset} className={`brass-btn ${row}`}><RotateCcw size={16} />Reset Step</button>
            {p.scripted ? <button type="button" data-tutorial-explore aria-pressed={p.exploring} onClick={p.onExplore} className={`brass-btn ${row} ${p.exploring ? 'is-on' : ''}`}><Compass size={16} />Free Explore</button>
              : <button type="button" data-tutorial-skip onClick={from(p.onSkip)} className={`brass-btn ${row}`}><SkipForward size={16} />Skip Drill</button>}
            {p.scripted && <button type="button" data-tutorial-skip onClick={from(p.onSkip)} className={`brass-btn ${row}`}><SkipForward size={16} />Skip Step</button>}
            <button type="button" data-tutorial-hub onClick={from(p.onModules)} className={`brass-btn ${row}`}><LayoutList size={16} />Modules</button>
            <button type="button" data-tutorial-exit onClick={p.onExit} className={`brass-btn ${row} ${p.scripted ? 'col-span-2 lying:col-span-1' : ''}`}><LogOut size={16} />Exit</button>
          </div>
        </div>
      )}
    </section>
  );
}
