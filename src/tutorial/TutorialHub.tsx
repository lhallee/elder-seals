import { ArrowLeft, Check, ChevronDown, Play, RotateCcw, ScrollText } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import type { TutorialModuleId } from '../engine/tutorialScenarios';
import type { PlayerCount } from '../engine/types';
import { Dialog } from '../ui/Dialog';
import { BottomSheet } from '../ui/MobileSheets';
import { usePhoneLayout } from '../ui/mobileViewport';
import { PartyToggle, StrategyCardsView } from './StrategyCardsView';
import { TUTORIAL_MODULES, TUTORIAL_STEPS, type TutorialModuleInfo } from './tutorialSteps';
import type { TutorialProgress, TutorialSessionRequest, TutorialStepDef } from './types';

export interface TutorialHubProps {
  readonly progress: TutorialProgress;
  readonly players?: PlayerCount;
  /** The module to lay open, such as the one just left. */
  readonly openModule?: TutorialModuleId;
  readonly onStart: (request: TutorialSessionRequest) => void;
  readonly onClose: () => void;
}

const DRILL_LETTER = ['A', 'B', 'C'];

/** A struck brass medal for each module, green with a tick once it is earned. */
function Medal({ numeral, done }: { numeral: string; done: boolean }) {
  return (
    <span className="relative flex h-[50px] w-[50px] flex-none items-center justify-center rounded-full font-display text-[18px] font-bold" style={done ? { background: 'radial-gradient(circle at 36% 28%,#7fd8b4,#2c8c6e 52%,#0f4434)', color: '#f0fff8', boxShadow: '0 0 0 2px #241b13, 0 0 0 4px #d9b563, 0 3px 7px rgb(40 24 6 / .5)' } : { background: 'radial-gradient(circle at 36% 28%,#fff0c0,#d9a94c 55%,#8a6226)', color: '#2b1a06', boxShadow: '0 0 0 2px #241b13, 0 0 0 4px #b89347, 0 3px 7px rgb(40 24 6 / .5)' }} aria-hidden>
      {done ? <Check size={25} strokeWidth={3.2} /> : numeral}
    </span>
  );
}

function StepRow({ step, label, done, onOpen }: { step: TutorialStepDef; label: string; done: boolean; onOpen: () => void }) {
  return (
    <li>
      <button type="button" data-tutorial-step={step.id} onClick={onOpen} className="group flex h-[32px] w-full items-center gap-2 rounded-[3px] px-2 text-left hover:bg-white/60 phone:h-11">
        <span className="num flex h-[20px] w-[20px] flex-none items-center justify-center rounded-full text-[12px] font-bold" style={done ? { background: '#1f6a55', color: '#f0fff8' } : { background: 'rgb(90 62 28 / .2)', color: '#3b2c18' }}>{done ? <Check size={13} strokeWidth={3.4} /> : label}</span>
        <span className="min-w-0 flex-1 truncate text-[15px] font-semibold">{step.title}</span>
        <Play size={12} fill="currentColor" className="flex-none text-[#7a2c24] opacity-0 group-hover:opacity-100 phone:opacity-70" />
      </button>
    </li>
  );
}

function ModuleCard({ info, progress, open, onToggle, onStart, extra, requestFor }: {
  info: TutorialModuleInfo; progress: TutorialProgress; open: boolean; onToggle: () => void; onStart: (request: TutorialSessionRequest) => void; extra?: ReactNode; requestFor: (step: TutorialStepDef) => TutorialSessionRequest;
}) {
  const steps = TUTORIAL_STEPS[info.id];
  const done = progress.completedModules.includes(info.id);
  const last = steps.find((s) => s.id === progress.lastSteps[info.id]);
  const resume = !done && last !== undefined && last.number > 1 ? last : undefined;
  const drills = info.id === 'm3';
  const label = done ? 'Replay' : resume ? 'Continue' : 'Start';
  return (
    <section data-tutorial-module={info.id} data-complete={done || undefined} className="rounded-[5px] px-3.5 py-3 text-[#241b13] phone:px-3 phone:py-2.5" style={{ background: 'linear-gradient(180deg,#fbf4e2,#ecdfc2)', boxShadow: `inset 0 0 0 1.5px ${done ? '#2c8c6e' : '#a37e38'}, 0 3px 9px rgb(50 30 8 / .3)` }}>
      <div className="flex items-center gap-3.5 phone:gap-3">
        <Medal numeral={info.numeral} done={done} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-x-2.5"><h3 className="font-display text-[18px] font-bold leading-[22px] phone:text-[16.5px] phone:leading-[20px]">{info.title}</h3><span className="whitespace-nowrap text-[14px] italic text-[#7a2c24]">{steps.length} {drills ? 'drills' : 'steps'}, about {info.minutes} min</span></div>
          <p className="text-[15px] leading-[18px] text-[#3b2c18] phone:text-[14px] phone:leading-[17px]">{info.blurb}</p>
        </div>
        <button type="button" data-tutorial-start={info.id} autoFocus={info.id === 'm1' && !done} onClick={() => onStart(requestFor(resume ?? steps[0]!))} className={`${done ? 'brass-btn' : 'gilt-btn'} flex h-10 flex-none items-center justify-center gap-1.5 whitespace-nowrap px-4 font-display text-[15px] font-bold phone:h-11 phone:px-3`}>{done ? <RotateCcw size={15} /> : <Play size={14} fill="currentColor" />}{label}</button>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2 pl-[64px] phone:pl-0">
        {extra}
        <button type="button" data-tutorial-steps={info.id} aria-expanded={open} onClick={onToggle} className="flex h-[28px] items-center gap-1 rounded-[3px] px-1.5 text-[14px] font-semibold text-[#4a3517] hover:bg-black/10 phone:h-11 phone:px-2">{drills ? 'Choose a drill' : resume ? `Steps, you reached ${resume.number}` : 'Choose a step'}<ChevronDown size={15} className="transition-transform" style={{ transform: open ? 'rotate(180deg)' : undefined }} /></button>
      </div>
      {open && <ol className="mt-1 grid grid-cols-2 gap-x-3 pl-[64px] phone:grid-cols-1 phone:pl-0 lying:grid-cols-2">{steps.map((s, i) => <StepRow key={s.id} step={s} label={drills ? DRILL_LETTER[i]! : String(s.number)} done={progress.completedSteps.includes(s.id)} onOpen={() => onStart(requestFor(s))} />)}</ol>}
    </section>
  );
}

/** Where every lesson starts. A dialog on the desktop, and a drawer on a phone. */
export function TutorialHub({ progress, players: seated = 2, openModule, onStart, onClose }: TutorialHubProps) {
  const { isPhone, isLandscapePhone } = usePhoneLayout();
  const [players, setPlayers] = useState<PlayerCount>(seated);
  const [open, setOpen] = useState<TutorialModuleId | null>(openModule ?? null);
  const [guide, setGuide] = useState(false);
  const requestFor = (step: TutorialStepDef): TutorialSessionRequest => (step.module === 'm3' ? { module: 'm3', players, drill: step.drill! } : { module: step.module, step: step.number });
  const earned = progress.completedModules.length;
  const back = <button type="button" data-tutorial-back onClick={() => setGuide(false)} className="brass-btn flex h-9 flex-none items-center gap-1.5 px-3 text-[14px] font-semibold text-[#eadfc8] phone:h-11"><ArrowLeft size={15} />Modules</button>;
  const body = guide ? <StrategyCardsView initialPlayers={players} onPractice={(n, drill) => onStart({ module: 'm3', players: n, drill })} /> : (
    <div className="space-y-3 phone:space-y-2.5">
      {TUTORIAL_MODULES.map((info) => (
        <ModuleCard
          key={info.id} info={info} progress={progress} open={open === info.id} onToggle={() => setOpen((now) => (now === info.id ? null : info.id))} onStart={onStart} requestFor={requestFor}
          extra={info.id === 'm3' && <><PartyToggle value={players} onChange={setPlayers} /><button type="button" data-open-strategy onClick={() => setGuide(true)} className="brass-btn flex h-9 items-center gap-1.5 whitespace-nowrap px-3 text-[14px] font-semibold phone:h-11"><ScrollText size={15} />Strategy Guide</button></>}
        />
      ))}
    </div>
  );
  const title = guide ? 'Strategy Guide' : 'Learn to Play';
  return (
    <div data-tutorial-hub-view={guide ? 'strategy' : 'modules'} className="fixed inset-0 z-[88]">
      {isPhone ? (
        <BottomSheet name="tutorial" title={title} landscape={isLandscapePhone} reach={82} onClose={onClose} aside={guide ? back : <span className="num font-semibold text-[#f3dda0]" data-tutorial-earned={earned}>{earned}/3 done</span>}>
          {guide ? <div className="parchment rounded-[6px] p-2.5">{body}</div> : <div className="pt-1">{body}</div>}
        </BottomSheet>
      ) : (
        <Dialog title={title} width={guide ? 1080 : 760} height={guide ? 700 : undefined} onClose={onClose} note={guide ? undefined : <span data-tutorial-earned={earned}>Lessons play on boards of their own and never touch your game or saves. <b>{earned} of 3 done.</b></span>} footer={guide ? back : undefined}>{body}</Dialog>
      )}
    </div>
  );
}
