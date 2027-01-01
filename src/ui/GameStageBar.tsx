import { Eye, ScrollText, Undo2 } from 'lucide-react';
import type { ReactNode } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import type { InvestigatorId } from '../engine/types';
import type { PlaybackSpeed } from '../state/playback';
import { EventTheater, SpeedToggle, type EventTheaterProps } from './EventTheater';

/** A pause before a mistake that no undo can take back. */
export interface StageGuard {
  readonly art: ReactNode;
  readonly title: string;
  readonly text: string;
  readonly confirmLabel: string;
  readonly cancelLabel: string;
  readonly onConfirm: () => void;
}

export interface GameStageBarProps {
  /** Events now playing. They outrank everything else on the stage. */
  readonly theater: EventTheaterProps | null;
  readonly guard: StageGuard | null;
  readonly onCancelGuard: () => void;
  /** A prompt answered in one click, or a teammate's prompt being waited on. */
  readonly prompt: ReactNode;
  readonly actorId: InvestigatorId;
  readonly actorInsane: boolean;
  readonly heading: string;
  readonly hint: string;
  readonly canUndo: boolean;
  readonly undoBlockedReason: string | null;
  /** Holds the blocked reason open after a Ctrl+Z that could not run. */
  readonly undoNudged: boolean;
  readonly onUndo: () => void;
  readonly lensOn: boolean;
  readonly onToggleLens: () => void;
  readonly speed: PlaybackSpeed;
  readonly onSpeedChange: (speed: PlaybackSpeed) => void;
  readonly chronicleOpen: boolean;
  readonly onToggleChronicle: () => void;
  /** A watcher has nothing to take back, so Undo is not offered at all. */
  readonly watching?: boolean;
  /** A lesson's own strip. It stands in for the guide, and gives way to everything else as the guide does. */
  readonly tutorial?: ReactNode;
}

const tool = 'brass-btn flex h-[34px] items-center gap-1.5 whitespace-nowrap px-2.5 text-[14px] font-semibold narrow:px-2 narrow:text-[13.5px]';

function GuardStrip({ guard, onCancel }: { guard: StageGuard; onCancel: () => void }) {
  return (
    <section role="alertdialog" aria-label={guard.title} data-guard className="a-stage absolute inset-0 flex items-center gap-4 px-5 narrow:gap-3 narrow:px-3" style={{ background: 'linear-gradient(180deg,#4b1a3c,#1d0a1b)', boxShadow: 'inset 0 -3px 0 #de4c60' }}>
      <div className="flex w-[76px] flex-none justify-center">{guard.art}</div>
      <div className="min-w-0 flex-1"><h2 className="font-display text-[19px] font-bold leading-[22px] text-[#ffd9e2] narrow:text-[17px]">{guard.title}</h2><p className="mt-0.5 text-[15.5px] leading-[18px] text-[#f1e6cc]">{guard.text}</p></div>
      <div className="flex flex-none gap-2.5">
        <button type="button" data-guard-confirm onClick={guard.onConfirm} className="brass-btn h-[42px] whitespace-nowrap px-4 text-[15px] font-semibold">{guard.confirmLabel}</button>
        <button type="button" data-guard-cancel autoFocus onClick={onCancel} className="gilt-btn h-[42px] whitespace-nowrap px-5 text-[15px] font-semibold">{guard.cancelLabel}</button>
      </div>
    </section>
  );
}

/**
 * The one place game moments are announced. It holds a single height in every phase, and
 * everything it shows is laid over that slot, so the board beneath can never move.
 */
export function GameStageBar(p: GameStageBarProps) {
  const mode = p.theater ? 'theater' : p.guard ? 'guard' : p.prompt ? 'prompt' : p.tutorial ? 'tutorial' : 'guide';
  const taught = mode === 'tutorial';
  const idle = mode === 'guide' || taught;
  return (
    <div data-stage={mode} className="iron relative z-20 h-[96px] w-full flex-none short:h-[88px]" style={{ boxShadow: '0 6px 16px rgb(0 0 0 / .45)' }}>
      <div inert={!idle} className="absolute inset-0 flex items-center gap-3.5 px-5 transition-opacity duration-300 narrow:gap-2.5 narrow:px-3" style={{ opacity: idle ? 1 : 0, boxShadow: 'inset 0 -2px 0 rgb(184 147 71 / .55)' }}>
        {p.tutorial}
        {!p.tutorial && <InvestigatorPawnSvg id={p.actorId} isInsane={p.actorInsane} size={56} className="flex-none" />}
        {!p.tutorial && <div className="min-w-0 flex-1" role="status">
          <div className="truncate font-display text-[17.5px] font-bold leading-[22px] text-[#f8e9c4] narrow:text-[16px]">{p.heading}</div>
          <div className="line-clamp-2 text-[15.5px] leading-[18px] text-[#dcc899] narrow:text-[14.5px] narrow:leading-[17px]">{p.hint}</div>
        </div>}
        {/* A lesson keeps the same tools in reach, in the corner its strip leaves for them. */}
        <div className={p.tutorial ? 'absolute right-4 top-[9px] flex items-center gap-1.5 narrow:right-3 narrow:gap-1 short:top-[7px]' : 'flex flex-none items-center gap-2 narrow:gap-1.5'} role="group" aria-label="Table tools">
          {!p.watching && <div className="has-pop relative">
            {/* aria-disabled, so the button can still be focused to say why it is locked. */}
            <button type="button" data-undo aria-disabled={!p.canUndo} aria-describedby={p.canUndo ? undefined : 'undo-why'} title={p.canUndo ? 'Take back the last action (Ctrl+Z)' : undefined} onClick={() => { if (p.canUndo) p.onUndo(); }} className={tool} style={p.canUndo ? undefined : { background: 'linear-gradient(180deg,#26231d,#191713)', color: '#8f8570', cursor: 'help' }}><Undo2 size={16} />Undo</button>
            {!p.canUndo && p.undoBlockedReason && (
              <div id="undo-why" role="tooltip" className={`popover parchment left-1/2 top-[42px] w-max max-w-[250px] -translate-x-1/2 rounded-[3px] px-3 py-2 text-left text-[14.5px] font-semibold leading-[18px] ${p.undoNudged && idle ? 'is-pinned' : ''}`} style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .7)' }}>{p.undoBlockedReason}</div>
            )}
          </div>}
          <button type="button" data-lens-toggle aria-pressed={p.lensOn} onClick={p.onToggleLens} title="Light every danger on the map (V, or hold Alt)" className={`${tool} ${p.lensOn ? 'is-on' : ''}`}><Eye size={16} />Threat Lens</button>
          <SpeedToggle speed={p.speed} onChange={p.onSpeedChange} />
          <button type="button" data-chronicle-toggle aria-pressed={p.chronicleOpen} onClick={p.onToggleChronicle} className={`${tool} ${p.chronicleOpen ? 'is-on' : ''}`}><ScrollText size={15} />Chronicle</button>
        </div>
      </div>
      {mode === 'theater' && p.theater && <EventTheater {...p.theater} />}
      {mode === 'guard' && p.guard && <GuardStrip guard={p.guard} onCancel={p.onCancelGuard} />}
      {mode === 'prompt' && p.prompt}
    </div>
  );
}
