import { Bus, DoorOpen, Footprints, HandHelping, Hourglass, Lock, Sparkles, Stamp, Swords, Waypoints } from 'lucide-react';
import { useCallback, useEffect, type ComponentType } from 'react';
import type { ActionCategory, BlockedActionReason, LegalAction } from '../engine/types';

export interface PhaseCommand { readonly label: string; /** Fits across a phone. */ readonly brief: string; readonly note: string; readonly onRun: () => void }

export interface ActionDockProps {
  readonly legalActions: readonly LegalAction[];
  readonly blockedReasons: readonly BlockedActionReason[];
  readonly activeMode: ActionCategory | null;
  readonly onSelectMode: (category: ActionCategory) => void;
  /** Label for the role button, for example "Harpoon" or "Bend the Light". */
  readonly roleAbilityLabel?: string;
  /** What the investigator's role does on its own, shown when it offers no command. */
  readonly roleNote?: string;
  /** Replaces the commands with one prominent button in the Draw and Summoning phases. */
  readonly phaseCommand?: PhaseCommand | null;
  /** Shown in place of the commands while a prompt or a teammate holds the table. */
  readonly waiting?: string | null;
  readonly onReopenPrompt?: () => void;
  /** Silences the hotkeys under an open dialog. */
  readonly suspended?: boolean;
  /** Keeps one locked explanation open for inspection captures. */
  readonly pinnedTooltipCategory?: ActionCategory | null;
  /** Cards that could change hands right now. */
  readonly tradeCount?: number;
  /** An action is on its way to the host, so nothing here answers until it lands. */
  readonly busy?: boolean;
}

export interface DockButton {
  readonly category: ActionCategory;
  /** Categories this one button stands for, in priority order. */
  readonly covers: readonly ActionCategory[];
  readonly label: string;
  readonly hotkey: string;
  readonly Icon: ComponentType<{ size?: number }>;
}

export const DOCK_BUTTONS: readonly DockButton[] = [
  { category: 'walk', covers: ['walk'], label: 'Walk', hotkey: 'W', Icon: Footprints },
  { category: 'take_bus', covers: ['take_bus', 'correspondent_bus_hop'], label: 'Take Bus', hotkey: 'B', Icon: Bus },
  { category: 'use_gate', covers: ['use_gate'], label: 'Traverse Gate', hotkey: 'G', Icon: DoorOpen },
  { category: 'defeat_cultist', covers: ['defeat_cultist'], label: 'Defeat Cultist', hotkey: 'C', Icon: Swords },
  { category: 'defeat_shoggoth', covers: ['defeat_shoggoth'], label: 'Defeat Shoggoth', hotkey: 'S', Icon: Waypoints },
  { category: 'trade_clue', covers: ['trade_clue', 'trade_relic'], label: 'Share Card', hotkey: 'T', Icon: HandHelping },
  { category: 'seal_gate', covers: ['seal_gate'], label: 'Seal Gate', hotkey: 'L', Icon: Stamp },
  { category: 'role_ability', covers: ['role_ability'], label: 'Role Ability', hotkey: 'R', Icon: Sparkles },
  { category: 'end_actions', covers: ['end_actions'], label: 'End Actions', hotkey: 'E', Icon: Hourglass },
];

/** How many trades stand open, struck in gilt on the corner of a key so that it takes no room from the label. */
export function TradeCount({ count, className }: { count: number; className: string }) {
  return <span data-trade-count={count} title={`${count} card${count === 1 ? '' : 's'} can change hands here`} className={`num pointer-events-none absolute flex h-[16px] min-w-[16px] items-center justify-center rounded-full px-1 text-[11.5px] font-semibold leading-none text-[#221706] ${className}`} style={{ background: 'linear-gradient(180deg,#f6e0a0,#d0a850 55%,#9a7430)', boxShadow: '0 0 0 1px #3d2c0c, 0 1px 3px rgb(0 0 0 / .6)' }}>{count}</span>;
}

export function ActionDock({ legalActions, blockedReasons, activeMode, onSelectMode: select, roleAbilityLabel, roleNote, phaseCommand, waiting, onReopenPrompt, suspended = false, pinnedTooltipCategory, tradeCount = 0, busy = false }: ActionDockProps) {
  const onSelectMode = useCallback((category: ActionCategory) => { if (!busy) select(category); }, [busy, select]);
  const commanding = !waiting && !phaseCommand;
  const canTradeRelic = legalActions.some((a) => a.category === 'trade_relic');
  useEffect(() => {
    if (suspended || !commanding) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target instanceof HTMLElement && e.target.closest('input, textarea, select, [role=dialog]'))) return;
      const button = DOCK_BUTTONS.find((b) => b.hotkey === e.key.toUpperCase());
      if (button && legalActions.some((a) => button.covers.includes(a.category))) onSelectMode(button.category);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [legalActions, onSelectMode, suspended, commanding]);
  if (!commanding) {
    return (
      <div className="can-busy flex h-[42px] w-full flex-none items-center justify-center gap-4" role="toolbar" aria-label="Actions" aria-busy={busy || undefined}>
        {phaseCommand && !waiting ? (
          <>
            <button type="button" data-phase-command onClick={() => { if (!busy) phaseCommand.onRun(); }} className="gilt-btn a-beckon h-[42px] flex-none whitespace-nowrap px-9 narrow:px-6 font-display text-[17px] font-bold tracking-[.01em]">{phaseCommand.label}</button>
            <span className="min-w-0 text-[15px] italic leading-[17px] text-[#dcc899]">{phaseCommand.note}</span>
          </>
        ) : <span className="font-display text-[16px] font-semibold text-[#f3dda0]" role="status">{waiting}</span>}
        {onReopenPrompt && <button type="button" onClick={onReopenPrompt} className="gilt-btn h-9 px-4 text-[15px] font-semibold">Return to the Choice</button>}
        {canTradeRelic && <button type="button" onClick={() => onSelectMode('trade_clue')} className="brass-btn flex h-9 items-center gap-1.5 px-3 text-[14.5px] font-semibold"><HandHelping size={16} />Free Relic Trade</button>}
      </div>
    );
  }
  return (
    <div className="can-busy flex h-[42px] w-full flex-none items-center gap-1.5 narrow:gap-1" role="toolbar" aria-label="Actions" aria-busy={busy || undefined}>
      {DOCK_BUTTONS.map(({ category, covers, label, hotkey, Icon }, i) => {
        const legal = legalActions.filter((a) => covers.includes(a.category));
        const blocked = legal.length ? undefined : blockedReasons.find((b) => covers.includes(b.category));
        const locked = legal.length === 0;
        const cost = legal.length ? Math.min(...legal.map((a) => a.actionCost)) : null;
        const on = activeMode !== null && covers.includes(activeMode);
        const name = category === 'role_ability' ? roleAbilityLabel ?? label : label;
        const edge = i < 2 ? 'left-0' : i > 6 ? 'right-0' : 'left-1/2 -translate-x-1/2';
        const pinned = pinnedTooltipCategory !== undefined && pinnedTooltipCategory !== null && covers.includes(pinnedTooltipCategory);
        return (
          <div key={category} className="has-pop relative flex-auto">
            {/* aria-disabled rather than disabled: a locked action must still take focus to explain itself. */}
            <button
              type="button"
              aria-disabled={locked}
              aria-describedby={locked ? `why-${category}` : undefined}
              onClick={() => { if (!locked) onSelectMode(category); }}
              className={`${category === 'end_actions' && !locked ? 'gilt-btn' : 'brass-btn'} ${on ? 'is-on' : ''} flex h-[38px] w-full items-center justify-center gap-1.5 whitespace-nowrap px-2 text-[14px] font-semibold narrow:gap-1 narrow:px-1 narrow:text-[13.5px]`}
              style={locked ? { background: 'linear-gradient(180deg,#26231d,#191713)', color: '#9d937d', cursor: 'help' } : undefined}
              title={locked ? undefined : `${legal[0]!.summary} (${hotkey})`}
            >
              {locked ? <Lock size={14} /> : <Icon size={16} />}
              <span>{name}</span>
              {cost !== null && (cost > 1 || category === 'defeat_cultist' || category === 'defeat_shoggoth') && <span className="num rounded-[2px] bg-black/40 px-1 text-[11px] text-[#ffe08a]" title={`Costs ${cost} action${cost === 1 ? '' : 's'}`}>{cost}</span>}
              {category === 'trade_clue' && !locked && tradeCount > 0 && <TradeCount count={tradeCount} className="-right-[3px] -top-[6px]" />}
            </button>
            {locked && (
              <div id={`why-${category}`} role="tooltip" className={`popover parchment bottom-[48px] w-[300px] rounded-[3px] p-3 text-left ${edge} ${pinned ? 'is-pinned' : ''}`} style={{ border: '2px solid #b08a3f', boxShadow: '0 10px 30px rgb(0 0 0 / .75), 0 0 0 1px #241b13' }}>
                <div className="flex items-start gap-2"><Lock size={16} className="mt-0.5 flex-none text-[#8d2333]" /><div className="font-display text-[14.5px] font-bold leading-tight">{blocked?.title ?? `${name} is not available`}</div></div>
                <div className="rule-ink my-1.5" />
                <div className="text-[14.5px] leading-snug">{blocked?.explanation ?? (category === 'role_ability' && roleNote ? `Nothing to trigger here. This role works on its own: ${roleNote}` : 'It has no legal target right now.')}</div>
                {blocked && <div className="mt-1.5 text-[13px] font-medium italic leading-snug text-[#7a2c24]">{blocked.ruleSource}</div>}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
