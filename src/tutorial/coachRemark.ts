/** What the coach has to say about a move just made, from its own readings before and after. */
import type { GameAction } from '../engine/types';
import { canonicalActionKey } from '../net';
import type { CoachSuggestion } from '../state';

export interface CoachReading {
  readonly winProb: number;
  readonly suggestions: readonly CoachSuggestion[];
}

export interface CoachRemark {
  /** `fate` is a move no one chose, such as drawing cards. It earns neither praise nor blame. */
  readonly verdict: 'strong' | 'risky' | 'fate';
  readonly before: number;
  readonly after: number;
  /** Change in percentage points, as the two figures shown differ. */
  readonly delta: number;
  readonly text: string;
}

const FORCED: readonly GameAction['type'][] = ['advance_draw', 'advance_summon'];
/** Long odds move by tenths, and whole numbers would hide it. */
const LONG_ODDS = 0.1;

export function remarkOn(action: GameAction, was: CoachReading, winProb: number): CoachRemark {
  const scale = Math.min(was.winProb, winProb) < LONG_ODDS ? 10 : 1;
  const percent = (p: number) => Math.round(Math.max(0, Math.min(1, p)) * 100 * scale) / scale;
  const [before, after] = [percent(was.winProb), percent(winProb)];
  const delta = Math.round((after - before) * scale) / scale;
  const top = was.suggestions[0];
  const agreed = top !== undefined && canonicalActionKey(top.action) === canonicalActionKey(action);
  const odds = `Win Prob ${before}% → ${after}% (${delta < 0 ? '-' : '+'}${Math.abs(delta)}pp)`;
  if (FORCED.includes(action.type)) return { verdict: 'fate', before, after, delta, text: `The cards fell — ${odds}.` };
  if (agreed) return { verdict: 'strong', before, after, delta, text: `Strong line — ${odds}. Matches Coach #1${delta < 0 ? ', and luck ran against it' : ''}.` };
  if (delta >= 0) return { verdict: 'strong', before, after, delta, text: `Strong line — ${odds}.` };
  return { verdict: 'risky', before, after, delta, text: `Risky line — ${odds}.${top ? ` Coach preferred ${top.label}.` : ''}` };
}
