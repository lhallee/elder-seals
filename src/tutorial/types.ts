import type { ReactNode } from 'react';
import type { LocationId, PlayerCount } from '../engine/types';
import type { TutorialDrillKind, TutorialModuleId, TutorialScenarioId } from '../engine/tutorialScenarios';

/* ------------------------------------- Strategy cards ------------------------------------- */

export type StrategyVerdict = 'wins' | 'risky' | 'dooms';

export interface StrategyCard {
  readonly id: string;
  readonly playerCount: 2 | 3 | 4;
  readonly verdict: StrategyVerdict;
  /** At most 48 characters. */
  readonly headline: string;
  /** One sentence on what happens on the board. */
  readonly takeaway: string;
  /** The measured effect, kept short. */
  readonly statBadge: string;
  /** Which model and how many games the number comes from. */
  readonly evidenceNote: string;
  readonly practiceDrillId?: TutorialDrillKind;
}

export interface StrategyCardDeckV2 {
  readonly schemaVersion: 1;
  readonly generatedFrom: string;
  readonly generatedAt: string;
  readonly cards: readonly StrategyCard[];
}

/* ----------------------------------------- Lessons ----------------------------------------- */

/** What an entry point asks for: the hub, one step of a scripted module, or one drill at one party size. */
export type TutorialSessionRequest =
  | { readonly module: 'hub' }
  | { readonly module: 'm1' | 'm2'; readonly step: number }
  | { readonly module: 'm3'; readonly players: PlayerCount; readonly drill: TutorialDrillKind };

/** How the runner knows that one part of a step has been done. */
export type TutorialTrigger =
  /** Something is on screen that only this part of the step brings up. */
  | { readonly kind: 'see'; readonly desktop: string; readonly phone: string }
  /** The same thing has been put away again. */
  | { readonly kind: 'gone'; readonly selector: string }
  | { readonly kind: 'tap'; readonly selector: string }
  /** The next action in the step's script has been played. */
  | { readonly kind: 'act' }
  | { readonly kind: 'undo' }
  | { readonly kind: 'ping'; readonly at: LocationId }
  /** The sample beat has run to its end. */
  | { readonly kind: 'preview' };

export interface TutorialGoal {
  readonly until: TutorialTrigger;
  /** What to do, for a mouse and keyboard. */
  readonly desktop: string;
  /** What to do, for a thumb. */
  readonly phone: string;
  /** Finishes "First, ..." when the player tries something else. */
  readonly ask: string;
  /** Where the brass ring goes. The first of these that can be seen takes it. */
  readonly desktopTargets: readonly string[];
  readonly phoneTargets: readonly string[];
  /** Counts only once everything before it is done. */
  readonly inOrder?: boolean;
  /** Asked of a phone alone. */
  readonly phoneOnly?: boolean;
}

export interface TutorialStepDef {
  readonly id: string;
  readonly module: TutorialModuleId;
  /** 1-based place in its module. */
  readonly number: number;
  readonly title: string;
  readonly takeaway: string;
  readonly goals: readonly TutorialGoal[];
  /** The board the step is played on. A drill picks its own by party size. */
  readonly scenarioId: TutorialScenarioId | null;
  /** The script may be played in any order. */
  readonly anyOrder?: boolean;
  readonly drill?: TutorialDrillKind;
  /** A drill's own opening words, by party size. */
  readonly briefs?: Readonly<Record<PlayerCount, { readonly desktop: string; readonly phone: string }>>;
}

export interface TutorialProgress {
  readonly version: 1;
  readonly completedModules: readonly TutorialModuleId[];
  readonly completedSteps: readonly string[];
  /** The step last opened in each module. */
  readonly lastSteps: Readonly<Partial<Record<TutorialModuleId, string>>>;
}

/** What a sandbox hands to the table it runs on. */
export interface TutorialTable {
  /** The step now on the table. A card left open on the chart closes when it changes. */
  readonly stepId: string;
  /** Takes the stage whenever no event, warning or prompt needs it. */
  readonly strip: ReactNode;
  /** The coach keeps its advice to itself until asked. */
  readonly veilAdvice: boolean;
  readonly onLeave: () => void;
}
