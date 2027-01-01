/** Which lessons this browser has finished. It is the only thing a lesson writes outside its own memory. */
import type { StorageLike } from '../auth/wardGate';
import type { TutorialModuleId } from '../engine/tutorialScenarios';
import type { TutorialProgress } from './types';

export const TUTORIAL_PROGRESS_KEY = 'elder_seals.tutorial_progress.v1';
const MODULES: readonly TutorialModuleId[] = ['m1', 'm2', 'm3'];

export const EMPTY_PROGRESS: TutorialProgress = { version: 1, completedModules: [], completedSteps: [], lastSteps: {} };

function browserStorage(): StorageLike | null {
  try { return window.localStorage; } catch { return null; }
}

const strings = (value: unknown): string[] => (Array.isArray(value) ? [...new Set(value.filter((v): v is string => typeof v === 'string'))] : []);

/** Anything missing, damaged or from another version reads as a fresh start. */
export function loadTutorialProgress(storage: StorageLike | null = browserStorage()): TutorialProgress {
  try {
    const kept = JSON.parse(storage?.getItem(TUTORIAL_PROGRESS_KEY) ?? 'null') as Partial<Record<keyof TutorialProgress, unknown>> | null;
    if (kept === null || typeof kept !== 'object' || kept.version !== 1) return EMPTY_PROGRESS;
    const last = (typeof kept.lastSteps === 'object' && kept.lastSteps !== null ? kept.lastSteps : {}) as Record<string, unknown>;
    return {
      version: 1,
      completedModules: MODULES.filter((m) => strings(kept.completedModules).includes(m)),
      completedSteps: strings(kept.completedSteps),
      lastSteps: Object.fromEntries(MODULES.flatMap((m) => (typeof last[m] === 'string' ? [[m, last[m]]] : []))),
    };
  } catch {
    return EMPTY_PROGRESS;
  }
}

export function saveTutorialProgress(progress: TutorialProgress, storage: StorageLike | null = browserStorage()): void {
  try { storage?.setItem(TUTORIAL_PROGRESS_KEY, JSON.stringify(progress)); } catch { /* Private browsing or a full disk. The lesson goes on, and only its tick is lost. */ }
}

const withOne = <T,>(all: readonly T[], one: T): readonly T[] => (all.includes(one) ? all : [...all, one]);

export const visitStep = (p: TutorialProgress, module: TutorialModuleId, stepId: string): TutorialProgress => (p.lastSteps[module] === stepId ? p : { ...p, lastSteps: { ...p.lastSteps, [module]: stepId } });
export const completeStep = (p: TutorialProgress, stepId: string): TutorialProgress => (p.completedSteps.includes(stepId) ? p : { ...p, completedSteps: withOne(p.completedSteps, stepId) });
export const completeModule = (p: TutorialProgress, module: TutorialModuleId): TutorialProgress => (p.completedModules.includes(module) ? p : { ...p, completedModules: withOne(p.completedModules, module) });
