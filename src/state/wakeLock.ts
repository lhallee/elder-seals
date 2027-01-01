/**
 * Phone & Desktop Screen Wake Lock controller (`navigator.wakeLock`) for Elder Seals.
 *
 * Keeps the screen awake during active tabletop sessions on mobile phones so
 * friends do not get dimmed out mid-turn, auto-reacquires on `visibilitychange`
 * when returning to the foreground, persists preference safely in `localStorage`,
 * and silently no-ops where unsupported.
 */

import type { StorageLike } from '../auth/wardGate';
import { safeStorageSetItem } from '../net/storage';

export const WAKE_LOCK_STORAGE_KEY = 'elder_seals.wake_lock.v1';

export interface WakeLockSentinelLike {
  readonly released: boolean;
  release(): Promise<void>;
  addEventListener?(type: 'release', listener: () => void): void;
  removeEventListener?(type: 'release', listener: () => void): void;
}

export interface WakeLockNavigatorLike {
  readonly wakeLock?: {
    request(type: 'screen'): Promise<WakeLockSentinelLike>;
  };
  readonly maxTouchPoints?: number;
}

export interface WakeLockDocumentLike {
  readonly visibilityState: string;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export interface ScreenWakeLockState {
  readonly supported: boolean;
  readonly enabled: boolean;
  readonly active: boolean;
}

export interface ScreenWakeLockOptions {
  readonly storage?: StorageLike | null;
  readonly navigator?: WakeLockNavigatorLike | null;
  readonly document?: WakeLockDocumentLike | null;
  readonly defaultEnabled?: boolean;
  readonly onChange?: (state: ScreenWakeLockState) => void;
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

function getDefaultNavigator(): WakeLockNavigatorLike | null {
  try {
    if (typeof navigator === 'undefined') return null;
    return navigator as unknown as WakeLockNavigatorLike;
  } catch {
    return null;
  }
}

function getDefaultDocument(): WakeLockDocumentLike | null {
  try {
    if (typeof document === 'undefined') return null;
    return document as unknown as WakeLockDocumentLike;
  } catch {
    return null;
  }
}

export function isWakeLockSupported(
  nav: WakeLockNavigatorLike | null = getDefaultNavigator(),
): boolean {
  return Boolean(nav?.wakeLock && typeof nav.wakeLock.request === 'function');
}

export function isTouchOrMobileDevice(
  nav: WakeLockNavigatorLike | null = getDefaultNavigator(),
): boolean {
  try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      if (window.matchMedia('(pointer: coarse)').matches) {
        return true;
      }
    }
    return typeof nav?.maxTouchPoints === 'number' && nav.maxTouchPoints > 0;
  } catch {
    return false;
  }
}

export function loadWakeLockEnabled(
  storage: StorageLike | null = getDefaultStorage(),
  defaultEnabled?: boolean,
  nav: WakeLockNavigatorLike | null = getDefaultNavigator(),
): boolean {
  const fallback = defaultEnabled !== undefined ? defaultEnabled : isTouchOrMobileDevice(nav);
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(WAKE_LOCK_STORAGE_KEY);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    return fallback;
  } catch {
    return fallback;
  }
}

export function saveWakeLockEnabled(
  enabled: boolean,
  storage: StorageLike | null = getDefaultStorage(),
): void {
  safeStorageSetItem(storage, WAKE_LOCK_STORAGE_KEY, String(enabled));
}

export class ScreenWakeLockController {
  private readonly storage: StorageLike | null;
  private readonly nav: WakeLockNavigatorLike | null;
  private readonly doc: WakeLockDocumentLike | null;
  private readonly onChange?: (state: ScreenWakeLockState) => void;
  private readonly supported: boolean;

  private enabled: boolean;
  private gameActive = false;
  private sentinel: WakeLockSentinelLike | null = null;
  private acquiring = false;
  private disposed = false;

  private readonly onVisibilityChange = () => {
    if (this.disposed) return;
    if (this.doc?.visibilityState === 'visible') {
      if (this.enabled && this.gameActive && !this.isActive()) {
        void this.acquire();
      }
    }
  };

  private readonly onSentinelRelease = () => {
    this.sentinel = null;
    if (!this.disposed) {
      this.emitState();
    }
  };

  constructor(options: ScreenWakeLockOptions = {}) {
    this.storage = options.storage !== undefined ? options.storage : getDefaultStorage();
    this.nav = options.navigator !== undefined ? options.navigator : getDefaultNavigator();
    this.doc = options.document !== undefined ? options.document : getDefaultDocument();
    this.onChange = options.onChange;
    this.supported = isWakeLockSupported(this.nav);
    this.enabled = loadWakeLockEnabled(this.storage, options.defaultEnabled, this.nav);
    this.doc?.addEventListener('visibilitychange', this.onVisibilityChange);
  }

  getState(): ScreenWakeLockState {
    return {
      supported: this.supported,
      enabled: this.enabled,
      active: this.isActive(),
    };
  }

  isSupported(): boolean {
    return this.supported;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  isActive(): boolean {
    return this.sentinel !== null && !this.sentinel.released;
  }

  setEnabled(enabled: boolean): void {
    if (this.disposed) return;
    this.enabled = enabled;
    saveWakeLockEnabled(enabled, this.storage);
    if (enabled && this.gameActive) {
      void this.acquire();
    } else if (!enabled) {
      void this.release();
    }
    this.emitState();
  }

  toggle(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  setGameActive(active: boolean): void {
    if (this.disposed) return;
    this.gameActive = active;
    if (active && this.enabled) {
      void this.acquire();
    } else if (!active) {
      void this.release();
    }
  }

  async acquire(): Promise<boolean> {
    if (
      this.disposed ||
      !this.supported ||
      !this.enabled ||
      !this.gameActive ||
      this.acquiring ||
      this.isActive()
    ) {
      return this.isActive();
    }
    if (this.doc && this.doc.visibilityState === 'hidden') {
      return false;
    }
    const wakeLock = this.nav?.wakeLock;
    if (!wakeLock) return false;
    this.acquiring = true;
    try {
      const sentinel = await wakeLock.request('screen');
      if (this.disposed || !this.enabled || !this.gameActive) {
        try {
          await sentinel.release();
        } catch {
          // Ignore release error on stale sentinel.
        }
        return false;
      }
      this.sentinel = sentinel;
      sentinel.addEventListener?.('release', this.onSentinelRelease);
      this.emitState();
      return true;
    } catch {
      this.sentinel = null;
      this.emitState();
      return false;
    } finally {
      this.acquiring = false;
    }
  }

  async release(): Promise<void> {
    const current = this.sentinel;
    this.sentinel = null;
    if (current) {
      current.removeEventListener?.('release', this.onSentinelRelease);
      try {
        await current.release();
      } catch {
        // Ignore release error if browser already released sentinel.
      }
    }
    if (!this.disposed) {
      this.emitState();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.doc?.removeEventListener('visibilitychange', this.onVisibilityChange);
    void this.release();
  }

  private emitState(): void {
    this.onChange?.(this.getState());
  }
}
