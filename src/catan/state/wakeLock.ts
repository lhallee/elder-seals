/**
 * Phone & Desktop Screen Wake Lock controller (`navigator.wakeLock`) for Isles of Casco.
 *
 * Self-contained inside `src/catan/state/` so Isles of Casco loads with 0 KB
 * dependency on Elder Seals (`src/state/`).
 */

import type { StorageLike } from '../../auth/wardGate';

export const CATAN_WAKE_LOCK_STORAGE_KEY = 'isles_of_casco.wake_lock.v1';

export interface CatanWakeLockSentinelLike {
  readonly released: boolean;
  release(): Promise<void>;
  addEventListener?(type: 'release', listener: () => void): void;
  removeEventListener?(type: 'release', listener: () => void): void;
}

export interface CatanWakeLockNavigatorLike {
  readonly wakeLock?: {
    request(type: 'screen'): Promise<CatanWakeLockSentinelLike>;
  };
  readonly maxTouchPoints?: number;
}

export interface CatanWakeLockDocumentLike {
  readonly visibilityState: string;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export interface CatanScreenWakeLockState {
  readonly supported: boolean;
  readonly enabled: boolean;
  readonly active: boolean;
}

export interface CatanScreenWakeLockOptions {
  readonly storage?: StorageLike | null;
  readonly navigator?: CatanWakeLockNavigatorLike | null;
  readonly document?: CatanWakeLockDocumentLike | null;
  readonly defaultEnabled?: boolean;
  readonly onChange?: (state: CatanScreenWakeLockState) => void;
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

function getDefaultNavigator(): CatanWakeLockNavigatorLike | null {
  try {
    if (typeof navigator === 'undefined') return null;
    return navigator as unknown as CatanWakeLockNavigatorLike;
  } catch {
    return null;
  }
}

function getDefaultDocument(): CatanWakeLockDocumentLike | null {
  try {
    if (typeof document === 'undefined') return null;
    return document as unknown as CatanWakeLockDocumentLike;
  } catch {
    return null;
  }
}

function safeSet(storage: StorageLike | null, key: string, value: string): void {
  if (!storage) return;
  try {
    storage.setItem(key, value);
  } catch {
    // Ignore quota / private-browsing errors.
  }
}

export function isCatanWakeLockSupported(
  nav: CatanWakeLockNavigatorLike | null = getDefaultNavigator(),
): boolean {
  return Boolean(nav?.wakeLock && typeof nav.wakeLock.request === 'function');
}

function isTouchDevice(nav: CatanWakeLockNavigatorLike | null): boolean {
  try {
    if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
      if (window.matchMedia('(pointer: coarse)').matches) return true;
    }
    return typeof nav?.maxTouchPoints === 'number' && nav.maxTouchPoints > 0;
  } catch {
    return false;
  }
}

export function loadCatanWakeLockEnabled(
  storage: StorageLike | null = getDefaultStorage(),
  defaultEnabled?: boolean,
  nav: CatanWakeLockNavigatorLike | null = getDefaultNavigator(),
): boolean {
  const fallback = defaultEnabled !== undefined ? defaultEnabled : isTouchDevice(nav);
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(CATAN_WAKE_LOCK_STORAGE_KEY);
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    return fallback;
  } catch {
    return fallback;
  }
}

export class CatanScreenWakeLockController {
  private readonly storage: StorageLike | null;
  private readonly nav: CatanWakeLockNavigatorLike | null;
  private readonly doc: CatanWakeLockDocumentLike | null;
  private readonly onChange?: (state: CatanScreenWakeLockState) => void;
  private readonly supported: boolean;

  private enabled: boolean;
  private gameActive = false;
  private sentinel: CatanWakeLockSentinelLike | null = null;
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

  constructor(options: CatanScreenWakeLockOptions = {}) {
    this.storage = options.storage !== undefined ? options.storage : getDefaultStorage();
    this.nav = options.navigator !== undefined ? options.navigator : getDefaultNavigator();
    this.doc = options.document !== undefined ? options.document : getDefaultDocument();
    this.onChange = options.onChange;
    this.supported = isCatanWakeLockSupported(this.nav);
    this.enabled = loadCatanWakeLockEnabled(this.storage, options.defaultEnabled, this.nav);
    this.doc?.addEventListener('visibilitychange', this.onVisibilityChange);
  }

  getState(): CatanScreenWakeLockState {
    return {
      supported: this.supported,
      enabled: this.enabled,
      active: this.isActive(),
    };
  }

  isActive(): boolean {
    return this.sentinel !== null && !this.sentinel.released;
  }

  setEnabled(enabled: boolean): void {
    if (this.disposed) return;
    this.enabled = enabled;
    safeSet(this.storage, CATAN_WAKE_LOCK_STORAGE_KEY, String(enabled));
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
          // Ignore stale sentinel release error.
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
        // Ignore release error.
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
