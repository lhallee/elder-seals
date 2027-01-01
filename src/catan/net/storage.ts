/**
 * Persistent player profile, quota-safe Snapshot Mirroring (`localStorage`),
 * and host-only recovery key storage for Isles of Casco.
 *
 * Strictly namespaced under `isles_of_casco.*` (zero collision with Elder Seals
 * snapshots!) while reading the shared player profile fallback so players keep
 * their name when moving across the Arcade Hub.
 */

import type { StorageLike } from '../../auth/wardGate';
import {
  parseCatanSavedGameBundle,
  type CatanSavedGameBundle,
} from './protocol';

export const CATAN_PLAYER_PROFILE_KEY = 'isles_of_casco.player_profile.v1';
const SHARED_ELDER_SEALS_PROFILE_KEY = 'elder_seals.player_profile.v1';
export const CATAN_MIRROR_LATEST_KEY = 'isles_of_casco.mirror_snapshot.latest.v1';
export const CATAN_MIRROR_ROOM_KEY_PREFIX = 'isles_of_casco.mirror_snapshot.room.v1.';
export const CATAN_HOST_RECOVERY_KEY_PREFIX = 'isles_of_casco.host_recovery_key.v1.';

export interface CatanPlayerProfile {
  readonly playerId: string;
  readonly name: string;
}

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function generateCatanPlayerId(): string {
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    return `plr_${globalThis.crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`;
  }
  const randA = Math.floor(Math.random() * 0xffffffff)
    .toString(16)
    .padStart(8, '0');
  const randB = Math.floor(Math.random() * 0xffffffff)
    .toString(16)
    .padStart(8, '0');
  return `plr_${randA}${randB}`;
}

export function isCatanQuotaExceededError(err: unknown): boolean {
  if (typeof err !== 'object' || err === null) return false;
  const e = err as { name?: string; code?: number };
  return (
    e.name === 'QuotaExceededError' ||
    e.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
    e.code === 22 ||
    e.code === 1014
  );
}

export function safeCatanStorageSetItem(
  storage: StorageLike | null | undefined,
  key: string,
  value: string,
): { readonly ok: boolean; readonly quotaExceeded: boolean } {
  if (!storage) {
    return { ok: false, quotaExceeded: false };
  }
  try {
    storage.setItem(key, value);
    return { ok: true, quotaExceeded: false };
  } catch (err) {
    return { ok: false, quotaExceeded: isCatanQuotaExceededError(err) };
  }
}

function tryReadProfile(
  storage: StorageLike | null,
  key: string,
  defaultName: string,
): CatanPlayerProfile | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(key);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      typeof (parsed as Record<string, unknown>).playerId === 'string' &&
      ((parsed as Record<string, unknown>).playerId as string).length > 0 &&
      typeof (parsed as Record<string, unknown>).name === 'string'
    ) {
      const p = parsed as CatanPlayerProfile;
      return {
        playerId: p.playerId,
        name: p.name.trim() || defaultName,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function loadOrCreateCatanPlayerProfile(
  storage: StorageLike | null = getDefaultLocalStorage(),
  defaultName = 'Captain',
): CatanPlayerProfile {
  const own = tryReadProfile(storage, CATAN_PLAYER_PROFILE_KEY, defaultName);
  if (own) return own;
  const shared = tryReadProfile(storage, SHARED_ELDER_SEALS_PROFILE_KEY, defaultName);
  if (shared) {
    saveCatanPlayerProfile(shared, storage);
    return shared;
  }
  const fresh: CatanPlayerProfile = {
    playerId: generateCatanPlayerId(),
    name: defaultName,
  };
  saveCatanPlayerProfile(fresh, storage);
  return fresh;
}

export function saveCatanPlayerProfile(
  profile: CatanPlayerProfile,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeCatanStorageSetItem(storage, CATAN_PLAYER_PROFILE_KEY, JSON.stringify(profile));
}

const MIRROR_HISTORY_TIERS = [120, 20, 0] as const;

export function saveCatanMirroredSnapshot(
  bundle: CatanSavedGameBundle,
  storage: StorageLike | null = getDefaultLocalStorage(),
): boolean {
  if (!storage) return false;
  for (const maxEvents of MIRROR_HISTORY_TIERS) {
    const trimmed =
      maxEvents === 0
        ? []
        : bundle.eventHistory.length > maxEvents
          ? bundle.eventHistory.slice(-maxEvents)
          : bundle.eventHistory;
    const compact: CatanSavedGameBundle =
      trimmed === bundle.eventHistory ? bundle : { ...bundle, eventHistory: trimmed };
    const serialized = JSON.stringify(compact);
    const latestWrite = safeCatanStorageSetItem(storage, CATAN_MIRROR_LATEST_KEY, serialized);
    if (latestWrite.ok) {
      if (bundle.roomCode) {
        const roomWrite = safeCatanStorageSetItem(
          storage,
          `${CATAN_MIRROR_ROOM_KEY_PREFIX}${bundle.roomCode}`,
          serialized,
        );
        if (!roomWrite.ok && roomWrite.quotaExceeded && maxEvents > 0) {
          const minimal = JSON.stringify({ ...bundle, eventHistory: [] });
          safeCatanStorageSetItem(
            storage,
            `${CATAN_MIRROR_ROOM_KEY_PREFIX}${bundle.roomCode}`,
            minimal,
          );
        }
      }
      return true;
    }
    if (!latestWrite.quotaExceeded) {
      return false;
    }
  }
  return false;
}

export function loadCatanMirroredSnapshot(
  roomCode?: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): CatanSavedGameBundle | null {
  if (!storage) return null;
  const keys = roomCode
    ? [`${CATAN_MIRROR_ROOM_KEY_PREFIX}${roomCode}`, CATAN_MIRROR_LATEST_KEY]
    : [CATAN_MIRROR_LATEST_KEY];

  for (const key of keys) {
    try {
      const raw = storage.getItem(key);
      if (!raw) continue;
      const parsed = parseCatanSavedGameBundle(raw);
      if (parsed.ok) {
        if (!roomCode || parsed.bundle.roomCode === roomCode) {
          return parsed.bundle;
        }
      }
    } catch {
      // Ignore corrupt entry and try next fallback.
    }
  }
  return null;
}

export function clearCatanMirroredSnapshot(
  roomCode?: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    if (roomCode) {
      storage.removeItem(`${CATAN_MIRROR_ROOM_KEY_PREFIX}${roomCode}`);
      const latest = loadCatanMirroredSnapshot(undefined, storage);
      if (latest && latest.roomCode === roomCode) {
        storage.removeItem(CATAN_MIRROR_LATEST_KEY);
      }
    } else {
      storage.removeItem(CATAN_MIRROR_LATEST_KEY);
    }
  } catch {
    // Ignore storage removal errors.
  }
}

/**
 * Host-only per-room recovery key stored ONLY on the Host device so a host
 * refreshing their own browser can decrypt any recovery mirror losslessly.
 */
export function saveCatanHostRecoveryKey(
  roomCode: string,
  recoveryKey: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeCatanStorageSetItem(storage, `${CATAN_HOST_RECOVERY_KEY_PREFIX}${roomCode}`, recoveryKey);
}

export function loadCatanHostRecoveryKey(
  roomCode: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): string | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(`${CATAN_HOST_RECOVERY_KEY_PREFIX}${roomCode}`);
    return raw && raw.trim().length > 0 ? raw.trim() : null;
  } catch {
    return null;
  }
}

export function clearCatanHostRecoveryKey(
  roomCode: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    storage.removeItem(`${CATAN_HOST_RECOVERY_KEY_PREFIX}${roomCode}`);
  } catch {
    // Ignore storage removal errors.
  }
}
