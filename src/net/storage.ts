/**
 * Persistent player profile and Guest Snapshot Mirroring storage (`localStorage`).
 *
 * Every peer (host and guest alike) mirrors the latest authoritative `SavedGameBundle`
 * after each `STATE_UPDATE`, enabling instant browser refresh recovery and
 * one-click "Claim Host & Resume" if the original host disconnects.
 */

import type { StorageLike } from '../auth/wardGate';
import {
  parseSavedGameBundle,
  type SavedGameBundle,
} from './protocol';

export const PLAYER_PROFILE_KEY = 'elder_seals.player_profile.v1';
export const MIRROR_LATEST_KEY = 'elder_seals.mirror_snapshot.latest.v1';
export const MIRROR_ROOM_KEY_PREFIX = 'elder_seals.mirror_snapshot.room.v1.';

export interface PlayerProfile {
  readonly playerId: string;
  readonly name: string;
}

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') {
      return null;
    }
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

export function generatePlayerId(): string {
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

export function loadOrCreatePlayerProfile(
  storage: StorageLike | null = getDefaultLocalStorage(),
  defaultName = 'Investigator',
): PlayerProfile {
  if (storage) {
    try {
      const raw = storage.getItem(PLAYER_PROFILE_KEY);
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        if (
          typeof parsed === 'object' &&
          parsed !== null &&
          typeof (parsed as Record<string, unknown>).playerId === 'string' &&
          ((parsed as Record<string, unknown>).playerId as string).length > 0 &&
          typeof (parsed as Record<string, unknown>).name === 'string'
        ) {
          const p = parsed as PlayerProfile;
          return {
            playerId: p.playerId,
            name: p.name.trim() || defaultName,
          };
        }
      }
    } catch {
      // Fall through to generate fresh profile.
    }
  }
  const fresh: PlayerProfile = {
    playerId: generatePlayerId(),
    name: defaultName,
  };
  savePlayerProfile(fresh, storage);
  return fresh;
}

export function isQuotaExceededError(err: unknown): boolean {
  if (typeof err !== 'object' || err === null) return false;
  const e = err as { name?: string; code?: number };
  return (
    e.name === 'QuotaExceededError' ||
    e.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
    e.code === 22 ||
    e.code === 1014
  );
}

export function safeStorageSetItem(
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
    return { ok: false, quotaExceeded: isQuotaExceededError(err) };
  }
}

export function savePlayerProfile(
  profile: PlayerProfile,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  safeStorageSetItem(storage, PLAYER_PROFILE_KEY, JSON.stringify(profile));
}

/**
 * Progressive history-cap tiers when mirroring `SavedGameBundle` into `localStorage`.
 * If `QuotaExceededError` hits on tight mobile storage, we trim `eventHistory`
 * gracefully (120 -> 20 -> 0) while ALWAYS preserving full `state`, `lobby`,
 * `roomCode`, `stateSeq`, and integrity `checksum`.
 */
const MIRROR_HISTORY_TIERS = [120, 20, 0] as const;

export function saveMirroredSnapshot(
  bundle: SavedGameBundle,
  storage: StorageLike | null = getDefaultLocalStorage(),
): boolean {
  if (!storage) {
    return false;
  }
  for (const maxEvents of MIRROR_HISTORY_TIERS) {
    const trimmedHistory =
      maxEvents === 0
        ? []
        : bundle.eventHistory.length > maxEvents
          ? bundle.eventHistory.slice(-maxEvents)
          : bundle.eventHistory;
    const compact: SavedGameBundle =
      trimmedHistory === bundle.eventHistory
        ? bundle
        : {
            ...bundle,
            eventHistory: trimmedHistory,
          };
    const serialized = JSON.stringify(compact);
    const latestWrite = safeStorageSetItem(storage, MIRROR_LATEST_KEY, serialized);
    if (latestWrite.ok) {
      if (bundle.roomCode) {
        const roomWrite = safeStorageSetItem(
          storage,
          `${MIRROR_ROOM_KEY_PREFIX}${bundle.roomCode}`,
          serialized,
        );
        if (!roomWrite.ok && roomWrite.quotaExceeded && maxEvents > 0) {
          // Keep latest mirror intact even if secondary room-key exceeds quota.
          const minimal = JSON.stringify({ ...bundle, eventHistory: [] });
          safeStorageSetItem(storage, `${MIRROR_ROOM_KEY_PREFIX}${bundle.roomCode}`, minimal);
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

export function loadMirroredSnapshot(
  roomCode?: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): SavedGameBundle | null {
  if (!storage) {
    return null;
  }
  const keys = roomCode
    ? [`${MIRROR_ROOM_KEY_PREFIX}${roomCode}`, MIRROR_LATEST_KEY]
    : [MIRROR_LATEST_KEY];

  for (const key of keys) {
    try {
      const raw = storage.getItem(key);
      if (!raw) {
        continue;
      }
      const parsed = parseSavedGameBundle(raw);
      if (parsed.ok) {
        if (!roomCode || parsed.bundle.roomCode === roomCode) {
          return parsed.bundle;
        }
      }
    } catch {
      // Ignore corrupt entry and try fallback.
    }
  }
  return null;
}

export function clearMirroredSnapshot(
  roomCode?: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) {
    return;
  }
  try {
    if (roomCode) {
      storage.removeItem(`${MIRROR_ROOM_KEY_PREFIX}${roomCode}`);
      const latest = loadMirroredSnapshot(undefined, storage);
      if (latest && latest.roomCode === roomCode) {
        storage.removeItem(MIRROR_LATEST_KEY);
      }
    } else {
      storage.removeItem(MIRROR_LATEST_KEY);
    }
  } catch {
    // Ignore storage removal errors.
  }
}
