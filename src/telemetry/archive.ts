/**
 * Local persistent game telemetry archive (`localStorage`) plus JSON / JSONL
 * exporters ready for pandas and DuckDB analysis.
 */

import type { StorageLike } from '../auth/wardGate';
import {
  isValidTelemetryRecord,
  stripLocalTelemetryReceipt,
  type GameTelemetryRecord,
} from './types';

export const TELEMETRY_ARCHIVE_KEY = 'elder_seals_telemetry_archive_v1';
export const MAX_ARCHIVED_GAMES = 200;

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

function sortNewestFirst(records: readonly GameTelemetryRecord[]): GameTelemetryRecord[] {
  return [...records].sort((a, b) => {
    const tA = Date.parse(a.finishedAt ?? a.startedAt) || 0;
    const tB = Date.parse(b.finishedAt ?? b.startedAt) || 0;
    return tB - tA;
  });
}

function persistArchive(records: readonly GameTelemetryRecord[], storage: StorageLike | null): void {
  if (!storage) return;
  const bounded = sortNewestFirst(records).slice(0, MAX_ARCHIVED_GAMES);
  try {
    storage.setItem(TELEMETRY_ARCHIVE_KEY, JSON.stringify(bounded));
  } catch {
    // If localStorage quota is tight, trim oldest half and retry once.
    try {
      const half = bounded.slice(0, Math.max(1, Math.floor(bounded.length / 2)));
      storage.setItem(TELEMETRY_ARCHIVE_KEY, JSON.stringify(half));
    } catch {
      // Ignore unrecoverable storage quota errors.
    }
  }
}

export function loadTelemetryArchive(
  storage: StorageLike | null = getDefaultLocalStorage(),
): GameTelemetryRecord[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(TELEMETRY_ARCHIVE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return sortNewestFirst(parsed.filter(isValidTelemetryRecord));
  } catch {
    return [];
  }
}

export function saveRecordToArchive(
  record: GameTelemetryRecord,
  storage: StorageLike | null = getDefaultLocalStorage(),
): GameTelemetryRecord[] {
  const existing = loadTelemetryArchive(storage);
  const filtered = existing.filter((r) => r.gameId !== record.gameId);
  const next = sortNewestFirst([record, ...filtered]).slice(0, MAX_ARCHIVED_GAMES);
  persistArchive(next, storage);
  return next;
}

export function markRecordSubmittedInArchive(
  gameId: string,
  receipt: { readonly issueNumber?: number | null; readonly issueUrl: string },
  storage: StorageLike | null = getDefaultLocalStorage(),
): GameTelemetryRecord[] {
  const existing = loadTelemetryArchive(storage);
  const next = existing.map((r) =>
    r.gameId === gameId
      ? {
          ...r,
          githubIssueNumber: receipt.issueNumber ?? r.githubIssueNumber ?? null,
          githubIssueUrl: receipt.issueUrl,
        }
      : r,
  );
  persistArchive(next, storage);
  return next;
}

export function deleteRecordFromArchive(
  gameId: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): GameTelemetryRecord[] {
  const existing = loadTelemetryArchive(storage);
  const next = existing.filter((r) => r.gameId !== gameId);
  persistArchive(next, storage);
  return next;
}

export function clearTelemetryArchive(
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    storage.removeItem(TELEMETRY_ARCHIVE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

/**
 * Formats a single telemetry record as indented JSON for download or inspection.
 */
export function exportRecordJson(record: GameTelemetryRecord): string {
  return JSON.stringify(stripLocalTelemetryReceipt(record), null, 2);
}

/**
 * Formats an array of telemetry records as strict newline-delimited JSON (JSONL)
 * ready for pandas (`pd.read_json(..., lines=True)`) or DuckDB (`read_json_auto`).
 */
export function exportArchiveJsonl(records: readonly GameTelemetryRecord[]): string {
  if (records.length === 0) {
    return '';
  }
  return records.map((r) => JSON.stringify(stripLocalTelemetryReceipt(r))).join('\n');
}
