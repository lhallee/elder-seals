/**
 * Zero-secret GitHub database submission pipeline targeting `lhallee/elder-seals`.
 *
 * Supports two submission paths:
 * 1. Zero-setup fallback: builds a pre-filled GitHub Issue URL (`labels=game-log`)
 *    plus markdown/JSON body text for instant 1-click browser submission.
 * 2. Optional Auto-Upload via a user-supplied fine-grained PAT stored strictly in
 *    this browser's `localStorage` (NEVER committed to repo or built JS bundle),
 *    deduplicated per `gameId` so finished games never double-post.
 */

import type { StorageLike } from '../auth/wardGate';
import {
  stripLocalTelemetryReceipt,
  TELEMETRY_GITHUB_LABEL,
  TELEMETRY_GITHUB_REPO,
  type GameTelemetryRecord,
} from './types';

export const GITHUB_TOKEN_STORAGE_KEY = 'elder_seals.github_upload_pat.v1';
export const GITHUB_UPLOADED_MAP_KEY = 'elder_seals.github_uploaded_games.v1';

/**
 * Conservative browser/GitHub query-string budget so pre-filled issue URLs
 * never hit HTTP 414 URI Too Long.
 */
export const MAX_GITHUB_ISSUE_URL_LENGTH = 7200;

export interface GithubIssueSubmission {
  readonly title: string;
  readonly bodyText: string;
  readonly issueUrl: string;
  readonly needsClipboardCopy: boolean;
}

export interface GithubUploadReceipt {
  readonly issueNumber: number;
  readonly issueUrl: string;
  readonly uploadedAt: number;
}

export type GithubApiSubmitResult =
  | {
      readonly ok: true;
      readonly issueNumber: number;
      readonly issueUrl: string;
      readonly alreadyUploaded: boolean;
    }
  | {
      readonly ok: false;
      readonly error: string;
      readonly status?: number;
    };

export interface SubmitRecordOptions {
  readonly repo?: string;
  readonly label?: string;
  readonly fetchFn?: typeof fetch;
  readonly storage?: StorageLike | null;
  readonly now?: () => number;
}

const inFlightUploads = new Map<string, Promise<GithubApiSubmitResult>>();

function getDefaultLocalStorage(): StorageLike | null {
  try {
    if (typeof window === 'undefined') return null;
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Local-Only Personal Access Token Storage (NEVER in repo/bundle)
// ---------------------------------------------------------------------------

export function getGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): string | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(GITHUB_TOKEN_STORAGE_KEY);
    const trimmed = raw?.trim() ?? '';
    return trimmed.length > 0 ? trimmed : null;
  } catch {
    return null;
  }
}

export function hasGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): boolean {
  return getGithubUploadToken(storage) !== null;
}

export function setGithubUploadToken(
  token: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  const trimmed = token.trim();
  try {
    if (trimmed.length === 0) {
      storage.removeItem(GITHUB_TOKEN_STORAGE_KEY);
    } else {
      storage.setItem(GITHUB_TOKEN_STORAGE_KEY, trimmed);
    }
  } catch {
    // Ignore storage errors.
  }
}

export function clearGithubUploadToken(
  storage: StorageLike | null = getDefaultLocalStorage(),
): void {
  if (!storage) return;
  try {
    storage.removeItem(GITHUB_TOKEN_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

// ---------------------------------------------------------------------------
// Dedupe Tracking by gameId
// ---------------------------------------------------------------------------

function loadUploadedMap(storage: StorageLike | null): Record<string, GithubUploadReceipt> {
  if (!storage) return {};
  try {
    const raw = storage.getItem(GITHUB_UPLOADED_MAP_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, GithubUploadReceipt>;
    }
    return {};
  } catch {
    return {};
  }
}

function saveUploadedReceipt(
  gameId: string,
  receipt: GithubUploadReceipt,
  storage: StorageLike | null,
): void {
  if (!storage) return;
  try {
    const map = loadUploadedMap(storage);
    map[gameId] = receipt;
    // Keep map bounded to latest 300 entries
    const entries = Object.entries(map).sort((a, b) => b[1].uploadedAt - a[1].uploadedAt).slice(0, 300);
    storage.setItem(GITHUB_UPLOADED_MAP_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Ignore storage errors.
  }
}

export function getUploadedReceipt(
  gameId: string,
  storage: StorageLike | null = getDefaultLocalStorage(),
): GithubUploadReceipt | null {
  const map = loadUploadedMap(storage);
  return map[gameId] ?? null;
}

// ---------------------------------------------------------------------------
// Zero-Setup GitHub Issue URL & Markdown Formatter
// ---------------------------------------------------------------------------

export function formatGithubIssueTitle(record: GameTelemetryRecord): string {
  return `[Game Log] ${record.outcome} | ${record.difficulty} | ${record.playerCount}P | ${record.turnsPlayed}T | ${record.gameId}`;
}

export function formatGithubIssueBody(record: GameTelemetryRecord): string {
  const clean = stripLocalTelemetryReceipt(record);
  const summaryLines = [
    `### Elder Seals Expedition Record — \`${clean.gameId}\``,
    '',
    `- **Outcome:** \`${clean.outcome}\`${clean.lossReason ? ` (\`${clean.lossReason}\`)` : ''}`,
    `- **Difficulty / Mode:** \`${clean.difficulty}\` / \`${clean.mode}\` (${clean.playerCount} investigators)`,
    `- **Investigators:** ${clean.investigators.join(', ')}`,
    `- **Turns / Actions:** ${clean.turnsPlayed} turns, ${clean.totalActions} recorded actions`,
    `- **Gates Sealed / Old Ones Awakened:** ${clean.gatesSealed}/4 gates, ${clean.oldOnesAwakened} awakened`,
    `- **Seed:** \`${clean.seed}\``,
    '',
    '```json',
    JSON.stringify(clean),
    '```',
  ];
  return summaryLines.join('\n');
}

export function buildGithubIssueSubmission(
  record: GameTelemetryRecord,
  options: { readonly repo?: string; readonly label?: string } = {},
): GithubIssueSubmission {
  const repo = options.repo ?? TELEMETRY_GITHUB_REPO;
  const label = options.label ?? TELEMETRY_GITHUB_LABEL;
  const title = formatGithubIssueTitle(record);
  const bodyText = formatGithubIssueBody(record);
  const baseUrl = `https://github.com/${repo}/issues/new`;

  const fullParams = new URLSearchParams({
    labels: label,
    title,
    body: bodyText,
  });
  const fullUrl = `${baseUrl}?${fullParams.toString()}`;

  if (fullUrl.length <= MAX_GITHUB_ISSUE_URL_LENGTH) {
    return {
      title,
      bodyText,
      issueUrl: fullUrl,
      needsClipboardCopy: false,
    };
  }

  const fallbackBody = [
    `### Elder Seals Expedition Record — \`${record.gameId}\``,
    '',
    'The full replay JSON was copied to your clipboard (too long for a URL query parameter).',
    'Please paste it below, replacing this line, then click **Create**.',
  ].join('\n');

  const compactParams = new URLSearchParams({
    labels: label,
    title,
    body: fallbackBody,
  });

  return {
    title,
    bodyText,
    issueUrl: `${baseUrl}?${compactParams.toString()}`,
    needsClipboardCopy: true,
  };
}

// ---------------------------------------------------------------------------
// Direct GitHub REST API Submission (Local PAT Auto-Upload, Deduped by gameId)
// ---------------------------------------------------------------------------

export async function submitRecordToGithubApi(
  record: GameTelemetryRecord,
  token: string,
  options: SubmitRecordOptions = {},
): Promise<GithubApiSubmitResult> {
  const cleanedToken = token.trim();
  if (!cleanedToken) {
    return { ok: false, error: 'No GitHub Personal Access Token configured.' };
  }

  const storage = options.storage !== undefined ? options.storage : getDefaultLocalStorage();
  const existing = getUploadedReceipt(record.gameId, storage);
  if (existing) {
    return {
      ok: true,
      issueNumber: existing.issueNumber,
      issueUrl: existing.issueUrl,
      alreadyUploaded: true,
    };
  }

  const pending = inFlightUploads.get(record.gameId);
  if (pending) {
    return pending;
  }

  const repo = options.repo ?? TELEMETRY_GITHUB_REPO;
  const label = options.label ?? TELEMETRY_GITHUB_LABEL;
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  const now = options.now ?? (() => Date.now());

  if (typeof fetchFn !== 'function') {
    return { ok: false, error: 'Fetch API is unavailable in this environment.' };
  }

  const title = formatGithubIssueTitle(record);
  const body = formatGithubIssueBody(record);
  const endpoint = `https://api.github.com/repos/${repo}/issues`;

  const uploadPromise: Promise<GithubApiSubmitResult> = (async () => {
    try {
      const response = await fetchFn(endpoint, {
        method: 'POST',
        headers: {
          Accept: 'application/vnd.github+json',
          Authorization: `Bearer ${cleanedToken}`,
          'X-GitHub-Api-Version': '2022-11-28',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          title,
          body,
          labels: [label],
        }),
      });

      if (!response.ok) {
        let detail = `GitHub API returned HTTP ${response.status}.`;
        try {
          const errJson = (await response.json()) as { message?: string };
          if (typeof errJson?.message === 'string' && errJson.message.length > 0) {
            detail = `GitHub API (${response.status}): ${errJson.message}`;
          }
        } catch {
          // Use generic HTTP status detail.
        }
        return { ok: false, error: detail, status: response.status };
      }

      const data = (await response.json()) as { number?: number; html_url?: string };
      const issueNumber = typeof data.number === 'number' ? data.number : 0;
      const issueUrl =
        typeof data.html_url === 'string' && data.html_url.length > 0
          ? data.html_url
          : `https://github.com/${repo}/issues/${issueNumber}`;

      saveUploadedReceipt(
        record.gameId,
        { issueNumber, issueUrl, uploadedAt: now() },
        storage,
      );

      return {
        ok: true,
        issueNumber,
        issueUrl,
        alreadyUploaded: false,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Network error submitting to GitHub.';
      return { ok: false, error: msg };
    } finally {
      inFlightUploads.delete(record.gameId);
    }
  })();

  inFlightUploads.set(record.gameId, uploadPromise);
  return uploadPromise;
}
