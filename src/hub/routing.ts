/**
 * Multi-Game Arcade Hub URL routing, persistent room-code game inference,
 * quick-join parsing, and browser history synchronization.
 *
 * Keeps full backwards compatibility with every legacy Elder Seals invite URL
 * (`?room=CASCO-4821`, `?room=QUODDY-1234`, `?room=ES-4821`, `?view=...`,
 * `?fixture=...`, `?spawn=...`, `?tutorial=...`, `?cinema=...`) while routing
 * `?game=catan`, `?room=IC-4821`, and `?game=catan&room=IC-4821` straight into
 * Isles of Casco once the shared session Ward Gate is unlocked.
 */

import {
  getDefaultStoragePair,
  getWardStatus,
  isWardUnlocked,
  type StoragePair,
  type WardStatus,
} from '../auth/wardGate';
import { normalizeGameId, type GameId } from './gameRegistry';

export type HubScreen = 'hub' | 'game';

export interface HubRoute {
  readonly screen: HubScreen;
  readonly gameId: GameId | null;
  readonly roomCode: string | null;
  readonly asSpectator: boolean;
  /** True when routed via a legacy Elder Seals preview/inspect query parameter. */
  readonly isLegacyInspect: boolean;
}

export interface QuickJoinTarget {
  readonly gameId: GameId;
  readonly roomCode: string;
  readonly asSpectator: boolean;
}

export interface HubWindowLike {
  readonly location?: { readonly href: string; readonly search?: string };
  readonly history?: {
    pushState(data: unknown, unused: string, url?: string | URL | null): void;
    replaceState(data: unknown, unused: string, url?: string | URL | null): void;
  };
  addEventListener?(type: string, listener: (event?: unknown) => void): void;
  removeEventListener?(type: string, listener: (event?: unknown) => void): void;
}

/**
 * Legacy Elder Seals Maine prefixes (duplicated here as a frozen constant list
 * so `src/hub/` has zero runtime imports from `src/net/` or `src/engine/`).
 */
const ELDER_SEALS_LEGACY_PREFIXES = new Set<string>([
  'ES',
  'CASCO',
  'QUODDY',
  'ACADIA',
  'BANGOR',
  'LUBEC',
  'CAMDEN',
  'PORTLD',
  'MONHEG',
  'SCHOOD',
  'KITTER',
  'MACHIA',
  'BELFAS',
  'ROCKLD',
  'BOOTHB',
  'BRUNSW',
  'DAMARS',
  'BARHAR',
  'PENOBS',
  'SACO',
  'ORONO',
]);

const CATAN_ROOM_PREFIXES = new Set<string>(['IC', 'ISLES']);

const STANDARD_ROOM_CODE_RE = /^([A-Z]{2,8})-([A-Z0-9]{4})$/;
const COMPACT_ROOM_CODE_RE = /^([A-Z]{2,8})([0-9]{4})$/;
const COMPACT_SHORT_PREFIX_RE = /^(IC|ES)([A-Z0-9]{4})$/;

const LEGACY_ELDER_SEALS_INSPECT_PARAMS = [
  'view',
  'fixture',
  'spawn',
  'tutorial',
  'cinema',
] as const;

function parseSearchParams(searchOrUrl?: string): URLSearchParams {
  const source =
    searchOrUrl ??
    (typeof window !== 'undefined' && window.location?.search
      ? window.location.search
      : '');
  if (!source) {
    return new URLSearchParams();
  }
  try {
    if (source.includes('://')) {
      return new URL(source).searchParams;
    }
    const qIdx = source.indexOf('?');
    const qs = qIdx >= 0 ? source.slice(qIdx + 1) : source;
    return new URLSearchParams(qs);
  } catch {
    return new URLSearchParams();
  }
}

function parseSpectatorFlag(params: URLSearchParams): boolean {
  const raw = (params.get('watch') ?? params.get('spectator') ?? '').trim().toLowerCase();
  return raw === '1' || raw === 'true' || raw === 'yes';
}

/**
 * Normalizes any multi-game room code (`IC-4821`, `ic4821`, `IC-K7M2`,
 * `ES-4821`, `CASCO-4821`, `casco 4821`) into canonical `PREFIX-XXXX` form.
 */
export function normalizeHubRoomCode(input: string): string {
  const cleaned = input.trim().toUpperCase().replace(/[\s_]+/g, '-');
  const direct = STANDARD_ROOM_CODE_RE.exec(cleaned);
  if (direct) {
    return `${direct[1]}-${direct[2]}`;
  }
  const alnum = cleaned.replace(/[^A-Z0-9]/g, '');
  const shortPrefix = COMPACT_SHORT_PREFIX_RE.exec(alnum);
  if (shortPrefix) {
    return `${shortPrefix[1]}-${shortPrefix[2]}`;
  }
  const compact = COMPACT_ROOM_CODE_RE.exec(alnum);
  if (compact) {
    return `${compact[1]}-${compact[2]}`;
  }
  return cleaned;
}

export function isValidHubRoomCode(code: string): boolean {
  return STANDARD_ROOM_CODE_RE.test(normalizeHubRoomCode(code));
}

/**
 * Infers which game owns a room code from its prefix:
 * - `IC-XXXX` (or `ISLES-XXXX`) -> `'catan'`
 * - `ES-XXXX` or any Elder Seals Maine coastal prefix (`CASCO-4821`, etc.) -> `'elder-seals'`
 * - Unknown valid `PREFIX-XXXX` -> `null` (caller may supply explicit `?game=...`).
 */
export function inferGameFromRoomCode(roomCode: string | null | undefined): GameId | null {
  if (typeof roomCode !== 'string' || roomCode.trim().length === 0) {
    return null;
  }
  const normalized = normalizeHubRoomCode(roomCode);
  const match = STANDARD_ROOM_CODE_RE.exec(normalized);
  if (!match) {
    return null;
  }
  const prefix = match[1]!;
  if (CATAN_ROOM_PREFIXES.has(prefix)) {
    return 'catan';
  }
  if (ELDER_SEALS_LEGACY_PREFIXES.has(prefix)) {
    return 'elder-seals';
  }
  return null;
}

/**
 * Resolves the active Hub/Game route from a URL or query string.
 *
 * Precedence:
 * 1. Explicit `?game=catan` or `?game=elder-seals` (and aliases).
 * 2. Inferred game from `?room=IC-...` / `?room=ES-...` / `?room=CASCO-...`.
 * 3. Legacy Elder Seals preview/inspect parameters (`?view=`, `?fixture=`, `?spawn=`,
 *    `?tutorial=`, `?cinema=`) when no `?game=` is specified.
 * 4. Otherwise `{ screen: 'hub', gameId: null, ... }` (Arcade Game Picker).
 */
export function resolveHubRoute(searchOrUrl?: string): HubRoute {
  const params = parseSearchParams(searchOrUrl);
  const explicitGame = normalizeGameId(params.get('game'));
  const rawRoom = params.get('room');
  const normalizedRoom =
    rawRoom && rawRoom.trim().length > 0 ? normalizeHubRoomCode(rawRoom) : null;
  const validRoom = normalizedRoom && isValidHubRoomCode(normalizedRoom) ? normalizedRoom : null;
  const asSpectator = validRoom ? parseSpectatorFlag(params) : false;
  const inferredFromRoom = validRoom ? inferGameFromRoomCode(validRoom) : null;

  if (explicitGame) {
    return {
      screen: 'game',
      gameId: explicitGame,
      roomCode: validRoom,
      asSpectator,
      isLegacyInspect: false,
    };
  }

  if (inferredFromRoom) {
    return {
      screen: 'game',
      gameId: inferredFromRoom,
      roomCode: validRoom,
      asSpectator,
      isLegacyInspect: false,
    };
  }

  const hasLegacyInspect = LEGACY_ELDER_SEALS_INSPECT_PARAMS.some((key) => params.has(key));
  if (hasLegacyInspect) {
    return {
      screen: 'game',
      gameId: 'elder-seals',
      roomCode: validRoom,
      asSpectator,
      isLegacyInspect: true,
    };
  }

  // Fallback for an unrecognized room prefix with no `?game=`: stay on Hub unless explicit.
  return {
    screen: 'hub',
    gameId: null,
    roomCode: validRoom,
    asSpectator,
    isLegacyInspect: false,
  };
}

/**
 * Parses a quick-join input box on the Arcade Hub. Accepts either a raw room code
 * (`IC-4821`, `ic4821`, `CASCO-4821`, `ES-1234`) or a full pasted invite URL
 * (`https://example.com/?game=catan&room=IC-4821&watch=1`).
 */
export function parseQuickJoinInput(
  rawInput: string,
  options?: { readonly fallbackGameId?: GameId; readonly asSpectator?: boolean },
): QuickJoinTarget | null {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    return null;
  }

  if (trimmed.includes('://') || trimmed.includes('?') || trimmed.includes('room=')) {
    const route = resolveHubRoute(trimmed);
    if (!route.roomCode) {
      return null;
    }
    const gameId = route.gameId ?? options?.fallbackGameId ?? null;
    if (!gameId) {
      return null;
    }
    return {
      gameId,
      roomCode: route.roomCode,
      asSpectator: options?.asSpectator ?? route.asSpectator,
    };
  }

  const normalized = normalizeHubRoomCode(trimmed);
  if (!isValidHubRoomCode(normalized)) {
    return null;
  }
  const gameId = inferGameFromRoomCode(normalized) ?? options?.fallbackGameId ?? null;
  if (!gameId) {
    return null;
  }
  return {
    gameId,
    roomCode: normalized,
    asSpectator: options?.asSpectator ?? false,
  };
}

/**
 * Builds a clean URL for returning to the Arcade Hub (strips game/room/watch/inspect params).
 */
export function buildHubUrl(baseUrl?: string): string {
  const originUrl =
    baseUrl ??
    (typeof window !== 'undefined' && window.location?.href
      ? window.location.href
      : 'https://elder-seals.local/');
  try {
    const url = new URL(originUrl);
    url.searchParams.delete('game');
    url.searchParams.delete('room');
    url.searchParams.delete('watch');
    url.searchParams.delete('spectator');
    for (const key of LEGACY_ELDER_SEALS_INSPECT_PARAMS) {
      url.searchParams.delete(key);
    }
    return url.toString();
  } catch {
    return './';
  }
}

/**
 * Builds a deep-link URL targeting a specific game (and optional room/watch flags).
 */
export function buildGameUrl(
  params: {
    readonly gameId: GameId;
    readonly roomCode?: string | null;
    readonly asSpectator?: boolean;
  },
  baseUrl?: string,
): string {
  const originUrl =
    baseUrl ??
    (typeof window !== 'undefined' && window.location?.href
      ? window.location.href
      : 'https://elder-seals.local/');
  try {
    const url = new URL(originUrl);
    url.searchParams.set('game', params.gameId);
    if (params.roomCode && isValidHubRoomCode(params.roomCode)) {
      url.searchParams.set('room', normalizeHubRoomCode(params.roomCode));
      if (params.asSpectator) {
        url.searchParams.set('watch', '1');
      } else {
        url.searchParams.delete('watch');
      }
      url.searchParams.delete('spectator');
    } else {
      url.searchParams.delete('room');
      url.searchParams.delete('watch');
      url.searchParams.delete('spectator');
    }
    return url.toString();
  } catch {
    const qs = new URLSearchParams({ game: params.gameId });
    if (params.roomCode && isValidHubRoomCode(params.roomCode)) {
      qs.set('room', normalizeHubRoomCode(params.roomCode));
      if (params.asSpectator) {
        qs.set('watch', '1');
      }
    }
    return `?${qs.toString()}`;
  }
}

function resolveHubWindow(win?: HubWindowLike | null): HubWindowLike | null {
  if (win !== undefined) {
    return win;
  }
  return typeof window !== 'undefined' ? (window as unknown as HubWindowLike) : null;
}

/**
 * Updates the browser address bar to match a Hub or Game route without full reload.
 */
export function syncHubUrlInBrowser(
  route:
    | { readonly screen: 'hub' }
    | {
        readonly screen: 'game';
        readonly gameId: GameId;
        readonly roomCode?: string | null;
        readonly asSpectator?: boolean;
      },
  options?: { readonly replace?: boolean; readonly win?: HubWindowLike | null },
): string | null {
  const win = resolveHubWindow(options?.win);
  if (!win?.location?.href || !win.history) {
    return null;
  }
  const nextHref =
    route.screen === 'hub'
      ? buildHubUrl(win.location.href)
      : buildGameUrl(
          {
            gameId: route.gameId,
            roomCode: route.roomCode,
            asSpectator: route.asSpectator,
          },
          win.location.href,
        );
  if (nextHref !== win.location.href) {
    if (options?.replace) {
      win.history.replaceState(null, '', nextHref);
    } else {
      win.history.pushState(null, '', nextHref);
    }
  }
  return nextHref;
}

/**
 * Subscribes to browser Back/Forward (`popstate`) transitions and delivers
 * the newly resolved `HubRoute`.
 */
export function subscribeToHubPopState(
  onRouteChange: (route: HubRoute) => void,
  options?: { readonly win?: HubWindowLike | null },
): () => void {
  const win = resolveHubWindow(options?.win);
  if (!win?.addEventListener || !win.removeEventListener) {
    return () => {};
  }
  const handler = () => {
    onRouteChange(resolveHubRoute(win.location?.href ?? win.location?.search ?? ''));
  };
  win.addEventListener('popstate', handler);
  return () => {
    win.removeEventListener?.('popstate', handler);
  };
}

/**
 * Shared Ward Gate session check for the Multi-Game Hub shell.
 * Once unlocked via `src/auth/wardGate.ts`, persisted in `sessionStorage`
 * (or `localStorage` if Remember is checked) for both games and Hub switching.
 */
export function getHubWardGateState(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): { readonly unlocked: boolean; readonly status: WardStatus } {
  const status = getWardStatus(storage, expectedHash);
  return {
    unlocked: status.unlocked,
    status,
  };
}

export function isHubWardUnlocked(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): boolean {
  return isWardUnlocked(storage, expectedHash);
}
