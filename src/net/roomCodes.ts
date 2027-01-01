/**
 * 1920s Maine coastal room code generator, PeerJS ID mapper, and invite URL parser.
 */

export const MAINE_ROOM_PREFIXES = [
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
] as const;

export const PEER_ID_PREFIX = 'elder-seals-v1-';

const ROOM_CODE_PATTERN = /^([A-Z]{3,8})-(\d{4})$/;
const COMPACT_ROOM_CODE_PATTERN = /^([A-Z]{3,8})(\d{4})$/;

export function generateRoomCode(random: () => number = Math.random): string {
  const prefixIndex = Math.floor(random() * MAINE_ROOM_PREFIXES.length) % MAINE_ROOM_PREFIXES.length;
  const prefix = MAINE_ROOM_PREFIXES[prefixIndex] ?? 'CASCO';
  const digits = 1000 + (Math.floor(random() * 9000) % 9000);
  return `${prefix}-${String(digits).padStart(4, '0')}`;
}

/**
 * Deterministically maps a game seed or `gameId` to a valid Maine room code so
 * even legacy or Solo/Local saves always have a stable, human-friendly code.
 */
export function deriveDeterministicRoomCode(seedInput: number | string): string {
  const text = String(seedInput);
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= ch + ((i + 1) * 31);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  const prefix = MAINE_ROOM_PREFIXES[h1 % MAINE_ROOM_PREFIXES.length] ?? 'CASCO';
  const digits = 1000 + (h2 % 9000);
  return `${prefix}-${String(digits).padStart(4, '0')}`;
}

/**
 * Returns the first valid Maine room code from `candidates`, or derives/generates
 * a stable fallback when none is present (e.g. legacy `'SOLO-LOCAL'` saves).
 */
export function resolvePersistentRoomCode(
  candidates: readonly (string | null | undefined)[],
  fallbackSeed?: number | string,
): string {
  for (const raw of candidates) {
    if (typeof raw === 'string' && raw.trim().length > 0) {
      const normalized = normalizeRoomCode(raw);
      if (isValidRoomCode(normalized)) {
        return normalized;
      }
    }
  }
  return fallbackSeed !== undefined
    ? deriveDeterministicRoomCode(fallbackSeed)
    : generateRoomCode();
}

export interface BrowserHistoryWindowLike {
  readonly location?: { readonly href: string };
  readonly history?: {
    replaceState(data: unknown, unused: string, url?: string | URL | null): void;
  };
}

/**
 * Synchronizes `?room=<CODE>` (and `&watch=1` only when spectating) in the
 * browser address bar via `history.replaceState` without disturbing path, hash,
 * or unrelated query parameters. Pass `roomCode: null` on explicit `leaveRoom()`
 * to remove room query parameters cleanly.
 */
export function syncRoomUrlInBrowser(
  params: {
    readonly roomCode: string | null;
    readonly asSpectator?: boolean;
  },
  targets?: { readonly win?: BrowserHistoryWindowLike | null },
): string | null {
  const win =
    targets?.win !== undefined
      ? targets.win
      : typeof window !== 'undefined'
        ? (window as unknown as BrowserHistoryWindowLike)
        : null;
  if (!win?.location?.href || typeof win.history?.replaceState !== 'function') {
    return null;
  }
  try {
    const url = new URL(win.location.href);
    if (params.roomCode && isValidRoomCode(params.roomCode)) {
      url.searchParams.set('room', normalizeRoomCode(params.roomCode));
      if (params.asSpectator === true) {
        url.searchParams.set('watch', '1');
        url.searchParams.delete('spectator');
      } else {
        url.searchParams.delete('watch');
        url.searchParams.delete('spectator');
      }
    } else if (params.roomCode === null) {
      url.searchParams.delete('room');
      url.searchParams.delete('watch');
      url.searchParams.delete('spectator');
    } else {
      return win.location.href;
    }
    const nextHref = url.toString();
    if (nextHref !== win.location.href) {
      win.history.replaceState(null, '', nextHref);
    }
    return nextHref;
  } catch {
    return null;
  }
}

export function normalizeRoomCode(input: string): string {
  const cleaned = input.trim().toUpperCase().replace(/[\s_]+/g, '-');
  const direct = ROOM_CODE_PATTERN.exec(cleaned);
  if (direct) {
    return `${direct[1]}-${direct[2]}`;
  }
  const alnum = cleaned.replace(/[^A-Z0-9]/g, '');
  const compact = COMPACT_ROOM_CODE_PATTERN.exec(alnum);
  if (compact) {
    return `${compact[1]}-${compact[2]}`;
  }
  return cleaned;
}

export function isValidRoomCode(code: string): boolean {
  return ROOM_CODE_PATTERN.test(normalizeRoomCode(code));
}

export function roomCodeToPeerId(roomCode: string): string {
  const normalized = normalizeRoomCode(roomCode);
  return `${PEER_ID_PREFIX}${normalized.toLowerCase()}`;
}

export function peerIdToRoomCode(peerId: string): string | null {
  if (!peerId.startsWith(PEER_ID_PREFIX)) {
    return null;
  }
  const rest = peerId.slice(PEER_ID_PREFIX.length);
  const normalized = normalizeRoomCode(rest);
  return isValidRoomCode(normalized) ? normalized : null;
}

export function buildInviteUrl(
  roomCode: string,
  baseUrl?: string,
  options?: { readonly asSpectator?: boolean },
): string {
  const normalized = normalizeRoomCode(roomCode);
  const originUrl =
    baseUrl ??
    (typeof window !== 'undefined' && window.location?.href
      ? window.location.href
      : 'https://elder-seals.local/');
  try {
    const url = new URL(originUrl);
    url.searchParams.set('room', normalized);
    if (options?.asSpectator) {
      url.searchParams.set('watch', '1');
    } else {
      url.searchParams.delete('watch');
    }
    return url.toString();
  } catch {
    return options?.asSpectator
      ? `?room=${encodeURIComponent(normalized)}&watch=1`
      : `?room=${encodeURIComponent(normalized)}`;
  }
}

export function buildWatchInviteUrl(roomCode: string, baseUrl?: string): string {
  return buildInviteUrl(roomCode, baseUrl, { asSpectator: true });
}

export interface ParsedInviteLink {
  readonly roomCode: string;
  readonly asSpectator: boolean;
}

export function parseInviteFromUrl(searchOrUrl?: string): ParsedInviteLink | null {
  const source =
    searchOrUrl ??
    (typeof window !== 'undefined' && window.location?.search
      ? window.location.search
      : '');
  if (!source) {
    return null;
  }
  let params: URLSearchParams;
  try {
    if (source.includes('://')) {
      params = new URL(source).searchParams;
    } else {
      const qs = source.startsWith('?') ? source.slice(1) : source;
      params = new URLSearchParams(qs);
    }
  } catch {
    return null;
  }
  const rawRoom = params.get('room');
  if (!rawRoom) {
    return null;
  }
  const normalized = normalizeRoomCode(rawRoom);
  if (!isValidRoomCode(normalized)) {
    return null;
  }
  const watchFlag = (params.get('watch') ?? params.get('spectator') ?? '').trim().toLowerCase();
  const asSpectator = watchFlag === '1' || watchFlag === 'true' || watchFlag === 'yes';
  return { roomCode: normalized, asSpectator };
}

export function parseRoomCodeFromUrl(searchOrUrl?: string): string | null {
  return parseInviteFromUrl(searchOrUrl)?.roomCode ?? null;
}
