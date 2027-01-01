/**
 * Persistent Isles of Casco (`IC-XXXX`) room code generator, PeerJS ID mapper,
 * deep-link invite URL builder, and browser URL synchronizer.
 */

export const CATAN_ROOM_PREFIX = 'IC' as const;
export const CATAN_PEER_ID_PREFIX = 'isles-of-casco-v1-' as const;

/** Unambiguous characters (no 0/O or 1/I/L) for readable room codes. */
const ROOM_CODE_ALPHABET = '23456789ABCDEFGHJKMNPQRSTUVWXYZ';

const CATAN_ROOM_CODE_PATTERN = /^(IC|ISLES)-([A-Z0-9]{4})$/;
const CATAN_COMPACT_CODE_PATTERN = /^(IC|ISLES)([A-Z0-9]{4})$/;

/**
 * Generates a persistent Isles of Casco room code (`IC-XXXX`), defaulting to
 * 4 unambiguous digits/alphanumerics (e.g. `IC-4821` or `IC-7K3M`).
 */
export function generateCatanRoomCode(random: () => number = Math.random): string {
  // Prefer crisp 4-digit codes (`IC-1000..IC-9999`) for easy voice callout,
  // while `isValidCatanRoomCode` accepts any `IC-[A-Z0-9]{4}` code.
  const digits = 1000 + (Math.floor(random() * 9000) % 9000);
  return `${CATAN_ROOM_PREFIX}-${String(digits).padStart(4, '0')}`;
}

export function generateAlphaNumericCatanRoomCode(random: () => number = Math.random): string {
  let suffix = '';
  for (let i = 0; i < 4; i += 1) {
    const idx = Math.floor(random() * ROOM_CODE_ALPHABET.length) % ROOM_CODE_ALPHABET.length;
    suffix += ROOM_CODE_ALPHABET[idx] ?? '7';
  }
  return `${CATAN_ROOM_PREFIX}-${suffix}`;
}

/**
 * Deterministically maps a game seed or `gameId` to a valid `IC-XXXX` code
 * so even Solo/Local saves always carry a stable persistent room code.
 */
export function deriveDeterministicCatanRoomCode(seedInput: number | string): string {
  const text = String(seedInput);
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  const digits = 1000 + (h % 9000);
  return `${CATAN_ROOM_PREFIX}-${String(digits).padStart(4, '0')}`;
}

export function normalizeCatanRoomCode(input: string): string {
  const cleaned = input.trim().toUpperCase().replace(/[\s_]+/g, '-');
  const direct = CATAN_ROOM_CODE_PATTERN.exec(cleaned);
  if (direct) {
    return `${direct[1]}-${direct[2]}`;
  }
  const alnum = cleaned.replace(/[^A-Z0-9]/g, '');
  const compact = CATAN_COMPACT_CODE_PATTERN.exec(alnum);
  if (compact) {
    return `${compact[1]}-${compact[2]}`;
  }
  return cleaned;
}

export function isValidCatanRoomCode(code: string): boolean {
  return CATAN_ROOM_CODE_PATTERN.test(normalizeCatanRoomCode(code));
}

export function resolvePersistentCatanRoomCode(
  candidates: readonly (string | null | undefined)[],
  fallbackSeed?: number | string,
): string {
  for (const raw of candidates) {
    if (typeof raw === 'string' && raw.trim().length > 0) {
      const normalized = normalizeCatanRoomCode(raw);
      if (isValidCatanRoomCode(normalized)) {
        return normalized;
      }
    }
  }
  return fallbackSeed !== undefined
    ? deriveDeterministicCatanRoomCode(fallbackSeed)
    : generateCatanRoomCode();
}

export function catanRoomCodeToPeerId(roomCode: string): string {
  const normalized = normalizeCatanRoomCode(roomCode);
  return `${CATAN_PEER_ID_PREFIX}${normalized.toLowerCase()}`;
}

export function peerIdToCatanRoomCode(peerId: string): string | null {
  if (!peerId.startsWith(CATAN_PEER_ID_PREFIX)) {
    return null;
  }
  const rest = peerId.slice(CATAN_PEER_ID_PREFIX.length);
  const normalized = normalizeCatanRoomCode(rest);
  return isValidCatanRoomCode(normalized) ? normalized : null;
}

export function buildCatanInviteUrl(
  roomCode: string,
  baseUrl?: string,
  options?: { readonly asSpectator?: boolean },
): string {
  const normalized = normalizeCatanRoomCode(roomCode);
  const originUrl =
    baseUrl ??
    (typeof window !== 'undefined' && window.location?.href
      ? window.location.href
      : 'https://elder-seals.local/');
  try {
    const url = new URL(originUrl);
    url.searchParams.set('game', 'catan');
    url.searchParams.set('room', normalized);
    if (options?.asSpectator) {
      url.searchParams.set('watch', '1');
    } else {
      url.searchParams.delete('watch');
    }
    url.searchParams.delete('spectator');
    return url.toString();
  } catch {
    return options?.asSpectator
      ? `?game=catan&room=${encodeURIComponent(normalized)}&watch=1`
      : `?game=catan&room=${encodeURIComponent(normalized)}`;
  }
}

export function buildCatanWatchInviteUrl(roomCode: string, baseUrl?: string): string {
  return buildCatanInviteUrl(roomCode, baseUrl, { asSpectator: true });
}

export interface ParsedCatanInviteLink {
  readonly roomCode: string;
  readonly asSpectator: boolean;
}

export function parseCatanInviteFromUrl(searchOrUrl?: string): ParsedCatanInviteLink | null {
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
      const qIdx = source.indexOf('?');
      const qs = qIdx >= 0 ? source.slice(qIdx + 1) : source;
      params = new URLSearchParams(qs);
    }
  } catch {
    return null;
  }
  const rawRoom = params.get('room');
  if (!rawRoom) {
    return null;
  }
  const normalized = normalizeCatanRoomCode(rawRoom);
  if (!isValidCatanRoomCode(normalized)) {
    return null;
  }
  const watchFlag = (params.get('watch') ?? params.get('spectator') ?? '').trim().toLowerCase();
  const asSpectator = watchFlag === '1' || watchFlag === 'true' || watchFlag === 'yes';
  return { roomCode: normalized, asSpectator };
}

export interface CatanBrowserHistoryWindowLike {
  readonly location?: { readonly href: string };
  readonly history?: {
    replaceState(data: unknown, unused: string, url?: string | URL | null): void;
  };
}

/**
 * Synchronizes `?game=catan&room=IC-XXXX` (and `&watch=1` when spectating)
 * without clobbering unrelated query parameters.
 */
export function syncCatanRoomUrlInBrowser(
  params: {
    readonly roomCode: string | null;
    readonly asSpectator?: boolean;
  },
  targets?: { readonly win?: CatanBrowserHistoryWindowLike | null },
): string | null {
  const win =
    targets?.win !== undefined
      ? targets.win
      : typeof window !== 'undefined'
        ? (window as unknown as CatanBrowserHistoryWindowLike)
        : null;
  if (!win?.location?.href || typeof win.history?.replaceState !== 'function') {
    return null;
  }
  try {
    const url = new URL(win.location.href);
    url.searchParams.set('game', 'catan');
    if (params.roomCode && isValidCatanRoomCode(params.roomCode)) {
      url.searchParams.set('room', normalizeCatanRoomCode(params.roomCode));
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
