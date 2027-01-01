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
