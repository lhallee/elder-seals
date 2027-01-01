/**
 * Passphrase Ward Gate ("Speak the Ward") for Elder Seals.
 *
 * Client-side SHA-256 verification keeps casual visitors to the public
 * github.io site behind an atmospheric 1920s Maine ward screen without storing
 * the plaintext passphrase anywhere in the built bundle.
 *
 * Default build-time digest corresponds to the team passphrase configured via
 * `VITE_WARD_PASSPHRASE_HASH` (64-char lowercase hex SHA-256).
 */

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface StoragePair {
  readonly session: StorageLike | null;
  readonly local: StorageLike | null;
}

export interface WardStatus {
  readonly unlocked: boolean;
  readonly remembered: boolean;
  readonly unlockedAt: number | null;
  readonly expectedHash: string;
}

export interface WardUnlockOptions {
  readonly remember?: boolean;
  readonly storage?: StoragePair;
  readonly expectedHash?: string;
  readonly now?: number;
}

export interface WardUnlockResult {
  readonly ok: boolean;
  readonly status: WardStatus;
  readonly reason?: 'empty_passphrase' | 'incorrect_passphrase';
}

interface PersistedWardToken {
  readonly version: 1;
  readonly hash: string;
  readonly unlockedAt: number;
}

export const WARD_STORAGE_KEY = 'elder_seals.ward_session.v1';
export const GM_STORAGE_KEY = 'elder_seals.gm_session.v1';

/**
 * Default SHA-256 hex digest (UTF-8, lowercase) used when `VITE_WARD_PASSPHRASE_HASH`
 * is not provided at build time. Override via `VITE_WARD_PASSPHRASE_HASH=<64-hex>`.
 */
export const DEFAULT_WARD_PASSPHRASE_HASH =
  '65637b6e8e41f959d522e47a285b13d38815eb1e54f1dd2a3891b8d8476dbe90';

/**
 * Default SHA-256 hex digest (UTF-8, lowercase) for Keeper / Game Master global
 * override mode when `VITE_GM_PASSPHRASE_HASH` is not set at build time.
 * Override via `VITE_GM_PASSPHRASE_HASH=<64-hex>`.
 */
export const DEFAULT_GM_PASSPHRASE_HASH =
  'a16e5a47f5a94dfc68ef79e60a9d3f05cea70ff2b1101be66f004bd47412613b';

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

// ---------------------------------------------------------------------------
// Pure FIPS-180-4 SHA-256 Synchronous Implementation (UTF-8 -> lowercase hex)
// Used for non-secure HTTP origins (e.g. LAN IPs where crypto.subtle is absent)
// and deterministic test contexts.
// ---------------------------------------------------------------------------

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

const SHA256_INIT = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

function encodeUtf8(input: string): Uint8Array {
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(input);
  }
  const bytes: number[] = [];
  for (let i = 0; i < input.length; i += 1) {
    let code = input.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < input.length) {
      const low = input.charCodeAt(i + 1);
      if (low >= 0xdc00 && low <= 0xdfff) {
        code = ((code - 0xd800) << 10) + (low - 0xdc00) + 0x10000;
        i += 1;
      }
    }
    if (code < 0x80) {
      bytes.push(code);
    } else if (code < 0x800) {
      bytes.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
    } else if (code < 0x10000) {
      bytes.push(
        0xe0 | (code >> 12),
        0x80 | ((code >> 6) & 0x3f),
        0x80 | (code & 0x3f),
      );
    } else {
      bytes.push(
        0xf0 | (code >> 18),
        0x80 | ((code >> 12) & 0x3f),
        0x80 | ((code >> 6) & 0x3f),
        0x80 | (code & 0x3f),
      );
    }
  }
  return new Uint8Array(bytes);
}

function rotr(value: number, bits: number): number {
  return ((value >>> bits) | (value << (32 - bits))) >>> 0;
}

function bytesToHex(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i += 1) {
    out += (bytes[i] ?? 0).toString(16).padStart(2, '0');
  }
  return out;
}

/**
 * Synchronous pure-TypeScript SHA-256 digest returning 64-char lowercase hex.
 */
export function sha256HexSync(input: string): string {
  const data = encodeUtf8(input);
  const bitLenHi = Math.floor((data.length * 8) / 0x100000000);
  const bitLenLo = (data.length * 8) >>> 0;

  // Pad to multiple of 64 bytes with 0x80, zero bytes, and 64-bit big-endian bit length.
  const paddedLen = Math.ceil((data.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(data);
  padded[data.length] = 0x80;

  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, bitLenHi, false);
  view.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = SHA256_INIT[0]!;
  let h1 = SHA256_INIT[1]!;
  let h2 = SHA256_INIT[2]!;
  let h3 = SHA256_INIT[3]!;
  let h4 = SHA256_INIT[4]!;
  let h5 = SHA256_INIT[5]!;
  let h6 = SHA256_INIT[6]!;
  let h7 = SHA256_INIT[7]!;

  const w = new Uint32Array(64);

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const w15 = w[i - 15]!;
      const w2 = w[i - 2]!;
      const s0 = (rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >>> 3)) >>> 0;
      const s1 = (rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >>> 10)) >>> 0;
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i += 1) {
      const s1 = (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) >>> 0;
      const ch = ((e & f) ^ (~e & g)) >>> 0;
      const temp1 = (h + s1 + ch + SHA256_K[i]! + w[i]!) >>> 0;
      const s0 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const temp2 = (s0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const outView = new DataView(out.buffer);
  outView.setUint32(0, h0, false);
  outView.setUint32(4, h1, false);
  outView.setUint32(8, h2, false);
  outView.setUint32(12, h3, false);
  outView.setUint32(16, h4, false);
  outView.setUint32(20, h5, false);
  outView.setUint32(24, h6, false);
  outView.setUint32(28, h7, false);
  return bytesToHex(out);
}

/**
 * Asynchronous SHA-256 hex digest using Web Crypto `crypto.subtle.digest` when
 * available, falling back cleanly to `sha256HexSync` in non-secure contexts.
 */
export async function sha256Hex(input: string): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === 'function') {
    try {
      const bytes = encodeUtf8(input);
      const buffer = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(buffer).set(bytes);
      const digest = await subtle.digest('SHA-256', buffer);
      return bytesToHex(new Uint8Array(digest));
    } catch {
      return sha256HexSync(input);
    }
  }
  return sha256HexSync(input);
}

function constantTimeHexEqual(a: string, b: string): boolean {
  if (a.length !== b.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

/**
 * Reads `VITE_WARD_PASSPHRASE_HASH` from Vite build env if present and valid,
 * otherwise returns `DEFAULT_WARD_PASSPHRASE_HASH`.
 */
export function getExpectedWardHash(overrideHash?: string): string {
  const candidate =
    overrideHash ??
    (typeof import.meta !== 'undefined' &&
    typeof import.meta.env === 'object' &&
    import.meta.env !== null &&
    typeof (import.meta.env as Record<string, unknown>).VITE_WARD_PASSPHRASE_HASH === 'string'
      ? ((import.meta.env as Record<string, unknown>).VITE_WARD_PASSPHRASE_HASH as string)
      : undefined);

  if (typeof candidate === 'string') {
    const cleaned = candidate.trim().toLowerCase();
    if (SHA256_HEX_RE.test(cleaned)) {
      return cleaned;
    }
  }
  return DEFAULT_WARD_PASSPHRASE_HASH;
}

export function normalizePassphrase(input: string): string {
  return input.trim();
}

export async function verifyWardPassphrase(
  passphrase: string,
  expectedHash?: string,
): Promise<boolean> {
  const trimmed = normalizePassphrase(passphrase);
  if (trimmed.length === 0) {
    return false;
  }
  const target = getExpectedWardHash(expectedHash);
  const exactDigest = await sha256Hex(trimmed);
  if (constantTimeHexEqual(exactDigest, target)) {
    return true;
  }
  const lowered = trimmed.toLowerCase();
  if (lowered !== trimmed) {
    const lowerDigest = await sha256Hex(lowered);
    return constantTimeHexEqual(lowerDigest, target);
  }
  return false;
}

export function verifyWardPassphraseSync(
  passphrase: string,
  expectedHash?: string,
): boolean {
  const trimmed = normalizePassphrase(passphrase);
  if (trimmed.length === 0) {
    return false;
  }
  const target = getExpectedWardHash(expectedHash);
  const exactDigest = sha256HexSync(trimmed);
  if (constantTimeHexEqual(exactDigest, target)) {
    return true;
  }
  const lowered = trimmed.toLowerCase();
  if (lowered !== trimmed) {
    const lowerDigest = sha256HexSync(lowered);
    return constantTimeHexEqual(lowerDigest, target);
  }
  return false;
}

// ---------------------------------------------------------------------------
// Session & Persistent Browser Unlock Storage
// ---------------------------------------------------------------------------

function safeGetBrowserStorage(kind: 'sessionStorage' | 'localStorage'): StorageLike | null {
  try {
    if (typeof window === 'undefined') {
      return null;
    }
    const store = window[kind];
    return store ?? null;
  } catch {
    return null;
  }
}

export function getDefaultStoragePair(): StoragePair {
  return {
    session: safeGetBrowserStorage('sessionStorage'),
    local: safeGetBrowserStorage('localStorage'),
  };
}

function readToken(store: StorageLike | null): PersistedWardToken | null {
  if (!store) {
    return null;
  }
  try {
    const raw = store.getItem(WARD_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed: unknown = JSON.parse(raw);
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      (parsed as Record<string, unknown>).version === 1 &&
      typeof (parsed as Record<string, unknown>).hash === 'string' &&
      typeof (parsed as Record<string, unknown>).unlockedAt === 'number'
    ) {
      return parsed as PersistedWardToken;
    }
    return null;
  } catch {
    return null;
  }
}

function writeToken(store: StorageLike | null, token: PersistedWardToken): void {
  if (!store) {
    return;
  }
  try {
    store.setItem(WARD_STORAGE_KEY, JSON.stringify(token));
  } catch {
    // Ignore quota / private-browsing storage write errors.
  }
}

function removeToken(store: StorageLike | null): void {
  if (!store) {
    return;
  }
  try {
    store.removeItem(WARD_STORAGE_KEY);
  } catch {
    // Ignore storage removal errors.
  }
}

export function getWardStatus(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): WardStatus {
  const target = getExpectedWardHash(expectedHash);
  const localToken = readToken(storage.local);
  if (localToken && constantTimeHexEqual(localToken.hash, target)) {
    return {
      unlocked: true,
      remembered: true,
      unlockedAt: localToken.unlockedAt,
      expectedHash: target,
    };
  }
  const sessionToken = readToken(storage.session);
  if (sessionToken && constantTimeHexEqual(sessionToken.hash, target)) {
    return {
      unlocked: true,
      remembered: false,
      unlockedAt: sessionToken.unlockedAt,
      expectedHash: target,
    };
  }
  return {
    unlocked: false,
    remembered: false,
    unlockedAt: null,
    expectedHash: target,
  };
}

export function isWardUnlocked(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): boolean {
  return getWardStatus(storage, expectedHash).unlocked;
}

export async function unlockWard(
  passphrase: string,
  options: WardUnlockOptions = {},
): Promise<WardUnlockResult> {
  const storage = options.storage ?? getDefaultStoragePair();
  const target = getExpectedWardHash(options.expectedHash);
  const trimmed = normalizePassphrase(passphrase);

  if (trimmed.length === 0) {
    return {
      ok: false,
      status: getWardStatus(storage, target),
      reason: 'empty_passphrase',
    };
  }

  const valid = await verifyWardPassphrase(trimmed, target);
  if (!valid) {
    return {
      ok: false,
      status: getWardStatus(storage, target),
      reason: 'incorrect_passphrase',
    };
  }

  const remember = options.remember ?? false;
  const token: PersistedWardToken = {
    version: 1,
    hash: target,
    unlockedAt: options.now ?? Date.now(),
  };

  writeToken(storage.session, token);
  if (remember) {
    writeToken(storage.local, token);
  } else {
    removeToken(storage.local);
  }

  return {
    ok: true,
    status: {
      unlocked: true,
      remembered: remember,
      unlockedAt: token.unlockedAt,
      expectedHash: target,
    },
  };
}

export function lockWard(storage: StoragePair = getDefaultStoragePair()): void {
  removeToken(storage.session);
  removeToken(storage.local);
}

// ---------------------------------------------------------------------------
// Keeper / Game Master Global Override Auth (SHA-256 Hash-Only Verification)
// ---------------------------------------------------------------------------

export interface GmStatus {
  readonly unlocked: boolean;
  readonly remembered: boolean;
  readonly unlockedAt: number | null;
  readonly expectedHash: string;
}

export interface GmUnlockOptions {
  /** Defaults to `false` (sessionStorage only) so closing the tab locks GM mode. */
  readonly remember?: boolean;
  readonly storage?: StoragePair;
  readonly expectedHash?: string;
  readonly now?: number;
}

export interface GmUnlockResult {
  readonly ok: boolean;
  readonly status: GmStatus;
  readonly hashProof: string | null;
  readonly reason?: 'empty_passphrase' | 'incorrect_passphrase';
}

function readTokenByKey(store: StorageLike | null, key: string): PersistedWardToken | null {
  if (!store) {
    return null;
  }
  try {
    const raw = store.getItem(key);
    if (!raw) {
      return null;
    }
    const parsed: unknown = JSON.parse(raw);
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      (parsed as Record<string, unknown>).version === 1 &&
      typeof (parsed as Record<string, unknown>).hash === 'string' &&
      typeof (parsed as Record<string, unknown>).unlockedAt === 'number'
    ) {
      return parsed as PersistedWardToken;
    }
    return null;
  } catch {
    return null;
  }
}

function writeTokenByKey(
  store: StorageLike | null,
  key: string,
  token: PersistedWardToken,
): void {
  if (!store) {
    return;
  }
  try {
    store.setItem(key, JSON.stringify(token));
  } catch {
    // Ignore storage write errors.
  }
}

function removeTokenByKey(store: StorageLike | null, key: string): void {
  if (!store) {
    return;
  }
  try {
    store.removeItem(key);
  } catch {
    // Ignore storage removal errors.
  }
}

/**
 * Reads `VITE_GM_PASSPHRASE_HASH` from Vite build env if present and valid,
 * otherwise returns `DEFAULT_GM_PASSPHRASE_HASH`.
 */
export function getExpectedGmHash(overrideHash?: string): string {
  const candidate =
    overrideHash ??
    (typeof import.meta !== 'undefined' &&
    typeof import.meta.env === 'object' &&
    import.meta.env !== null &&
    typeof (import.meta.env as Record<string, unknown>).VITE_GM_PASSPHRASE_HASH === 'string'
      ? ((import.meta.env as Record<string, unknown>).VITE_GM_PASSPHRASE_HASH as string)
      : undefined);

  if (typeof candidate === 'string') {
    const cleaned = candidate.trim().toLowerCase();
    if (SHA256_HEX_RE.test(cleaned)) {
      return cleaned;
    }
  }
  return DEFAULT_GM_PASSPHRASE_HASH;
}

/**
 * Verifies a wire-transmitted 64-char hex GM hash proof in constant time
 * against the host's configured expected GM hash.
 */
export function verifyGmHashProof(proof: string, expectedHash?: string): boolean {
  if (typeof proof !== 'string') {
    return false;
  }
  const cleaned = proof.trim().toLowerCase();
  if (!SHA256_HEX_RE.test(cleaned)) {
    return false;
  }
  return constantTimeHexEqual(cleaned, getExpectedGmHash(expectedHash));
}

export async function verifyGmPassphrase(
  passphrase: string,
  expectedHash?: string,
): Promise<boolean> {
  const trimmed = normalizePassphrase(passphrase);
  if (trimmed.length === 0) {
    return false;
  }
  const target = getExpectedGmHash(expectedHash);
  const exactDigest = await sha256Hex(trimmed);
  if (constantTimeHexEqual(exactDigest, target)) {
    return true;
  }
  const upper = trimmed.toUpperCase();
  if (upper !== trimmed) {
    const upperDigest = await sha256Hex(upper);
    if (constantTimeHexEqual(upperDigest, target)) {
      return true;
    }
  }
  const lower = trimmed.toLowerCase();
  if (lower !== trimmed && lower !== upper) {
    const lowerDigest = await sha256Hex(lower);
    return constantTimeHexEqual(lowerDigest, target);
  }
  return false;
}

export function verifyGmPassphraseSync(
  passphrase: string,
  expectedHash?: string,
): boolean {
  const trimmed = normalizePassphrase(passphrase);
  if (trimmed.length === 0) {
    return false;
  }
  const target = getExpectedGmHash(expectedHash);
  const exactDigest = sha256HexSync(trimmed);
  if (constantTimeHexEqual(exactDigest, target)) {
    return true;
  }
  const upper = trimmed.toUpperCase();
  if (upper !== trimmed) {
    const upperDigest = sha256HexSync(upper);
    if (constantTimeHexEqual(upperDigest, target)) {
      return true;
    }
  }
  const lower = trimmed.toLowerCase();
  if (lower !== trimmed && lower !== upper) {
    const lowerDigest = sha256HexSync(lower);
    return constantTimeHexEqual(lowerDigest, target);
  }
  return false;
}

export function getGmStatus(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): GmStatus {
  const target = getExpectedGmHash(expectedHash);
  const sessionToken = readTokenByKey(storage.session, GM_STORAGE_KEY);
  if (sessionToken && constantTimeHexEqual(sessionToken.hash, target)) {
    return {
      unlocked: true,
      remembered: false,
      unlockedAt: sessionToken.unlockedAt,
      expectedHash: target,
    };
  }
  const localToken = readTokenByKey(storage.local, GM_STORAGE_KEY);
  if (localToken && constantTimeHexEqual(localToken.hash, target)) {
    return {
      unlocked: true,
      remembered: true,
      unlockedAt: localToken.unlockedAt,
      expectedHash: target,
    };
  }
  return {
    unlocked: false,
    remembered: false,
    unlockedAt: null,
    expectedHash: target,
  };
}

export function isGmUnlocked(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): boolean {
  return getGmStatus(storage, expectedHash).unlocked;
}

export function getStoredGmHashProof(
  storage: StoragePair = getDefaultStoragePair(),
  expectedHash?: string,
): string | null {
  const status = getGmStatus(storage, expectedHash);
  return status.unlocked ? status.expectedHash : null;
}

export async function unlockGmMode(
  passphrase: string,
  options: GmUnlockOptions = {},
): Promise<GmUnlockResult> {
  const storage = options.storage ?? getDefaultStoragePair();
  const target = getExpectedGmHash(options.expectedHash);
  const trimmed = normalizePassphrase(passphrase);

  if (trimmed.length === 0) {
    return {
      ok: false,
      status: getGmStatus(storage, target),
      hashProof: null,
      reason: 'empty_passphrase',
    };
  }

  const valid = await verifyGmPassphrase(trimmed, target);
  if (!valid) {
    return {
      ok: false,
      status: getGmStatus(storage, target),
      hashProof: null,
      reason: 'incorrect_passphrase',
    };
  }

  const remember = options.remember ?? false;
  const token: PersistedWardToken = {
    version: 1,
    hash: target,
    unlockedAt: options.now ?? Date.now(),
  };

  writeTokenByKey(storage.session, GM_STORAGE_KEY, token);
  if (remember) {
    writeTokenByKey(storage.local, GM_STORAGE_KEY, token);
  } else {
    removeTokenByKey(storage.local, GM_STORAGE_KEY);
  }

  return {
    ok: true,
    hashProof: target,
    status: {
      unlocked: true,
      remembered: remember,
      unlockedAt: token.unlockedAt,
      expectedHash: target,
    },
  };
}

export function lockGmMode(storage: StoragePair = getDefaultStoragePair()): void {
  removeTokenByKey(storage.session, GM_STORAGE_KEY);
  removeTokenByKey(storage.local, GM_STORAGE_KEY);
}
