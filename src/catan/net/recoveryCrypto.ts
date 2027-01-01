/**
 * Authenticated symmetric encryption (SHA-256 CTR stream + Encrypt-then-MAC +
 * fixed 512-byte block padding) for Isles of Casco Host-Only Recovery Mirrors.
 *
 * Allows guests to carry an opaque, authenticated encrypted mirror of the
 * authoritative hidden-information game state so:
 * 1. ZERO opponent resources, hidden VP/Dev cards, devDeck order, or rngState
 *    ever leak in plaintext over WebRTC or into guest `localStorage`.
 * 2. Plaintext JSON is framed and padded to fixed 512-byte blocks before CTR
 *    encryption so ciphertext length NEVER leaks card names (e.g. `maritime_charter`
 *    vs `road_works`) or stolen resource name lengths.
 * 3. When a host reconnects, hands off the session recovery key (e.g. via GM
 *    handoff), or imports a save, the exact unredacted state decrypts with
 *    constant-time integrity verification.
 */

import { sha256HexSync } from '../../auth/wardGate';

export const RECOVERY_ENVELOPE_VERSION = 1 as const;
export const RECOVERY_PADDING_BLOCK_BYTES = 512 as const;

export interface EncryptedRecoveryEnvelope {
  readonly version: typeof RECOVERY_ENVELOPE_VERSION;
  readonly alg: 'sha256-ctr-mac';
  readonly nonce: string;
  readonly ciphertext: string;
  readonly mac: string;
}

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

function decodeUtf8(bytes: Uint8Array): string {
  if (typeof TextDecoder !== 'undefined') {
    return new TextDecoder().decode(bytes);
  }
  let out = '';
  for (let i = 0; i < bytes.length; ) {
    const b0 = bytes[i++] ?? 0;
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
    } else if ((b0 & 0xe0) === 0xc0) {
      const b1 = bytes[i++] ?? 0;
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (b1 & 0x3f));
    } else if ((b0 & 0xf0) === 0xe0) {
      const b1 = bytes[i++] ?? 0;
      const b2 = bytes[i++] ?? 0;
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
    } else {
      const b1 = bytes[i++] ?? 0;
      const b2 = bytes[i++] ?? 0;
      const b3 = bytes[i++] ?? 0;
      const cp =
        (((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f)) - 0x10000;
      out += String.fromCharCode(0xd800 | (cp >> 10), 0xdc00 | (cp & 0x3ff));
    }
  }
  return out;
}

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16) & 0xff;
  }
  return out;
}

function bytesToBase64(bytes: Uint8Array): string {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i] ?? 0;
    const b1 = i + 1 < bytes.length ? bytes[i + 1]! : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2]! : 0;
    const triple = (b0 << 16) | (b1 << 8) | b2;
    out += alphabet[(triple >> 18) & 0x3f];
    out += alphabet[(triple >> 12) & 0x3f];
    out += i + 1 < bytes.length ? alphabet[(triple >> 6) & 0x3f] : '=';
    out += i + 2 < bytes.length ? alphabet[triple & 0x3f] : '=';
  }
  return out;
}

function base64ToBytes(b64: string): Uint8Array | null {
  const cleaned = b64.replace(/\s+/g, '');
  if (cleaned.length % 4 !== 0) {
    return null;
  }
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const padding = cleaned.endsWith('==') ? 2 : cleaned.endsWith('=') ? 1 : 0;
  const outLen = (cleaned.length / 4) * 3 - padding;
  const out = new Uint8Array(outLen);
  let outIdx = 0;
  for (let i = 0; i < cleaned.length; i += 4) {
    const c0 = alphabet.indexOf(cleaned[i]!);
    const c1 = alphabet.indexOf(cleaned[i + 1]!);
    const c2 = cleaned[i + 2] === '=' ? 0 : alphabet.indexOf(cleaned[i + 2]!);
    const c3 = cleaned[i + 3] === '=' ? 0 : alphabet.indexOf(cleaned[i + 3]!);
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) {
      return null;
    }
    const triple = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (outIdx < outLen) out[outIdx++] = (triple >> 16) & 0xff;
    if (outIdx < outLen) out[outIdx++] = (triple >> 8) & 0xff;
    if (outIdx < outLen) out[outIdx++] = triple & 0xff;
  }
  return out;
}

function constantTimeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

function padPlaintextFrame(plainBytes: Uint8Array): Uint8Array {
  const unpaddedLen = 4 + plainBytes.length;
  const paddedLen =
    Math.max(1, Math.ceil(unpaddedLen / RECOVERY_PADDING_BLOCK_BYTES)) *
    RECOVERY_PADDING_BLOCK_BYTES;
  const frame = new Uint8Array(paddedLen);
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  view.setUint32(0, plainBytes.length, false);
  frame.set(plainBytes, 4);
  return frame;
}

function unpadPlaintextFrame(frame: Uint8Array): Uint8Array | null {
  if (frame.length < 4 || frame.length % RECOVERY_PADDING_BLOCK_BYTES !== 0) {
    return null;
  }
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const origLen = view.getUint32(0, false);
  if (origLen > frame.length - 4) {
    return null;
  }
  for (let i = 4 + origLen; i < frame.length; i += 1) {
    if (frame[i] !== 0) {
      return null;
    }
  }
  return frame.subarray(4, 4 + origLen);
}

function xorKeystream(data: Uint8Array, keyHex: string, nonce: string): Uint8Array {
  const out = new Uint8Array(data.length);
  let offset = 0;
  let counter = 0;
  while (offset < data.length) {
    const blockHex = sha256HexSync(`ic-ctr-v1:${keyHex}:${nonce}:${counter}`);
    const block = hexToBytes(blockHex);
    const take = Math.min(block.length, data.length - offset);
    for (let i = 0; i < take; i += 1) {
      out[offset + i] = data[offset + i]! ^ block[i]!;
    }
    offset += take;
    counter += 1;
  }
  return out;
}

function computeEnvelopeMac(keyHex: string, nonce: string, ciphertext: string): string {
  const macKey = sha256HexSync(`ic-mac-key-v1:${keyHex}`);
  return sha256HexSync(`ic-mac-v1:${macKey}:${nonce}:${ciphertext}`);
}

export function generateRecoveryKey(): string {
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const bytes = new Uint8Array(32);
    globalThis.crypto.getRandomValues(bytes);
    let hex = '';
    for (let i = 0; i < bytes.length; i += 1) {
      hex += (bytes[i] ?? 0).toString(16).padStart(2, '0');
    }
    return hex;
  }
  const seed = `${Date.now()}:${Math.random()}:${Math.random()}`;
  return sha256HexSync(`ic-recovery-key:${seed}`);
}

export function generateRecoveryNonce(): string {
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    let hex = '';
    for (let i = 0; i < bytes.length; i += 1) {
      hex += (bytes[i] ?? 0).toString(16).padStart(2, '0');
    }
    return hex;
  }
  return sha256HexSync(`ic-nonce:${Date.now()}:${Math.random()}`).slice(0, 32);
}

export function isEncryptedRecoveryEnvelope(raw: unknown): raw is EncryptedRecoveryEnvelope {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return false;
  }
  const r = raw as Record<string, unknown>;
  return (
    r.version === RECOVERY_ENVELOPE_VERSION &&
    r.alg === 'sha256-ctr-mac' &&
    typeof r.nonce === 'string' &&
    r.nonce.length >= 16 &&
    typeof r.ciphertext === 'string' &&
    r.ciphertext.length > 0 &&
    typeof r.mac === 'string' &&
    /^[0-9a-f]{64}$/.test(r.mac)
  );
}

export function encryptRecoveryPayload(
  plaintextJson: string,
  recoveryKey: string,
  nonce: string = generateRecoveryNonce(),
): EncryptedRecoveryEnvelope {
  const keyHex = sha256HexSync(`ic-enc-key-v1:${recoveryKey}`);
  const plainBytes = encodeUtf8(plaintextJson);
  const paddedFrame = padPlaintextFrame(plainBytes);
  const cipherBytes = xorKeystream(paddedFrame, keyHex, nonce);
  const ciphertext = bytesToBase64(cipherBytes);
  const mac = computeEnvelopeMac(recoveryKey, nonce, ciphertext);
  return {
    version: RECOVERY_ENVELOPE_VERSION,
    alg: 'sha256-ctr-mac',
    nonce,
    ciphertext,
    mac,
  };
}

export function decryptRecoveryPayload(
  envelope: EncryptedRecoveryEnvelope,
  recoveryKey: string,
): { readonly ok: true; readonly plaintextJson: string } | { readonly ok: false; readonly error: string } {
  if (!isEncryptedRecoveryEnvelope(envelope)) {
    return { ok: false, error: 'Invalid recovery envelope format.' };
  }
  if (!recoveryKey || recoveryKey.trim().length === 0) {
    return { ok: false, error: 'Missing recovery key.' };
  }
  const expectedMac = computeEnvelopeMac(recoveryKey, envelope.nonce, envelope.ciphertext);
  if (!constantTimeEqual(expectedMac, envelope.mac)) {
    return {
      ok: false,
      error: 'Recovery envelope integrity check failed (wrong key or tampered data).',
    };
  }
  const cipherBytes = base64ToBytes(envelope.ciphertext);
  if (!cipherBytes) {
    return { ok: false, error: 'Corrupted recovery ciphertext encoding.' };
  }
  const keyHex = sha256HexSync(`ic-enc-key-v1:${recoveryKey}`);
  const paddedFrame = xorKeystream(cipherBytes, keyHex, envelope.nonce);
  const unpadded = unpadPlaintextFrame(paddedFrame);
  if (!unpadded) {
    return { ok: false, error: 'Corrupted recovery frame padding.' };
  }
  return { ok: true, plaintextJson: decodeUtf8(unpadded) };
}
