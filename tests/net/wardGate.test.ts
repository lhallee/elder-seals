import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_WARD_PASSPHRASE_HASH,
  getExpectedWardHash,
  getWardStatus,
  isWardUnlocked,
  lockWard,
  sha256Hex,
  sha256HexSync,
  unlockWard,
  verifyWardPassphrase,
  verifyWardPassphraseSync,
  WARD_STORAGE_KEY,
} from '../../src/auth/wardGate';
import { createMemoryStoragePair } from './testHelpers';

const DUMMY_TEST_PASSPHRASE = 'example-test-ward';
const DUMMY_TEST_HASH = sha256HexSync(DUMMY_TEST_PASSPHRASE);

describe('Passphrase Ward Gate (wardGate.ts)', () => {
  it('computes RFC/FIPS-180-4 exact SHA-256 digests synchronously and asynchronously', async () => {
    const vectors: readonly [string, string][] = [
      ['', 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
      ['abc', 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'],
      [
        'The quick brown fox jumps over the lazy dog',
        'd7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592',
      ],
      [
        'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq',
        '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
      ],
    ];

    for (const [input, expected] of vectors) {
      expect(sha256HexSync(input)).toBe(expected);
      expect(await sha256Hex(input)).toBe(expected);
    }

    // Multi-byte UTF-8 parity between Web Crypto and sync fallback
    const utf8Sample = 'Passamaquoddy — 1926 Maine lighthouse ⚓';
    expect(await sha256Hex(utf8Sample)).toBe(sha256HexSync(utf8Sample));
  });

  it('exposes a valid 64-char lowercase hex SHA-256 DEFAULT_WARD_PASSPHRASE_HASH', () => {
    expect(DEFAULT_WARD_PASSPHRASE_HASH).toMatch(/^[0-9a-f]{64}$/);
    expect(DEFAULT_WARD_PASSPHRASE_HASH).not.toBe(sha256HexSync(''));
    expect(DEFAULT_WARD_PASSPHRASE_HASH).not.toBe(DUMMY_TEST_HASH);
  });

  it('falls back cleanly to synchronous SHA-256 when crypto.subtle is unavailable', async () => {
    const originalCrypto = globalThis.crypto;
    vi.stubGlobal('crypto', undefined);
    try {
      const digest = await sha256Hex(DUMMY_TEST_PASSPHRASE);
      expect(digest).toBe(DUMMY_TEST_HASH);
      expect(await verifyWardPassphrase(DUMMY_TEST_PASSPHRASE, DUMMY_TEST_HASH)).toBe(true);
    } finally {
      vi.stubGlobal('crypto', originalCrypto);
    }
  });

  it('verifies passphrases with whitespace/case tolerance and rejects wrong or empty inputs', async () => {
    expect(verifyWardPassphraseSync(DUMMY_TEST_PASSPHRASE, DUMMY_TEST_HASH)).toBe(true);
    expect(await verifyWardPassphrase('  Example-Test-Ward  ', DUMMY_TEST_HASH)).toBe(true);
    expect(await verifyWardPassphrase('EXAMPLE-TEST-WARD', DUMMY_TEST_HASH)).toBe(true);
    expect(await verifyWardPassphrase('', DUMMY_TEST_HASH)).toBe(false);
    expect(await verifyWardPassphrase('   ', DUMMY_TEST_HASH)).toBe(false);
    expect(await verifyWardPassphrase('wrong-ward', DUMMY_TEST_HASH)).toBe(false);
  });

  it('supports custom build-time SHA-256 hash overrides including case-sensitive secrets', async () => {
    const customHash = sha256HexSync('CascoBay!1926');
    expect(getExpectedWardHash(customHash)).toBe(customHash);
    expect(await verifyWardPassphrase('CascoBay!1926', customHash)).toBe(true);
    expect(await verifyWardPassphrase('cascobay!1926', customHash)).toBe(false);
    expect(await verifyWardPassphrase(DUMMY_TEST_PASSPHRASE, customHash)).toBe(false);

    // Invalid override falls back safely to default hash
    expect(getExpectedWardHash('not-a-valid-hex-hash')).toBe(DEFAULT_WARD_PASSPHRASE_HASH);
  });

  it('persists session-only vs remember-on-device unlock state and invalidates on lock or hash rotation', async () => {
    const { session, local, pair } = createMemoryStoragePair();

    expect(isWardUnlocked(pair, DUMMY_TEST_HASH)).toBe(false);

    // Wrong passphrase keeps locked
    const failed = await unlockWard('bad-guess', {
      storage: pair,
      remember: true,
      expectedHash: DUMMY_TEST_HASH,
    });
    expect(failed.ok).toBe(false);
    expect(failed.reason).toBe('incorrect_passphrase');
    expect(isWardUnlocked(pair, DUMMY_TEST_HASH)).toBe(false);

    // Empty passphrase returns explicit reason
    const empty = await unlockWard('   ', { storage: pair, expectedHash: DUMMY_TEST_HASH });
    expect(empty.ok).toBe(false);
    expect(empty.reason).toBe('empty_passphrase');

    // Unlock without remember -> sessionStorage only
    const sessUnlock = await unlockWard(DUMMY_TEST_PASSPHRASE, {
      storage: pair,
      remember: false,
      expectedHash: DUMMY_TEST_HASH,
      now: 1700000000000,
    });
    expect(sessUnlock.ok).toBe(true);
    expect(sessUnlock.status.unlocked).toBe(true);
    expect(sessUnlock.status.remembered).toBe(false);
    expect(session.getItem(WARD_STORAGE_KEY)).not.toBeNull();
    expect(local.getItem(WARD_STORAGE_KEY)).toBeNull();

    // Unlock with remember -> persists in localStorage too
    const rememberUnlock = await unlockWard(DUMMY_TEST_PASSPHRASE, {
      storage: pair,
      remember: true,
      expectedHash: DUMMY_TEST_HASH,
      now: 1700000005000,
    });
    expect(rememberUnlock.ok).toBe(true);
    expect(rememberUnlock.status.remembered).toBe(true);
    expect(local.getItem(WARD_STORAGE_KEY)).not.toBeNull();

    // New tab (empty sessionStorage) stays unlocked via localStorage
    const newTabPair = { session: createMemoryStoragePair().session, local };
    const status = getWardStatus(newTabPair, DUMMY_TEST_HASH);
    expect(status.unlocked).toBe(true);
    expect(status.remembered).toBe(true);

    // Rotating configured hash automatically re-locks stale stored tokens
    const rotatedHash = sha256HexSync('rotated-test-ward');
    expect(isWardUnlocked(newTabPair, rotatedHash)).toBe(false);

    // lockWard clears both storages
    lockWard(pair);
    expect(isWardUnlocked(pair, DUMMY_TEST_HASH)).toBe(false);
    expect(session.getItem(WARD_STORAGE_KEY)).toBeNull();
    expect(local.getItem(WARD_STORAGE_KEY)).toBeNull();
  });
});
