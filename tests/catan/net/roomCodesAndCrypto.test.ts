import { describe, expect, it } from 'vitest';
import {
  CatanPeerJsHostTransport,
  isCatanConnectionBackpressured,
  liveCatanEngineAdapter,
} from '../../../src/catan/net';
import {
  decryptRecoveryPayload,
  encryptRecoveryPayload,
  generateRecoveryKey,
  isEncryptedRecoveryEnvelope,
} from '../../../src/catan/net/recoveryCrypto';
import {
  buildCatanInviteUrl,
  buildCatanWatchInviteUrl,
  CATAN_PEER_ID_PREFIX,
  catanRoomCodeToPeerId,
  deriveDeterministicCatanRoomCode,
  generateAlphaNumericCatanRoomCode,
  generateCatanRoomCode,
  isValidCatanRoomCode,
  normalizeCatanRoomCode,
  parseCatanInviteFromUrl,
  peerIdToCatanRoomCode,
  resolvePersistentCatanRoomCode,
  syncCatanRoomUrlInBrowser,
} from '../../../src/catan/net/roomCodes';

describe('Isles of Casco Room Codes & Deep Links', () => {
  it('generates and normalizes persistent IC-XXXX room codes and PeerJS IDs', () => {
    const code = generateCatanRoomCode(() => 0.42);
    expect(code).toMatch(/^IC-\d{4}$/);
    expect(isValidCatanRoomCode(code)).toBe(true);

    const alpha = generateAlphaNumericCatanRoomCode(() => 0.31);
    expect(alpha).toMatch(/^IC-[2-9A-Z]{4}$/);
    expect(isValidCatanRoomCode(alpha)).toBe(true);

    expect(normalizeCatanRoomCode('  ic 4821 ')).toBe('IC-4821');
    expect(normalizeCatanRoomCode('ick7m2')).toBe('IC-K7M2');
    expect(isValidCatanRoomCode('CASCO-4821')).toBe(false);

    const peerId = catanRoomCodeToPeerId('IC-4821');
    expect(peerId).toBe(`${CATAN_PEER_ID_PREFIX}ic-4821`);
    expect(peerIdToCatanRoomCode(peerId)).toBe('IC-4821');
    expect(peerIdToCatanRoomCode('elder-seals-v1-casco-4821')).toBeNull();
  });

  it('derives deterministic fallback codes and builds/parses game=catan invite URLs', () => {
    const a = deriveDeterministicCatanRoomCode('ic_seed_42');
    const b = deriveDeterministicCatanRoomCode('ic_seed_42');
    expect(a).toBe(b);
    expect(isValidCatanRoomCode(a)).toBe(true);

    expect(resolvePersistentCatanRoomCode([null, 'invalid', 'ic9001'], 42)).toBe('IC-9001');
    expect(resolvePersistentCatanRoomCode([null, ''], 'ic_seed_42')).toBe(a);

    const playUrl = buildCatanInviteUrl('ic4821', 'https://arcade.local/');
    expect(playUrl).toBe('https://arcade.local/?game=catan&room=IC-4821');
    expect(parseCatanInviteFromUrl(playUrl)).toEqual({
      roomCode: 'IC-4821',
      asSpectator: false,
    });

    const watchUrl = buildCatanWatchInviteUrl('IC-4821', 'https://arcade.local/');
    expect(watchUrl).toBe('https://arcade.local/?game=catan&room=IC-4821&watch=1');
    expect(parseCatanInviteFromUrl(watchUrl)).toEqual({
      roomCode: 'IC-4821',
      asSpectator: true,
    });
  });

  it('synchronizes ?game=catan&room=IC-XXXX in browser history cleanly', () => {
    let href = 'https://arcade.local/?clean=1';
    const win = {
      location: {
        get href() {
          return href;
        },
      },
      history: {
        replaceState(_data: unknown, _unused: string, url?: string | URL | null) {
          if (typeof url === 'string') href = url;
        },
      },
    };
    const next = syncCatanRoomUrlInBrowser({ roomCode: 'ic-7744', asSpectator: true }, { win });
    expect(next).toBe('https://arcade.local/?clean=1&game=catan&room=IC-7744&watch=1');
    const cleared = syncCatanRoomUrlInBrowser({ roomCode: null }, { win });
    expect(cleared).toBe('https://arcade.local/?clean=1&game=catan');
  });
});

describe('Host-Only Encrypted Recovery Envelope', () => {
  it('encrypts hidden hands with zero plaintext leakage and detects wrong key or tampering', () => {
    const secretPayload = JSON.stringify({
      devDeck: ['victory_point', 'monopoly', 'knight'],
      secretHands: [{ timber: 4, iron: 3, hiddenVp: 2 }],
    });
    const key = generateRecoveryKey();
    const otherKey = generateRecoveryKey();

    const env = encryptRecoveryPayload(secretPayload, key);
    expect(isEncryptedRecoveryEnvelope(env)).toBe(true);
    expect(env.ciphertext).not.toContain('victory_point');
    expect(env.ciphertext).not.toContain('monopoly');
    expect(env.ciphertext).not.toContain('timber');

    const ok = decryptRecoveryPayload(env, key);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.plaintextJson).toBe(secretPayload);
    }

    const wrongKey = decryptRecoveryPayload(env, otherKey);
    expect(wrongKey.ok).toBe(false);

    const tampered = {
      ...env,
      ciphertext: env.ciphertext.slice(0, -2) + (env.ciphertext.endsWith('AA') ? 'BB' : 'AA'),
    };
    expect(decryptRecoveryPayload(tampered, key).ok).toBe(false);

    // Fixed 512-byte block padding eliminates CTR length oracle across differing card/resource names
    const envShort = encryptRecoveryPayload(
      JSON.stringify({ card: 'road_works', res: 'iron' }),
      key,
    );
    const envLong = encryptRecoveryPayload(
      JSON.stringify({ card: 'maritime_charter', res: 'granite' }),
      key,
    );
    expect(envShort.ciphertext.length).toBe(envLong.ciphertext.length);
  });

  it('retries preferred IC-XXXX room code on unavailable-id and checks spectator backpressure cleanly', async () => {
    expect(isCatanConnectionBackpressured({ dataChannel: { bufferedAmount: 100 } })).toBe(false);
    expect(isCatanConnectionBackpressured({ dataChannel: { bufferedAmount: 600_000 } })).toBe(true);

    const attemptedPeerIds: string[] = [];
    const peerFactory = (peerId: string) => {
      attemptedPeerIds.push(peerId);
      const handlers = new Map<string, (...args: unknown[]) => void>();
      const fake = {
        destroyed: false,
        disconnected: false,
        on(ev: string, cb: (...args: unknown[]) => void) {
          handlers.set(ev, cb);
          if (ev === 'error' && attemptedPeerIds.length <= 2) {
            setTimeout(() => cb({ type: 'unavailable-id', message: 'ID taken' }), 0);
          } else if (ev === 'open' && attemptedPeerIds.length > 2) {
            setTimeout(() => cb(), 0);
          }
          return fake;
        },
        reconnect() {},
        destroy() {
          fake.destroyed = true;
        },
      };
      return fake;
    };

    const host = new CatanPeerJsHostTransport({
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      preferredRoomCode: 'IC-4444',
      unavailableIdMaxRetries: 1,
      unavailableIdRetryDelayMs: 5,
      peerFactory: peerFactory as never,
    });

    if (host.getConnectionInfo().status !== 'connected') {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          unsub();
          resolve();
        }, 500);
        const unsub = host.subscribe('connectionChanged', (info) => {
          if (info.status === 'connected') {
            clearTimeout(timer);
            unsub();
            resolve();
          }
        });
      });
    }
    // Attempt 1: IC-4444 -> unavailable-id -> retry Attempt 2: IC-4444 -> unavailable-id -> Attempt 3: fresh IC-XXXX fallback
    expect(attemptedPeerIds[0]).toBe('isles-of-casco-v1-ic-4444');
    expect(attemptedPeerIds[1]).toBe('isles-of-casco-v1-ic-4444');
    expect(attemptedPeerIds.length).toBeGreaterThanOrEqual(3);
    expect(attemptedPeerIds[2]).not.toBe('isles-of-casco-v1-ic-4444');
    expect(host.getConnectionInfo().status).toBe('connected');
    host.dispose();
  });
});
