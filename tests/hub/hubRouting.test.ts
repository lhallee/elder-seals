import { describe, expect, it } from 'vitest';
import {
  DEFAULT_WARD_PASSPHRASE_HASH,
  lockWard,
  sha256HexSync,
  unlockWard,
  type StorageLike,
  type StoragePair,
} from '../../src/auth/wardGate';
import {
  buildGameUrl,
  buildHubUrl,
  createLazyGameLoaderMap,
  GAME_IDS,
  GAME_LIST,
  GAME_REGISTRY,
  getGameEntry,
  getHubWardGateState,
  inferGameFromRoomCode,
  isGameId,
  isHubWardUnlocked,
  isValidHubRoomCode,
  normalizeGameId,
  normalizeHubRoomCode,
  parseQuickJoinInput,
  resolveHubRoute,
  subscribeToHubPopState,
  syncHubUrlInBrowser,
  type HubWindowLike,
} from '../../src/hub';

function createMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem(key: string): string | null {
      return map.get(key) ?? null;
    },
    setItem(key: string, value: string): void {
      map.set(key, value);
    },
    removeItem(key: string): void {
      map.delete(key);
    },
  };
}

function createFakeWindow(initialHref: string): {
  win: HubWindowLike;
  getHref(): string;
  historyCalls: { readonly method: 'push' | 'replace'; readonly url: string }[];
  firePopState(nextHref: string): void;
} {
  let href = initialHref;
  const historyCalls: { readonly method: 'push' | 'replace'; readonly url: string }[] = [];
  const listeners = new Map<string, Set<() => void>>();

  const win: HubWindowLike = {
    location: {
      get href() {
        return href;
      },
      get search() {
        return new URL(href).search;
      },
    },
    history: {
      pushState(_data, _unused, url) {
        if (typeof url === 'string') {
          href = url;
          historyCalls.push({ method: 'push', url });
        }
      },
      replaceState(_data, _unused, url) {
        if (typeof url === 'string') {
          href = url;
          historyCalls.push({ method: 'replace', url });
        }
      },
    },
    addEventListener(type, fn) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(fn as () => void);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn as () => void);
    },
  };

  return {
    win,
    getHref: () => href,
    historyCalls,
    firePopState(nextHref: string) {
      href = nextHref;
      for (const fn of listeners.get('popstate') ?? []) {
        fn();
      }
    },
  };
}

describe('Multi-Game Arcade Hub Registry', () => {
  it('registers Elder Seals and Isles of Casco with distinct metadata and peer prefixes', () => {
    expect(GAME_IDS).toEqual(['elder-seals', 'catan']);
    expect(GAME_LIST).toHaveLength(2);
    expect(isGameId('elder-seals')).toBe(true);
    expect(isGameId('catan')).toBe(true);
    expect(isGameId('other')).toBe(false);

    const es = getGameEntry('elder-seals');
    const ic = getGameEntry('catan');
    expect(es.title).toBe('Elder Seals');
    expect(es.cooperative).toBe(true);
    expect(es.hiddenInformation).toBe(false);
    expect(ic.title).toBe('Isles of Casco');
    expect(ic.cooperative).toBe(false);
    expect(ic.hiddenInformation).toBe(true);
    expect(es.peerIdPrefix).not.toBe(ic.peerIdPrefix);
    expect(GAME_REGISTRY.catan.roomCodePrefix).toBe('IC');
    expect(GAME_REGISTRY['elder-seals'].roomCodePrefix).toBe('ES');
  });

  it('normalizes canonical game IDs and friendly aliases', () => {
    expect(normalizeGameId('catan')).toBe('catan');
    expect(normalizeGameId('ISLES-OF-CASCO')).toBe('catan');
    expect(normalizeGameId('ic')).toBe('catan');
    expect(normalizeGameId('elder-seals')).toBe('elder-seals');
    expect(normalizeGameId('ES')).toBe('elder-seals');
    expect(normalizeGameId('unknown')).toBeNull();
    expect(normalizeGameId(null)).toBeNull();
  });

  it('freezes lazy loader maps without eagerly invoking either game loader', async () => {
    let esCalls = 0;
    let catanCalls = 0;
    const loaders = createLazyGameLoaderMap({
      'elder-seals': async () => {
        esCalls += 1;
        return { default: 'ElderSealsMock' };
      },
      catan: async () => {
        catanCalls += 1;
        return { default: 'CatanMock' };
      },
    });
    expect(esCalls).toBe(0);
    expect(catanCalls).toBe(0);
    const loaded = await loaders.catan();
    expect(loaded.default).toBe('CatanMock');
    expect(catanCalls).toBe(1);
    expect(esCalls).toBe(0);
  });
});

describe('Multi-Game Hub Routing & Persistent Room-Code Inference', () => {
  it('routes bare URL to Arcade Hub picker', () => {
    expect(resolveHubRoute('')).toEqual({
      screen: 'hub',
      gameId: null,
      roomCode: null,
      asSpectator: false,
      isLegacyInspect: false,
    });
    expect(resolveHubRoute('https://arcade.local/')).toEqual({
      screen: 'hub',
      gameId: null,
      roomCode: null,
      asSpectator: false,
      isLegacyInspect: false,
    });
  });

  it('routes ?game=catan&room=CODE and ?room=IC-... straight into Isles of Casco', () => {
    expect(resolveHubRoute('?game=catan&room=ic4821')).toEqual({
      screen: 'game',
      gameId: 'catan',
      roomCode: 'IC-4821',
      asSpectator: false,
      isLegacyInspect: false,
    });

    expect(resolveHubRoute('?room=IC-7392&watch=1')).toEqual({
      screen: 'game',
      gameId: 'catan',
      roomCode: 'IC-7392',
      asSpectator: true,
      isLegacyInspect: false,
    });

    expect(resolveHubRoute('?room=ic-k7m2')).toEqual({
      screen: 'game',
      gameId: 'catan',
      roomCode: 'IC-K7M2',
      asSpectator: false,
      isLegacyInspect: false,
    });
  });

  it('preserves 100% backwards compatibility with Elder Seals room codes and inspect URLs', () => {
    expect(resolveHubRoute('?room=CASCO-4821')).toEqual({
      screen: 'game',
      gameId: 'elder-seals',
      roomCode: 'CASCO-4821',
      asSpectator: false,
      isLegacyInspect: false,
    });

    expect(resolveHubRoute('?room=ES-9104&spectator=true')).toEqual({
      screen: 'game',
      gameId: 'elder-seals',
      roomCode: 'ES-9104',
      asSpectator: true,
      isLegacyInspect: false,
    });

    expect(resolveHubRoute('?view=tabletop&fixture=midgame')).toEqual({
      screen: 'game',
      gameId: 'elder-seals',
      roomCode: null,
      asSpectator: false,
      isLegacyInspect: true,
    });

    expect(resolveHubRoute('?tutorial=strategy')).toEqual({
      screen: 'game',
      gameId: 'elder-seals',
      roomCode: null,
      asSpectator: false,
      isLegacyInspect: true,
    });
  });

  it('normalizes and classifies room codes accurately', () => {
    expect(normalizeHubRoomCode('  ic 4821 ')).toBe('IC-4821');
    expect(normalizeHubRoomCode('icK7m2')).toBe('IC-K7M2');
    expect(normalizeHubRoomCode('es1234')).toBe('ES-1234');
    expect(normalizeHubRoomCode('quoddy9876')).toBe('QUODDY-9876');
    expect(isValidHubRoomCode('IC-4821')).toBe(true);
    expect(isValidHubRoomCode('bad')).toBe(false);
    expect(inferGameFromRoomCode('IC-4821')).toBe('catan');
    expect(inferGameFromRoomCode('ES-4821')).toBe('elder-seals');
    expect(inferGameFromRoomCode('QUODDY-4821')).toBe('elder-seals');
    expect(inferGameFromRoomCode('ZZZZ-4821')).toBeNull();
  });

  it('parses Hub quick-join inputs for both bare codes and full invite URLs', () => {
    expect(parseQuickJoinInput('IC-4821')).toEqual({
      gameId: 'catan',
      roomCode: 'IC-4821',
      asSpectator: false,
    });
    expect(parseQuickJoinInput('CASCO-4821', { asSpectator: true })).toEqual({
      gameId: 'elder-seals',
      roomCode: 'CASCO-4821',
      asSpectator: true,
    });
    expect(
      parseQuickJoinInput('https://site.github.io/elder-seals/?game=catan&room=IC-9012&watch=1'),
    ).toEqual({
      gameId: 'catan',
      roomCode: 'IC-9012',
      asSpectator: true,
    });
    expect(parseQuickJoinInput('not-a-code')).toBeNull();
  });

  it('builds clean Hub/Game URLs and synchronizes browser history + popstate', () => {
    const base = 'https://site.github.io/elder-seals/?clean=1';
    const catanUrl = buildGameUrl({ gameId: 'catan', roomCode: 'IC-5120', asSpectator: true }, base);
    expect(catanUrl).toContain('game=catan');
    expect(catanUrl).toContain('room=IC-5120');
    expect(catanUrl).toContain('watch=1');
    expect(catanUrl).toContain('clean=1');

    const backToHub = buildHubUrl(catanUrl);
    expect(backToHub).not.toContain('game=');
    expect(backToHub).not.toContain('room=');
    expect(backToHub).not.toContain('watch=');
    expect(backToHub).toContain('clean=1');

    const fake = createFakeWindow(base);
    syncHubUrlInBrowser(
      { screen: 'game', gameId: 'catan', roomCode: 'IC-5120' },
      { win: fake.win },
    );
    expect(fake.historyCalls).toHaveLength(1);
    expect(fake.historyCalls[0]?.method).toBe('push');
    expect(resolveHubRoute(fake.getHref()).gameId).toBe('catan');

    const seen: ReturnType<typeof resolveHubRoute>[] = [];
    const unsub = subscribeToHubPopState((r) => seen.push(r), { win: fake.win });
    fake.firePopState(backToHub);
    expect(seen).toHaveLength(1);
    expect(seen[0]?.screen).toBe('hub');
    unsub();
  });

  it('shares the existing SHA-256 Ward Gate session unlock across Hub and both games', async () => {
    const storage: StoragePair = {
      session: createMemoryStorage(),
      local: createMemoryStorage(),
    };
    const testPass = 'test-arcade-ward-pass-2027';
    const testHash = sha256HexSync(testPass);

    expect(isHubWardUnlocked(storage, testHash)).toBe(false);
    expect(DEFAULT_WARD_PASSPHRASE_HASH).toMatch(/^[0-9a-f]{64}$/);

    const unlocked = await unlockWard(testPass, { storage, expectedHash: testHash, remember: false });
    expect(unlocked.ok).toBe(true);
    expect(isHubWardUnlocked(storage, testHash)).toBe(true);
    expect(getHubWardGateState(storage, testHash).status.remembered).toBe(false);

    lockWard(storage);
    expect(isHubWardUnlocked(storage, testHash)).toBe(false);
  });
});
