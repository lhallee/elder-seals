import { describe, expect, it } from 'vitest';
import {
  applyAction,
  assertInvariants,
  createCatanGame,
  getActingPlayerIndex,
  getLegalActions,
  type CatanAction,
  type CatanEvent,
  type CatanGameState,
} from '../../../src/catan/engine';
import {
  CatanMockGuestTransport,
  CatanMockHostTransport,
  CatanMockNetworkBus,
  decryptRecoveryPayload,
  liveCatanEngineAdapter,
  reconstructFullStateFromRedacted,
  redactEventForViewer,
  redactGameStateForViewer,
} from '../../../src/catan/net';

function createMemoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => {
      map.set(k, v);
    },
    removeItem: (k: string) => {
      map.delete(k);
    },
  };
}

/** Advances setup snake draft deterministically across Host + 3 Guests. */
async function completeOnlineSetupDraft(
  host: CatanMockHostTransport,
  guestsBySeat: readonly [
    CatanMockHostTransport,
    CatanMockGuestTransport,
    CatanMockGuestTransport,
    CatanMockGuestTransport,
  ],
): Promise<void> {
  let guard = 0;
  while (guard < 40) {
    guard += 1;
    const auth = host.getAuthoritativeStateForHostBots()!;
    if (auth.phase !== 'setup_round_1' && auth.phase !== 'setup_round_2') {
      break;
    }
    const seat = getActingPlayerIndex(auth);
    const legal = getLegalActions(auth);
    const res = await guestsBySeat[seat]!.sendAction(legal[0]!);
    expect(res.ok).toBe(true);
  }
}

describe('Isles of Casco Per-Viewer Hidden-Hand Redaction & Zero-Leakage Proof', () => {
  it('enforces 0-byte hidden-hand, hidden-VP, devDeck, and rngState leakage across 4 players + spectators', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-4102';
    const hostStorage = createMemoryStorage();
    const g1Storage = createMemoryStorage();
    const g2Storage = createMemoryStorage();
    const g3Storage = createMemoryStorage();
    const specStorage = createMemoryStorage();

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'plr_host',
      playerName: 'Captain Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 4,
      boardLayout: 'beginner',
      storage: hostStorage,
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_g1',
      playerId: 'plr_g1',
      playerName: 'Captain One',
      storage: g1Storage,
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_g2',
      playerId: 'plr_g2',
      playerName: 'Captain Two',
      storage: g2Storage,
    });
    const g3 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_g3',
      playerId: 'plr_g3',
      playerName: 'Captain Three',
      storage: g3Storage,
    });
    const spectator = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_spec',
      playerId: 'plr_spec',
      playerName: 'Harbor Watcher',
      asSpectator: true,
      storage: specStorage,
    });

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    g3.updateLocalPlayer({ ready: true });

    const started = host.startGame({ seed: 202705 });
    expect(started.ok).toBe(true);

    const peersBySeat = [host, g1, g2, g3] as const;
    await completeOnlineSetupDraft(host, peersBySeat);

    // Every player now holds starting resources from Round 2 of setup!
    const authState = host.getAuthoritativeStateForHostBots()!;
    expect(authState.phase).toBe('pre_roll');
    expect(authState.devDeck.length).toBe(25);
    expect(authState.rngState).not.toBe(0);

    // Verify each seated player sees ONLY their own exact hand, and ZERO opponent hands (plus redacted seed!)
    for (let seat = 0; seat < 4; seat += 1) {
      const peerState = peersBySeat[seat]!.getLatestState()!.state;
      expect(peerState.isRedacted).toBe(true);
      expect(peerState.viewerSeats).toEqual([seat]);
      expect(peerState.seed).toBe(0);
      expect(peerState.rngState).toBe(0);
      expect(peerState.devDeck).toEqual([]);
      expect(peerState.devDeckRemaining).toBe(25);
      // Lobby seed MUST also be redacted to null on clients while ongoing
      expect(peersBySeat[seat]!.getLobby()!.seed).toBeNull();

      for (let p = 0; p < 4; p += 1) {
        const viewPlayer = peerState.players[p]!;
        const truePlayer = authState.players[p]!;
        expect(viewPlayer.resourceCount).toBe(truePlayer.resourceCount);
        expect(viewPlayer.unplayedDevCount).toBe(truePlayer.unplayedDevCount);

        if (p === seat) {
          expect(viewPlayer.isHandHidden).toBe(false);
          expect(viewPlayer.resources).toEqual(truePlayer.resources);
        } else {
          expect(viewPlayer.isHandHidden).toBe(true);
          expect(viewPlayer.resources).toEqual({
            timber: 0,
            granite: 0,
            wool: 0,
            wheat: 0,
            iron: 0,
          });
          expect(viewPlayer.unplayedDevCards).toEqual([]);
          expect(viewPlayer.hiddenVpCount).toBeNull();
          expect(viewPlayer.totalVictoryPoints).toBeNull();
        }
      }
    }

    // Verify Spectator receives counts-only for ALL 4 seats, ZERO hands, and redacted seed
    const specState = spectator.getLatestState()!.state;
    expect(specState.isRedacted).toBe(true);
    expect(specState.viewerSeats).toEqual([]);
    expect(specState.seed).toBe(0);
    expect(specState.rngState).toBe(0);
    expect(specState.devDeck).toEqual([]);
    expect(spectator.getLobby()!.seed).toBeNull();
    const specGameStarted = spectator.getEventHistory().find((e) => e.type === 'game_started');
    if (specGameStarted && specGameStarted.type === 'game_started') {
      expect(specGameStarted.seed).toBe(0);
    }
    for (let p = 0; p < 4; p += 1) {
      const sp = specState.players[p]!;
      expect(sp.isHandHidden).toBe(true);
      expect(sp.resourceCount).toBe(authState.players[p]!.resourceCount);
      expect(sp.resources).toEqual({ timber: 0, granite: 0, wool: 0, wheat: 0, iron: 0 });
      expect(sp.unplayedDevCards).toEqual([]);
    }

    // Verify raw wire payloads sent to guests & spectators contain ZERO plaintext devDeck, seed, or opponent hands
    const guestWireToSpec = bus.wireLog.filter((w) => w.to === 'peer_spec');
    expect(guestWireToSpec.length).toBeGreaterThan(0);
    for (const frame of guestWireToSpec) {
      expect(frame.payload).not.toContain('202705');
      expect(frame.payload).not.toContain('maritime_charter');
      expect(frame.payload).not.toContain('harbor_monopoly');
      const parsed = JSON.parse(frame.payload) as {
        type: string;
        state?: { seed?: number; devDeck?: unknown[]; rngState?: number };
        lobby?: { seed?: number | null };
        encryptedRecovery?: { ciphertext: string };
      };
      if (parsed.type === 'STATE_UPDATE' || parsed.type === 'WELCOME') {
        if (parsed.state) {
          expect(parsed.state.seed).toBe(0);
          expect(parsed.state.devDeck).toEqual([]);
          expect(parsed.state.rngState).toBe(0);
        }
        if (parsed.lobby) {
          expect(parsed.lobby.seed).toBeNull();
        }
        if (parsed.encryptedRecovery) {
          expect(parsed.encryptedRecovery.ciphertext).not.toContain('coast_guard');
          expect(decryptRecoveryPayload(parsed.encryptedRecovery as never, 'wrong-key').ok).toBe(
            false,
          );
        }
      }
    }

    host.dispose();
    g1.dispose();
    g2.dispose();
    g3.dispose();
    spectator.dispose();
  });

  it('redacts private event payloads (robber_stole and dev_card_bought) per viewer and reveals winner VP on win', () => {
    const stealEvent: CatanEvent = {
      seq: 12,
      turnNumber: 4,
      type: 'robber_stole',
      thiefIndex: 0,
      victimIndex: 2,
      hexIndex: 5,
      stolenResource: 'iron',
    };
    const buyDevEvent: CatanEvent = {
      seq: 13,
      turnNumber: 4,
      type: 'dev_card_bought',
      playerIndex: 1,
      cardType: 'maritime_charter',
      devDeckRemaining: 24,
    };

    // Thief (seat 0) and Victim (seat 2) see stolenResource; seat 1 & spectator get null
    expect((redactEventForViewer(stealEvent, [0]) as typeof stealEvent).stolenResource).toBe('iron');
    expect((redactEventForViewer(stealEvent, [2]) as typeof stealEvent).stolenResource).toBe('iron');
    expect((redactEventForViewer(stealEvent, [1]) as typeof stealEvent).stolenResource).toBeNull();
    expect((redactEventForViewer(stealEvent, []) as typeof stealEvent).stolenResource).toBeNull();

    // Buyer (seat 1) sees bought Dev card; opponents & spectators get null
    expect((redactEventForViewer(buyDevEvent, [1]) as typeof buyDevEvent).cardType).toBe(
      'maritime_charter',
    );
    expect((redactEventForViewer(buyDevEvent, [0]) as typeof buyDevEvent).cardType).toBeNull();
    expect((redactEventForViewer(buyDevEvent, []) as typeof buyDevEvent).cardType).toBeNull();

    // ALL players' maritime_charter VP cards reveal publicly upon victory (5e Almanac p.14)
    // while non-VP Dev cards and opponent resources stay hidden, and seed reveals post-game.
    const created = createCatanGame({ seed: 99, playerCount: 3, boardLayout: 'beginner' });
    let state: CatanGameState = created.state;
    // Fast setup draft
    while (state.phase === 'setup_round_1' || state.phase === 'setup_round_2') {
      const legal = getLegalActions(state);
      state = applyAction(state, legal[0] as CatanAction).state;
    }

    // Ongoing game_started event redacts seed; post-game reveals seed
    const startedEv = created.events.find((e) => e.type === 'game_started')!;
    expect((redactEventForViewer(startedEv, [0]) as typeof startedEv).seed).toBe(0);
    expect(
      (redactEventForViewer(startedEv, [0], { revealSeed: true }) as typeof startedEv).seed,
    ).toBe(created.state.seed);

    const wonState: CatanGameState = {
      ...state,
      phase: 'finished',
      outcome: { status: 'won', winnerIndex: 0, reason: 'victory_points', revealedVpCards: 2 },
      players: state.players.map((p, idx) =>
        idx === 0
          ? {
              ...p,
              unplayedDevCards: [
                { id: 'vp1', type: 'maritime_charter', boughtTurn: 1 },
                { id: 'vp2', type: 'maritime_charter', boughtTurn: 2 },
                { id: 'kn1', type: 'coast_guard', boughtTurn: 3 },
              ],
              unplayedDevCount: 3,
            }
          : idx === 1
            ? {
                ...p,
                unplayedDevCards: [
                  { id: 'vp3', type: 'maritime_charter', boughtTurn: 2 },
                  { id: 'rw1', type: 'road_works', boughtTurn: 3 },
                ],
                unplayedDevCount: 2,
              }
            : p,
      ),
    };

    const specView = redactGameStateForViewer(wonState, []);
    expect(specView.seed).toBe(wonState.seed);
    expect(specView.players[0]!.unplayedDevCards.map((c) => c.type)).toEqual([
      'maritime_charter',
      'maritime_charter',
    ]);
    expect(specView.players[0]!.hiddenVpCount).toBe(2);
    // Losing seat 1 also reveals its maritime_charter VP card (NOT its road_works!)
    expect(specView.players[1]!.unplayedDevCards.map((c) => c.type)).toEqual(['maritime_charter']);
    expect(specView.players[1]!.hiddenVpCount).toBe(1);
    expect(specView.players[1]!.totalVictoryPoints).toBe(
      specView.players[1]!.publicVictoryPoints + 1,
    );
    expect(specView.players[0]!.resources).toEqual({
      timber: 0,
      granite: 0,
      wool: 0,
      wheat: 0,
      iron: 0,
    });
    assertInvariants(state);
  });

  it('preserves public boughtTurn on fallback failover and uses CSPRNG entropy (never backdating newly bought Dev cards)', () => {
    const created = createCatanGame({ seed: 4242, playerCount: 3, boardLayout: 'beginner' });
    let state = created.state;
    while (state.phase === 'setup_round_1' || state.phase === 'setup_round_2') {
      state = applyAction(state, getLegalActions(state)[0]!).state;
    }
    const turnNow = state.turnNumber;
    const withFreshDev: CatanGameState = {
      ...state,
      devDeck: state.devDeck.slice(1),
      devDeckRemaining: state.devDeckRemaining - 1,
      players: state.players.map((p, i) =>
        i === 1
          ? {
              ...p,
              unplayedDevCards: [{ id: 'dev_fresh', type: 'coast_guard', boughtTurn: turnNow }],
              unplayedDevCount: 1,
            }
          : p,
      ),
    };

    const seat0Redacted = redactGameStateForViewer(withFreshDev, [0]);
    expect(seat0Redacted.players[1]!.unplayedDevBoughtTurns).toEqual([turnNow]);

    const recA = reconstructFullStateFromRedacted(seat0Redacted);
    const recB = reconstructFullStateFromRedacted(seat0Redacted);
    // CSPRNG reseed guarantees unpredictable distinct rngStates across fallbacks
    expect(recA.rngState).not.toBe(0);
    expect(recB.rngState).not.toBe(recA.rngState);
    // Newly bought Dev card preserves exact boughtTurn === turnNow (NOT turnNow - 1!)
    expect(recA.players[1]!.unplayedDevCards).toHaveLength(1);
    expect(recA.players[1]!.unplayedDevCards[0]!.boughtTurn).toBe(turnNow);
    assertInvariants(recA);
  });

  it('guarantees zero diff on opponent/spectator views when opponent hands or devDeck are scrambled', () => {
    const created = createCatanGame({ seed: 777, playerCount: 3, boardLayout: 'variable' });
    let state = created.state;
    while (state.phase === 'setup_round_1' || state.phase === 'setup_round_2') {
      state = applyAction(state, getLegalActions(state)[0]!).state;
    }

    const baseSeat0 = redactGameStateForViewer(state, [0]);
    const baseSpec = redactGameStateForViewer(state, []);

    // Scramble seat 1 & seat 2 exact resource distributions (keeping totals identical) + reverse devDeck + mutate rngState
    const scrambled: CatanGameState = {
      ...state,
      rngState: (state.rngState ^ 0xdeadbeef) >>> 0,
      devDeck: [...state.devDeck].reverse(),
      players: state.players.map((p, i) => {
        if (i === 0) return p;
        return {
          ...p,
          resources: {
            timber: p.resourceCount,
            granite: 0,
            wool: 0,
            wheat: 0,
            iron: 0,
          },
          unplayedDevCards:
            p.unplayedDevCount > 0
              ? p.unplayedDevCards.map((c) => ({ ...c, type: 'harbor_monopoly' as const }))
              : [],
        };
      }) as typeof state.players,
    };

    expect(redactGameStateForViewer(scrambled, [0])).toEqual(baseSeat0);
    expect(redactGameStateForViewer(scrambled, [])).toEqual(baseSpec);
  });
});
