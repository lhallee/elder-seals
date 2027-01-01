import { describe, expect, it } from 'vitest';
import {
  assertInvariants,
  getActingPlayerIndex,
  getLegalActions,
  singleResourceBundle,
  type CatanGameState,
  type ResourceId,
} from '../../../src/catan/engine';
import {
  CatanMockGuestTransport,
  CatanMockHostTransport,
  CatanMockNetworkBus,
  liveCatanEngineAdapter,
  loadCatanMirroredSnapshot,
  parseCatanSavedGameBundle,
  serializeCatanSavedGameBundle,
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

function findFirstResource(hand: CatanGameState['players'][number]['resources']): ResourceId {
  for (const r of ['timber', 'granite', 'wool', 'wheat', 'iron'] as const) {
    if (hand[r] > 0) return r;
  }
  return 'timber';
}

describe('Isles of Casco Multiplayer Trade Sync, Idempotency, Resync & Save/Reload', () => {
  it('syncs domestic trade proposal -> accept/counter -> confirm across 3P peers and blocks unauthorized responders', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-3301';

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Guest 1',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Guest 2',
    });
    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 12345 }).ok).toBe(true);

    const peers: readonly (CatanMockHostTransport | CatanMockGuestTransport)[] = [host, g1, g2];
    // Complete setup snake draft
    while (true) {
      const auth = host.getAuthoritativeStateForHostBots()!;
      if (auth.phase === 'pre_roll') break;
      const seat = getActingPlayerIndex(auth);
      const legal = getLegalActions(auth);
      const res = await peers[seat]!.sendAction(legal[0]!);
      expect(res.ok).toBe(true);
    }

    // Roll dice on Seat 0 (resolve robber/discards if 7 rolled)
    await host.sendAction({ type: 'roll_dice' });
    while (host.getAuthoritativeStateForHostBots()!.promptQueue.length > 0) {
      const auth = host.getAuthoritativeStateForHostBots()!;
      const seat = getActingPlayerIndex(auth);
      const legal = getLegalActions(auth);
      await peers[seat]!.sendAction(legal[0]!);
    }

    const preTradeAuth = host.getAuthoritativeStateForHostBots()!;
    expect(preTradeAuth.phase).toBe('main');
    expect(preTradeAuth.activePlayerIndex).toBe(0);

    // Pick a resource seat 0 holds and a different resource seat 1 holds
    const giveRes = findFirstResource(preTradeAuth.players[0]!.resources);
    let wantRes: ResourceId = 'iron';
    for (const r of ['timber', 'granite', 'wool', 'wheat', 'iron'] as const) {
      if (r !== giveRes && preTradeAuth.players[1]!.resources[r] > 0) {
        wantRes = r;
        break;
      }
    }

    // Seat 1 cannot propose a trade during Seat 0's turn
    const unauthPropose = await g1.sendAction({
      type: 'propose_trade',
      give: singleResourceBundle(wantRes, 1),
      want: singleResourceBundle(giveRes, 1),
      targetPlayerIndex: null,
    });
    expect(unauthPropose.ok).toBe(false);
    if (!unauthPropose.ok) expect(unauthPropose.code).toBe('unauthorized_player');

    // Seat 0 proposes 1:1 trade to Seat 1
    const proposeRes = await host.sendAction({
      type: 'propose_trade',
      give: singleResourceBundle(giveRes, 1),
      want: singleResourceBundle(wantRes, 1),
      targetPlayerIndex: 1,
    });
    expect(proposeRes.ok).toBe(true);
    expect(g1.getLatestState()!.state.promptQueue[0]?.kind).toBe('trade_response');

    // Seat 2 cannot hijack Seat 1's trade_response prompt
    const hijacked = await g2.sendAction({ type: 'decline_trade' });
    expect(hijacked.ok).toBe(false);

    // Seat 1 accepts trade
    const acceptRes = await g1.sendAction({ type: 'accept_trade' });
    expect(acceptRes.ok).toBe(true);
    expect(host.getLatestState()!.state.promptQueue[0]?.kind).toBe('trade_confirm');

    // Seat 0 confirms trade with Seat 1
    const confirmRes = await host.sendAction({ type: 'confirm_trade', partnerIndex: 1 });
    expect(confirmRes.ok).toBe(true);

    const postTradeAuth = host.getAuthoritativeStateForHostBots()!;
    expect(postTradeAuth.players[0]!.resources[giveRes]).toBe(
      preTradeAuth.players[0]!.resources[giveRes] - 1,
    );
    expect(postTradeAuth.players[0]!.resources[wantRes]).toBe(
      preTradeAuth.players[0]!.resources[wantRes] + 1,
    );
    expect(postTradeAuth.players[1]!.resources[giveRes]).toBe(
      preTradeAuth.players[1]!.resources[giveRes] + 1,
    );
    expect(postTradeAuth.players[1]!.resources[wantRes]).toBe(
      preTradeAuth.players[1]!.resources[wantRes] - 1,
    );
    // All peers see identical public stateSeq and trade completion history
    expect(g1.getLatestState()!.stateSeq).toBe(host.getLatestState()!.stateSeq);
    expect(g2.getLatestState()!.stateSeq).toBe(host.getLatestState()!.stateSeq);
    assertInvariants(postTradeAuth);

    host.dispose();
    g1.dispose();
    g2.dispose();
  });

  it('enforces requestId idempotency, expectedStateSeq stale resync, and rule-safe undo lock after roll', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-5510';

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'beginner',
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Guest 1',
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Guest 2',
    });
    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    host.startGame({ seed: 42 });

    // Host places setup outpost #1, then tests rule-safe Undo (deterministic setup step!)
    const firstLegal = getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!;
    await host.sendAction(firstLegal);
    const seqAfterFirst = host.getLatestState()!.stateSeq;
    expect(host.getUndoStatus().canUndo).toBe(true);
    const undoRes = await host.sendUndo();
    expect(undoRes.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqAfterFirst + 1);
    expect(host.getAuthoritativeStateForHostBots()!.promptQueue[0]?.kind).toBe('setup_outpost');

    // Re-apply seat 0 setup outpost + road so seat 1 acts
    await host.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);
    await host.sendAction(getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!);

    // Seat 1 sends an action with a fixed requestId twice -> second is deduplicated with no double-mutation
    const seat1Action = getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!;
    const seqBeforeDup = host.getLatestState()!.stateSeq;
    const first = await g1.sendRawActionRequest({
      action: seat1Action,
      requestId: 'dup_req_001',
      expectedStateSeq: seqBeforeDup,
    });
    expect(first.ok).toBe(true);
    const seqAfterDup1 = host.getLatestState()!.stateSeq;
    expect(seqAfterDup1).toBe(seqBeforeDup + 1);

    const second = await g1.sendRawActionRequest({
      action: seat1Action,
      requestId: 'dup_req_001',
      expectedStateSeq: seqBeforeDup,
    });
    expect(second.ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(seqAfterDup1);

    // Seat 1 sends a stale expectedStateSeq -> receives stale_state rejection + automatic resync
    const stale = await g1.sendRawActionRequest({
      action: getLegalActions(host.getAuthoritativeStateForHostBots()!)[0]!,
      requestId: 'stale_req_002',
      expectedStateSeq: 1,
    });
    expect(stale.ok).toBe(false);
    if (!stale.ok) expect(stale.code).toBe('stale_state');
    expect(g1.getLatestState()!.stateSeq).toBe(host.getLatestState()!.stateSeq);

    // Finish setup and roll dice -> Undo MUST lock after RNG dice roll
    const peers: readonly (CatanMockHostTransport | CatanMockGuestTransport)[] = [host, g1, g2];
    while (host.getAuthoritativeStateForHostBots()!.phase !== 'pre_roll') {
      const auth = host.getAuthoritativeStateForHostBots()!;
      const seat = getActingPlayerIndex(auth);
      await peers[seat]!.sendAction(getLegalActions(auth)[0]!);
    }

    // Cross-seat undo guard: Seat 0 cannot undo Seat 2's final setup road!
    expect(host.getUndoStatus().canUndo).toBe(false);
    const crossSeatUndo = await host.sendUndo();
    expect(crossSeatUndo.ok).toBe(false);

    await host.sendAction({ type: 'roll_dice' });
    expect(host.getUndoStatus().canUndo).toBe(false);
    expect(host.getUndoStatus().undoBlockedReason).toContain('dice roll');

    // Domestic trade proposal MUST also lock Undo so neither proposer nor responder can undo across seats
    while (host.getAuthoritativeStateForHostBots()!.promptQueue.length > 0) {
      const auth = host.getAuthoritativeStateForHostBots()!;
      const seat = getActingPlayerIndex(auth);
      await peers[seat]!.sendAction(getLegalActions(auth)[0]!);
    }
    const authMain = host.getAuthoritativeStateForHostBots()!;
    const giveRes = findFirstResource(authMain.players[0]!.resources);
    const wantRes: ResourceId = giveRes === 'iron' ? 'timber' : 'iron';
    const prop = await host.sendAction({
      type: 'propose_trade',
      give: singleResourceBundle(giveRes, 1),
      want: singleResourceBundle(wantRes, 1),
      targetPlayerIndex: 1,
    });
    expect(prop.ok).toBe(true);
    expect(host.getUndoStatus().canUndo).toBe(false);
    // Responder Seat 1 cannot undo Seat 0's proposal
    const g1Undo = await g1.sendUndo();
    expect(g1Undo.ok).toBe(false);

    // Harbor Monopoly MUST lock Undo immediately (zero Monopoly hand-scanning exploit!)
    await g1.sendAction({ type: 'decline_trade' });
    const withMonopoly = host.getAuthoritativeStateForHostBots()!;
    // Inject a playable Harbor Monopoly card via restoreFromBundle on a fresh host authority
    const monopolyBundle = host.exportFullSaveBundle()!;
    const modifiedState: CatanGameState = {
      ...withMonopoly,
      turnNumber: Math.max(2, withMonopoly.turnNumber),
      devDeck: withMonopoly.devDeck.filter((_, idx) => idx !== withMonopoly.devDeck.indexOf('harbor_monopoly')),
      devDeckRemaining: withMonopoly.devDeckRemaining - 1,
      players: withMonopoly.players.map((p, i) =>
        i === 0
          ? {
              ...p,
              unplayedDevCards: [
                ...p.unplayedDevCards,
                { id: 'mono_test', type: 'harbor_monopoly', boughtTurn: 0 },
              ],
              unplayedDevCount: p.unplayedDevCount + 1,
            }
          : p,
      ),
    };
    const monoHost = new CatanMockHostTransport({
      bus,
      roomCode: 'IC-5511',
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
    });
    monoHost.restoreFromBundle({
      ...monopolyBundle,
      state: modifiedState,
    });
    const monoRes = await monoHost.sendAction({ type: 'play_harbor_monopoly', resource: 'timber' });
    expect(monoRes.ok).toBe(true);
    expect(monoHost.getUndoStatus().canUndo).toBe(false);
    const monoUndo = await monoHost.sendUndo();
    expect(monoUndo.ok).toBe(false);
    monoHost.dispose();

    host.dispose();
    g1.dispose();
    g2.dispose();
  });

  it('exports/imports Host full JSON saves, detects checksum tampering, and recovers from Guest encrypted mirror (lossless & fallback)', async () => {
    const bus = new CatanMockNetworkBus();
    const roomCode = 'IC-7788';
    const hostStorage = createMemoryStorage();
    const guestStorage = createMemoryStorage();

    const host = new CatanMockHostTransport({
      bus,
      roomCode,
      playerId: 'p0',
      playerName: 'Host',
      engine: liveCatanEngineAdapter,
      targetPlayerCount: 3,
      boardLayout: 'variable',
      storage: hostStorage,
    });
    const g1 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_1',
      playerId: 'p1',
      playerName: 'Guest 1',
      storage: guestStorage,
    });
    const g2 = new CatanMockGuestTransport({
      bus,
      roomCode,
      peerId: 'peer_2',
      playerId: 'p2',
      playerName: 'Guest 2',
    });
    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    host.startGame({ seed: 9001 });

    const peers: readonly (CatanMockHostTransport | CatanMockGuestTransport)[] = [host, g1, g2];
    while (host.getAuthoritativeStateForHostBots()!.phase !== 'pre_roll') {
      const auth = host.getAuthoritativeStateForHostBots()!;
      const seat = getActingPlayerIndex(auth);
      await peers[seat]!.sendAction(getLegalActions(auth)[0]!);
    }

    const originalFull = host.getAuthoritativeStateForHostBots()!;
    const recoveryKey = host.getHostRecoveryKey()!;

    // 1. Host Full Export + Checksum Tamper Detection
    const fullBundle = host.exportFullSaveBundle()!;
    expect(fullBundle.visibility).toBe('full');
    const json = serializeCatanSavedGameBundle(fullBundle);
    expect(parseCatanSavedGameBundle(json).ok).toBe(true);
    const tamperedJson = JSON.stringify({
      ...fullBundle,
      state: { ...fullBundle.state, seed: originalFull.seed + 1 },
    });
    expect(parseCatanSavedGameBundle(tamperedJson).ok).toBe(false);

    // 2. Guest localStorage mirror is STRICTLY redacted + carries encryptedRecovery
    const guestMirror = loadCatanMirroredSnapshot(roomCode, guestStorage)!;
    expect(guestMirror.visibility).toBe('redacted');
    expect(guestMirror.encryptedRecovery).not.toBeNull();
    expect(guestMirror.state.devDeck).toEqual([]);
    expect(guestMirror.state.players[0]!.resources).toEqual({
      timber: 0,
      granite: 0,
      wool: 0,
      wheat: 0,
      iron: 0,
    });

    // 3. Lossless Claim Host & Resume using recoveryKey restores exact devDeck & all hands
    host.dispose();
    const newHostLossless = new CatanMockHostTransport({
      bus,
      roomCode: 'IC-7789',
      playerId: 'p1',
      playerName: 'Guest 1',
      engine: liveCatanEngineAdapter,
    });
    const losslessRes = newHostLossless.restoreFromBundle(guestMirror, { recoveryKey });
    expect(losslessRes.ok).toBe(true);
    if (losslessRes.ok) {
      expect(losslessRes.reconstructedHiddenHands).toBe(false);
    }
    const restoredExact = newHostLossless.getAuthoritativeStateForHostBots()!;
    expect(restoredExact.devDeck).toEqual(originalFull.devDeck);
    expect(restoredExact.players[0]!.resources).toEqual(originalFull.players[0]!.resources);
    expect(restoredExact.players[2]!.resources).toEqual(originalFull.players[2]!.resources);
    assertInvariants(restoredExact);

    // 4. Fallback Claim Host & Resume WITHOUT recoveryKey preserves 100% board/own hand & passes all invariants
    const newHostFallback = new CatanMockHostTransport({
      bus,
      roomCode: 'IC-7790',
      playerId: 'p1',
      playerName: 'Guest 1',
      engine: liveCatanEngineAdapter,
    });
    const fallbackRes = newHostFallback.restoreFromBundle(guestMirror, {
      allowReconstructFallback: true,
    });
    expect(fallbackRes.ok).toBe(true);
    if (fallbackRes.ok) {
      expect(fallbackRes.reconstructedHiddenHands).toBe(true);
    }
    const reconstructed = newHostFallback.getAuthoritativeStateForHostBots()!;
    expect(reconstructed.vertices).toEqual(originalFull.vertices);
    expect(reconstructed.edges).toEqual(originalFull.edges);
    expect(reconstructed.players[1]!.resources).toEqual(originalFull.players[1]!.resources);
    assertInvariants(reconstructed);

    newHostLossless.dispose();
    newHostFallback.dispose();
    g1.dispose();
    g2.dispose();
  });
});
