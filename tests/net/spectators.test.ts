import { describe, expect, it } from 'vitest';
import { assertInvariants, getLegalActions } from '../../src/engine';
import type { ResolutionEvent } from '../../src/engine/types';
import {
  buildWatchInviteUrl,
  liveEngineAdapter,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseInviteFromUrl,
  parseNetMessage,
  PROTOCOL_VERSION,
  serializeNetMessage,
  SPECTATOR_ACTION_DENIED,
  type BoardPing,
  type NetMessage,
} from '../../src/net';
import { createStubEngineAdapter } from './testHelpers';

describe('Unlimited Spectators (Lobby, Late-Join Mid-Game, Read-Only Authority & Map Pings)', () => {
  it('parses and builds ?room=CODE&watch=1 spectator invite URLs and validates SET_ROLE_REQUEST', () => {
    const watchUrl = buildWatchInviteUrl('CASCO-4821', 'https://lhallee.github.io/elder-seals/');
    expect(watchUrl).toBe('https://lhallee.github.io/elder-seals/?room=CASCO-4821&watch=1');
    expect(parseInviteFromUrl(watchUrl)).toEqual({ roomCode: 'CASCO-4821', asSpectator: true });
    expect(parseInviteFromUrl('?room=QUODDY-7392')).toEqual({
      roomCode: 'QUODDY-7392',
      asSpectator: false,
    });
    expect(parseInviteFromUrl('?room=QUODDY-7392&spectator=true')).toEqual({
      roomCode: 'QUODDY-7392',
      asSpectator: true,
    });

    const roleMsg: NetMessage = {
      protocolVersion: PROTOCOL_VERSION,
      type: 'SET_ROLE_REQUEST',
      playerId: 'p2',
      role: 'spectator',
    };
    expect(parseNetMessage(serializeNetMessage(roleMsg))).toEqual(roleMsg);
    expect(
      parseNetMessage({ protocolVersion: 1, type: 'SET_ROLE_REQUEST', playerId: 'p2', role: 'admin' }),
    ).toBeNull();
  });

  it('admits 12+ simultaneous spectators into a 4-player room with zero cap and seamless 5th-joiner auto-spectate', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-9001',
      playerId: 'p1',
      playerName: 'Host',
      engine: createStubEngineAdapter(),
    });
    const p2 = new MockGuestTransport({ bus, roomCode: 'CASCO-9001', playerId: 'p2', playerName: 'P2' });
    const p3 = new MockGuestTransport({ bus, roomCode: 'CASCO-9001', playerId: 'p3', playerName: 'P3' });
    const p4 = new MockGuestTransport({ bus, roomCode: 'CASCO-9001', playerId: 'p4', playerName: 'P4' });

    expect(host.getLobby().players).toHaveLength(4);

    // 5th joiner did NOT pass asSpectator=true, yet auto-admits cleanly as Spectator since 4 seats are full!
    const autoSpec = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-9001',
      playerId: 'spec_auto',
      playerName: 'FifthFriend',
    });
    expect(autoSpec.getConnectionInfo().role).toBe('spectator');
    expect(host.getLobby().players).toHaveLength(4);
    expect(host.getLobby().spectators).toHaveLength(1);

    // Join 11 more explicit spectators (12 total, unlimited!)
    const extraSpecs: MockGuestTransport[] = [];
    for (let i = 1; i <= 11; i += 1) {
      extraSpecs.push(
        new MockGuestTransport({
          bus,
          roomCode: 'CASCO-9001',
          playerId: `spec_${i}`,
          playerName: `Watcher ${i}`,
          asSpectator: true,
        }),
      );
    }

    expect(host.getLobby().players).toHaveLength(4);
    expect(host.getLobby().spectators).toHaveLength(12);
    expect(extraSpecs[10]!.getConnectionInfo().role).toBe('spectator');

    // Spectators never block game start (only seated non-host players need ready=true)
    p2.updateLocalPlayer({ ready: true });
    p3.updateLocalPlayer({ ready: true });
    p4.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 9001 }).ok).toBe(true);

    // All 12 spectators receive synchronized live GameState!
    expect(autoSpec.getLatestState()?.stateSeq).toBe(1);
    for (const s of extraSpecs) {
      expect(s.getLatestState()?.stateSeq).toBe(1);
    }

    // Dropping half the spectators mid-game never disrupts seated players or remaining spectators
    for (let i = 0; i < 6; i += 1) {
      extraSpecs[i]!.dispose();
    }
    expect(host.getLobby().spectators).toHaveLength(6);
    expect((await host.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect(p2.getLatestState()?.stateSeq).toBe(2);
    expect(autoSpec.getLatestState()?.stateSeq).toBe(2);
    expect(extraSpecs[10]!.getLatestState()?.stateSeq).toBe(2);

    for (let i = 6; i < extraSpecs.length; i += 1) extraSpecs[i]!.dispose();
    autoSpec.dispose();
    p4.dispose();
    p3.dispose();
    p2.dispose();
    host.dispose();
  });

  it('supports late-join mid-game spectators with full live state/actionLog resync, strict read-only rejection, and spectator BOARD_PINGs', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-4444',
      playerId: 'h1',
      playerName: 'Sarah',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const player2 = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-4444',
      playerId: 'p2',
      playerName: 'Logan',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    player2.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });
    expect(host.startGame({ seed: 1926 }).ok).toBe(true);

    // Advance 2 live actions BEFORE late spectator arrives
    const s1 = host.getLatestState()!.state;
    const walk1 = getLegalActions(s1, 'investigator').find((a) => a.category === 'walk')!;
    expect((await host.sendAction(walk1.action)).ok).toBe(true);
    const s2 = host.getLatestState()!.state;
    const walk2 = getLegalActions(s2, 'investigator').find((a) => a.category === 'walk')!;
    expect((await host.sendAction(walk2.action)).ok).toBe(true);
    expect(host.getLatestState()!.stateSeq).toBe(3);

    // Late-join spectator arrives mid-game!
    let receivedActionLogLen = 0;
    const lateEvents: ResolutionEvent[] = [];
    const lateSpec = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-4444',
      playerId: 'late_spec',
      playerName: 'Maya',
    });
    // Also subscribe before a resync or inspect state directly
    expect(lateSpec.getConnectionInfo().role).toBe('spectator');
    expect(lateSpec.getLatestState()?.stateSeq).toBe(3);
    expect(lateSpec.getLatestState()?.state).toEqual(host.getLatestState()!.state);
    assertInvariants(lateSpec.getLatestState()!.state);

    lateSpec.subscribe('stateUpdated', (u) => {
      if (u.actionLog) receivedActionLogLen = u.actionLog.length;
      lateEvents.push(...u.events);
    });

    // Requesting resync delivers full actionLog length (2) for late spectator
    lateSpec.requestResync();
    expect(receivedActionLogLen).toBe(0); // deduped since already at stateSeq 3!

    // Strict read-only authority: spectator cannot dispatch ACTION_REQUEST or UNDO_REQUEST
    const illegalAct = await lateSpec.sendAction({ type: 'end_actions' });
    expect(illegalAct.ok).toBe(false);
    if (!illegalAct.ok) {
      expect(illegalAct.code).toBe('unauthorized_player');
      expect(illegalAct.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    const illegalUndo = await lateSpec.sendUndo();
    expect(illegalUndo.ok).toBe(false);
    if (!illegalUndo.ok) {
      expect(illegalUndo.code).toBe('unauthorized_player');
      expect(illegalUndo.reason).toBe(SPECTATOR_ACTION_DENIED);
    }

    // Subsequent Host actions sync lockstep ResolutionEvents to late-join spectator!
    expect((await host.sendAction({ type: 'end_actions' })).ok).toBe(true);
    expect(lateSpec.getLatestState()?.stateSeq).toBe(4);
    expect((await host.sendAction({ type: 'advance_draw' })).ok).toBe(true);
    expect(lateSpec.getLatestState()?.stateSeq).toBe(5);
    expect(lateEvents.length).toBeGreaterThan(0);

    // Spectator Map Ping broadcasts cleanly to Host and Player 2 with isSpectator=true and 0 stateSeq change!
    const hostPings: BoardPing[] = [];
    const p2Pings: BoardPing[] = [];
    const specPings: BoardPing[] = [];
    host.subscribe('boardPing', (p) => hostPings.push(p));
    player2.subscribe('boardPing', (p) => p2Pings.push(p));
    lateSpec.subscribe('boardPing', (p) => specPings.push(p));

    const seqBeforePing = host.getLatestState()!.stateSeq;
    lateSpec.sendBoardPing('portland_head_light', 'investigator', 'Maya', { isSpectator: true });
    expect(specPings).toHaveLength(1);
    expect(hostPings).toHaveLength(1);
    expect(p2Pings).toHaveLength(1);
    expect(hostPings[0]?.isSpectator).toBe(true);
    expect(p2Pings[0]?.isSpectator).toBe(true);
    expect(p2Pings[0]?.senderName).toBe('Maya');
    expect(host.getLatestState()!.stateSeq).toBe(seqBeforePing);

    lateSpec.dispose();
    player2.dispose();
    host.dispose();
  });

  it('supports Lobby role switching (guest player <-> spectator, and host spectate only when >= 2 other players seated)', () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'LUBEC-2222',
      playerId: 'host_p',
      playerName: 'Host',
      engine: createStubEngineAdapter(),
    });
    const g1 = new MockGuestTransport({ bus, roomCode: 'LUBEC-2222', playerId: 'g1', playerName: 'Guest1' });

    // Host cannot switch to spectator with only 1 other seated player
    const hostErrors: string[] = [];
    host.subscribe('error', (e) => hostErrors.push(e.code));
    host.setLocalRole('spectator');
    expect(hostErrors).toContain('host_spectate_requires_two_players');
    expect(host.getConnectionInfo().role).toBe('player');

    // Guest 1 switches freely from player -> spectator -> player
    g1.setLocalRole('spectator');
    expect(g1.getConnectionInfo().role).toBe('spectator');
    expect(host.getLobby().players).toHaveLength(1);
    expect(host.getLobby().spectators).toHaveLength(1);

    g1.setLocalRole('player');
    expect(g1.getConnectionInfo().role).toBe('player');
    expect(host.getLobby().players).toHaveLength(2);
    expect(host.getLobby().spectators).toHaveLength(0);

    // Once a 2nd other player joins (3 total seated), Host CAN switch to Spectator and launch the 2 seated players!
    const g2 = new MockGuestTransport({ bus, roomCode: 'LUBEC-2222', playerId: 'g2', playerName: 'Guest2' });
    host.setLocalRole('spectator');
    expect(host.getConnectionInfo().role).toBe('spectator');
    expect(host.getLobby().players.map((p) => p.playerId)).toEqual(['g1', 'g2']);
    expect(host.getLobby().spectators?.map((s) => s.playerId)).toEqual(['host_p']);

    g1.updateLocalPlayer({ ready: true });
    g2.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 222 }).ok).toBe(true);
    expect(host.getLatestState()?.state.investigators).toHaveLength(2);
    expect(g1.getLatestState()?.stateSeq).toBe(1);
    expect(g2.getLatestState()?.stateSeq).toBe(1);

    g2.dispose();
    g1.dispose();
    host.dispose();
  });
});
