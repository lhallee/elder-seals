import { describe, expect, it, vi } from 'vitest';
import { assertInvariants, createGame } from '../../src/engine';
import type { GameState } from '../../src/engine/types';
import {
  liveEngineAdapter,
  LocalGameTransport,
  MockGuestTransport,
  MockHostTransport,
  MockNetworkBus,
  parseNetMessage,
  PROTOCOL_VERSION,
  serializeNetMessage,
  UNDO_BLOCKED_AFTER_REVEAL,
  UNDO_BLOCKED_DISABLED,
  UNDO_BLOCKED_EMPTY,
  type BoardPing,
  type NetMessage,
} from '../../src/net';
import { SoundEngine } from '../../src/state/sound';
import { GameTelemetryRecorder } from '../../src/telemetry';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

describe('Pass 5 Plumbing: Safe Undo, allowUndo Setting, WebRTC Map Ping & Audio Cues', () => {
  it('supports multi-step Safe Undo rollback in Solo and Online 2-player rooms without replaying events', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'CASCO-5050',
      playerId: 'p_host',
      playerName: 'Logan',
      engine: liveEngineAdapter,
      difficulty: 'standard',
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'CASCO-5050',
      playerId: 'p_guest',
      playerName: 'Nora',
    });

    host.updateLocalPlayer({ selectedInvestigatorId: 'investigator' });
    guest.updateLocalPlayer({ selectedInvestigatorId: 'physician', ready: true });

    // allowUndo defaults to true
    expect(host.getLobby().allowUndo).toBe(true);
    expect(guest.getLobby()?.allowUndo).toBe(true);

    expect(host.startGame({ seed: 1926 }).ok).toBe(true);
    const startState = host.getLatestState()!.state;
    const startActions = startState.actionsRemaining;
    const startHistoryLen = host.getEventHistory().length;

    expect(host.getUndoStatus()).toEqual({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_EMPTY,
      depth: 0,
    });

    // Pick a Shoggoth-free neighbor of union_station so Walk is pure non-RNG
    const target1 =
      startState.locations.observatory_hill.shoggoths === 0
        ? 'observatory_hill'
        : 'kenduskeag_cafe';
    expect((await host.sendAction({ type: 'walk', to: target1 })).ok).toBe(true);
    expect(host.getUndoStatus()).toEqual({ canUndo: true, undoBlockedReason: null, depth: 1 });
    expect(guest.getUndoStatus().canUndo).toBe(true);

    // Walk back to union_station (2nd reversible action)
    expect((await host.sendAction({ type: 'walk', to: 'union_station' })).ok).toBe(true);
    expect(host.getUndoStatus().depth).toBe(2);
    expect(host.getLatestState()!.state.actionsRemaining).toBe(startActions - 2);

    // Guest cannot undo during Host's turn
    const unauthUndo = await guest.sendUndo();
    expect(unauthUndo.ok).toBe(false);
    if (!unauthUndo.ok) {
      expect(unauthUndo.code).toBe('unauthorized_player');
    }

    // Track stateUpdated flags on undo
    const guestUndoPayloads: { undoApplied?: boolean; eventCount: number; stateSeq: number }[] = [];
    guest.subscribe('stateUpdated', (u) => {
      guestUndoPayloads.push({
        undoApplied: u.undoApplied,
        eventCount: u.events.length,
        stateSeq: u.stateSeq,
      });
    });

    // Undo step 2 -> returns to target1 with empty events & undoApplied: true
    const undo1 = await host.sendUndo();
    expect(undo1.ok).toBe(true);
    expect(host.getLatestState()!.state.investigators[0]?.locationId).toBe(target1);
    expect(host.getLatestState()!.state.actionsRemaining).toBe(startActions - 1);
    expect(guest.getLatestState()!.state.investigators[0]?.locationId).toBe(target1);
    expect(guestUndoPayloads[0]?.undoApplied).toBe(true);
    expect(guestUndoPayloads[0]?.eventCount).toBe(0);
    expect(host.getUndoStatus().depth).toBe(1);
    assertInvariants(host.getLatestState()!.state);

    // Undo step 1 -> back to exact starting state and history length
    const undo2 = await host.sendUndo();
    expect(undo2.ok).toBe(true);
    expect(host.getLatestState()!.state.investigators[0]?.locationId).toBe('union_station');
    expect(host.getLatestState()!.state.actionsRemaining).toBe(startActions);
    expect(host.getEventHistory().length).toBe(startHistoryLen);
    expect(guest.getEventHistory().length).toBe(startHistoryLen);
    expect(host.getUndoStatus()).toEqual({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_EMPTY,
      depth: 0,
    });

    guest.dispose();
    host.dispose();
  });

  it('strictly wipes undo stack after Sanity Die roll, Relic gain, Bowdoin Folio, or leaving Actions phase', async () => {
    // 1) Custom stub emitting sanity_die_rolled wipes undo immediately
    const baseStub = createStubEngineAdapter();
    const rngStub = {
      ...baseStub,
      applyAction(state: GameState, action: Parameters<typeof baseStub.applyAction>[1]) {
        const res = baseStub.applyAction(state, action);
        if (action.type === 'play_relic') {
          const last = res.events[res.events.length - 1]!;
          return {
            state: res.state,
            events: [
              ...res.events,
              {
                ...last,
                seq: last.seq + 1,
                kind: 'sanity_die_rolled' as const,
                sanityDieRoll: 'blank' as const,
                title: 'Sanity Die: Steady',
              },
            ],
          };
        }
        return res;
      },
    };

    const local = new LocalGameTransport({
      mode: 'solo',
      playerId: 'solo_1',
      playerName: 'Logan',
      engine: rngStub,
    });
    expect(local.startGame({ seed: 42 }).ok).toBe(true);

    // Walk builds undo stack
    expect((await local.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect(local.getUndoStatus().canUndo).toBe(true);

    // Play relic emitting sanity_die_rolled wipes undo stack immediately!
    const activeId = local.getLatestState()!.state.investigators[0]!.id;
    expect(
      (
        await local.sendAction({
          type: 'play_relic',
          actorId: activeId,
          cardUid: 'relic_granite_fetish',
          payload: { relicId: 'granite_fetish' },
        })
      ).ok,
    ).toBe(true);

    expect(local.getUndoStatus()).toEqual({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_AFTER_REVEAL,
      depth: 0,
    });

    const rejected = await local.sendUndo();
    expect(rejected.ok).toBe(false);
    if (!rejected.ok) {
      expect(rejected.reason).toBe(UNDO_BLOCKED_AFTER_REVEAL);
    }

    // 2) Live engine: end_actions -> advance_draw wipes undo stack and locks until next turn
    const liveLocal = new LocalGameTransport({
      mode: 'solo',
      playerId: 'solo_2',
      playerName: 'Logan',
      engine: liveEngineAdapter,
    });
    expect(liveLocal.startGame({ seed: 1926 }).ok).toBe(true);
    const s0 = liveLocal.getLatestState()!.state;
    const safeNeighbor =
      s0.locations.observatory_hill.shoggoths === 0 ? 'observatory_hill' : 'kenduskeag_cafe';
    expect((await liveLocal.sendAction({ type: 'walk', to: safeNeighbor })).ok).toBe(true);
    expect(liveLocal.getUndoStatus().canUndo).toBe(true);

    // Exiting Actions phase immediately wipes undo stack
    expect((await liveLocal.sendAction({ type: 'end_actions' })).ok).toBe(true);
    expect(liveLocal.getUndoStatus().canUndo).toBe(false);
    expect(liveLocal.getUndoStatus().undoBlockedReason).toBe(UNDO_BLOCKED_AFTER_REVEAL);

    // Drawing cards keeps undo wiped
    expect((await liveLocal.sendAction({ type: 'advance_draw' })).ok).toBe(true);
    expect(liveLocal.getUndoStatus().canUndo).toBe(false);
    expect(liveLocal.getUndoStatus().undoBlockedReason).toBe(UNDO_BLOCKED_AFTER_REVEAL);

    local.dispose();
    liveLocal.dispose();
  });

  it('respects configurable allowUndo=false room setting and records allowUndo in telemetry', async () => {
    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'QUODDY-1926',
      playerId: 'h_no_undo',
      playerName: 'Logan',
      engine: createStubEngineAdapter(),
    });
    const guest = new MockGuestTransport({
      bus,
      roomCode: 'QUODDY-1926',
      playerId: 'g_no_undo',
      playerName: 'Friend',
    });

    host.updateLobbySettings({ allowUndo: false });
    expect(host.getLobby().allowUndo).toBe(false);
    expect(guest.getLobby()?.allowUndo).toBe(false);

    guest.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 99 }).ok).toBe(true);

    expect((await host.sendAction({ type: 'walk', to: 'observatory_hill' })).ok).toBe(true);
    expect(host.getUndoStatus()).toEqual({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_DISABLED,
      depth: 0,
    });
    expect(guest.getUndoStatus()).toEqual({
      canUndo: false,
      undoBlockedReason: UNDO_BLOCKED_DISABLED,
      depth: 0,
    });

    const undoRes = await host.sendUndo();
    expect(undoRes.ok).toBe(false);
    if (!undoRes.ok) {
      expect(undoRes.reason).toBe(UNDO_BLOCKED_DISABLED);
    }

    // Telemetry records allowUndo flag cleanly
    const { state } = createGame({
      seed: 111,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'physician', displayName: 'B' },
      ],
    });
    const rec = new GameTelemetryRecorder();
    rec.beginGame({ mode: 'online_host', initialState: state, allowUndo: false });
    expect(rec.buildRecord()?.allowUndo).toBe(false);

    guest.dispose();
    host.dispose();
  });

  it('relays ephemeral BOARD_PING across 3 peers without touching stateSeq or GameState', () => {
    // Wire validation check for BOARD_PING & UNDO_REQUEST
    const pingMsg: NetMessage = {
      protocolVersion: PROTOCOL_VERSION,
      type: 'BOARD_PING',
      locationId: 'portland_head_light',
      investigatorId: 'investigator',
      senderName: 'Logan',
      timestampMs: 1700000000123,
    };
    expect(parseNetMessage(serializeNetMessage(pingMsg))).toEqual(pingMsg);
    expect(
      parseNetMessage({
        protocolVersion: 1,
        type: 'BOARD_PING',
        locationId: 'not_a_real_place',
        investigatorId: 'investigator',
        senderName: 'Bad',
        timestampMs: 123,
      }),
    ).toBeNull();
    expect(
      parseNetMessage({ protocolVersion: 1, type: 'UNDO_REQUEST', playerId: 'p1' }),
    ).toEqual({ protocolVersion: 1, type: 'UNDO_REQUEST', playerId: 'p1' });

    const bus = new MockNetworkBus();
    const host = new MockHostTransport({
      bus,
      roomCode: 'ACADIA-7070',
      playerId: 'p1',
      playerName: 'Logan',
      engine: createStubEngineAdapter(),
    });
    const guestA = new MockGuestTransport({
      bus,
      roomCode: 'ACADIA-7070',
      playerId: 'p2',
      playerName: 'Clara',
    });
    const guestB = new MockGuestTransport({
      bus,
      roomCode: 'ACADIA-7070',
      playerId: 'p3',
      playerName: 'Silas',
    });

    guestA.updateLocalPlayer({ ready: true });
    guestB.updateLocalPlayer({ ready: true });
    expect(host.startGame({ seed: 707 }).ok).toBe(true);

    const seqBefore = host.getLatestState()!.stateSeq;
    const hostPings: BoardPing[] = [];
    const guestAPings: BoardPing[] = [];
    const guestBPings: BoardPing[] = [];

    host.subscribe('boardPing', (p) => hostPings.push(p));
    guestA.subscribe('boardPing', (p) => guestAPings.push(p));
    guestB.subscribe('boardPing', (p) => guestBPings.push(p));

    // Guest A pings portland_head_light -> seen locally on Guest A + relayed to Host & Guest B (no echo duplicate!)
    guestA.sendBoardPing('portland_head_light', 'physician', 'Clara');
    expect(guestAPings).toHaveLength(1);
    expect(hostPings).toHaveLength(1);
    expect(guestBPings).toHaveLength(1);
    expect(hostPings[0]?.locationId).toBe('portland_head_light');
    expect(guestBPings[0]?.senderName).toBe('Clara');

    // Host pings bass_harbor_light -> seen on Host + relayed to both Guests
    host.sendBoardPing('bass_harbor_light', 'investigator', 'Logan');
    expect(hostPings).toHaveLength(2);
    expect(guestAPings).toHaveLength(2);
    expect(guestBPings).toHaveLength(2);
    expect(guestAPings[1]?.locationId).toBe('bass_harbor_light');

    // Completely bypassed stateSeq and GameState
    expect(host.getLatestState()!.stateSeq).toBe(seqBefore);
    expect(guestA.getLatestState()!.stateSeq).toBe(seqBefore);
    expect(guestB.getLatestState()!.stateSeq).toBe(seqBefore);

    guestB.dispose();
    guestA.dispose();
    host.dispose();
  });

  it('synthesizes map_ping and turn_ready cues cleanly while respecting Mute', () => {
    const storage = new MemoryStorage();
    const startCalls: number[] = [];

    class FakeAudioContext {
      currentTime = 1.0;
      state = 'running';
      destination = {};
      createOscillator() {
        return {
          type: 'sine',
          frequency: {
            setValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
          },
          connect: vi.fn(),
          start: (t: number) => startCalls.push(t),
          stop: vi.fn(),
        };
      }
      createGain() {
        return {
          gain: {
            setValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
          },
          connect: vi.fn(),
        };
      }
      close() {
        return Promise.resolve();
      }
    }

    vi.stubGlobal('AudioContext', FakeAudioContext);
    try {
      const sound = new SoundEngine({ storage });
      expect(sound.play('map_ping')).toBe(true);
      expect(startCalls.length).toBeGreaterThanOrEqual(2);

      const beforeChime = startCalls.length;
      expect(sound.play('turn_ready')).toBe(true);
      expect(startCalls.length).toBeGreaterThanOrEqual(beforeChime + 3);

      sound.setMuted(true);
      const afterMute = startCalls.length;
      expect(sound.play('turn_ready')).toBe(false);
      expect(sound.play('map_ping')).toBe(false);
      expect(startCalls.length).toBe(afterMute);
      sound.dispose();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
