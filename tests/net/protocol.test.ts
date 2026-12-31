import { describe, expect, it } from 'vitest';
import {
  buildInviteUrl,
  computeStateChecksum,
  createSavedGameBundle,
  generateRoomCode,
  isNetMessage,
  isValidRoomCode,
  loadMirroredSnapshot,
  normalizeRoomCode,
  parseNetMessage,
  parseRoomCodeFromUrl,
  parseSavedGameBundle,
  peerIdToRoomCode,
  PROTOCOL_VERSION,
  roomCodeToPeerId,
  saveMirroredSnapshot,
  serializeNetMessage,
  serializeSavedGameBundle,
  type LobbyState,
  type NetMessage,
} from '../../src/net';
import { mapEventToSoundEffect, SoundEngine } from '../../src/state/sound';
import { createStubEngineAdapter, MemoryStorage } from './testHelpers';

function makeSampleLobby(roomCode = 'CASCO-4821'): LobbyState {
  return {
    roomCode,
    hostPlayerId: 'plr_host',
    mode: 'online_host',
    phase: 'in_game',
    difficulty: 'standard',
    targetPlayerCount: 2,
    seed: 1926,
    updatedAt: 1700000000000,
    players: [
      {
        playerId: 'plr_host',
        peerId: null,
        name: 'Logan',
        isHost: true,
        ready: true,
        selectedInvestigatorId: 'investigator',
        assignedInvestigatorIds: ['investigator'],
        connectionStatus: 'connected',
        lastSeenAt: 1700000000000,
        latencyMs: 0,
      },
      {
        playerId: 'plr_guest',
        peerId: 'peer_guest',
        name: 'Nora',
        isHost: false,
        ready: true,
        selectedInvestigatorId: 'physician',
        assignedInvestigatorIds: ['physician'],
        connectionStatus: 'connected',
        lastSeenAt: 1700000000000,
        latencyMs: 28,
      },
    ],
  };
}

describe('Room codes, invite URLs, protocol validation, saves, and sound synth', () => {
  it('generates, normalizes, and round-trips Maine coastal room codes and invite URLs', () => {
    const generated = generateRoomCode(() => 0.25);
    expect(isValidRoomCode(generated)).toBe(true);
    expect(generated).toMatch(/^[A-Z]{3,8}-\d{4}$/);

    expect(normalizeRoomCode('casco4821')).toBe('CASCO-4821');
    expect(normalizeRoomCode('  quoddy_7392 ')).toBe('QUODDY-7392');
    expect(isValidRoomCode('BAD')).toBe(false);

    const peerId = roomCodeToPeerId('CASCO-4821');
    expect(peerId).toBe('elder-seals-v1-casco-4821');
    expect(peerIdToRoomCode(peerId)).toBe('CASCO-4821');
    expect(peerIdToRoomCode('unrelated-peer')).toBeNull();

    const invite = buildInviteUrl('CASCO-4821', 'https://lhallee.github.io/elder-seals/');
    expect(invite).toBe('https://lhallee.github.io/elder-seals/?room=CASCO-4821');
    expect(parseRoomCodeFromUrl(invite)).toBe('CASCO-4821');
    expect(parseRoomCodeFromUrl('?room=quoddy7392')).toBe('QUODDY-7392');
    expect(parseRoomCodeFromUrl('?room=invalid')).toBeNull();
  });

  it('serializes and strictly validates wire protocol messages', () => {
    const validPing: NetMessage = {
      protocolVersion: PROTOCOL_VERSION,
      type: 'PING',
      playerId: 'plr_guest',
      sentAt: 1700000001000,
      nonce: 7,
    };
    const wire = serializeNetMessage(validPing);
    const decoded = parseNetMessage(wire);
    expect(decoded).toEqual(validPing);
    expect(isNetMessage(decoded)).toBe(true);

    // Malformed messages rejected cleanly
    expect(parseNetMessage('not json')).toBeNull();
    expect(parseNetMessage({ protocolVersion: 99, type: 'PING' })).toBeNull();
    expect(parseNetMessage({ protocolVersion: 1, type: 'ACTION_REQUEST', seq: 'bad' })).toBeNull();
    expect(parseNetMessage({ protocolVersion: 1, type: 'UNKNOWN_MSG' })).toBeNull();
  });

  it('exports, mirrors, validates, and detects tampering in SavedGameBundle JSON saves', () => {
    const engine = createStubEngineAdapter();
    const { state, events } = engine.createGame({
      seed: 1926,
      difficulty: 'standard',
      players: [
        { investigatorId: 'investigator', displayName: 'Logan' },
        { investigatorId: 'physician', displayName: 'Nora' },
      ],
    });

    const bundle = createSavedGameBundle({
      roomCode: 'CASCO-4821',
      stateSeq: 5,
      lobby: makeSampleLobby('CASCO-4821'),
      state,
      eventHistory: events,
      savedAt: 1700000000000,
    });

    expect(bundle.checksum).toBe(computeStateChecksum(state, 5));

    const json = serializeSavedGameBundle(bundle);
    const imported = parseSavedGameBundle(json);
    expect(imported.ok).toBe(true);
    if (imported.ok) {
      expect(imported.bundle.stateSeq).toBe(5);
      expect(imported.bundle.state.seed).toBe(1926);
    }

    // Tampering with cultistSupply invalidates checksum
    const tampered = JSON.parse(json) as { state: { cultistSupply: number } };
    tampered.state.cultistSupply = 99;
    const tamperedResult = parseSavedGameBundle(JSON.stringify(tampered));
    expect(tamperedResult.ok).toBe(false);
    if (!tamperedResult.ok) {
      expect(tamperedResult.error).toContain('checksum');
    }

    // Mirror storage persistence round-trip
    const storage = new MemoryStorage();
    expect(saveMirroredSnapshot(bundle, storage)).toBe(true);
    const restored = loadMirroredSnapshot('CASCO-4821', storage);
    expect(restored?.stateSeq).toBe(5);
    expect(restored?.checksum).toBe(bundle.checksum);
  });

  it('persists SoundEngine mute/volume preferences and maps events to cues safely in headless Node', () => {
    const storage = new MemoryStorage();
    const sound = new SoundEngine({ storage });
    expect(sound.isMuted()).toBe(false);
    expect(sound.getVolume()).toBeCloseTo(0.45);

    sound.toggleMute();
    expect(sound.isMuted()).toBe(true);
    sound.setVolume(0.75);

    // Reload from persisted storage
    const reloaded = new SoundEngine({ storage });
    expect(reloaded.isMuted()).toBe(true);
    expect(reloaded.getVolume()).toBeCloseTo(0.75);

    // Headless Node safely returns false without throwing
    reloaded.setMuted(false);
    expect(reloaded.play('eldritch_gong')).toBe(false);

    const engine = createStubEngineAdapter();
    const { events } = engine.createGame({
      seed: 42,
      difficulty: 'introductory',
      players: [
        { investigatorId: 'investigator', displayName: 'A' },
        { investigatorId: 'slayer', displayName: 'B' },
      ],
    });
    const baseEvent = events[0]!;
    expect(mapEventToSoundEffect({ ...baseEvent, kind: 'old_one_awakened' })).toBe('eldritch_gong');
    expect(mapEventToSoundEffect({ ...baseEvent, kind: 'gate_sealed' })).toBe('gate_seal');
    expect(mapEventToSoundEffect({ ...baseEvent, kind: 'sanity_die_rolled' })).toBe('sanity_die');
    expect(mapEventToSoundEffect({ ...baseEvent, kind: 'cards_drawn' })).toBe('card_flick');
    expect(mapEventToSoundEffect({ ...baseEvent, kind: 'investigator_moved' })).toBe('move_click');
  });
});
