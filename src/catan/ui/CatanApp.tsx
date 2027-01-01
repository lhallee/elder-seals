/** The root of the Isles of Casco chunk. Nothing of the game, its styles included, is fetched until this is. */
import '../styles/catan.css';
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import type { GameMountProps } from '../../hub/gameRegistry';
import { DEFAULT_PLAYER_COLORS } from '../engine/catalog';
import { chooseHeuristicAction } from '../engine/heuristicBot';
import { applyAction, createCatanGame } from '../engine/resolver';
import type { CatanGameState, PlayerIndex } from '../engine/types';
import { createCatanSavedGameBundle, serializeCatanSavedGameBundle, type CatanLobbyState } from '../net';
import { useCatanController, type UseCatanControllerOptions } from '../state/useCatanController';
import { CatanLobby } from './CatanLobby';
import { CatanTabletop } from './CatanTabletop';

/** The lessons and their boards. Nobody who does not ask for them ever fetches them. */
const CatanTutorialOverlay = lazy(() => import('./CatanTutorialOverlay'));

export type CatanPreviewMode = 'lobby' | 'tabletop' | 'trade' | 'victory' | 'tutorial';

export interface CatanAppProps extends GameMountProps {
  readonly onLockWard?: () => void;
  /** Opens one screen on a fixed game that lives in memory alone, for looking it over. */
  readonly previewMode?: CatanPreviewMode | null;
}

/* ------------------------------------ Previews ------------------------------------ */

const PREVIEW_ROOM = 'IC-4821';
const PREVIEW_SEED = 4821;
const PREVIEW_CAPTAINS = ['You (Captain)', 'Capt. Winslow', 'Capt. Abbott', 'Capt. Lowell'] as const;
const MOST_MOVES = 6000;

function memoryStore() {
  const kept = new Map<string, string>();
  return { getItem: (key: string) => kept.get(key) ?? null, setItem: (key: string, value: string) => { kept.set(key, value); }, removeItem: (key: string) => { kept.delete(key); } };
}

const readyToTrade = (s: CatanGameState): boolean => s.turnNumber >= 24 && s.activePlayerIndex === 0 && s.phase === 'main' && s.promptQueue.length === 0 && (s.players[0]?.resourceCount ?? 0) >= 5;

/** Plays one seed forward by the same steady hand every time, until the position asked for comes up. */
function playTo(reached: (state: CatanGameState) => boolean): CatanGameState {
  let state = createCatanGame({ seed: PREVIEW_SEED, playerCount: 4, boardLayout: 'beginner', players: PREVIEW_CAPTAINS.map((displayName, i) => ({ seatIndex: i as PlayerIndex, displayName, color: DEFAULT_PLAYER_COLORS[i]! })) }).state;
  for (let move = 0; move < MOST_MOVES && !reached(state); move += 1) {
    if (state.outcome.status === 'won') break;
    state = applyAction(state, chooseHeuristicAction(state)).state;
  }
  if (!reached(state)) throw new Error('The preview game never reached the position asked for.');
  return state;
}

function previewSave(localPlayerId: string, state: CatanGameState): string {
  const lobby: CatanLobbyState = {
    roomCode: PREVIEW_ROOM, hostPlayerId: localPlayerId, mode: 'solo', phase: 'in_game', targetPlayerCount: 4, boardLayout: state.boardLayout, victoryPointsToWin: state.victoryPointsToWin, seed: state.seed, allowUndo: true, updatedAt: 0,
    players: state.players.map((p) => ({ playerId: p.seatIndex === 0 ? localPlayerId : `preview_bot_${p.seatIndex}`, peerId: null, name: p.displayName, isHost: p.seatIndex === 0, ready: true, seatIndex: p.seatIndex, preferredColor: p.color, connectionStatus: 'connected', lastSeenAt: 0, latencyMs: null, isBot: p.seatIndex !== 0 })),
  };
  return serializeCatanSavedGameBundle(createCatanSavedGameBundle({ visibility: 'full', roomCode: PREVIEW_ROOM, stateSeq: state.eventSeq, lobby, state, eventHistory: [], savedAt: 0 }));
}

/* ------------------------------------ The game ------------------------------------ */

export default function CatanApp({ initialRoomCode = null, initialAsSpectator = false, onReturnToHub, onLockWard, previewMode = null }: CatanAppProps) {
  const [options] = useState<UseCatanControllerOptions>(() => (previewMode
    ? { disableTelemetry: true, storage: { session: memoryStore(), local: memoryStore() }, autoJoinInvite: false, initialRoomCode: null }
    : { initialRoomCode, initialAsSpectator }));
  const c = useCatanController(options);
  const { mode, lobby, pendingInviteRoomCode, openSoloLobby, importSave, localPlayerId } = c;
  const [learning, setLearning] = useState(previewMode === 'tutorial');
  const openTutorial = useCallback(() => setLearning(true), []);

  // Leaving a table reopens the lobby with the settings it was played at.
  const lastTable = useRef(lobby);
  useEffect(() => { if (lobby) lastTable.current = lobby; }, [lobby]);
  useEffect(() => {
    if (mode !== null || pendingInviteRoomCode || (previewMode === null && initialRoomCode && !lastTable.current)) return;
    const last = lastTable.current;
    openSoloLobby({ targetPlayerCount: last?.targetPlayerCount ?? 4, boardLayout: last?.boardLayout ?? 'variable', allowUndo: last?.allowUndo ?? true });
  }, [initialRoomCode, mode, openSoloLobby, pendingInviteRoomCode, previewMode]);

  const staged = useRef(false);
  useEffect(() => {
    if (staged.current || (previewMode !== 'tabletop' && previewMode !== 'trade' && previewMode !== 'victory')) return;
    staged.current = true;
    const result = importSave(previewSave(localPlayerId, playTo(previewMode === 'victory' ? (s) => s.outcome.status === 'won' : readyToTrade)), { mode: 'solo' });
    if (!result.ok) throw new Error(`The preview could not be laid out: ${result.error}`);
  }, [importSave, localPlayerId, previewMode]);

  return (
    <>
      {/* The table stays mounted and connected under a lesson. It only stops answering, and holds still while hidden. */}
      <div className="contents" inert={learning} data-beneath={learning ? '' : undefined}>
        {c.liveState
          ? <CatanTabletop controller={c} onReturnToHub={onReturnToHub} onOpenTutorial={openTutorial} initialPanel={previewMode === 'trade' ? 'trade' : null} asleep={learning} />
          : <CatanLobby controller={c} onReturnToHub={onReturnToHub} onLockWard={onLockWard} onOpenTutorial={openTutorial} learning={learning} />}
      </div>
      {learning && <Suspense fallback={<div className="a-late fixed inset-0 z-[95] bg-[#050302]/60" role="status" aria-label="Opening the tutorial" />}><CatanTutorialOverlay onExit={() => setLearning(false)} /></Suspense>}
    </>
  );
}
