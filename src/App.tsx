import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react';
import { ElderCrestSvg, SharedSvgDefs } from './assets/svgArtwork';
import { isWardUnlocked } from './auth/wardGate';
import { useGameController } from './state/useGameController';
import type { TutorialSessionRequest } from './tutorial/types';
import { WardGate } from './ui/WardGate';
import { VIEWS, type View } from './ui/views';
import { whenIdle } from './ui/whenIdle';

const loadTabletop = () => import('./ui/LiveTabletop');
const loadLobby = () => import('./ui/RoomLobby');
const LiveTabletop = lazy(() => loadTabletop().then((m) => ({ default: m.LiveTabletop })));
const RoomLobby = lazy(() => loadLobby().then((m) => ({ default: m.RoomLobby })));
/** The lessons and their boards. Nobody who does not ask for them ever fetches them. */
const TutorialOverlay = lazy(() => import('./tutorial/TutorialOverlay'));
/** Brings the sample games with it, so it is fetched only when a screen is asked for by name. */
const InspectedGame = lazy(() => import('./ui/InspectedGame'));

/** Dark oak and a brass crest, for the moment a screen takes to arrive. Its words wait, since most never need them. */
function LayingTheTable() {
  return (
    <div className="oak app-shell flex flex-col items-center justify-center gap-4" role="status" aria-label="Laying the table" data-loading-table>
      <ElderCrestSvg size={84} className="a-glow" />
      <p className="brass-text a-late font-display text-[17px] font-bold tracking-[.03em]">Laying the table</p>
      <span className="brass-rail a-late w-[150px] rounded-full" />
    </div>
  );
}

/** The default runtime: ward, lobby, then the table. */
function LiveGame() {
  const c = useGameController();
  const { wardUnlocked, mode, lobby, pendingInviteRoomCode, openSoloLobby } = c;
  const [lesson, setLesson] = useState<TutorialSessionRequest | null>(null);
  // Leaving a table reopens the lobby with the party size, difficulty, undo and deal settings it was played at.
  const lastTable = useRef(lobby);
  useEffect(() => { if (lobby) lastTable.current = lobby; }, [lobby]);
  useEffect(() => {
    if (wardUnlocked && mode === null && !pendingInviteRoomCode) openSoloLobby({ targetPlayerCount: lastTable.current?.targetPlayerCount, difficulty: lastTable.current?.difficulty, allowUndo: lastTable.current?.allowUndo, winnableDealsOnly: lastTable.current?.winnableDealsOnly });
  }, [wardUnlocked, mode, pendingInviteRoomCode, openSoloLobby]);

  // While the passphrase is being typed, the rooms behind the door are fetched, so they stand ready when it opens.
  useEffect(() => whenIdle(() => { void loadLobby(); void loadTabletop(); }), []);

  if (!wardUnlocked) return <WardGate onSubmit={c.unlockWard} inviteRoomCode={pendingInviteRoomCode} inviteAsSpectator={c.pendingInviteAsSpectator} />;
  const learning = lesson !== null;
  // The table stays mounted and connected under a lesson. It only stops answering, and holds still while it cannot be seen.
  return (
    <>
      <div className="contents" inert={learning} data-beneath={learning && lesson.module !== 'hub' ? '' : undefined}>{c.liveState ? <LiveTabletop controller={c} onOpenTutorial={setLesson} asleep={learning} /> : <RoomLobby controller={c} onOpenTutorial={setLesson} learning={learning} />}</div>
      {lesson && <Suspense fallback={<div className="a-late fixed inset-0 z-[60] bg-[#050302]/60" role="status" aria-label="Opening the tutorial" />}><TutorialOverlay request={lesson} onRequest={setLesson} onExit={() => setLesson(null)} live={c} /></Suspense>}
    </>
  );
}

/** The screen an address asks to look over, by its own name or by something only one screen shows. */
function inspectedView(params: URLSearchParams): View | null {
  const named = VIEWS.find((v) => v === params.get('view'));
  if (named) return named;
  if (params.has('fixture') || params.has('spawn')) return 'tabletop';
  if (params.has('tutorial')) return params.get('tutorial') === 'strategy' ? 'rules' : 'lobby';
  return (['victory', 'defeat'] as const).find((v) => v === params.get('cinema')) ?? null;
}

export function App() {
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const allowInspect = import.meta.env.DEV || isWardUnlocked();
  const [view, setView] = useState<View | null>(() => (allowInspect ? inspectedView(params) : null));
  const choose = (next: View) => {
    const url = new URL(window.location.href);
    url.searchParams.set('view', next);
    url.searchParams.delete('fixture');
    params.delete('fixture');
    window.history.replaceState(null, '', url);
    setView(next);
  };
  return (
    <>
      <SharedSvgDefs />
      <Suspense fallback={<LayingTheTable />}>{view === null ? <LiveGame /> : <InspectedGame key={view} view={view} params={params} />}</Suspense>
      {view !== null && params.get('clean') !== '1' && (
        <nav className="fixed left-2 top-[92px] z-[90] flex flex-col gap-0.5 rounded-[4px] bg-black/75 p-1 text-[12.500px]" aria-label="Preview views">
          {VIEWS.map((v) => <button key={v} type="button" onClick={() => choose(v)} className={`rounded-[2px] px-2 py-0.5 text-left capitalize ${v === view ? 'bg-[#d9b563] font-semibold text-black' : 'text-[#eadfc8] hover:bg-white/15'}`}>{v}</button>)}
        </nav>
      )}
    </>
  );
}
