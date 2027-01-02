/**
 * The shell: one ward, one parlor, and a door to each game. Each game is fetched only when its door is opened, and
 * neither ever brings the other with it.
 */
import { ArrowLeft } from 'lucide-react';
import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ElderCrestSvg, SharedSvgDefs } from './assets/svgArtwork';
import { getWardStatus, lockWard, unlockWard } from './auth/wardGate';
import { ArcadeHub } from './hub/ArcadeHub';
import type { GameId } from './hub/gameRegistry';
import { resolveHubRoute, subscribeToHubPopState, syncHubUrlInBrowser, type HubRoute } from './hub/routing';
import { WardGate } from './ui/WardGate';
import { VIEWS, type View } from './ui/views';
import { whenIdle } from './ui/whenIdle';

/* ------------------------------------ Elder Seals ------------------------------------ */

type LessonRequest = import('./tutorial/types').TutorialSessionRequest;

const loadElderSeals = () => import('./state/useGameController');
const loadTabletop = () => import('./ui/LiveTabletop');
const loadLobby = () => import('./ui/RoomLobby');
const LiveTabletop = lazy(() => loadTabletop().then((m) => ({ default: m.LiveTabletop })));
const RoomLobby = lazy(() => loadLobby().then((m) => ({ default: m.RoomLobby })));
/** The lessons and their boards. Nobody who does not ask for them ever fetches them. */
const TutorialOverlay = lazy(() => import('./tutorial/TutorialOverlay'));
/** Brings the sample games with it, so it is fetched only when a screen is asked for by name. */
const InspectedGame = lazy(() => import('./ui/InspectedGame'));

interface ElderSealsProps {
  readonly onReturnToHub: () => void;
  /** The ward was locked from within the game. */
  readonly onWardLocked: () => void;
}

/** Lobby, then the table. The controller comes with the game, so its hook is bound once it has arrived. */
const ElderSealsGame = lazy(async () => {
  const { useGameController } = await loadElderSeals();
  function LiveGame({ onReturnToHub, onWardLocked }: ElderSealsProps) {
    const c = useGameController();
    const { wardUnlocked, mode, lobby, pendingInviteRoomCode, openSoloLobby } = c;
    const [lesson, setLesson] = useState<LessonRequest | null>(null);
    // Leaving a table reopens the lobby with the party size, difficulty, undo and deal settings it was played at.
    const lastTable = useRef(lobby);
    useEffect(() => { if (lobby) lastTable.current = lobby; }, [lobby]);
    useEffect(() => {
      if (wardUnlocked && mode === null && !pendingInviteRoomCode) openSoloLobby({ targetPlayerCount: lastTable.current?.targetPlayerCount, difficulty: lastTable.current?.difficulty, allowUndo: lastTable.current?.allowUndo, winnableDealsOnly: lastTable.current?.winnableDealsOnly });
    }, [wardUnlocked, mode, pendingInviteRoomCode, openSoloLobby]);
    useEffect(() => { if (!wardUnlocked) onWardLocked(); }, [wardUnlocked, onWardLocked]);
    useEffect(() => whenIdle(() => { void loadTabletop(); }), []);
    if (!wardUnlocked) return null;

    const learning = lesson !== null;
    // The table stays mounted and connected under a lesson. It only stops answering, and holds still while it cannot be seen.
    return (
      <>
        <div className="contents" inert={learning} data-beneath={learning && lesson.module !== 'hub' ? '' : undefined}>
          {c.liveState ? <LiveTabletop controller={c} onOpenTutorial={setLesson} asleep={learning} /> : (
            // The way back has a rail of its own, and the lobby takes the height that is left, so neither covers the other.
            <div className="oak app-shell flex flex-col overflow-hidden">
              <nav aria-label="Parlor" className="iron safe-top safe-left safe-right flex-none"><div className="flex h-[36px] items-center px-5 phone:h-[46px] phone:px-2"><button type="button" data-back-to-hub onClick={onReturnToHub} className="brass-btn flex h-[28px] items-center gap-1.5 whitespace-nowrap px-3 font-display text-[13.5px] font-bold phone:h-11"><ArrowLeft size={15} aria-hidden />Parlor Hub</button></div></nav>
              <div className="relative min-h-0 flex-1 [&_header.safe-top]:!pt-0 [&>main]:!h-full"><RoomLobby controller={c} onOpenTutorial={setLesson} learning={learning} /></div>
            </div>
          )}
        </div>
        {lesson && <Suspense fallback={<div className="a-late fixed inset-0 z-[60] bg-[#050302]/60" role="status" aria-label="Opening the tutorial" />}><TutorialOverlay request={lesson} onRequest={setLesson} onExit={() => setLesson(null)} live={c} /></Suspense>}
      </>
    );
  }
  return { default: LiveGame };
});

/** The screen an address asks to look over, by its own name or by something only one screen shows. */
function inspectedView(params: URLSearchParams): View | null {
  const named = VIEWS.find((v) => v === params.get('view'));
  if (named) return named;
  if (params.has('fixture') || params.has('spawn')) return 'tabletop';
  if (params.has('tutorial')) return params.get('tutorial') === 'strategy' ? 'rules' : 'lobby';
  return (['victory', 'defeat'] as const).find((v) => v === params.get('cinema')) ?? null;
}

function Inspector({ first, params }: { first: View; params: URLSearchParams }) {
  const [view, setView] = useState(first);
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
      <InspectedGame key={view} view={view} params={params} />
      {params.get('clean') !== '1' && (
        <nav className="fixed left-2 top-[92px] z-[90] flex flex-col gap-0.5 rounded-[4px] bg-black/75 p-1 text-[12.500px]" aria-label="Preview views">
          {VIEWS.map((v) => <button key={v} type="button" onClick={() => choose(v)} className={`rounded-[2px] px-2 py-0.5 text-left capitalize ${v === view ? 'bg-[#d9b563] font-semibold text-black' : 'text-[#eadfc8] hover:bg-white/15'}`}>{v}</button>)}
        </nav>
      )}
    </>
  );
}

/* ------------------------------------ Isles of Casco ------------------------------------ */

const loadCatan = () => import('./catan/ui/CatanApp');
const CatanApp = lazy(loadCatan);

const CATAN_PREVIEWS = ['lobby', 'tabletop', 'trade', 'victory', 'tutorial'] as const;
const catanPreview = (params: URLSearchParams) => CATAN_PREVIEWS.find((p) => p === params.get('preview')) ?? null;

/* ------------------------------------ The shell ------------------------------------ */

const PARLOR_TITLE = 'Maine Maritime Parlor — Elder Seals & Isles of Casco';
const GAME_TITLES: Readonly<Record<GameId, string>> = {
  'elder-seals': 'Elder Seals — The Four Thresholds of Maine',
  catan: 'Isles of Casco — Coastal Maine Trade & Settlement',
};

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

export function App() {
  const [unlocked, setUnlocked] = useState(() => getWardStatus().unlocked);
  const [route, setRoute] = useState<HubRoute>(() => resolveHubRoute(window.location.href));
  useEffect(() => subscribeToHubPopState(setRoute), []);

  // The address changes first, because a game reads its invitation from there as it opens.
  const go = useCallback((next: Parameters<typeof syncHubUrlInBrowser>[0]) => {
    const url = new URL(window.location.href);
    if (url.searchParams.has('preview')) { url.searchParams.delete('preview'); window.history.replaceState(null, '', url); }
    syncHubUrlInBrowser(next);
    setRoute(resolveHubRoute(window.location.href));
  }, []);
  const toHub = useCallback(() => go({ screen: 'hub' }), [go]);
  const enter = (gameId: GameId, roomCode: string | null = null, asSpectator = false) => go({ screen: 'game', gameId, roomCode, asSpectator });
  const submitWard = async (passphrase: string, remember?: boolean) => {
    const result = await unlockWard(passphrase, { remember });
    if (result.ok) setUnlocked(true);
    return result;
  };
  const lock = useCallback(() => { lockWard(); setUnlocked(false); }, []);

  // Read once per screen: the inspector edits its own copy as it goes.
  const params = useMemo(() => new URLSearchParams(window.location.search), [route]);
  const view = route.isLegacyInspect ? inspectedView(params) : null;
  const preview = route.gameId === 'catan' ? catanPreview(params) : null;
  // Only a developer's own build may look a screen over before the ward is open. A published one never does.
  const open = unlocked || (import.meta.env.DEV && (view !== null || preview !== null));

  // While the passphrase is being typed, the game an invitation names is fetched, so it stands ready when the door opens.
  const { gameId } = route;
  const title = open && gameId ? GAME_TITLES[gameId] : PARLOR_TITLE;
  useEffect(() => { document.title = title; }, [title]);
  useEffect(() => whenIdle(() => {
    if (gameId === 'catan') void loadCatan();
    if (gameId === 'elder-seals' && view === null) { void loadElderSeals(); void loadLobby(); }
  }), [gameId, view]);

  const screen = () => {
    if (!open) return <WardGate onSubmit={submitWard} inviteRoomCode={route.roomCode} inviteAsSpectator={route.asSpectator} />;
    if (gameId === 'catan') return <CatanApp key={preview ?? 'live'} initialRoomCode={route.roomCode} initialAsSpectator={route.asSpectator} previewMode={preview} onReturnToHub={toHub} onLockWard={lock} />;
    if (gameId === 'elder-seals') return view ? <Inspector first={view} params={params} /> : <ElderSealsGame onReturnToHub={toHub} onWardLocked={lock} />;
    return <ArcadeHub onSelectGame={enter} onQuickJoin={(t) => enter(t.gameId, t.roomCode, t.asSpectator)} onLockWard={lock} initialNotice={route.roomCode ? `Room ${route.roomCode} belongs to neither table. Check the code and try again.` : null} />;
  };
  return (
    <>
      <SharedSvgDefs />
      <Suspense fallback={<LayingTheTable />}>{screen()}</Suspense>
    </>
  );
}
