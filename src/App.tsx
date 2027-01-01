import { useEffect, useMemo, useRef, useState } from 'react';
import { SharedSvgDefs } from './assets/svgArtwork';
import { isWardUnlocked } from './auth/wardGate';
import { FIXTURE_IDS, type FixtureId } from './engine/fixtures';
import { LOCATION_IDS } from './engine/catalog';
import type { ActionCategory } from './engine/types';
import { useGameController, type UseGameControllerOptions } from './state/useGameController';
import { LiveTabletop } from './ui/LiveTabletop';
import { RoomLobby } from './ui/RoomLobby';
import { WardGate } from './ui/WardGate';
import { FixtureLobbyTransport, FixtureTransport, SAMPLE_ROOM, memoryStorage } from './ui/fixtureTransport';

const VIEWS = ['ward', 'lobby', 'tabletop', 'theater', 'rules', 'victory', 'defeat'] as const;
type View = (typeof VIEWS)[number];

const VIEW_FIXTURE: Readonly<Partial<Record<View, FixtureId>>> = {
  tabletop: 'midgame_crisis', theater: 'dread_rising_cascade', rules: 'midgame_crisis', victory: 'victory', defeat: 'defeat',
};

/** The default runtime: ward, lobby, then the table. */
function LiveGame() {
  const c = useGameController();
  const { wardUnlocked, mode, lobby, pendingInviteRoomCode, openSoloLobby } = c;
  // Leaving a table reopens the lobby with the party size, difficulty and undo setting it was played at.
  const lastTable = useRef(lobby);
  useEffect(() => { if (lobby) lastTable.current = lobby; }, [lobby]);
  useEffect(() => {
    if (wardUnlocked && mode === null && !pendingInviteRoomCode) openSoloLobby({ targetPlayerCount: lastTable.current?.targetPlayerCount, difficulty: lastTable.current?.difficulty, allowUndo: lastTable.current?.allowUndo });
  }, [wardUnlocked, mode, pendingInviteRoomCode, openSoloLobby]);

  if (!wardUnlocked) return <WardGate onSubmit={c.unlockWard} inviteRoomCode={pendingInviteRoomCode} inviteAsSpectator={c.pendingInviteAsSpectator} />;
  return c.liveState ? <LiveTabletop controller={c} /> : <RoomLobby controller={c} />;
}

/**
 * `?view=` and `?fixture=` run the same screens over in-memory storage, for inspection.
 *
 * `spectator=1` looks on from the gallery, `watchers=N` fills it, and `ping=<location>` has someone there
 * point at a place. In the lobby, `host=1`, `guest=1` or `spectator=1` opens a sample room of `others=N`.
 *
 * At the table, `away=<investigator>` empties a seat and `proxy=<investigator>` has it played for (`1` picks the
 * second seat). `menu=1` opens the session menu and `keeper=1` the Keeper Console, which stays locked until the
 * passphrase is given. Each of these, like `host=1` and `guest=1`, seats one in a sample room.
 */
function InspectedGame({ view, fixture, params }: { view: View; fixture: FixtureId | undefined; params: URLSearchParams }) {
  const step = Number(params.get('step') ?? 0);
  const archive = params.get('archive') === '1';
  const inventory = params.get('inventory') === '1';
  const ledger = params.get('ledger') === 'player' ? 'player' : params.get('discard') === '1' || params.get('ledger') === 'summoning' ? 'summoning' : null;
  const plays = view === 'theater' || params.get('play') === '1';
  const spectating = params.get('spectator') === '1';
  const roomAs = fixture || view === 'ward' ? null : spectating ? 'spectator' : params.get('host') === '1' ? 'host' : params.get('guest') === '1' ? 'guest' : null;
  const [away, proxy, menu, keeper] = [params.get('away'), params.get('proxy'), params.get('menu') === '1', params.get('keeper') === '1'];
  const tableAs = spectating ? 'spectator' : params.get('guest') === '1' ? 'guest' : away || proxy || menu || keeper || params.get('host') === '1' ? 'host' : null;
  const watchers = Math.max(0, Math.min(60, Number(params.get('watchers') ?? (spectating ? 3 : 0)) || 0));
  const staged = useRef<FixtureTransport | null>(null);
  const options = useMemo<UseGameControllerOptions>(() => ({
    storage: memoryStorage(), autoJoinInvite: false, initialInviteSearch: view === 'ward' ? window.location.search : '',
    ...(fixture ? { createTransportOverride: ({ kind, playerId, playerName }) => {
      // Asked for again as a host, it is the Keeper taking the room over from where they sat.
      const as = kind === 'online_host' ? 'host' as const : tableAs;
      return (staged.current = new FixtureTransport(fixture, plays, { watchers, away, proxy, self: as ? { playerId, name: playerName, as } : undefined }));
    } } : {}),
    ...(roomAs ? { createTransportOverride: ({ playerId, playerName }) => new FixtureLobbyTransport({ playerId, name: playerName, as: roomAs, others: Math.min(4, Number(params.get('others') ?? 2) || 0), watchers }) } : {}),
  }), [fixture, plays, view, tableAs, away, proxy, roomAs, watchers, params]);
  const c = useGameController(options);
  const { startQuickSoloGame, openSoloLobby, joinOnlineRoom, hostOnlineRoom, playback } = c;
  useEffect(() => {
    if (view === 'ward') return;
    if (!fixture) {
      if (roomAs === 'host') hostOnlineRoom({ roomCode: SAMPLE_ROOM });
      else if (roomAs) joinOnlineRoom(SAMPLE_ROOM, { asSpectator: spectating });
      else openSoloLobby();
      return;
    }
    if (tableAs === null) startQuickSoloGame();
    else {
      if (tableAs === 'host') hostOnlineRoom({ roomCode: SAMPLE_ROOM }); else joinOnlineRoom(SAMPLE_ROOM, { asSpectator: spectating });
      staged.current!.startGame();
    }
    const pinged = LOCATION_IDS.find((id) => id === params.get('ping'));
    if (pinged) staged.current!.pingFromGallery(pinged);
    if (step > 0) playback.setPaused(true);
    for (let i = 1; i < step; i += 1) playback.stepNext();
    // Runs once per inspected screen: the parent keys this component by its view and fixture.
  }, []);

  if (view === 'ward') return <WardGate onSubmit={c.unlockWard} inviteRoomCode={c.pendingInviteRoomCode} inviteAsSpectator={c.pendingInviteAsSpectator} />;
  if (!fixture) return c.liveState ? <LiveTabletop controller={c} /> : <RoomLobby controller={c} initialArchive={archive} initialKeeper={keeper} />;
  return c.liveState && <LiveTabletop controller={c} initialRules={view === 'rules'} initialLedger={ledger} initialArchive={archive} initialInventory={inventory} initialMenu={menu} initialKeeper={keeper} pinnedTooltip={params.get('pin') as ActionCategory | null} />;
}

export function App() {
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const allowInspect = import.meta.env.DEV || isWardUnlocked();
  const asked = allowInspect ? FIXTURE_IDS.find((id) => id === params.get('fixture')) : undefined;
  const [view, setView] = useState<View | null>(() =>
    allowInspect ? (VIEWS.find((v) => v === params.get('view')) ?? (asked ? 'tabletop' : null)) : null,
  );
  const [fixture, setFixture] = useState<FixtureId | undefined>(asked ?? (view ? VIEW_FIXTURE[view] : undefined));
  const choose = (next: View) => {
    const url = new URL(window.location.href);
    url.searchParams.set('view', next);
    url.searchParams.delete('fixture');
    window.history.replaceState(null, '', url);
    setView(next);
    setFixture(VIEW_FIXTURE[next]);
  };
  return (
    <>
      <SharedSvgDefs />
      {view === null ? <LiveGame /> : <InspectedGame key={`${view}-${fixture}`} view={view} fixture={fixture} params={params} />}
      {view !== null && params.get('clean') !== '1' && (
        <nav className="fixed left-2 top-[92px] z-[90] flex flex-col gap-0.5 rounded-[4px] bg-black/75 p-1 text-[12.500px]" aria-label="Preview views">
          {VIEWS.map((v) => <button key={v} type="button" onClick={() => choose(v)} className={`rounded-[2px] px-2 py-0.5 text-left capitalize ${v === view ? 'bg-[#d9b563] font-semibold text-black' : 'text-[#eadfc8] hover:bg-white/15'}`}>{v}</button>)}
        </nav>
      )}
    </>
  );
}
