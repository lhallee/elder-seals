import { Suspense, lazy, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { LOCATION_IDS } from '../engine/catalog';
import { FIXTURE_IDS, type FixtureId } from '../engine/fixtures';
import type { ActionCategory } from '../engine/types';
import { useGameController, type GameNotice, type UseGameControllerOptions } from '../state/useGameController';
import type { TutorialSessionRequest } from '../tutorial/types';
import { CALLOUT_IDS } from './FunCallouts';
import { LiveTabletop } from './LiveTabletop';
import { RoomLobby } from './RoomLobby';
import { WardGate } from './WardGate';
import type { CinemaPreview } from './finale';
import { FixtureLobbyTransport, FixtureTransport, SAMPLE_ROOM, memoryStorage } from './fixtureTransport';
import type { View } from './views';

const VIEW_FIXTURE: Readonly<Partial<Record<View, FixtureId>>> = {
  tabletop: 'midgame_crisis', theater: 'dread_rising_cascade', rules: 'midgame_crisis', victory: 'victory', defeat: 'defeat',
};

const TutorialOverlay = lazy(() => import('../tutorial/TutorialOverlay'));

/** The lesson an address asks for. Anything out of range falls to the nearest lesson there is. */
function askedLesson(params: URLSearchParams): TutorialSessionRequest | null {
  const asked = params.get('tutorial');
  if (asked === 'hub') return { module: 'hub' };
  if (asked === 'm1' || asked === 'm2') return { module: asked, step: Number(params.get('step') ?? 1) || 1 };
  if (asked !== 'm3') return null;
  const players = ([2, 3, 4] as const).find((n) => String(n) === params.get('players')) ?? 2;
  return { module: 'm3', players, drill: (['opening', 'triage', 'endgame'] as const).find((d) => d === params.get('drill')) ?? 'opening' };
}

const NO_NOTICES: readonly GameNotice[] = [];
const SAMPLE_NOTICES: readonly GameNotice[] = [
  { id: 'sample-presence', kind: 'presence', text: 'Beatrix is watching', createdAt: 0 }, { id: 'sample-sync', kind: 'sync', text: 'Reconnected and synced', createdAt: 1 },
];

/**
 * `?view=` and `?fixture=` run the same screens over in-memory storage, for inspection.
 *
 * `spectator=1` looks on from the gallery, `watchers=N` fills it, and `ping=<location>` has someone there
 * point at a place. In the lobby, `host=1`, `guest=1` or `spectator=1` opens a sample room of `others=N`.
 *
 * At the table, `away=<investigator>` empties a seat and `proxy=<investigator>` has it played for (`1` picks the
 * second seat). `menu=1` opens the session menu and `keeper=1` the Keeper Console, which stays locked until the
 * passphrase is given. Each of these, like `host=1` and `guest=1`, seats one in a sample room.
 *
 * `callout=<id>` plays one burst over the chart, and `freeze=1` holds it at its fullest. `notice=1` pins two sample
 * notices to the board, `line=slow` or `line=reconnecting` spoils a sample room's connection, and `crash=1` tears the
 * screen to show what stands behind it.
 *
 * `cinema=defeat` or `cinema=victory` plays that ending over the table, and `freeze=1` holds it at its fullest, or at
 * `at=<ms>`. `spawn=ambush` stops the theater on a real Ambush. `coach=1` turns the coach on, and `coachOpen=1` spreads
 * its suggestions out. `bots=N` has Bots play the last seats of a sample room, in the lobby or at the table.
 *
 * `tutorial=hub`, or `tutorial=m1` or `m2` at `step=N`, or `tutorial=m3` with `players=N` and `drill=<name>`, opens the
 * tutorial over the screen. `tutorial=strategy` opens the manual at its Strategy Guide.
 */
export default function InspectedGame({ view, params }: { view: View; params: URLSearchParams }) {
  const fixture = FIXTURE_IDS.find((id) => id === params.get('fixture')) ?? VIEW_FIXTURE[view];
  if (params.get('crash') === '1') throw new Error('This tear was asked for with ?crash=1.');
  const [lesson, setLesson] = useState(() => askedLesson(params));
  // A lesson counts its own steps.
  const step = lesson ? 0 : Number(params.get('step') ?? 0);
  const archive = params.get('archive') === '1';
  const inventory = params.get('inventory') === '1';
  const ledger = params.get('ledger') === 'player' ? 'player' : params.get('discard') === '1' || params.get('ledger') === 'summoning' ? 'summoning' : null;
  const plays = view === 'theater' || params.get('play') === '1';
  const spectating = params.get('spectator') === '1';
  const roomAs = fixture || view === 'ward' ? null : spectating ? 'spectator' : params.get('host') === '1' ? 'host' : params.get('guest') === '1' ? 'guest' : null;
  const line = (['slow', 'reconnecting'] as const).find((l) => l === params.get('line')) ?? null;
  const callout = CALLOUT_IDS.find((id) => id === params.get('callout')) ?? null;
  const [away, proxy, menu, keeper] = [params.get('away'), params.get('proxy'), params.get('menu') === '1', params.get('keeper') === '1'];
  const bots = Math.max(0, Math.min(3, Number(params.get('bots') ?? 0) || 0));
  const tableAs = spectating ? 'spectator' : params.get('guest') === '1' ? 'guest' : away || proxy || menu || keeper || line || bots > 0 || params.get('host') === '1' ? 'host' : null;
  const frozen = params.get('freeze') === '1';
  const cinema = (['defeat', 'victory'] as const).find((k) => k === params.get('cinema')) ?? null;
  const [reel] = useState<CinemaPreview | null>(() => cinema && { kind: cinema, frozen, atMs: params.has('at') ? Number(params.get('at')) || 0 : null });
  const watchers = Math.max(0, Math.min(60, Number(params.get('watchers') ?? (spectating ? 3 : 0)) || 0));
  const staged = useRef<FixtureTransport | null>(null);
  const options = useMemo<UseGameControllerOptions>(() => ({
    storage: memoryStorage(), autoJoinInvite: false, initialInviteSearch: view === 'ward' ? window.location.search : '',
    ...(fixture ? { createTransportOverride: ({ kind, playerId, playerName }) => {
      // Asked for again as a host, it is the Keeper taking the room over from where they sat.
      const as = kind === 'online_host' ? 'host' as const : tableAs;
      return (staged.current = new FixtureTransport(fixture, plays, { watchers, away, proxy, line, bots, self: as ? { playerId, name: playerName, as } : undefined }));
    } } : {}),
    ...(roomAs ? { createTransportOverride: ({ playerId, playerName }) => new FixtureLobbyTransport({ playerId, name: playerName, as: roomAs, others: Math.min(4 - bots, Number(params.get('others') ?? Math.min(2, 3 - bots)) || 0), watchers, bots }) } : {}),
  }), [fixture, plays, view, tableAs, away, proxy, line, roomAs, watchers, bots, params]);
  const live = useGameController(options);
  const [notices, setNotices] = useState(params.get('notice') === '1' ? SAMPLE_NOTICES : NO_NOTICES);
  const c = notices.length === 0 ? live : { ...live, notifications: notices, dismissNotice: (id: string) => setNotices((all) => all.filter((n) => n.id !== id)) };
  const { startQuickSoloGame, openSoloLobby, joinOnlineRoom, hostOnlineRoom, playback } = c;
  useEffect(() => {
    if (view === 'ward') return;
    if (params.get('coach') === '1' && !c.coach.enabled) c.coach.toggleEnabled();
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
    if (params.get('spawn') === 'ambush' && staged.current!.stageAmbush()) playback.setPaused(true);
    if (step > 0) playback.setPaused(true);
    for (let i = 1; i < step; i += 1) playback.stepNext();
    // Runs once per inspected screen: the parent keys this component by its view and fixture.
  }, []);

  if (view === 'ward') return <WardGate onSubmit={c.unlockWard} inviteRoomCode={c.pendingInviteRoomCode} inviteAsSpectator={c.pendingInviteAsSpectator} />;
  const learning = lesson !== null;
  const under = (screen: ReactNode) => (
    <>
      <div className="contents" inert={learning} data-beneath={learning && lesson.module !== 'hub' ? '' : undefined}>{screen}</div>
      {lesson && <Suspense fallback={<div className="a-late fixed inset-0 z-[60] bg-[#050302]/60" role="status" aria-label="Opening the tutorial" />}><TutorialOverlay request={lesson} onRequest={setLesson} onExit={() => setLesson(null)} live={c} /></Suspense>}
    </>
  );
  if (!fixture) return under(c.liveState ? <LiveTabletop controller={c} onOpenTutorial={setLesson} asleep={learning} /> : <RoomLobby controller={c} initialArchive={archive} initialKeeper={keeper} onOpenTutorial={setLesson} learning={learning} />);
  return under(c.liveState && <LiveTabletop controller={c} onOpenTutorial={setLesson} asleep={learning} initialRules={view === 'rules' && (params.get('tutorial') === 'strategy' ? 'Strategy Guide' : true)} initialLedger={ledger} initialArchive={archive} initialInventory={inventory} initialMenu={menu} initialKeeper={keeper} pinnedTooltip={params.get('pin') as ActionCategory | null} initialCallout={callout} freezeCallout={frozen} initialCinema={reel} quietEnding={!plays} initialCoachOpen={params.get('coachOpen') === '1'} />);
}
