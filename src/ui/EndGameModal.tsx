import { Clapperboard, Download, Github, LibraryBig } from 'lucide-react';
import type { ReactNode } from 'react';
import { CultistTokenSvg, GateSigilSvg, InvestigatorPawnSvg, OldOneArtworkSvg, ShoggothTokenSvg } from '../assets/svgArtwork';
import { TOWN_IDS, TOWNS } from '../engine/catalog';
import type { GameOutcome, GateState, LossReason, TownId } from '../engine/types';
import type { TelemetryViewModel } from '../state/useGameController';
import type { GameTelemetryRecord } from '../telemetry';
import { LOSS_TITLE } from './finale';
import { downloadText, SubmitNote, type GithubSubmitter, type SubmitFeedback } from './telemetryUi';

const LOSS: Readonly<Record<LossReason, { title: string; text: string; art: ReactNode }>> = {
  cthulhu_awakened: { title: LOSS_TITLE.cthulhu_awakened, text: 'The seventh stone turned, and the horizon stood up. From Casco Bay to Passamaquoddy the bells rang under the water. Cthulhu has awakened.', art: <OldOneArtworkSvg oldOneId="cthulhu" size={150} /> },
  no_cultists_in_supply: { title: LOSS_TITLE.no_cultists_in_supply, text: 'Every wharf, chapel, and sawmill holds a lantern and a hood. There were no more Cultists to place, because there was no one left to turn.', art: <CultistTokenSvg count={3} size={130} /> },
  no_shoggoths_in_supply: { title: LOSS_TITLE.no_shoggoths_in_supply, text: 'One more Shoggoth was called, and none remained to answer. What came ashore in its place had no edges at all.', art: <ShoggothTokenSvg size={140} /> },
  player_deck_exhausted: { title: LOSS_TITLE.player_deck_exhausted, text: 'The last page of the ledger was blank. With no Clues left to draw, the fog closed over the open Gates and the coast road both.', art: <svg viewBox="-32 -32 64 64" width="140" height="140" aria-hidden><path d="M-20-24H12L20-16V24H-20z" fill="url(#es-parch)" stroke="#241b13" strokeWidth="2" /><path d="M12-24V-16H20M-13-12H5M-13-5H13M-13 2H10" fill="none" stroke="#241b13" strokeWidth="1.500" opacity=".55" /><path d="M-26 12Q-12 2 0 12T26 10V28H-26z" fill="#3d5a62" opacity=".85" /></svg> },
  all_investigators_insane: { title: LOSS_TITLE.all_investigators_insane, text: 'The last steady voice on the expedition began to hum along with the tide. Every investigator is Insane, and the ledger stops mid-sentence.', art: <InvestigatorPawnSvg id="investigator" isInsane size={132} /> },
};

export interface EndGameModalProps {
  readonly outcome: Exclude<GameOutcome, { status: 'ongoing' }>;
  readonly gates: Readonly<Record<TownId, GateState>>;
  readonly tally: { readonly cultists: number; readonly shoggoths: number; readonly relics: number; readonly oldOnes: number };
  readonly telemetry: TelemetryViewModel;
  readonly github: GithubSubmitter;
  readonly onOpenArchive: () => void;
  readonly onReviewChronicle: () => void;
  /** Runs the closing cinema again, whether or not it played the first time. */
  readonly onReplayCinema: () => void;
  /** A watcher keeps the story and the replay. Logging the game is left to those who played it. */
  readonly watching?: boolean;
  /** Omitted for online guests, whose host opens the next room. */
  readonly onPlayAgain?: () => void;
  readonly onReturnToLobby: () => void;
}

const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? '' : 's'}`;

/** Where this run stands with the GitHub database. */
function uploadFeedback(record: GameTelemetryRecord | null, t: TelemetryViewModel, github: GithubSubmitter): SubmitFeedback | undefined {
  if (record?.githubIssueUrl) return { kind: 'logged', issueUrl: record.githubIssueUrl, issueNumber: record.githubIssueNumber ?? 0, already: false };
  const own = github.feedbackFor(record);
  if (own || !github.ownsSharedStatus(record)) return own;
  if (t.uploadStatus === 'uploading') return { kind: 'busy' };
  if (t.uploadStatus === 'uploaded' && t.lastIssueUrl) return { kind: 'logged', issueUrl: t.lastIssueUrl, issueNumber: 0, already: false };
  if (t.uploadStatus === 'error') return { kind: 'error', message: t.lastUploadError ?? 'The upload to GitHub did not go through.' };
  return undefined;
}

export function EndGameModal({ outcome, gates, tally, telemetry: t, github, onOpenArchive, onReviewChronicle, onReplayCinema, watching = false, onPlayAgain, onReturnToLobby }: EndGameModalProps) {
  const won = outcome.status === 'won';
  const loss = outcome.status === 'lost' ? LOSS[outcome.reason] : null;
  const record = t.lastCompletedRecord;
  const feedback = uploadFeedback(record, t, github);
  const filed = record !== null && t.archive.some((r) => r.gameId === record.gameId);
  const stats = [
    { label: 'Turns', value: outcome.turnNumber },
    { label: 'Actions Logged', value: record?.totalActions ?? t.currentActionCount },
    { label: 'Gates Sealed', value: `${TOWN_IDS.filter((town) => gates[town].sealed).length}/4` },
    { label: 'Old Ones Awakened', value: record?.oldOnesAwakened ?? tally.oldOnes },
  ];
  const saveReplay = () => { const json = t.exportCurrentJson(record ?? undefined); if (json) downloadText(`elder-seals-replay-${record?.gameId ?? 'current'}.json`, json); };
  const tool = 'brass-btn flex h-10 items-center justify-center gap-2 whitespace-nowrap px-4 text-[14.5px] font-semibold';
  return (
    <div className="absolute inset-0 z-[70] flex items-center justify-center p-6 phone:px-2.5 phone:pb-[max(10px,env(safe-area-inset-bottom))] phone:pt-[max(10px,env(safe-area-inset-top))]" style={{ background: won ? 'radial-gradient(circle at 50% 40%, rgb(20 88 68 / .62), rgb(3 12 10 / .93))' : 'radial-gradient(circle at 50% 40%, rgb(96 14 34 / .6), rgb(8 2 5 / .94))' }}>
      <div role="dialog" aria-modal="true" aria-label={won ? 'Victory' : 'Defeat'} className="parchment scroll-brass a-rise relative max-h-full w-[860px] max-w-full overflow-y-auto rounded-[4px] px-11 py-9 short:py-6 phone:max-h-[min(100%,92dvh)] phone:overscroll-contain phone:px-3.5 phone:py-4" style={{ border: `4px solid ${won ? '#2c8c6e' : '#7a1c2c'}`, outline: '2px solid #b89347', outlineOffset: 5, boxShadow: '0 30px 90px #000' }}>
        <div className="flex items-center gap-9 phone:flex-col phone:gap-3 phone:text-center lying:flex-row lying:text-left">
          <span className="flex h-[176px] w-[176px] phone:h-[124px] phone:w-[124px] phone:[&>svg]:h-[78%] phone:[&>svg]:w-[78%] flex-none items-center justify-center rounded-full" style={{ background: won ? '#0b2a22' : '#27080f', boxShadow: '0 0 0 3px #b89347, 0 10px 26px rgb(40 20 4 / .45)' }}>{loss ? loss.art : <GateSigilSvg status="warded" size={146} />}</span>
          <div className="min-w-0 flex-1">
            <h2 className="font-display text-[35px] font-bold leading-[1.12] phone:text-[25px]" style={{ color: won ? '#12513f' : '#7a1c2c', textWrap: 'balance' }}>{loss ? loss.title : 'The Four Thresholds Hold'}</h2>
            <p className="mt-2 text-pretty text-[18px] leading-[24px] phone:text-[16px] phone:leading-[20px]">{loss ? loss.text : 'The last Clue went into the wax and the coast let out its breath. Four Gates are shut from Casco Bay to Passamaquoddy, and the fog this morning is only fog.'}</p>
            <div className="mt-3.5 flex gap-6 phone:mt-2.5 phone:flex-wrap phone:justify-center phone:gap-x-4 phone:gap-y-1">{TOWN_IDS.map((town) => <div key={town} className="flex items-center gap-1.5"><GateSigilSvg status={gates[town].warded ? 'warded' : gates[town].sealed ? 'sealed' : 'open'} size={30} /><span className="whitespace-nowrap text-[14.5px] font-semibold">{TOWNS[town].name}</span></div>)}</div>
          </div>
        </div>
        <dl className="mt-6 grid grid-cols-4 border-y-2 border-[#241b13]/45 py-3 text-center short:mt-5 phone:mt-3 phone:grid-cols-2 phone:gap-y-2 phone:py-2 lying:grid-cols-4">{stats.map((s, i) => <div key={s.label} className={`flex flex-col-reverse ${i ? 'border-l border-[#241b13]/25' : ''}`}><dt className="text-[15px] italic">{s.label}</dt><dd className="num text-[27px] font-semibold leading-[32px]">{s.value}</dd></div>)}</dl>
        <p className="mt-2 text-center text-[15px] italic text-[#55432f]">{plural(tally.cultists, 'Cultist')} and {plural(tally.shoggoths, 'Shoggoth')} defeated, {plural(tally.relics, 'Relic')} played.</p>
        <section className="mt-4 rounded-[3px] bg-white/25 px-4 pb-3.5 pt-2.5 short:mt-3" style={{ boxShadow: 'inset 0 0 0 1.5px #a37e38' }} aria-label="Expedition record">
          <div className="flex min-h-[26px] items-center justify-center text-center text-[14.5px] leading-[18px]" role="status" data-upload={feedback?.kind ?? 'idle'}>{feedback ? <SubmitNote feedback={feedback} /> : filed ? 'This run is filed in your Study Archive on this browser.' : 'This run is not in your Study Archive.'}</div>
          <div className="mt-2 flex justify-center gap-2.5 phone:flex-col phone:gap-2 phone:[&>button]:justify-center">
            {feedback?.kind !== 'logged' && !watching && <button type="button" disabled={feedback?.kind === 'busy'} onClick={() => void github.submit(record)} className="gilt-btn flex h-10 items-center gap-2 whitespace-nowrap px-5 text-[15px] font-semibold"><Github size={16} />Log Game to GitHub DB</button>}
            <button type="button" className={tool} onClick={saveReplay}><Download size={16} />Download Replay JSON</button>
            <button type="button" className={tool} onClick={onOpenArchive}><LibraryBig size={16} />Open Study Archive</button>
          </div>
        </section>
        <div className="mt-5 flex justify-center gap-3 text-[16px] font-semibold short:mt-4 phone:mt-3 phone:flex-col phone:gap-2 lying:flex-row">{onPlayAgain && <button type="button" className="gilt-btn h-12 px-8 font-display font-bold" onClick={onPlayAgain}>Play Again</button>}<button type="button" data-replay-cinema className="brass-btn flex h-12 items-center justify-center gap-2 whitespace-nowrap px-5 lying:px-3" onClick={onReplayCinema}><Clapperboard size={18} className="flex-none text-[#ffe08a]" />Replay Finale</button><button type="button" className="brass-btn h-12 px-5 lying:px-3" onClick={onReviewChronicle}>Review the Chronicle</button><button type="button" className="brass-btn h-12 px-5" onClick={onReturnToLobby}>Return to Lobby</button></div>
      </div>
    </div>
  );
}
