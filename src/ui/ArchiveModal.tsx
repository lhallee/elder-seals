import { ChevronDown, Download, FileJson, Github, KeyRound, LibraryBig, ShieldCheck, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { InvestigatorPawnSvg } from '../assets/svgArtwork';
import { DIFFICULTIES, INVESTIGATORS } from '../engine/catalog';
import type { TelemetryViewModel } from '../state/useGameController';
import { TELEMETRY_GITHUB_REPO, type GameTelemetryRecord } from '../telemetry';
import { Dialog } from './Dialog';
import { downloadText, IssueLink, LOSS_LABEL, SubmitNote, type GithubSubmitter } from './telemetryUi';

const WHEN = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
/** "Harbor Detective" is told apart by its last word, which is all a row has room for. */
const shortRole = (name: string) => name.split(' ').at(-1);
const paperBtn = 'flex h-[30px] items-center justify-center gap-1.5 whitespace-nowrap rounded-[2px] border px-2 text-[13.5px] font-semibold';
const plainBtn = `${paperBtn} border-[#241b13]/55 bg-white/30 hover:bg-white/70`;

function Tally({ value, label, ink }: { value: number; label: string; ink?: string }) {
  return <div className="flex flex-col-reverse leading-none"><dt className="mt-1 text-[13.5px] italic">{label}</dt><dd className="num text-[22px] font-semibold" style={{ color: ink }}>{value}</dd></div>;
}

function RunRow({ record: r, telemetry: t, github }: { record: GameTelemetryRecord; telemetry: TelemetryViewModel; github: GithubSubmitter }) {
  const [confirming, setConfirming] = useState(false);
  const feedback = github.feedbackFor(r);
  const won = r.outcome === 'victory';
  const saveJson = () => { const json = t.exportCurrentJson(r); if (json) downloadText(`elder-seals-replay-${r.gameId}.json`, json); };
  const numbers = [['Turns', r.turnsPlayed], ['Actions', r.totalActions], ['Gates Sealed', r.gatesSealed], ['Old Ones Awake', r.oldOnesAwakened]] as const;
  return (
    <li className="rounded-[3px] border border-[#241b13]/30 bg-white/25 py-2 pl-3.5 pr-2.5" style={{ borderLeft: `5px solid ${won ? '#2c8c6e' : '#a12b3d'}` }} data-run={r.gameId}>
      <div className="flex items-center gap-4 phone:flex-col phone:items-stretch phone:gap-2.5">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 whitespace-nowrap text-[14px] phone:flex-wrap phone:gap-y-1">
            <span className="rounded-[2px] px-2 py-px font-display text-[13px] font-bold" style={won ? { background: '#1f5a47', color: '#dcffef' } : { background: '#7a1c2c', color: '#ffe3dc' }}>{won ? 'Victory' : 'Defeat'}</span>
            <span className="truncate text-[15.5px] font-semibold">{r.lossReason ? LOSS_LABEL[r.lossReason] : 'All four Gates sealed'}</span>
            <span className="rounded-[2px] border border-[#241b13]/45 px-1.5 text-[12.5px] font-semibold">{DIFFICULTIES[r.difficulty].label}</span>
            <time className="text-[13.5px] italic text-[#55432f]" dateTime={r.finishedAt ?? r.startedAt}>{WHEN.format(new Date(r.finishedAt ?? r.startedAt))}</time>
          </div>
          <div className="mt-1.5 flex items-center gap-2.5 text-[13.5px] phone:flex-wrap phone:gap-y-1">
            <span className="num rounded-[2px] bg-[#3b2412] px-1.5 text-[13px] font-semibold text-[#ffe08a]" title={`${r.playerCount} investigators`}>{r.playerCount}P</span>
            {r.investigators.map((id) => <span key={id} className="flex min-w-0 items-center gap-1" title={INVESTIGATORS[id].name}><InvestigatorPawnSvg id={id} size={25} className="flex-none" /><span className="truncate">{shortRole(INVESTIGATORS[id].name)}</span></span>)}
          </div>
        </div>
        <dl className="grid flex-none grid-cols-4 text-center">
          {numbers.map(([label, value]) => <div key={label} className="flex w-[60px] phone:w-auto flex-col-reverse justify-end border-l border-[#241b13]/25"><dt className="px-1 text-[12px] italic leading-[13px]">{label}</dt><dd className="num text-[18px] font-semibold leading-[22px]">{value}</dd></div>)}
        </dl>
        <div className="w-[176px] flex-none space-y-1 phone:w-full phone:space-y-1.5">
          {r.githubIssueUrl
            ? <IssueLink url={r.githubIssueUrl} label={r.githubIssueNumber ? `GitHub Issue #${r.githubIssueNumber}` : 'GitHub Issue'} className="h-[30px] w-full justify-center text-[13.5px]" />
            : <button type="button" disabled={feedback?.kind === 'busy'} onClick={() => void github.submit(r)} className="gilt-btn flex h-[30px] w-full items-center justify-center gap-1.5 whitespace-nowrap text-[13.5px] font-semibold"><Github size={14} />Submit to GitHub DB</button>}
          <div className="flex gap-1">
            {confirming ? (
              <>
                <button type="button" autoFocus onClick={() => t.deleteArchivedGame(r.gameId)} className={`${paperBtn} flex-1 border-[#4d0f1a] bg-[#7a1c2c] text-[#ffe3dc] hover:brightness-125`}>Delete run</button>
                <button type="button" onClick={() => setConfirming(false)} className={plainBtn}>Keep</button>
              </>
            ) : (
              <>
                <button type="button" onClick={saveJson} className={`${plainBtn} flex-1`}><Download size={14} />Download JSON</button>
                <button type="button" onClick={() => setConfirming(true)} aria-label="Delete" title="Delete this run" className={`${plainBtn} text-[#7a2c24]`}><Trash2 size={14} /></button>
              </>
            )}
          </div>
        </div>
      </div>
      {feedback && !(feedback.kind === 'logged' && r.githubIssueUrl) && <p role="status" className="mt-1.5 border-t border-[#241b13]/25 pt-1.5 text-[14px] leading-[18px]"><SubmitNote feedback={feedback} /></p>}
    </li>
  );
}

function TokenPanel({ telemetry: t }: { telemetry: TelemetryViewModel }) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState('');
  return (
    <section className="iron mt-3 flex-none rounded-[3px] px-4 text-[#eadfc8]" style={{ boxShadow: 'inset 0 0 0 1.5px #b89347' }} aria-label="Auto-Upload to GitHub">
      <button type="button" data-token-panel aria-expanded={open} onClick={() => setOpen((v) => !v)} className="flex h-[42px] w-full items-center gap-2.5 text-left">
        <KeyRound size={16} className="flex-none text-[#f3dda0]" /><span className="font-display text-[14.5px] font-bold text-[#f3dda0]">Auto-Upload to GitHub (Local Token)</span>
        <span className="ml-auto flex items-center gap-1.5 text-[13.5px]" style={{ color: t.hasAutoUploadToken ? '#9fe0c2' : '#cdb98c' }}>{t.hasAutoUploadToken ? <><ShieldCheck size={15} />Enabled</> : 'Off'}</span>
        <ChevronDown size={16} className={`flex-none transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="pb-3.5">
          <p className="max-w-[104ch] text-[14.5px] leading-[18px]">Optional: save a personal fine-grained GitHub token (<b>Issues: Write</b> on <b>{TELEMETRY_GITHUB_REPO}</b> only) to automatically upload completed expeditions to the GitHub database. Stored strictly in this browser’s <code className="num text-[13px]">localStorage</code> and never bundled or sent anywhere else.</p>
          {t.hasAutoUploadToken ? (
            <div className="mt-2.5 flex items-center gap-3 phone:flex-col phone:items-stretch">
              <span className="flex h-9 items-center gap-1.5 rounded-[2px] bg-[#1f5a47] px-3 text-[14px] font-semibold text-[#dcffef]" style={{ boxShadow: 'inset 0 0 0 1px #54c8a0' }}><ShieldCheck size={15} />Auto-Upload Enabled (Local Browser Token)</span>
              <button type="button" onClick={t.clearAutoUploadToken} className="brass-btn h-9 px-3.5 text-[14px] font-semibold">Remove Token</button>
            </div>
          ) : (
            <form className="mt-2.5 flex gap-2 phone:flex-col" onSubmit={(e) => { e.preventDefault(); t.setAutoUploadToken(draft); setDraft(''); }}>
              <div className="w-[420px] max-w-full"><input type="password" autoComplete="off" spellCheck={false} aria-label="GitHub token" placeholder="Paste a fine-grained token" value={draft} onChange={(e) => setDraft(e.target.value)} className="field h-9 text-[14.5px]" style={{ background: '#efe3c8' }} /></div>
              <button type="submit" disabled={!draft.trim()} className="gilt-btn h-9 px-4 text-[14px] font-semibold">Save Local Token</button>
            </form>
          )}
        </div>
      )}
    </section>
  );
}

export interface ArchiveModalProps {
  readonly telemetry: TelemetryViewModel;
  readonly github: GithubSubmitter;
  /** A run is on the table right now and still being recorded. */
  readonly inGame?: boolean;
  readonly onClose: () => void;
}

/** Every finished expedition this browser has kept, ready for study. */
export function ArchiveModal({ telemetry: t, github, inGame = false, onClose }: ArchiveModalProps) {
  const { archive } = t;
  const wins = archive.filter((r) => r.outcome === 'victory').length;
  return (
    <Dialog title="Expedition Study Archive" width={1000} height={740} note="Every finished expedition is kept in this browser with its seed and each action taken, so it can be replayed." onClose={onClose}>
      <div className="flex flex-none items-center gap-7 pb-3 phone:flex-col phone:items-stretch phone:gap-2.5">
        <dl className="flex gap-7 text-center phone:justify-around"><Tally value={archive.length} label="Expeditions" /><Tally value={wins} label="Victories" ink="#12513f" /><Tally value={archive.length - wins} label="Defeats" ink="#7a1c2c" /></dl>
        {inGame && <span className="rounded-[2px] bg-[#3b2412] px-2.5 py-1 text-[14px] font-semibold text-[#ffe08a]" data-live-count>Current game: <span className="num">{t.currentActionCount}</span> {t.currentActionCount === 1 ? 'action' : 'actions'} logged</span>}
        <div className="ml-auto flex items-center gap-3 phone:ml-0 phone:[&>button]:flex-1 phone:[&>button]:justify-center">
          <span className="text-right phone:text-left text-[13.5px] italic leading-[15px] text-[#55432f]">One run per line,<br />ready for pandas or DuckDB</span>
          <button type="button" disabled={archive.length === 0} onClick={() => downloadText('elder-seals-archive.jsonl', t.exportArchiveJsonl(), 'application/x-ndjson')} className="gilt-btn flex h-11 items-center gap-2 whitespace-nowrap px-4 text-[15px] font-semibold"><FileJson size={17} />Export All as JSONL</button>
        </div>
      </div>
      {archive.length > 0
        ? <ul className="scroll-brass -mr-1 min-h-0 flex-1 space-y-2 overflow-y-auto border-t border-[#241b13]/35 pr-1 pt-2.5" aria-label="Archived expeditions" tabIndex={0}>{archive.map((r) => <RunRow key={r.gameId} record={r} telemetry={t} github={github} />)}</ul>
        : <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 border-t border-[#241b13]/35 text-center"><LibraryBig size={46} strokeWidth={1.2} className="text-[#785c26]" /><p className="font-display text-[19px] font-bold">The shelves are empty</p><p className="max-w-[46ch] text-[16px] leading-[21px]">Finish an expedition, won or lost, and its full record will be filed here.</p></div>}
      <TokenPanel telemetry={t} />
    </Dialog>
  );
}
