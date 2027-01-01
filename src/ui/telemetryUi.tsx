import { Check, ExternalLink, LoaderCircle, TriangleAlert } from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import type { LossReason } from '../engine/types';
import type { TelemetryViewModel } from '../state/useGameController';
import { buildGithubIssueSubmission, TELEMETRY_GITHUB_REPO, type GameTelemetryRecord } from '../telemetry';

export const LOSS_LABEL: Readonly<Record<LossReason, string>> = {
  cthulhu_awakened: 'Cthulhu awakened',
  no_cultists_in_supply: 'No Cultists left in supply',
  no_shoggoths_in_supply: 'No Shoggoths left in supply',
  player_deck_exhausted: 'The Player deck ran out',
  all_investigators_insane: 'Every investigator went Insane',
};

export function downloadText(name: string, text: string, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

/** Resolves false instead of throwing when the browser withholds the clipboard. */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export type SubmitFeedback =
  | { readonly kind: 'busy' }
  | { readonly kind: 'opened'; readonly issueUrl: string; readonly bodyText: string; readonly needsPaste: boolean; readonly copied: boolean }
  | { readonly kind: 'logged'; readonly issueUrl: string; readonly issueNumber: number; readonly already: boolean }
  | { readonly kind: 'error'; readonly message: string };

export interface GithubSubmitter {
  readonly feedbackFor: (record: GameTelemetryRecord | null) => SubmitFeedback | undefined;
  readonly submit: (record: GameTelemetryRecord | null) => Promise<void>;
  /** True while the controller's one shared upload status describes this run, not an older one sent from the archive. */
  readonly ownsSharedStatus: (record: GameTelemetryRecord | null) => boolean;
}

const keyOf = (record: GameTelemetryRecord | null) => record?.gameId ?? 'current';

/** Submits runs to the GitHub database and keeps the answer for each one. */
export function useGithubSubmit(telemetry: TelemetryViewModel): GithubSubmitter {
  const [feedback, setFeedback] = useState<Readonly<Record<string, SubmitFeedback>>>({});
  const [last, setLast] = useState<{ readonly sent: string; readonly during: string } | null>(null);

  const submit = useCallback(async (record: GameTelemetryRecord | null) => {
    const key = keyOf(record);
    const answer = (next: SubmitFeedback) => setFeedback((all) => ({ ...all, [key]: next }));
    answer({ kind: 'busy' });
    setLast({ sent: key, during: keyOf(telemetry.lastCompletedRecord) });
    // The controller opens the GitHub tab itself, and that tab takes the focus the clipboard needs, so copy first.
    const draft = record && !telemetry.hasAutoUploadToken ? buildGithubIssueSubmission(record) : null;
    const copying = draft?.needsClipboardCopy ? copyText(draft.bodyText) : null;
    const result = await telemetry.submitToGithub(record ?? undefined);
    if (!result.ok) {
      answer({ kind: 'error', message: result.error });
    } else if (result.mode === 'api') {
      answer({ kind: 'logged', issueUrl: result.issueUrl, issueNumber: result.issueNumber, already: result.alreadyUploaded });
    } else {
      const copied = result.needsClipboardCopy && (await (copying ?? copyText(result.bodyText)));
      answer({ kind: 'opened', issueUrl: result.issueUrl, bodyText: result.bodyText, needsPaste: result.needsClipboardCopy, copied });
    }
  }, [telemetry]);
  const feedbackFor = useCallback((record: GameTelemetryRecord | null) => feedback[keyOf(record)], [feedback]);
  const ownsSharedStatus = useCallback((record: GameTelemetryRecord | null) => last === null || last.sent === keyOf(record) || last.during !== keyOf(record), [last]);

  return useMemo(() => ({ feedbackFor, submit, ownsSharedStatus }), [feedbackFor, submit, ownsSharedStatus]);
}

export function IssueLink({ url, label = 'GitHub Issue', className = '' }: { url: string; label?: string; className?: string }) {
  return <a href={url} target="_blank" rel="noopener noreferrer" className={`inline-flex items-center gap-1 whitespace-nowrap rounded-[2px] bg-[#1f5a47] px-2 py-0.5 font-semibold text-[#dcffef] hover:brightness-125 ${className}`} style={{ boxShadow: 'inset 0 0 0 1px #54c8a0' }}><Check size={13} />{label}<ExternalLink size={12} /></a>;
}

/** What happened to a submission, in one line. */
export function SubmitNote({ feedback: f }: { feedback: SubmitFeedback }) {
  const [recopied, setRecopied] = useState<boolean | null>(null);
  const link = 'font-semibold underline underline-offset-2';
  if (f.kind === 'busy') return <span className="inline-flex items-center gap-1.5 font-semibold text-[#6b4a12]"><LoaderCircle size={15} className="animate-spin" />Logging expedition to GitHub DB...</span>;
  if (f.kind === 'error') return <span className="inline-flex items-center gap-1.5 font-semibold text-[#8d1f31]"><TriangleAlert size={15} className="flex-none" />{f.message}</span>;
  if (f.kind === 'logged') return <span className="inline-flex items-center gap-2"><span className="font-semibold text-[#12513f]">{f.already ? 'Already in the GitHub DB' : 'Logged to GitHub DB'}</span><IssueLink url={f.issueUrl} label={f.issueNumber > 0 ? `Issue #${f.issueNumber}` : 'GitHub Issue'} /></span>;
  const copied = recopied ?? f.copied;
  return (
    <span className="text-[#12513f]">
      <a href={f.issueUrl} target="_blank" rel="noopener noreferrer" className={link}>Opened GitHub Issue on {TELEMETRY_GITHUB_REPO}</a>
      {!f.needsPaste ? '. Press Create there to log the run.'
        : copied ? <>. <b>Full replay JSON copied to clipboard — paste into the issue body.</b></>
          : <span className="text-[#8d1f31]">. The clipboard was unavailable. <button type="button" className={link} onClick={() => void copyText(f.bodyText).then(setRecopied)}>Copy the replay JSON</button>, then paste it into the issue body.</span>}
    </span>
  );
}
