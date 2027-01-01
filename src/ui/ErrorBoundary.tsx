import { Component, useEffect, useState, type ErrorInfo, type ReactNode } from 'react';
import { loadMirroredSnapshot, serializeSavedGameBundle } from '../net';
import { downloadText } from './telemetryUi';

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : typeof error === 'string' ? error : 'Something at the table gave way without a word.');

/** A page left open across a new release asks for files that are no longer there. */
const isStalePage = (error: unknown) => /dynamically imported module|module script failed|ChunkLoadError/i.test(messageOf(error));

/** What went wrong and on what screen. The address is given without its query, which can carry a room code. */
function reportOf(error: unknown, componentStack: string | null): string {
  const stack = error instanceof Error && error.stack ? error.stack.split('\n').slice(0, 9).join('\n') : messageOf(error);
  return [
    'Elder Seals error report', `When: ${new Date().toISOString()}`, `Path: ${window.location.pathname}`, `Viewport: ${window.innerWidth}x${window.innerHeight} @${window.devicePixelRatio}x`, `Browser: ${navigator.userAgent}`,
    '', stack, ...(componentStack ? ['', 'Within:', ...componentStack.trim().split('\n').slice(0, 7)] : []),
  ].join('\n');
}

function TornChart({ error, componentStack }: { error: unknown; componentStack: string | null }) {
  const [copied, setCopied] = useState<'yes' | 'no' | null>(null);
  const [saved, setSaved] = useState<'yes' | 'none' | null>(null);
  const stale = isStalePage(error);
  const copy = () => navigator.clipboard.writeText(reportOf(error, componentStack)).then(() => setCopied('yes'), () => setCopied('no'));
  const exportLast = () => {
    const bundle = loadMirroredSnapshot();
    if (bundle) downloadText(`elder-seals-last-saved-turn-${bundle.state.turnNumber}.json`, serializeSavedGameBundle(bundle));
    setSaved(bundle ? 'yes' : 'none');
  };
  const quiet = 'brass-btn h-11 px-4 text-[15px] font-semibold';
  return (
    <main className="oak app-shell flex items-center justify-center overflow-y-auto p-4" data-error-boundary>
      <section role="alertdialog" aria-labelledby="torn-title" aria-describedby="torn-text" className="parchment relative w-full max-w-[560px] rounded-[4px] px-8 py-7 text-center phone:px-4 phone:py-5" style={{ border: '3px solid #8d6d30', outline: '1.5px solid #b89347', outlineOffset: 4, boxShadow: '0 30px 80px #000' }}>
        {/* A chart torn across, drawn here so that it needs nothing from the table that failed. */}
        <svg viewBox="0 0 220 92" className="mx-auto block h-[92px] w-[220px]" aria-hidden>
          <path d="M14 10H104L96 26 110 40 98 56 108 72 100 84H14Z" fill="#e9dbb9" stroke="#241b13" strokeWidth="2" strokeLinejoin="round" />
          <path d="M122 6H206V80H118L126 68 116 52 128 36 114 22Z" fill="#dccaa0" stroke="#241b13" strokeWidth="2" strokeLinejoin="round" transform="rotate(4 160 44)" />
          <path d="M26 66Q40 44 58 52T92 34" fill="none" stroke="#7a2c24" strokeWidth="2.4" strokeDasharray="6 4" /><path d="M136 46Q152 32 168 44T198 30" fill="none" stroke="#7a2c24" strokeWidth="2.4" strokeDasharray="6 4" transform="rotate(4 160 44)" />
          <circle cx="26" cy="66" r="4.500" fill="#1f5a47" stroke="#241b13" /><path d="M192 24L204 36M204 24L192 36" stroke="#9c1530" strokeWidth="3.4" strokeLinecap="round" />
        </svg>
        <p className="mt-3 text-[14.5px] italic text-[#7a2c24]">{stale ? 'A newer edition is out' : 'Unexpected Table Error'}</p>
        <h1 id="torn-title" className="font-display text-[29px] font-bold leading-[34px] text-[#5e1a26] phone:text-[24px]">The Chart Has Torn</h1>
        <p id="torn-text" className="mx-auto mt-2 max-w-[430px] text-pretty text-[17px] leading-[22px]">{stale ? 'The game was updated while this page was open. Reload the table to carry on from the last saved board.' : 'The table stopped, but your last board is saved in this browser. Reload the table, then resume from the lobby.'}</p>
        <p className="num mx-auto mt-3 line-clamp-3 max-w-[460px] select-text break-words rounded-[3px] bg-[#241b13]/10 px-3 py-2 text-[12.5px] leading-[17px]" data-error-message>{messageOf(error)}</p>
        <button type="button" data-reload-table onClick={() => window.location.reload()} className="gilt-btn mt-4 h-12 w-full font-display text-[17px] font-bold">Reload Table</button>
        <div className="mt-2 grid grid-cols-2 gap-2 phone:grid-cols-1">
          <button type="button" data-export-last-save onClick={exportLast} className={quiet}>{saved === 'yes' ? 'Save Exported' : 'Export Last Saved JSON'}</button>
          <button type="button" data-copy-error onClick={() => void copy()} className={quiet}>{copied === 'yes' ? 'Copied' : 'Copy Error Report'}</button>
        </div>
        <p role="status" className="mt-2 min-h-[18px] text-[14px] italic leading-[18px] text-[#55432f]">{saved === 'none' ? 'No saved board was found in this browser.' : copied === 'no' ? 'The browser withheld the clipboard.' : ''}</p>
      </section>
    </main>
  );
}

const NOTE_MS = 9000;

/** Work that failed with no one waiting on it still says so, beside a table that carries on. */
function RejectionNotes() {
  const [note, setNote] = useState<{ readonly text: string } | null>(null);
  useEffect(() => {
    const onRejection = (event: PromiseRejectionEvent) => {
      // Closing a share sheet or leaving a request unfinished is a choice, not a fault.
      if (event.reason instanceof DOMException && event.reason.name === 'AbortError') return;
      setNote({ text: messageOf(event.reason) });
    };
    window.addEventListener('unhandledrejection', onRejection);
    return () => window.removeEventListener('unhandledrejection', onRejection);
  }, []);
  useEffect(() => {
    if (!note) return;
    const timer = setTimeout(() => setNote(null), NOTE_MS);
    return () => clearTimeout(timer);
  }, [note]);
  if (!note) return null;
  return (
    <div role="status" data-rejection-toast className="pointer-events-none fixed inset-x-0 bottom-[196px] z-[96] flex justify-center px-3 phone:bottom-[calc(134px+env(safe-area-inset-bottom,0px))] lying:bottom-3">
      <div className="a-rise pointer-events-auto flex max-w-[520px] items-center gap-3 rounded-[4px] py-1.5 pl-4 pr-1.5 text-[14.5px] leading-[18px] text-[#ffe9d8]" style={{ background: 'linear-gradient(180deg,#4d1824,#260a11)', boxShadow: '0 0 0 1.5px #b89347, 0 14px 34px rgb(0 0 0 / .7)' }}>
        <span className="min-w-0"><b className="text-[#ffcf78]">Something slipped in the background.</b> <span className="line-clamp-2 break-words">{note.text}</span></span>
        <button type="button" onClick={() => setNote(null)} className="brass-btn h-9 flex-none px-3 text-[14px] font-semibold">Dismiss</button>
      </div>
    </div>
  );
}

interface Props { readonly children: ReactNode }
interface State { readonly failed: boolean; readonly error: unknown; readonly componentStack: string | null }

/** The last thing standing when a screen fails to draw. */
export class ErrorBoundary extends Component<Props, State> {
  override state: State = { failed: false, error: null, componentStack: null };
  static getDerivedStateFromError(error: unknown): Partial<State> { return { failed: true, error }; }
  override componentDidCatch(_: unknown, info: ErrorInfo) { this.setState({ componentStack: info.componentStack ?? null }); }
  override render() {
    return <>{this.state.failed ? <TornChart error={this.state.error} componentStack={this.state.componentStack} /> : this.props.children}<RejectionNotes /></>;
  }
}
