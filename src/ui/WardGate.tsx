import { Eye, EyeOff } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import type { WardUnlockResult } from '../auth/wardGate';
import { ParlorCrest } from '../hub/ArcadeHub';
import { useKeyboardInset } from './mobileViewport';

export interface WardGateProps {
  readonly onSubmit: (passphrase: string, remember: boolean) => Promise<WardUnlockResult>;
  /** Room from a `?room=` invite, joined as soon as the ward opens. */
  readonly inviteRoomCode?: string | null;
  /** The invite came from a watch link, so its bearer joins without a seat. */
  readonly inviteAsSpectator?: boolean;
}

const REFUSAL: Readonly<Record<NonNullable<WardUnlockResult['reason']>, string>> = {
  empty_passphrase: 'The door waits in silence. Speak the passphrase first.',
  incorrect_passphrase: 'The iron stays cold. That is not the ward. Check the wording and speak it again.',
};

const GLYPHS = ['M-5-8V8M-5-2L5-8M-5 4L5-1', 'M0-8V8M-6-3L0-8 6-3', 'M-5 8V-8L5 0-5 3', 'M-5-8L5 8M5-8L-5 8', 'M-5-8V8M5-8V8M-5-5L5 3', 'M0 8V-8M0-5L6 0 0 5', 'M-6 8L0-8 6 8M-3 2H3'];

/** Light caught by turned metal: narrow sectors laid over one another, brightest down the middle of each fan. */
const GLINTS = [-56, 124].flatMap((bearing) => [34, 25, 17, 10, 5].map((half) => {
  const edge = (deg: number) => { const a = ((bearing + deg) * Math.PI) / 180; return `${(392 * Math.cos(a)).toFixed(1)} ${(392 * Math.sin(a)).toFixed(1)}`; };
  return `M0 0L${edge(-half)}A392 392 0 0 1 ${edge(half)}Z`;
}));

function VaultDoor() {
  return (
    <svg viewBox="-500 -500 1000 1000" className="absolute left-1/2 top-1/2 h-[min(1060px,132vmin)] w-[min(1060px,132vmin)] max-w-none -translate-x-1/2 -translate-y-1/2 phone:h-[min(1060px,172vmin)] phone:w-[min(1060px,172vmin)]" aria-hidden>
      <defs>
        <radialGradient id="wg-door" cx=".42" cy=".34" r=".75"><stop offset="0" stopColor="#4d5557" /><stop offset=".5" stopColor="#262c2f" /><stop offset="1" stopColor="#0c1013" /></radialGradient>
        <radialGradient id="wg-sheen" cx=".36" cy=".26" r=".62"><stop offset="0" stopColor="#f0e2bb" stopOpacity=".34" /><stop offset=".45" stopColor="#d9c9a0" stopOpacity=".1" /><stop offset="1" stopColor="#d9c9a0" stopOpacity="0" /></radialGradient>
        <radialGradient id="wg-dish" cx=".5" cy=".5" r=".5"><stop offset=".72" stopColor="#05080a" stopOpacity="0" /><stop offset=".93" stopColor="#05080a" stopOpacity=".5" /><stop offset="1" stopColor="#e7d6a6" stopOpacity=".2" /></radialGradient>
      </defs>
      <circle r="432" fill="#050607" /><circle r="424" fill="url(#es-brass)" /><circle r="398" fill="#17120a" /><circle r="392" fill="url(#wg-door)" />
      {/* Iron turned on a lathe: fine rings, each cut dark with a bright lip, and two fans of light across them. */}
      <g fill="#e9dcb4" fillOpacity=".04">{GLINTS.map((d) => <path key={d} d={d} />)}</g>
      <g fill="none">{Array.from({ length: 21 }, (_, i) => <g key={i} opacity={i % 4 ? 0.55 : 1}><circle r={48 + i * 16.5} stroke="#020405" strokeWidth={i % 4 ? 1.200 : 2.200} opacity=".42" /><circle r={49.800 + i * 16.5} stroke="#efe2bb" strokeWidth=".9" opacity=".13" /></g>)}</g>
      <circle r="392" fill="url(#wg-sheen)" /><circle r="392" fill="url(#wg-dish)" />
      {Array.from({ length: 24 }, (_, i) => <g key={i} transform={`rotate(${i * 15}) translate(0 -411)`}><circle r="8" fill="#3a2b10" cy="1.500" /><circle r="7" fill="url(#es-brass)" stroke="#2b1d08" /></g>)}
      <g className="a-spin-vault">
        <circle r="368" fill="none" stroke="url(#es-brass)" strokeWidth="5" /><circle r="308" fill="none" stroke="url(#es-brass)" strokeWidth="5" />
        {Array.from({ length: 28 }, (_, i) => <path key={i} d={GLYPHS[i % 7]} fill="none" stroke="#e2c176" strokeWidth="2.600" strokeLinecap="round" transform={`rotate(${(i * 360) / 28}) translate(0 -338) scale(1.700)`} />)}
      </g>
      <g>
        <circle r="296" fill="none" stroke="#54c8a0" strokeWidth="1.500" strokeDasharray="22 9" opacity=".75" />
        {[0, 1, 2, 3, 4].map((i) => { const a = (k: number) => ((k * 144 - 90) * Math.PI) / 180; return <path key={i} d={`M${296 * Math.cos(a(i))} ${296 * Math.sin(a(i))}L${296 * Math.cos(a(i + 1))} ${296 * Math.sin(a(i + 1))}`} stroke="#54c8a0" strokeWidth="2.200" opacity=".5" />; })}
      </g>
      {[45, 135, 225, 315].map((a) => <g key={a} transform={`rotate(${a})`}><path d="M-15-396H15L10-300H-10Z" fill="url(#es-brass)" stroke="#1b1206" strokeWidth="2" /><circle cy="-316" r="12" fill="url(#es-iron)" stroke="#1b1206" /></g>)}
    </svg>
  );
}

function Headland() {
  return (
    <svg viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" className="absolute inset-0 h-full w-full" aria-hidden>
      <defs>
        <linearGradient id="wg-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#0a1620" /><stop offset=".55" stopColor="#1c3b46" /><stop offset=".72" stopColor="#39585a" /><stop offset="1" stopColor="#0b1a22" /></linearGradient>
        <linearGradient id="wg-beam" x1="0" x2="1"><stop offset="0" stopColor="#ffe9ad" stopOpacity=".85" /><stop offset="1" stopColor="#ffe9ad" stopOpacity="0" /></linearGradient>
        <radialGradient id="wg-fog"><stop offset="0" stopColor="#cfe0df" stopOpacity=".5" /><stop offset="1" stopColor="#cfe0df" stopOpacity="0" /></radialGradient>
      </defs>
      <rect width="1440" height="900" fill="url(#wg-sky)" />
      <g transform="translate(148 400) rotate(3)"><path d="M0 0L1300-150V130Z" fill="url(#wg-beam)" opacity=".5" /></g>
      <path d="M0 640Q90 610 150 622T300 700 420 770Q540 838 660 900H0ZM1440 600Q1360 590 1310 640T1200 720 1090 790Q960 846 820 900H1440Z" fill="#071016" />
      <path d="M126 625L134 430H164L172 625Z" fill="#101d23" stroke="#d9b563" strokeWidth="1.500" strokeOpacity=".5" /><path d="M130 540H168L170 580H128ZM133 455H165L166 492H131Z" fill="#5c1b24" /><path d="M128 430H170V424H128ZM136 424V388H162V424ZM132 388L149 368 166 388Z" fill="#0d171c" stroke="#d9b563" strokeWidth="1.500" strokeOpacity=".6" /><circle cx="149" cy="406" r="26" fill="url(#es-ember)" />
      {[1240, 1275, 1306, 1345, 1378, 1410].map((x, i) => <path key={x} d="M0-74L16-44H8L24-16H12L30 16H-30L-12-16H-24L-8-44H-16ZM-3 16H3V40H-3Z" fill="#050c10" transform={`translate(${x} ${655 - (i % 3) * 14}) scale(${1.1 + (i % 2) * 0.4})`} />)}
      <g stroke="#7ea5a8" strokeWidth="1.200" fill="none" opacity=".3">{Array.from({ length: 11 }, (_, i) => <path key={i} d={`M0 ${742 + i * 15}Q60 ${734 + i * 15} 120 ${742 + i * 15}T240 ${742 + i * 15} 360 ${742 + i * 15} 480 ${742 + i * 15} 600 ${742 + i * 15} 720 ${742 + i * 15} 840 ${742 + i * 15} 960 ${742 + i * 15} 1080 ${742 + i * 15} 1200 ${742 + i * 15} 1320 ${742 + i * 15} 1440 ${742 + i * 15}`} />)}</g>
    </svg>
  );
}

export function WardGate({ onSubmit, inviteRoomCode = null, inviteAsSpectator = false }: WardGateProps) {
  const [phrase, setPhrase] = useState('');
  const [visible, setVisible] = useState(false);
  const [remember, setRemember] = useState(true);
  const [failed, setFailed] = useState<WardUnlockResult['reason']>();
  const [busy, setBusy] = useState(false);
  const keyboard = useKeyboardInset();

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setFailed(undefined);
    const result = await onSubmit(phrase, remember);
    setBusy(false);
    if (!result.ok) setFailed(result.reason ?? 'incorrect_passphrase');
  }

  return (
    <main className="app-shell relative w-full overflow-hidden">
      <Headland />
      <VaultDoor />
      <svg style={{ overflow: 'visible' }} className="pointer-events-none absolute inset-x-[-10%] bottom-0 h-[420px] w-[120%]" viewBox="0 0 1700 420" preserveAspectRatio="none" aria-hidden>
        {([[200, 330, 430, 100], [760, 380, 520, 90], [1380, 310, 460, 120], [1000, 220, 340, 60]] as const).map(([x, y, rx, ry]) => <ellipse key={x} cx={x} cy={y} rx={rx} ry={ry} fill="url(#wg-fog)" />)}
      </svg>
      {/* A keyboard takes its height from this layer alone, so the card centres in what is left and can still be scrolled. */}
      <div className="absolute inset-x-0 top-0 z-10 overflow-y-auto overflow-x-hidden overscroll-none" style={{ bottom: keyboard }}>
      {/* The crest stands 46px proud of the card, past its 3px border, and the margin answers for it, so the two together centre on the door. */}
      <div className="flex min-h-full items-center justify-center px-[14px] py-5">
        <form onSubmit={submit} className={`parchment relative mt-[46px] w-[min(416px,calc(100vw-28px))] rounded-[4px] px-9 pb-7 pt-14 phone:px-6 phone:pb-5 phone:pt-12 ${failed ? 'a-shudder' : ''}`} style={{ border: '3px solid #8d6d30', boxShadow: '0 0 0 1px #1b1206, 0 24px 60px rgb(0 0 0 / .75), inset 0 0 30px rgb(110 72 28 / .4)' }}>
          <div className="absolute left-1/2 top-[-49px] -translate-x-1/2"><ParlorCrest size={92} /></div>
          <h1 className="whitespace-nowrap text-center font-display text-[26px] font-bold leading-none phone:text-[clamp(17px,5.8vw,24px)]">Maine Maritime Parlor</h1>
          <p className="mt-1.5 text-center text-[17px] italic text-[#7a2c24]">Elder Seals · Isles of Casco</p>
          <div className="rule-ink my-4 phone:my-3" />
          {inviteRoomCode && <p role="status" data-invite={inviteAsSpectator ? 'watch' : 'play'} className="-mt-1 mb-3.5 rounded-[3px] px-3 py-2 text-center text-[15px] font-semibold leading-[19px] text-[#4a3208]" style={{ background: 'linear-gradient(180deg, rgb(246 224 160 / .85), rgb(208 168 80 / .55))', boxShadow: 'inset 0 0 0 1px #a37e38' }}>{inviteAsSpectator && <Eye size={17} className="-mt-0.5 mr-1.5 inline" aria-hidden />}{inviteAsSpectator ? 'Invited to watch Room' : 'Invited to Room'} <span className="num whitespace-nowrap">{inviteRoomCode}</span> — Speak the Ward to {inviteAsSpectator ? 'spectate' : 'join'}</p>}
          <label htmlFor="ward" className="font-display text-[15px] font-bold">Speak the Ward</label>
          <div className="relative mt-1.5">
            <input id="ward" className="field h-[44px] pr-11 phone:!pr-12 text-[18px]" type={visible ? 'text' : 'password'} value={phrase} onChange={(e) => { setPhrase(e.target.value); setFailed(undefined); }} placeholder="Passphrase" autoComplete="current-password" aria-invalid={failed !== undefined} aria-describedby={failed ? 'ward-error' : undefined} style={failed ? { boxShadow: '0 0 0 2px #a12b3d' } : undefined} />
            <button type="button" onClick={() => setVisible((v) => !v)} aria-label={visible ? 'Hide passphrase' : 'Show passphrase'} className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-1.5 hover:bg-black/10 phone:right-0 phone:flex phone:items-center phone:justify-center">{visible ? <EyeOff size={18} /> : <Eye size={18} />}</button>
          </div>
          <p id="ward-error" role="alert" className="mb-1.5 mt-1.5 min-h-[40px] text-[15px] font-medium leading-[19px] text-[#8d1f31]">{failed && REFUSAL[failed]}</p>
          <label className="flex cursor-pointer items-center gap-2 text-[15.500px] phone:min-h-[44px]"><input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} className="h-4 w-4 accent-[#2c8c6e]" />Remember on this browser</label>
          <button type="submit" disabled={busy} className="gilt-btn mt-4 phone:mt-2 h-[48px] w-full font-display text-[17px] font-bold">{busy ? 'Turning the lock' : 'Unseal the Threshold'}</button>
        </form>
      </div>
      </div>
    </main>
  );
}
