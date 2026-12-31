import { BookOpen, ChevronDown, ScrollText, Volume2, VolumeX, Wifi } from 'lucide-react';
import type { ReactNode } from 'react';
import { CultistTokenSvg, ElderCrestSvg, ShoggothTokenSvg } from '../assets/svgArtwork';
import { SUMMONING_RATE_TRACK, TOTAL_CULTIST_SUPPLY, TOTAL_SHOGGOTH_SUPPLY } from '../engine/catalog';
import type { OldOneTrackSlot, TurnPhase } from '../engine/types';
import { OldOneTileView } from './Cards';

export const PHASE_LABEL: Readonly<Record<TurnPhase, string>> = { actions: 'Actions', draw: 'Draw Cards', summon: 'Summoning', game_over: 'Game Over' };

export interface TopAltarBarProps {
  readonly turnNumber: number;
  readonly phase: TurnPhase;
  readonly sealedGates: number;
  readonly oldOneTrack: readonly OldOneTrackSlot[];
  readonly cultistSupply: number;
  readonly shoggothSupply: number;
  readonly cultistsOnBoard: number;
  readonly shoggothsOnBoard: number;
  readonly azathothRemoved: number;
  readonly playerDeckCount: number;
  readonly summoningDiscardCount: number;
  readonly roomLabel: string;
  readonly roomInk: string;
  readonly isSessionOpen: boolean;
  readonly onToggleSession: () => void;
  readonly isMuted: boolean;
  readonly isChronicleOpen: boolean;
  readonly onOpenSummoningDiscard: () => void;
  readonly onToggleMute: () => void;
  readonly onToggleChronicle: () => void;
  readonly onOpenRules: () => void;
}

function Gauge({ icon, value, max, label, low, heading, detail }: { icon: ReactNode; value: number; max?: number; label: ReactNode; low: boolean; heading: string; detail: readonly string[] }) {
  return (
    <div className="has-pop relative flex items-center gap-1.5 rounded-[3px] outline-offset-4" tabIndex={0} aria-label={`${heading}. ${detail.join(' ')}`}>
      {icon}
      <div className="leading-none">
        <div className="num whitespace-nowrap text-[15px] font-semibold" style={{ color: low ? '#ff8d92' : '#f3e6c6' }}>{value}{max && <span className="text-[11.5px] opacity-65">/{max}</span>}</div>
        <div className="mt-[3px] whitespace-nowrap text-[12px]" style={{ color: low ? '#ff9ba3' : '#cdb98c' }}>{label}</div>
      </div>
      <TipCard heading={heading} lines={detail} />
    </div>
  );
}

function TipCard({ heading, lines }: { heading: string; lines: readonly string[] }) {
  return (
    <div className="popover parchment left-1/2 top-[52px] w-[250px] -translate-x-1/2 rounded-[3px] p-3 text-left" style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .7)' }}>
      <div className="font-display text-[14.5px] font-bold leading-tight">{heading}</div><div className="rule-ink my-1.5" />
      {lines.map((l) => <div key={l} className="text-[14px] leading-[18px]">{l}</div>)}
    </div>
  );
}

const Divider = () => <span className="h-10 w-px flex-none bg-gradient-to-b from-transparent via-[#b89347] to-transparent" />;

export function TopAltarBar(p: TopAltarBarProps) {
  const revealed = p.oldOneTrack.filter((s) => s.revealed).length;
  const rate = SUMMONING_RATE_TRACK[Math.min(revealed, SUMMONING_RATE_TRACK.length - 1)]!;
  const icon = 'brass-btn flex h-8 w-9 items-center narrow:w-8 justify-center';
  return (
    <header className="iron relative z-40 flex h-[80px] w-full items-center justify-between gap-2 px-3 narrow:gap-1.5 narrow:px-2.5">
      <div className="flex flex-none items-center gap-2.5 narrow:gap-2">
        <ElderCrestSvg size={50} className="narrow:h-[42px] narrow:w-[42px]" />
        <div className="leading-none">
          <h1 className="brass-text whitespace-nowrap font-display text-[20px] font-bold tracking-[.03em]">Elder Seals</h1>
          <p className="mt-1 whitespace-nowrap text-[12.5px] italic text-[#cdb98c]">The Four Thresholds of Maine</p>
        </div>
        <Divider />
        <div className="leading-none">
          <div className="whitespace-nowrap text-[13px] text-[#cdb98c]">Turn <span className="num text-[14px] text-[#f3e6c6]">{p.turnNumber}</span></div>
          <div className="mt-1.5 whitespace-nowrap font-display text-[13.5px] font-semibold text-[#f3dda0]">{PHASE_LABEL[p.phase]}</div>
        </div>
      </div>

      <div className="flex items-center gap-3 narrow:gap-2">
        <div className="text-center leading-none" title="Gates sealed">
          <div className="flex gap-1">{Array.from({ length: 4 }, (_, i) => <span key={i} className="h-3.5 w-3.5 rounded-full" style={{ background: i < p.sealedGates ? 'radial-gradient(circle at 35% 30%,#a5f5d2,#2c8c6e 60%,#0c3a2e)' : 'radial-gradient(circle at 50% 50%,#d2527a,#4b2286 65%,#150a2b)', boxShadow: '0 0 0 1.5px #b89347' }} />)}</div>
          <div className="num mt-1.5 text-[13.5px] font-semibold">{p.sealedGates} / 4</div>
          <div className="mt-[3px] text-[12px] text-[#cdb98c]">Sealed</div>
        </div>
        <Divider />
        <div className="flex items-end gap-[5px] narrow:gap-[3px]" aria-label="Old Ones track">
          {p.oldOneTrack.map((slot, i) => <OldOneTileView key={slot.slotIndex} slot={slot} isNext={revealed > 0 && i === revealed - 1} />)}
        </div>
        <div className="has-pop relative rounded-[3px] text-center leading-none outline-offset-4" tabIndex={0} aria-label={`Summoning rate ${rate}`}>
          <div className="mx-auto flex h-[38px] w-[38px] items-center justify-center rounded-full font-mono text-[19px] font-semibold text-[#2b0a10]" style={{ background: 'radial-gradient(circle at 36% 28%,#fff0c0,#d9a94c 55%,#7a5320)', boxShadow: '0 0 0 2px #2b1d08, 0 0 0 3.5px #b89347, 0 0 14px rgb(255 160 60 / .5)' }}>{rate}</div>
          <div className="mt-[7px] whitespace-nowrap text-[12px] text-[#cdb98c]">Summon rate</div>
          <TipCard heading={`Reveal ${rate} Summoning cards each turn`} lines={['0–3 awake: 2 · 4–6 awake: 3 · 7th (Cthulhu): Defeat', `${revealed} of 7 awake now.`]} />
        </div>
      </div>

      <div className="flex flex-none items-center gap-2.5 narrow:gap-2">
        <Gauge icon={<CultistTokenSvg size={27} />} value={p.cultistSupply} max={TOTAL_CULTIST_SUPPLY} label={<>Cultists<span className="narrow:hidden"> left</span></>} low={p.cultistSupply <= 6} heading="Cultists in supply" detail={[`${p.cultistsOnBoard} on board · ${p.cultistSupply} left in supply`, ...(p.azathothRemoved > 0 ? [`${p.azathothRemoved} removed by Azathoth`] : []), 'If one must be placed and none remain, the expedition is lost.']} />
        <Gauge icon={<ShoggothTokenSvg size={29} />} value={p.shoggothSupply} max={TOTAL_SHOGGOTH_SUPPLY} label={<>Shoggoths<span className="narrow:hidden"> left</span></>} low={p.shoggothSupply <= 1} heading="Shoggoths in supply" detail={[`${p.shoggothsOnBoard} on board · ${p.shoggothSupply} left in supply`, 'If one must be placed and none remain, the expedition is lost.']} />
        <Gauge icon={<svg viewBox="0 0 22 28" width="21" height="27" aria-hidden><path d="M5 1H21V23H5z" fill="#785c26" stroke="#120c04" /><path d="M1 5H17V27H1z" fill="url(#es-parch)" stroke="#241b13" strokeWidth="1.300" /><path d="M9 10L13 16 9 22 5 16z" fill="none" stroke="#7a2c24" strokeWidth="1.500" /></svg>} value={p.playerDeckCount} label="Deck" low={p.playerDeckCount <= 8} heading="Player deck" detail={[`${p.playerDeckCount} cards left, ${Math.floor(p.playerDeckCount / 2)} full draws.`, 'If 2 cards cannot be drawn, the expedition is lost.']} />
        <button type="button" className="brass-btn h-9 flex-none whitespace-nowrap px-2 text-[13px]" onClick={p.onOpenSummoningDiscard} title="Inspect the Summoning discard pile">Discard <span className="num ml-0.5 text-[#ff9ba3]">{p.summoningDiscardCount}</span></button>
        <div>
        <div className="flex gap-1">
          <button type="button" className={icon} onClick={p.onToggleMute} aria-label={p.isMuted ? 'Unmute sound' : 'Mute sound'} title={p.isMuted ? 'Unmute' : 'Mute'}>{p.isMuted ? <VolumeX size={17} /> : <Volume2 size={17} />}</button>
          <button type="button" className={`${icon} ${p.isChronicleOpen ? 'is-on' : ''}`} onClick={p.onToggleChronicle} aria-label="Chronicle" title="Chronicle"><ScrollText size={17} /></button>
          <button type="button" className={icon} onClick={p.onOpenRules} aria-label="Rules manual" title="Rules manual"><BookOpen size={17} /></button>
        </div>
        <button type="button" data-session onClick={p.onToggleSession} aria-expanded={p.isSessionOpen} title="Session, saves, and recovery" className="num mt-1 flex h-[20px] w-full items-center justify-center gap-1 whitespace-nowrap rounded-[2px] px-1 text-[11.5px] leading-none hover:bg-white/10" style={{ color: p.roomInk, boxShadow: 'inset 0 0 0 1px rgb(184 147 71 / .55)' }}><Wifi size={12} />{p.roomLabel}<ChevronDown size={11} /></button>
        </div>
      </div>
    </header>
  );
}
