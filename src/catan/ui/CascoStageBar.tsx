/**
 * The one place the game speaks. The stage keeps a single height in every phase, and all it shows is laid over that
 * slot, so the board beneath it never moves. The phone has its own stage, built from the same words.
 */
import { Check, ChevronsRight, Pause, Play, Repeat2, ScrollText, Sparkles, Undo2, X } from 'lucide-react';
import type { ReactNode } from 'react';
import { BrigandPieceSvg, DevCardIconSvg, DieSvg, PlayerEmblemSvg, ResourceIconSvg, type CascoDevKind, type CascoPlayerColor } from '../assets/cascoArtwork';
import { hasResources } from '../engine/catalog';
import { RESOURCE_DISPLAY, RESOURCE_IDS } from '../engine/persistentIds';
import type { CatanAction, CatanEvent, CatanGameState, PlayerIndex, ResourceCounts, ResourceId } from '../engine/types';
import { useEscape } from '../../ui/useEscape';
import { CASCO_TONE_INK, describeCatanEvent, formatBundle, getOwnHand, seatColor, seatName, type CascoBuildMode, type CascoPlaybackSpeed, type CascoTone } from './cascoViewHelpers';

export interface CascoTheaterProgress {
  readonly beat: number;
  readonly total: number;
  readonly isPaused: boolean;
  readonly onSkip: () => void;
  readonly onTogglePause: () => void;
}

export interface CascoStageBarProps {
  readonly state: CatanGameState;
  /** Null for a watcher. */
  readonly viewerSeat: PlayerIndex | null;
  /** The viewer holds the move, and nothing is playing. */
  readonly canAct: boolean;
  readonly watching: boolean;
  readonly buildMode: CascoBuildMode;
  readonly onCancelBuildMode: () => void;
  readonly legalActions: readonly CatanAction[];
  readonly onAct: (action: CatanAction) => void;
  readonly onOpenCounterTrade: () => void;
  /** The event now playing. It outranks everything else on the stage. */
  readonly theaterEvent: CatanEvent | null;
  readonly theaterProgress?: CascoTheaterProgress | null;
  readonly canUndo: boolean;
  readonly undoBlockedReason?: string | null;
  readonly onUndo: () => void;
  readonly vfxOn: boolean;
  readonly onToggleVfx: () => void;
  readonly speed: CascoPlaybackSpeed;
  readonly onSpeedChange: (speed: CascoPlaybackSpeed) => void;
  readonly chronicleOpen: boolean;
  readonly onToggleChronicle: () => void;
  /** A lesson's own strip. It stands in for the turn guide, and gives way to everything else as the guide does. */
  readonly tutorialStrip?: ReactNode;
}

/* ------------------------------------ Small parts ------------------------------------ */

const SPEEDS: readonly { readonly id: CascoPlaybackSpeed; readonly label: string }[] = [{ id: 'slow', label: 'Slow' }, { id: 'normal', label: 'Normal' }, { id: 'fast', label: 'Fast' }];
const LOCKED = { background: 'linear-gradient(180deg,#26231d,#191713)', color: '#a99f88' } as const;
const nothing = () => undefined;

/** A player's emblem on a struck medal of their own colour. */
function SeatMedal({ color, size }: { color: CascoPlayerColor; size: number }) {
  return (
    <span className="flex flex-none items-center justify-center rounded-full" style={{ width: size, height: size, background: 'radial-gradient(circle at 36% 28%,#fbf0d0,#d9b563 58%,#8d6d30)', boxShadow: 'inset 0 0 0 2px #5d4216, inset 0 0 0 3.5px #ffe9ad, 0 2px 6px rgb(0 0 0 / .6)' }} aria-hidden>
      <PlayerEmblemSvg color={color} size={Math.round(size * 0.58)} />
    </span>
  );
}

function BrigandMedal({ size }: { size: number }) {
  return <svg viewBox="-26 -38 52 56" width={size} height={size} className="flex-none" aria-hidden><BrigandPieceSvg cx={0} cy={0} /></svg>;
}

/** A bundle as icons with their counts, so a trade can be read at a glance. */
function BundleChips({ bundle, label, phone }: { bundle: ResourceCounts; label: string; phone: boolean }) {
  return (
    <span className={`inline-flex items-center rounded-[4px] ${phone ? 'gap-1 px-1 py-px' : 'gap-1.5 px-2 py-[3px]'}`} style={{ background: 'rgb(12 9 5 / .55)', boxShadow: 'inset 0 0 0 1px rgb(217 181 99 / .5)' }} role="img" aria-label={`${label} ${formatBundle(bundle)}`}>
      <span className={`font-semibold text-[#dcc899] ${phone ? 'text-[12px]' : 'text-[13.5px]'}`}>{label}</span>
      {RESOURCE_IDS.filter((r) => bundle[r] > 0).map((r) => (
        <span key={r} className="inline-flex items-center gap-[2px]"><span className={`num font-bold text-[#fff3d6] ${phone ? 'text-[12.5px]' : 'text-[15px]'}`}>{bundle[r]}</span><ResourceIconSvg resource={r} size={phone ? 17 : 22} /></span>
      ))}
    </span>
  );
}

interface PickerProps {
  readonly name: string;
  readonly counts: ResourceCounts | null;
  readonly enabled: (resource: ResourceId) => boolean;
  readonly verb: string;
  readonly phone: boolean;
  readonly onPick: (resource: ResourceId) => void;
}

/** Five goods in a row, each taken with a single press. */
function ResourcePicker({ name, counts, enabled, verb, phone, onPick }: PickerProps) {
  return (
    <div className={`flex flex-none items-center ${phone ? 'gap-[3px]' : 'gap-2 narrow:gap-1.5'}`} role="group" aria-label={name} data-stage-picker>
      {RESOURCE_IDS.map((r) => {
        const open = enabled(r);
        const label = RESOURCE_DISPLAY[r].displayName;
        return (
          <button key={r} type="button" disabled={!open} data-pick-resource={r} onClick={() => onPick(r)} aria-label={`${verb} ${label}${counts ? `, ${counts[r]} there` : ''}`} title={`${verb} ${label}`}
            className={`brass-btn relative flex flex-none flex-col items-center justify-center disabled:opacity-40 ${phone ? 'h-[46px] w-[44px] !min-w-0' : 'h-[62px] w-[70px] gap-[2px] narrow:w-[64px] short:h-[58px]'}`} style={open ? undefined : LOCKED}>
            <ResourceIconSvg resource={r} size={phone ? 25 : 31} />
            <span className={`font-semibold leading-none ${phone ? 'text-[11px]' : 'text-[13px]'}`}>{label}</span>
            {counts && <span className={`num absolute -right-[4px] -top-[5px] flex items-center justify-center rounded-full bg-[#f6e0a0] px-1 font-bold leading-none text-[#221706] ${phone ? 'h-[16px] min-w-[16px] text-[11px]' : 'h-[20px] min-w-[20px] text-[13px]'}`} style={{ boxShadow: '0 0 0 1.5px #3d2c0c' }}>{counts[r]}</span>}
          </button>
        );
      })}
    </div>
  );
}

/* ------------------------------------ Tools ------------------------------------ */

const tool = 'brass-btn flex h-[34px] items-center gap-1.5 whitespace-nowrap px-2.5 text-[14px] font-semibold narrow:px-2 narrow:text-[13.5px]';

function DeskTools(p: CascoStageBarProps) {
  return (
    <div className="flex flex-none items-center gap-2 narrow:gap-1.5" role="group" aria-label="Table tools">
      {!p.watching && (
        <div className="has-pop relative">
          {/* aria-disabled, so the button can still be focused to say why it is locked. */}
          <button type="button" data-catan-undo aria-disabled={!p.canUndo} title={p.canUndo ? 'Take back the last action' : undefined} onClick={() => { if (p.canUndo) p.onUndo(); }} className={tool} style={p.canUndo ? undefined : { ...LOCKED, cursor: 'help' }}><Undo2 size={16} />Undo</button>
          {!p.canUndo && p.undoBlockedReason && <div role="tooltip" className="popover parchment left-1/2 top-[42px] w-max max-w-[250px] -translate-x-1/2 rounded-[3px] px-3 py-2 text-left text-[14.5px] font-semibold leading-[18px]" style={{ border: '2px solid #8d6d30', boxShadow: '0 10px 28px rgb(0 0 0 / .7)' }}>{p.undoBlockedReason}</div>}
        </div>
      )}
      <button type="button" data-catan-vfx aria-pressed={p.vfxOn} onClick={p.onToggleVfx} title={p.vfxOn ? 'Turn the board effects off' : 'Turn the board effects on'} className={`${tool} ${p.vfxOn ? 'is-on' : ''}`}><Sparkles size={15} />Effects</button>
      <div className="flex h-[34px] flex-none overflow-hidden rounded-[3px]" role="group" aria-label="Playback speed" style={{ boxShadow: '0 0 0 1px #45340f, inset 0 0 0 1px rgb(217 181 99 / .38)' }}>
        {SPEEDS.map(({ id, label }) => (
          <button key={id} type="button" aria-pressed={p.speed === id} onClick={() => p.onSpeedChange(id)} className={`px-2 text-[13px] font-semibold narrow:px-1.5 ${p.speed === id ? 'text-[#221706]' : 'text-[#dcc899] hover:text-[#fff3d6]'}`} style={{ background: p.speed === id ? 'linear-gradient(180deg,#f6e0a0,#d0a850 45%,#9a7430)' : 'linear-gradient(180deg,#3a3222,#241e13)' }}>{label}</button>
        ))}
      </div>
      <button type="button" data-catan-chronicle aria-pressed={p.chronicleOpen} onClick={p.onToggleChronicle} className={`${tool} ${p.chronicleOpen ? 'is-on' : ''}`}><ScrollText size={15} />Chronicle</button>
    </div>
  );
}

function PhoneTools(p: CascoStageBarProps) {
  const button = 'brass-btn flex h-11 w-11 flex-none items-center justify-center';
  return (
    <div className="flex flex-none gap-1" role="group" aria-label="Table tools">
      {!p.watching && <button type="button" data-catan-undo disabled={!p.canUndo} onClick={p.onUndo} aria-label="Undo" title={p.canUndo ? 'Undo' : p.undoBlockedReason ?? 'Nothing to undo'} className={button} style={p.canUndo ? undefined : LOCKED}><Undo2 size={19} /></button>}
      <button type="button" data-catan-vfx aria-pressed={p.vfxOn} onClick={p.onToggleVfx} aria-label={p.vfxOn ? 'Turn the board effects off' : 'Turn the board effects on'} className={`${button} ${p.vfxOn ? 'is-on' : ''}`}><Sparkles size={18} /></button>
    </div>
  );
}

/* ------------------------------------ Scenes ------------------------------------ */

interface Scene {
  readonly mode: string;
  readonly tone: CascoTone;
  readonly art: ReactNode;
  readonly title: string;
  readonly text: ReactNode;
  readonly controls?: ReactNode;
  /** The table tools stay in reach wherever a scene leaves room for them. */
  readonly tools?: boolean;
}

const DEV_EVENT_CARD = (event: CatanEvent): CascoDevKind | null => (event.type === 'dev_card_played' ? event.cardType : event.type === 'harbor_monopoly_resolved' ? 'harbor_monopoly' : event.type === 'year_of_plenty_taken' ? 'bountiful_catch' : null);

/** Whoever the event is about, for the medal at its left. */
function eventSeat(event: CatanEvent): PlayerIndex | null {
  switch (event.type) {
    case 'robber_stole': return event.thiefIndex;
    case 'trade_proposed':
    case 'trade_completed':
    case 'trade_cancelled': return event.proposerIndex;
    case 'trade_responded': return event.responderIndex;
    case 'longest_road_changed':
    case 'largest_army_changed': return event.newOwner;
    case 'turn_ended': return event.nextPlayerIndex;
    case 'victory': return event.winnerIndex;
    case 'game_started':
    case 'resources_produced': return null;
    default: return event.playerIndex;
  }
}

function theaterScene(p: CascoStageBarProps, event: CatanEvent, phone: boolean): Scene {
  const told = describeCatanEvent(event, p.state, p.viewerSeat);
  const size = phone ? 38 : 52;
  const card = DEV_EVENT_CARD(event);
  const seat = eventSeat(event);
  const progress = p.theaterProgress;
  const art = event.type === 'dice_rolled'
    ? <span key={event.seq} className="flex flex-none gap-1"><DieSvg value={event.die1} size={phone ? 34 : 54} rolling tone="ivory" /><DieSvg value={event.die2} size={phone ? 34 : 54} rolling tone="mahogany" /></span>
    : event.type === 'seven_rolled' || event.type === 'robber_moved' ? <BrigandMedal size={size + 6} />
      : card ? <DevCardIconSvg kind={card} size={size} />
        : seat !== null ? <SeatMedal color={seatColor(p.state, seat)} size={size} /> : <DieSvg value={p.state.lastRoll?.die1 ?? 6} size={size} />;
  return {
    mode: 'theater', tone: told.tone, art, title: told.title, text: told.detail,
    controls: progress && (
      <div className="flex flex-none items-center gap-2 phone:gap-1">
        <span className="num text-[14px] font-semibold text-[#dcc899] phone:text-[12px]" aria-label={`Event ${progress.beat} of ${progress.total}`}>{progress.beat}/{progress.total}</span>
        <button type="button" onClick={progress.onTogglePause} aria-label={progress.isPaused ? 'Play the events' : 'Pause the events'} className="brass-btn flex h-[40px] w-[40px] items-center justify-center phone:h-11 phone:w-11">{progress.isPaused ? <Play size={17} /> : <Pause size={17} />}</button>
        <button type="button" data-catan-skip onClick={progress.onSkip} className="gilt-btn flex h-[40px] items-center gap-1 px-3.5 font-display text-[14.5px] font-bold phone:h-11 phone:px-2 phone:text-[13px]">Skip<ChevronsRight size={17} /></button>
      </div>
    ),
  };
}

function promptScene(p: CascoStageBarProps, phone: boolean): Scene | null {
  const { state, viewerSeat, canAct, onAct } = p;
  const prompt = state.promptQueue[0];
  if (!prompt) return null;
  const mine = viewerSeat !== null && prompt.playerIndex === viewerSeat;
  const live = mine && canAct;
  const who = seatName(state, prompt.playerIndex);
  const own = getOwnHand(state, viewerSeat);
  const medal = <SeatMedal color={seatColor(state, prompt.playerIndex)} size={phone ? 38 : 52} />;
  const press = phone ? 'Tap' : 'Click';
  const waiting = (text: string, tone: CascoTone = 'sea', detail = 'The table waits on this choice.'): Scene => ({ mode: 'waiting', tone, art: medal, title: text, text: detail, tools: true });
  const place = (title: string, text: string, tone: CascoTone = 'gold', art: ReactNode = medal): Scene => ({ mode: 'instruction', tone, art, title, text, tools: true });
  const big = 'flex h-[46px] flex-none items-center justify-center gap-1.5 whitespace-nowrap px-4 text-[15px] font-semibold narrow:px-3 phone:h-[46px] phone:w-[52px] phone:flex-col phone:gap-0 phone:px-0 phone:text-[11.5px] phone:leading-[13px]';

  switch (prompt.kind) {
    case 'setup_outpost':
      return mine ? place('Found an Outpost', `${press} a glowing site on the archipelago. Rich numbers and mixed goods pay best.`) : waiting(`Waiting for ${who} to found an Outpost`, 'gold', 'Each captain places two before the first roll.');
    case 'setup_road':
      return mine ? place('Lay a Timber Road', `${press} a glowing site on the archipelago, beside the Outpost you just founded.`) : waiting(`Waiting for ${who} to lay a Timber Road`, 'gold', 'It must touch the new Outpost.');
    case 'move_robber':
      return mine ? place('Move the Brigand', `${press} a glowing hex on the archipelago. It stops producing, and you may steal there.`, 'crimson', <BrigandMedal size={phone ? 42 : 58} />) : waiting(`Waiting for ${who} to move the Brigand`, 'crimson', 'The hex he lands on stops producing.');
    case 'road_building':
      return mine ? place(`Road Works: ${prompt.roadsRemaining} free ${prompt.roadsRemaining === 1 ? 'road' : 'roads'} to lay`, `${press} a glowing site on the archipelago. These roads cost nothing.`) : waiting(`Waiting for ${who} to lay ${prompt.roadsRemaining} free ${prompt.roadsRemaining === 1 ? 'road' : 'roads'}`, 'gold');
    case 'discard_seven':
      if (!mine || !own) return waiting(`Waiting for ${who} to discard ${prompt.remaining} ${prompt.remaining === 1 ? 'card' : 'cards'}...`, 'crimson', 'Any hand over 7 cards gives up half.');
      return {
        mode: 'discard', tone: 'crimson', art: phone ? null : <BrigandMedal size={58} />, title: `Discard ${prompt.remaining} more`, text: phone ? `${prompt.requiredTotal - prompt.remaining} of ${prompt.requiredTotal} given` : `The Brigand takes half of a heavy hand: ${prompt.requiredTotal - prompt.remaining} of ${prompt.requiredTotal} given.`,
        controls: <ResourcePicker name="Discard a card" verb="Discard" counts={own.resources} enabled={(r) => live && own.resources[r] > 0} phone={phone} onPick={(resource) => onAct({ type: 'discard_resource', resource })} />,
      };
    case 'steal_resource':
      if (!mine) return waiting(`Waiting for ${who} to choose a victim...`, 'crimson', 'One card will change hands, unseen.');
      return {
        mode: 'steal', tone: 'crimson', art: phone ? null : <BrigandMedal size={58} />, title: 'Steal from whom?', text: phone ? '1 card, at random' : 'You take one card at random from the rival you choose.',
        controls: (
          <div className="thumb-row min-w-0 max-w-[66%] gap-2 px-1 py-1 phone:gap-1" role="group" aria-label="Choose a victim">
            {prompt.victims.map((v) => (
              <button key={v} type="button" data-steal-from={v} disabled={!live} onClick={() => onAct({ type: 'steal_resource', victimIndex: v })} className="brass-btn flex h-[50px] flex-none items-center gap-2 px-3 text-left disabled:opacity-45 phone:h-11 phone:gap-1.5 phone:px-2">
                <PlayerEmblemSvg color={seatColor(state, v)} size={phone ? 20 : 26} />
                <span className="leading-tight"><span className="block max-w-[130px] truncate text-[15px] font-bold text-[#fff3d6] phone:max-w-[78px] phone:text-[13px]">{seatName(state, v)}</span><span className="num block text-[12.5px] text-[#dcc899] phone:text-[11.5px]">{state.players[v]?.resourceCount ?? 0} cards</span></span>
              </button>
            ))}
          </div>
        ),
      };
    case 'year_of_plenty':
      if (!mine) return waiting(`Waiting for ${who} to pick ${prompt.picksRemaining} from the Bank`, 'emerald', 'Bountiful Catch takes any two cards.');
      return {
        mode: 'bounty', tone: 'emerald', art: phone ? null : <DevCardIconSvg kind="bountiful_catch" size={52} />, title: `Pick ${prompt.picksRemaining} from Bank`, text: phone ? 'Bountiful Catch' : 'Bountiful Catch takes any card the Bank still holds.',
        controls: <ResourcePicker name="Take from the Bank" verb="Take" counts={state.bank} enabled={(r) => live && state.bank[r] > 0} phone={phone} onPick={(resource) => onAct({ type: 'take_year_of_plenty_resource', resource })} />,
      };
    case 'trade_response': {
      const { offer } = prompt;
      const proposer = seatName(state, offer.proposerIndex);
      const affordable = own !== null && hasResources(own.resources, offer.want);
      return {
        mode: 'trade', tone: 'sea', art: phone && mine ? null : <SeatMedal color={seatColor(state, offer.proposerIndex)} size={phone ? 38 : 52} />,
        title: mine ? `${proposer} offers a trade` : `Waiting for ${who} to answer ${proposer}`,
        text: <span className="flex flex-wrap items-center gap-1.5 phone:gap-1"><BundleChips bundle={offer.give} label="Gives" phone={phone} /><Repeat2 size={phone ? 13 : 17} className="flex-none text-[#ffe08a]" aria-hidden /><BundleChips bundle={offer.want} label="Wants" phone={phone} /></span>,
        controls: mine && (
          <div className="flex flex-none gap-2 phone:gap-1">
            <button type="button" data-trade-accept disabled={!live || !affordable} title={affordable ? `You give ${formatBundle(offer.want)}` : `You do not hold ${formatBundle(offer.want)}`} onClick={() => onAct({ type: 'accept_trade' })} className={`gilt-btn ${big} disabled:opacity-60`}><Check size={18} />Accept</button>
            <button type="button" data-trade-counter disabled={!live} onClick={p.onOpenCounterTrade} className={`brass-btn ${big} disabled:opacity-45`}><Repeat2 size={17} />Counter</button>
            <button type="button" data-trade-decline disabled={!live} onClick={() => onAct({ type: 'decline_trade' })} className={`brass-btn ${big} disabled:opacity-45`}><X size={18} />Decline</button>
          </div>
        ),
        tools: !mine && !phone,
      };
    }
    case 'trade_confirm': {
      if (!mine || !own) return waiting(`Waiting for ${who} to choose a partner`, 'sea', 'At least one captain will deal.');
      const willing = prompt.offer.responses.filter((r) => r.status !== 'declined');
      return {
        mode: 'confirm', tone: 'emerald', art: phone ? null : medal, title: phone ? 'Close the deal' : 'Choose your trade partner', text: phone ? `${willing.length} willing` : `${willing.length} ${willing.length === 1 ? 'captain is' : 'captains are'} ready to deal.`,
        controls: (
          <div className="thumb-row min-w-0 max-w-[76%] items-center gap-2 px-1 py-1 phone:gap-1">
            {willing.map((r) => (
              <button key={r.playerIndex} type="button" data-trade-confirm={r.playerIndex} disabled={!live || !hasResources(own.resources, r.give)} title={`You give ${formatBundle(r.give)} and get ${formatBundle(r.want)}`} onClick={() => onAct({ type: 'confirm_trade', partnerIndex: r.playerIndex })} className="gilt-btn flex h-[54px] flex-none items-center gap-2 px-3 text-left phone:h-[46px] phone:gap-1.5 phone:px-2">
                <PlayerEmblemSvg color={seatColor(state, r.playerIndex)} size={phone ? 18 : 24} />
                <span className="leading-tight"><span className="block whitespace-nowrap text-[15px] font-bold phone:text-[13px]">Trade with {seatName(state, r.playerIndex)}</span><span className="block max-w-[230px] truncate text-[13px] font-semibold text-[#3b2c10] phone:max-w-[170px] phone:text-[11.5px]">{r.status === 'countered' ? 'Counter: ' : ''}{formatBundle(r.give)} for {formatBundle(r.want)}</span></span>
              </button>
            ))}
            <button type="button" data-trade-cancel disabled={!live} onClick={() => onAct({ type: 'cancel_trade' })} className="brass-btn h-[46px] flex-none whitespace-nowrap px-3 text-[14.5px] font-semibold disabled:opacity-45 phone:px-2 phone:text-[13px]">Cancel Offer</button>
          </div>
        ),
      };
    }
  }
}

const PLACEMENT = { road: ['Place a Timber Road', 'a glowing edge that joins your network'], outpost: ['Place an Outpost', 'a glowing corner, two edges clear of any other'], port_city: ['Raise a Port City', 'one of your Outposts to upgrade it'] } as const;

function buildScene(p: CascoStageBarProps, phone: boolean): Scene | null {
  const { buildMode, legalActions, canAct } = p;
  if (buildMode === null || p.viewerSeat === null) return null;
  const cancel = <button type="button" data-cancel-build onClick={p.onCancelBuildMode} className="brass-btn flex h-[44px] flex-none items-center justify-center gap-1 whitespace-nowrap px-3.5 text-[14.5px] font-semibold phone:px-2 phone:text-[13px]">{phone ? <X size={19} aria-label="Cancel" /> : 'Cancel (Esc)'}</button>;
  if (buildMode === 'monopoly') {
    return {
      mode: 'monopoly', tone: 'gold', art: phone ? null : <DevCardIconSvg kind="harbor_monopoly" size={52} />,
      title: phone ? 'Harbor Monopoly' : 'Harbor Monopoly — Choose 1 resource to claim from all rivals', text: phone ? 'Claim 1 from all' : 'Every rival hands over all they hold of it.',
      controls: (
        <div className="flex flex-none items-center gap-2 phone:gap-[3px]">
          <ResourcePicker name="Claim a resource" verb="Claim all" counts={null} phone={phone} enabled={(r) => canAct && legalActions.some((a) => a.type === 'play_harbor_monopoly' && a.resource === r)} onPick={(resource) => { p.onAct({ type: 'play_harbor_monopoly', resource }); p.onCancelBuildMode(); }} />
          {cancel}
        </div>
      ),
    };
  }
  const [title, where] = PLACEMENT[buildMode];
  return { mode: 'build', tone: 'gold', art: <SeatMedal color={seatColor(p.state, p.viewerSeat)} size={phone ? 38 : 52} />, title, text: `${phone ? 'Tap' : 'Click'} ${where}.`, controls: cancel };
}

function guideScene(p: CascoStageBarProps, phone: boolean): Scene {
  const { state, viewerSeat, legalActions } = p;
  const seat = state.outcome.status === 'won' ? state.outcome.winnerIndex : state.activePlayerIndex;
  const who = seatName(state, seat);
  const scene = (title: string, text: string): Scene => ({ mode: 'guide', tone: 'gold', art: <SeatMedal color={seatColor(state, seat)} size={phone ? 38 : 52} />, title, text, tools: true });
  if (state.outcome.status === 'won') return scene(seat === viewerSeat ? 'You rule the Isles of Casco' : `${who} rules the Isles of Casco`, 'The game is over. The board is yours to study.');
  if (seat !== viewerSeat) return scene(p.watching ? `${who} to ${state.phase === 'pre_roll' ? 'Roll' : 'Trade & Build'}` : `Waiting for ${who}`, state.phase === 'pre_roll' ? 'The dice come next, and every hand may gain.' : p.watching ? 'Trades and building, until the turn ends.' : 'You may be asked to trade before the turn ends.');
  if (state.phase === 'pre_roll') return scene('Your Turn — Roll the Dice', legalActions.some((a) => a.type === 'play_coast_guard') ? 'Roll for resources, or play Coast Guard first to shift the Brigand.' : 'Every hex that matches the total produces.');
  const canBuild = legalActions.some((a) => a.type === 'build_road' || a.type === 'build_outpost' || a.type === 'build_city' || a.type === 'buy_dev_card');
  return scene('Your Turn — Trade & Build', canBuild ? 'You can afford to build. Pick a piece below, trade, or end your turn.' : 'Trade with the Bank or a rival for what you lack, or end your turn.');
}

/** What the stage has to say now, in strict order of rank. Null leaves it to the lesson's strip. */
function sceneNow(p: CascoStageBarProps, phone: boolean): Scene | null {
  if (p.theaterEvent) return theaterScene(p, p.theaterEvent, phone);
  return promptScene(p, phone) ?? buildScene(p, phone) ?? (p.tutorialStrip ? null : guideScene(p, phone));
}

const beneath = (tone: CascoTone): string => `inset 0 1px 0 rgb(255 225 160 / .14), inset 0 -3px 0 ${CASCO_TONE_INK[tone].light}`;

/* ------------------------------------ The stages ------------------------------------ */

export function CascoStageBar(p: CascoStageBarProps) {
  useEscape(p.buildMode === null ? nothing : p.onCancelBuildMode);
  const scene = sceneNow(p, false);
  return (
    <div data-catan-stage={scene?.mode ?? 'tutorial'} className="iron relative z-20 h-[92px] w-full flex-none overflow-visible short:h-[84px]" style={{ boxShadow: '0 6px 16px rgb(0 0 0 / .45)' }}>
      {scene ? (
        <section key={scene.mode} className="a-stage absolute inset-0 flex items-center gap-4 px-5 narrow:gap-3 narrow:px-3" style={{ background: scene.mode === 'guide' ? undefined : CASCO_TONE_INK[scene.tone].ground, boxShadow: beneath(scene.tone) }} aria-label={scene.title}>
          {scene.art}
          <div className="min-w-0 flex-1" role="status">
            <h2 className="line-clamp-2 font-display text-[18.5px] font-bold leading-[22px] narrow:text-[16.5px] narrow:leading-[20px]" style={{ color: CASCO_TONE_INK[scene.tone].light }}>{scene.title}</h2>
            <div className="mt-0.5 line-clamp-2 text-[15.5px] leading-[19px] text-[#f1e6cc] narrow:text-[14.5px] narrow:leading-[18px]">{scene.text}</div>
          </div>
          {scene.controls}
          {scene.tools && <DeskTools {...p} />}
        </section>
      ) : (
        <section className="absolute inset-0 flex items-center gap-3 px-5 narrow:px-3" style={{ boxShadow: beneath('gold') }} aria-label="Lesson">
          <div className="relative flex h-full min-w-0 flex-1 items-center">{p.tutorialStrip}</div>
          <DeskTools {...p} />
        </section>
      )}
    </div>
  );
}

export function CascoMobileStageBar(p: CascoStageBarProps) {
  useEscape(p.buildMode === null ? nothing : p.onCancelBuildMode);
  const scene = sceneNow(p, true);
  return (
    <div data-catan-stage={scene?.mode ?? 'tutorial'} className="iron relative z-20 h-[68px] w-full flex-none lying:h-[52px]" style={{ boxShadow: '0 5px 14px rgb(0 0 0 / .45)' }}>
      {scene ? (
        <section key={scene.mode} className="a-stage absolute inset-0 flex items-center gap-2 overflow-hidden px-2" style={{ background: scene.mode === 'guide' ? undefined : CASCO_TONE_INK[scene.tone].ground, boxShadow: beneath(scene.tone) }} aria-label={scene.title}>
          {scene.art}
          <div className="min-w-0 flex-1" role="status">
            <h2 className="line-clamp-2 font-display text-[14px] font-bold leading-[16px] lying:line-clamp-1" style={{ color: CASCO_TONE_INK[scene.tone].light }}>{scene.title}</h2>
            <div className="mt-px line-clamp-2 text-[13px] leading-[15px] text-[#f1e6cc] lying:line-clamp-1">{scene.text}</div>
          </div>
          {scene.controls}
          {scene.tools && <PhoneTools {...p} />}
        </section>
      ) : (
        <section className="absolute inset-0 flex items-center px-2" style={{ boxShadow: beneath('gold') }} aria-label="Lesson">
          <div className="relative flex h-full min-w-0 flex-1 items-center">{p.tutorialStrip}</div>
        </section>
      )}
    </div>
  );
}
