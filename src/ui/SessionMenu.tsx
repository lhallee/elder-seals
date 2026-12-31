import { Anchor, Check, Copy, Download, LibraryBig, LockKeyhole, LogOut, RefreshCw, TriangleAlert, X } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import type { RoomConnectionInfo } from '../net';
import type { GameControllerViewModel } from '../state/useGameController';
import { useEscape } from './RulesModal';
import { downloadText } from './telemetryUi';

export const CONNECTION: Readonly<Record<RoomConnectionInfo['status'], { label: string; ink: string }>> = {
  idle: { label: 'Not connected', ink: '#cdb98c' },
  connecting: { label: 'Connecting', ink: '#ffd98a' },
  connected: { label: 'Connected', ink: '#9fe0c2' },
  reconnecting: { label: 'Reconnecting', ink: '#ffb765' },
  offline: { label: 'Offline', ink: '#ff9ba3' },
  error: { label: 'Connection error', ink: '#ff9ba3' },
};

/** A guest whose host has gone quiet can carry the game on from the mirrored snapshot. */
export const hostIsLost = (c: Pick<GameControllerViewModel, 'mode' | 'roomStatus'>): boolean =>
  c.mode === 'online_guest' && (c.roomStatus.status === 'offline' || c.roomStatus.status === 'reconnecting' || c.roomStatus.status === 'error');

export function useCopied(): readonly [boolean, (text: string) => void] {
  const [copied, setCopied] = useState(false);
  return [copied, (text) => {
    void navigator.clipboard.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 2200); });
  }];
}

export function SessionMenu({ controller: c, onOpenArchive, onClose }: { controller: GameControllerViewModel; onOpenArchive: () => void; onClose: () => void }) {
  useEscape(onClose);
  const [copied, copy] = useCopied();
  const online = c.mode === 'online_host' || c.mode === 'online_guest';
  const status = CONNECTION[c.roomStatus.status];
  const item = (icon: ReactNode, label: string, note: string, onClick: () => void) => (
    <button key={label} type="button" onClick={onClick} className="brass-btn flex w-full items-center gap-2.5 px-3 py-1.5 text-left"><span className="flex-none text-[#f3dda0]">{icon}</span><span className="leading-tight"><span className="block text-[15px] font-semibold">{label}</span><span className="block text-[13px] opacity-80">{note}</span></span></button>
  );
  return (
    <>
      <div className="absolute inset-0 z-[55]" onClick={onClose} />
      <section role="dialog" aria-label="Session and recovery" className="iron a-rise absolute right-3 top-[86px] z-[56] w-[304px] rounded-[4px] p-3.5" style={{ boxShadow: 'inset 0 0 0 1.5px #b89347, 0 18px 44px rgb(0 0 0 / .8)' }}>
        <h2 className="font-display text-[15.5px] font-bold text-[#f3dda0]">Session and Recovery</h2>
        <div className="parchment my-2.5 rounded-[3px] px-3 py-2">
          <div className="num text-[18px] font-semibold">{c.roomStatus.roomCode ?? (c.mode === 'local' ? 'Pass-and-Play' : 'Solo')}</div>
          <div className="text-[14px]">{online ? status.label : 'Playing on this device'}{c.mode === 'online_guest' && c.roomStatus.status === 'connected' && c.roomStatus.latencyMs !== null && <span className="num ml-1.5 text-[13px]">{Math.round(c.roomStatus.latencyMs)} ms</span>}</div>
        </div>
        <div className="space-y-1.5">
          {online && c.roomStatus.inviteUrl && item(copied ? <Check size={17} /> : <Copy size={17} />, copied ? 'Copied' : 'Copy Invite Link', 'Send it to a teammate', () => copy(c.roomStatus.inviteUrl!))}
          {item(<Download size={17} />, 'Export JSON Save', 'Keep this turn as a file', () => { const json = c.exportSave(); if (json) downloadText(`elder-seals-turn-${c.liveState?.turnNumber ?? 0}.json`, json); })}
          {item(<LibraryBig size={17} />, 'Study Archive', `${c.telemetry.archive.length} recorded, ${c.telemetry.currentActionCount} actions logged this run`, onOpenArchive)}
          {c.mode === 'online_guest' && item(<RefreshCw size={17} />, 'Request Resync', 'Fetch the host’s latest board', c.requestResync)}
          {c.mode === 'online_guest' && item(<Anchor size={17} />, 'Claim Host & Resume', 'Carry the game on in a new room', () => { onClose(); void c.takeOverHost(); })}
          {item(<LogOut size={17} />, 'Return to Lobby', 'The last board stays saved here', c.leaveRoom)}
          {item(<LockKeyhole size={17} />, 'Lock Ward', 'Ask for the passphrase again', c.lockWard)}
        </div>
      </section>
    </>
  );
}

export function HostLostRibbon({ controller: c }: { controller: GameControllerViewModel }) {
  const status = CONNECTION[c.roomStatus.status];
  return (
    <div role="alert" className="relative z-30 flex h-[44px] flex-none items-center justify-center gap-4 px-6 text-[15.5px] font-medium text-[#2b1804]" style={{ background: 'linear-gradient(180deg,#ffcf78,#d9963a)', boxShadow: '0 4px 12px rgb(0 0 0 / .5)' }}>
      <TriangleAlert size={18} /><span>{status.label}. The host’s line has dropped, and this browser holds the latest board.</span>
      <button type="button" className="brass-btn h-8 px-3 text-[14.5px] font-semibold" onClick={() => void c.takeOverHost()}>Claim Host & Resume</button>
    </div>
  );
}

export function MovedRoomRibbon({ roomCode, onFollow }: { roomCode: string; onFollow: () => void }) {
  return (
    <div role="alert" className="relative z-30 flex h-[44px] flex-none items-center justify-center gap-4 px-6 text-[15.5px] font-medium text-[#062018]" style={{ background: 'linear-gradient(180deg,#a5f5d2,#54c8a0)' }}>
      <span>The expedition has moved to room <span className="num font-semibold">{roomCode}</span>.</span>
      <button type="button" className="brass-btn h-8 px-3 text-[14.5px] font-semibold" onClick={onFollow}>Follow to the New Room</button>
    </div>
  );
}

export function ErrorToast({ message, onDismiss, bottom }: { message: string; onDismiss: () => void; bottom: number }) {
  return (
    <div role="alert" className="a-rise absolute left-1/2 z-[95] flex max-w-[620px] -translate-x-1/2 items-center gap-3 rounded-[4px] py-2.5 pl-4 pr-2.5 text-[15.5px] text-[#ffe9d8]" style={{ bottom, background: 'linear-gradient(180deg,#4d1824,#260a11)', boxShadow: '0 0 0 1.5px #b89347, 0 14px 34px rgb(0 0 0 / .7)' }}>
      <TriangleAlert size={18} className="flex-none text-[#ffb765]" /><span>{message}</span>
      <button type="button" onClick={onDismiss} aria-label="Dismiss" className="flex-none rounded p-1 hover:bg-white/15"><X size={17} /></button>
    </div>
  );
}
