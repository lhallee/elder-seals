import { useEffect } from 'react';

/** Escape closes whatever asked for it, for as long as that is open. */
export function useEscape(onClose: () => void) {
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => { if (ev.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
}
