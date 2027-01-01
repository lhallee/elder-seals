/** A brass automaton's face, for every seat the machine plays. */
export function BotCrestSvg({ size = 20, className }: { size?: number; className?: string }) {
  return (
    <svg viewBox="-20 -21 40 40" width={size} height={size} className={className} aria-hidden>
      {/* Aerial and ear bolts. */}
      <path d="M-1.4-17H1.400V-11H-1.400Z" fill="#8d6d30" /><path d="M0-21L3.200-17.800 0-14.600-3.200-17.800Z" fill="#ffcf5e" stroke="#3d2c0c" strokeWidth=".8" />
      <path d="M-18-4L-13-6V5L-18 3Z" fill="#a37e38" stroke="#3d2c0c" strokeWidth=".9" /><path d="M18-4L13-6V5L18 3Z" fill="#6b5122" stroke="#3d2c0c" strokeWidth=".9" />
      {/* Plates, lit from the upper left. */}
      <path d="M-9-12H9L14-6V8L8 16H-8L-14 8V-6Z" fill="#b89347" stroke="#2b1f09" strokeWidth="1.600" strokeLinejoin="round" />
      <path d="M-9-12H0V-5L-14-6Z" fill="#fbe7b0" /><path d="M9-12H0V-5L14-6Z" fill="#dcb865" /><path d="M-14-6L0-5V4L-14 8Z" fill="#dfbd6c" /><path d="M14-6L0-5V4L14 8Z" fill="#a8833b" />
      <path d="M-14 8L0 4V16H-8Z" fill="#a37e38" /><path d="M14 8L0 4V16H8Z" fill="#765a26" />
      {/* Lamps for eyes, and a grille to speak through. */}
      <path d="M-10.500-3.500L-7-6 -2.500-4V1L-7 2.500-10.500 1Z" fill="#1c1206" /><path d="M10.500-3.500L7-6 2.500-4V1L7 2.500 10.500 1Z" fill="#1c1206" />
      <path d="M-6.600-4.400L-4-1.600-6.600 1.200-9.200-1.600Z" fill="#ffb02e" /><path d="M6.600-4.400L9.200-1.600 6.600 1.200 4-1.600Z" fill="#ffb02e" /><path d="M-6.600-4.400L-5.300-3-6.600-1.600-7.900-3Z" fill="#fff6d0" /><path d="M6.600-4.400L7.900-3 6.600-1.600 5.300-3Z" fill="#fff6d0" />
      <path d="M-6 6.500H6L4.800 12.500H-4.800Z" fill="#1c1206" /><path d="M-3.400 7.300V11.700M0 7.300V11.700M3.400 7.300V11.700" stroke="#e8c676" strokeWidth="1.300" />
    </svg>
  );
}

/** Marks a seat the AI plays. `compact` leaves out the word where the row has no room for it. */
export function BotBadge({ compact = false, className = '', ...data }: { compact?: boolean; className?: string } & Readonly<Record<`data-${string}`, string | boolean>>) {
  return (
    <span role="img" aria-label="Played by an AI Bot" title="Played by an AI Bot" {...data} className={`inline-flex flex-none items-center gap-1 rounded-full align-middle text-[12px] font-bold not-italic leading-none text-[#2a1d08] ${compact ? 'h-[17px] w-[17px] justify-center' : 'h-[18px] pl-[3px] pr-[7px]'} ${className}`} style={{ background: 'linear-gradient(180deg,#f6e0a0,#cfa650 55%,#9a7430)', boxShadow: 'inset 0 0 0 1px #4d3a18' }}>
      <BotCrestSvg size={compact ? 15 : 14} />{!compact && 'Bot'}
    </span>
  );
}
