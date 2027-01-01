/**
 * Multi-Game Arcade Hub Registry.
 *
 * Intentionally zero-dependency on either game's engine, net, or UI bundles so
 * the Hub shell stays tiny and enforces 0 KB cross-game bundle bleed when each
 * game is mounted via lazy route chunks.
 */

export type GameId = 'elder-seals' | 'catan';

export const GAME_IDS: readonly GameId[] = ['elder-seals', 'catan'] as const;

export interface GameMountProps {
  readonly initialRoomCode?: string | null;
  readonly initialAsSpectator?: boolean;
  readonly onReturnToHub: () => void;
}

export type GameModuleLoader<TComponent = unknown> = () => Promise<{
  readonly default: TComponent;
}>;

export interface GameRegistryEntry {
  readonly id: GameId;
  readonly title: string;
  readonly subtitle: string;
  readonly tagline: string;
  readonly modeBadge: string;
  readonly minPlayers: number;
  readonly maxPlayers: number;
  readonly cooperative: boolean;
  readonly hiddenInformation: boolean;
  readonly roomCodePrefix: string;
  readonly peerIdPrefix: string;
  readonly accentHex: string;
  readonly secondaryAccentHex: string;
  readonly features: readonly string[];
}

export const GAME_REGISTRY: Readonly<Record<GameId, GameRegistryEntry>> = Object.freeze({
  'elder-seals': Object.freeze({
    id: 'elder-seals',
    title: 'Elder Seals',
    subtitle: 'The Four Thresholds of Maine',
    tagline:
      'A 1926 coastal Maine cooperative investigation. Hold back cultists, seal four eldritch thresholds, and keep your wits before the Great Old Ones awaken.',
    modeBadge: '2-4P Co-op',
    minPlayers: 2,
    maxPlayers: 4,
    cooperative: true,
    hiddenInformation: false,
    roomCodePrefix: 'ES',
    peerIdPrefix: 'elder-seals-v1-',
    accentHex: '#d9b563',
    secondaryAccentHex: '#54c8a0',
    features: Object.freeze([
      '2-4P Co-op',
      'Live WebRTC Rooms',
      'AI Coach & Bots',
      'Event Theater',
    ]),
  }),
  catan: Object.freeze({
    id: 'catan',
    title: 'Isles of Casco',
    subtitle: 'Coastal Maine Trade & Settlement',
    tagline:
      'Chart timber roads, raise coastal outposts and granite port cities, bargain at Maine harbors, and claim 10 Victory Points across a living 19-hex archipelago.',
    modeBadge: '3-4P Competitive',
    minPlayers: 3,
    maxPlayers: 4,
    cooperative: false,
    hiddenInformation: true,
    roomCodePrefix: 'IC',
    peerIdPrefix: 'isles-of-casco-v1-',
    accentHex: '#e2a44c',
    secondaryAccentHex: '#3f9bb3',
    features: Object.freeze([
      '3-4P Strategy',
      'Hidden-Hand Rooms',
      'Domestic & Harbor Trade',
      'Bots & AI Coach',
    ]),
  }),
});

export const GAME_LIST: readonly GameRegistryEntry[] = Object.freeze(
  GAME_IDS.map((id) => GAME_REGISTRY[id]),
);

const GAME_ID_ALIASES: Readonly<Record<string, GameId>> = Object.freeze({
  'elder-seals': 'elder-seals',
  elder_seals: 'elder-seals',
  elderseals: 'elder-seals',
  es: 'elder-seals',
  catan: 'catan',
  'isles-of-casco': 'catan',
  isles_of_casco: 'catan',
  islesofcasco: 'catan',
  isles: 'catan',
  casco: 'catan',
  ic: 'catan',
});

export function isGameId(value: unknown): value is GameId {
  return value === 'elder-seals' || value === 'catan';
}

export function normalizeGameId(raw: string | null | undefined): GameId | null {
  if (typeof raw !== 'string') {
    return null;
  }
  const key = raw.trim().toLowerCase();
  if (!key) {
    return null;
  }
  return GAME_ID_ALIASES[key] ?? null;
}

export function getGameEntry(gameId: GameId): GameRegistryEntry {
  return GAME_REGISTRY[gameId];
}

/**
 * Registers lazy chunk loaders supplied by the top-level shell (`App.tsx`)
 * without creating static import edges inside `src/hub/`.
 */
export interface LazyGameLoaderMap<TComponent = unknown> {
  readonly 'elder-seals': GameModuleLoader<TComponent>;
  readonly catan: GameModuleLoader<TComponent>;
}

export function createLazyGameLoaderMap<TComponent>(
  loaders: LazyGameLoaderMap<TComponent>,
): Readonly<LazyGameLoaderMap<TComponent>> {
  return Object.freeze({
    'elder-seals': loaders['elder-seals'],
    catan: loaders.catan,
  });
}
