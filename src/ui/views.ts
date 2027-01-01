/** Screens that `?view=` can open for inspection. */
export const VIEWS = ['ward', 'lobby', 'tabletop', 'theater', 'rules', 'victory', 'defeat'] as const;
export type View = (typeof VIEWS)[number];
