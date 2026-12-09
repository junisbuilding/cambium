export interface CambiumGenome {
  // Surface & Color (11 dims)
  polarity: number;            // 0 = dark, 1 = light
  ground_depth: number;        // 0 = soft/muted, 1 = deep obsidian or gallery white
  bg_hue_cos: number;          // [-1, 1]
  bg_hue_sin: number;          // [-1, 1]
  bg_chroma: number;           // [0, 1]
  accent_hue_cos: number;      // [-1, 1]
  accent_hue_sin: number;      // [-1, 1]
  accent_chroma: number;       // [0, 1]
  accent_lightness: number;    // [0, 1]
  secondary_hue_shift: number; // [-1, 1] -> [-180deg, +180deg]
  surface_grain: number;       // [0, 1]

  // Variable Typography (6 dims)
  voice_serif: number;         // 0 = Recursive, 1 = Fraunces
  type_mono: number;           // [0, 1] Recursive MONO
  type_organic: number;        // [0, 1] Fraunces SOFT/WONK & Recursive CASL
  display_weight: number;      // [0, 1] 250 -> 880
  type_scale: number;          // [0, 1] 1.14 -> 1.42
  tracking_leading: number;    // [0, 1] tight -> airy

  // Geometry & Tactility (4 dims)
  radius: number;              // [0, 1] 0px -> 24px
  border_weight: number;       // [0, 1] 0px -> 2.5px
  elevation: number;           // [0, 1] flat -> pronounced
  ornament_rules: number;      // [0, 1] bare -> editorial ornaments

  // Layout & Rhythm (3 dims)
  density: number;             // [0, 1] compact -> gallery whitespace
  measure: number;             // [0, 1] 44ch -> 76ch
  alignment: number;           // [0, 1] 0=left, 0.5=offset, 1=centered

  // Motion Physics (2 dims)
  motion_tempo: number;        // [0, 1] slow meditative -> snappy
  motion_bounce: number;       // [0, 1] overdamped -> bouncy
}

export const GENOME_DIM = 26;

export const GENOME_KEYS: readonly (keyof CambiumGenome)[] = [
  'polarity',
  'ground_depth',
  'bg_hue_cos',
  'bg_hue_sin',
  'bg_chroma',
  'accent_hue_cos',
  'accent_hue_sin',
  'accent_chroma',
  'accent_lightness',
  'secondary_hue_shift',
  'surface_grain',
  'voice_serif',
  'type_mono',
  'type_organic',
  'display_weight',
  'type_scale',
  'tracking_leading',
  'radius',
  'border_weight',
  'elevation',
  'ornament_rules',
  'density',
  'measure',
  'alignment',
  'motion_tempo',
  'motion_bounce',
] as const;

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function degToRad(deg: number): number {
  return (deg * Math.PI) / 180;
}

export function radToDeg(rad: number): number {
  const d = (rad * 180) / Math.PI;
  return ((d % 360) + 360) % 360;
}

export function degToUnit(deg: number): [number, number] {
  const r = degToRad(deg);
  return [Math.cos(r), Math.sin(r)];
}

export function unitToDeg(cos: number, sin: number): number {
  if (Math.abs(cos) < 1e-6 && Math.abs(sin) < 1e-6) return 0;
  return radToDeg(Math.atan2(sin, cos));
}

export function shortestAngleDelta(fromDeg: number, toDeg: number): number {
  return ((((toDeg - fromDeg) % 360) + 540) % 360) - 180;
}

export function normalizeUnit(cos: number, sin: number): [number, number] {
  const len = Math.hypot(cos, sin);
  if (len < 1e-6) return [1, 0];
  return [cos / len, sin / len];
}

export function clampGenome(g: CambiumGenome): CambiumGenome {
  const [bgCos, bgSin] = normalizeUnit(g.bg_hue_cos, g.bg_hue_sin);
  const [acCos, acSin] = normalizeUnit(g.accent_hue_cos, g.accent_hue_sin);
  return {
    polarity: clamp(g.polarity, 0, 1),
    ground_depth: clamp(g.ground_depth, 0, 1),
    bg_hue_cos: bgCos,
    bg_hue_sin: bgSin,
    bg_chroma: clamp(g.bg_chroma, 0, 1),
    accent_hue_cos: acCos,
    accent_hue_sin: acSin,
    accent_chroma: clamp(g.accent_chroma, 0, 1),
    accent_lightness: clamp(g.accent_lightness, 0, 1),
    secondary_hue_shift: clamp(g.secondary_hue_shift, -1, 1),
    surface_grain: clamp(g.surface_grain, 0, 1),
    voice_serif: clamp(g.voice_serif, 0, 1),
    type_mono: clamp(g.type_mono, 0, 1),
    type_organic: clamp(g.type_organic, 0, 1),
    display_weight: clamp(g.display_weight, 0, 1),
    type_scale: clamp(g.type_scale, 0, 1),
    tracking_leading: clamp(g.tracking_leading, 0, 1),
    radius: clamp(g.radius, 0, 1),
    border_weight: clamp(g.border_weight, 0, 1),
    elevation: clamp(g.elevation, 0, 1),
    ornament_rules: clamp(g.ornament_rules, 0, 1),
    density: clamp(g.density, 0, 1),
    measure: clamp(g.measure, 0, 1),
    alignment: clamp(g.alignment, 0, 1),
    motion_tempo: clamp(g.motion_tempo, 0, 1),
    motion_bounce: clamp(g.motion_bounce, 0, 1),
  };
}

export function genomeToVector(g: CambiumGenome): Float32Array {
  const out = new Float32Array(GENOME_DIM);
  for (let i = 0; i < GENOME_DIM; i++) {
    out[i] = g[GENOME_KEYS[i]];
  }
  return out;
}

export function vectorToGenome(vec: ArrayLike<number>): CambiumGenome {
  const raw = {} as Record<keyof CambiumGenome, number>;
  for (let i = 0; i < GENOME_DIM; i++) {
    raw[GENOME_KEYS[i]] = Number.isFinite(vec[i]) ? vec[i] : 0;
  }
  return clampGenome(raw as CambiumGenome);
}

/** Convenience builder that accepts hue degrees instead of (cos, sin). */
export interface FriendlyGenomeInput
  extends Omit<
    CambiumGenome,
    'bg_hue_cos' | 'bg_hue_sin' | 'accent_hue_cos' | 'accent_hue_sin'
  > {
  bg_hue_deg: number;
  accent_hue_deg: number;
}

export function makeGenome(input: FriendlyGenomeInput): CambiumGenome {
  const [bg_hue_cos, bg_hue_sin] = degToUnit(input.bg_hue_deg);
  const [accent_hue_cos, accent_hue_sin] = degToUnit(input.accent_hue_deg);
  const { bg_hue_deg: _bh, accent_hue_deg: _ah, ...rest } = input;
  return clampGenome({
    ...rest,
    bg_hue_cos,
    bg_hue_sin,
    accent_hue_cos,
    accent_hue_sin,
  });
}

export function getBgHueDeg(g: CambiumGenome): number {
  return unitToDeg(g.bg_hue_cos, g.bg_hue_sin);
}

export function getAccentHueDeg(g: CambiumGenome): number {
  return unitToDeg(g.accent_hue_cos, g.accent_hue_sin);
}

export function cloneGenome(g: CambiumGenome): CambiumGenome {
  return { ...g };
}
