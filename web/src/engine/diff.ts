import {
  CambiumGenome,
  GENOME_DIM,
  clamp,
  degToRad,
  getAccentHueDeg,
  getBgHueDeg,
  lerp,
  shortestAngleDelta,
} from './genome';
import { resolveGenome } from './resolver';

export interface PerceptualAxisPoint {
  id: string;
  label: string;
  value: number; // [0, 1]
}

export interface ShiftItem {
  id: string;
  label: string;
  detail: string;
  magnitude: number; // normalized [0, 1] for ranking
  direction: 'up' | 'down' | 'shift';
  group: 'color' | 'type' | 'geometry' | 'layout' | 'motion';
  swatchFrom?: string;
  swatchTo?: string;
}

export interface EvolutionDiff {
  prevAxes: PerceptualAxisPoint[];
  nextAxes: PerceptualAxisPoint[];
  topShifts: ShiftItem[];
  prevBgHex: string;
  nextBgHex: string;
  prevAccentHex: string;
  nextAccentHex: string;
  movedCount: number;
  preservedCount: number;
}

/** Perceptual warmth score in [0, 1]: peaks near amber/terracotta (~55°), trough near glacial blue (~235°). */
export function hueWarmth(hueDeg: number): number {
  const rad = degToRad(hueDeg - 55);
  return clamp(0.5 + 0.5 * Math.cos(rad), 0, 1);
}

/**
 * Projects the 26-dim Cambium Genome onto 8 intuitive human perceptual axes
 * for the live concentric Shift Ring visualization.
 */
export function computePerceptualAxes(g: CambiumGenome): PerceptualAxisPoint[] {
  const bgHue = getBgHueDeg(g);
  const acHue = getAccentHueDeg(g);
  // Blend warmth weighted by actual chroma so achromatic neutral grey sits near 0.5
  const rawWarmth = 0.55 * hueWarmth(bgHue) + 0.45 * hueWarmth(acHue);
  const chromaWeight = clamp(Math.max(g.bg_chroma, g.accent_chroma) * 1.35, 0.15, 1);
  const warmth = lerp(0.5, rawWarmth, chromaWeight);

  return [
    { id: 'light', label: 'Light', value: clamp(g.polarity, 0, 1) },
    { id: 'warmth', label: 'Warmth', value: warmth },
    { id: 'chroma', label: 'Vivid', value: clamp(0.7 * g.accent_chroma + 0.3 * g.bg_chroma, 0, 1) },
    { id: 'serif', label: 'Serif', value: clamp(g.voice_serif * 0.8 + (1 - g.type_mono) * 0.2, 0, 1) },
    { id: 'bold', label: 'Weight', value: clamp(0.62 * g.display_weight + 0.38 * g.type_scale, 0, 1) },
    { id: 'soft', label: 'Soft', value: clamp(0.55 * g.radius + 0.45 * g.type_organic, 0, 1) },
    { id: 'space', label: 'Airy', value: clamp(0.65 * g.density + 0.35 * g.tracking_leading, 0, 1) },
    { id: 'energy', label: 'Tempo', value: clamp(0.65 * g.motion_tempo + 0.35 * g.motion_bounce, 0, 1) },
  ];
}

function fmtPctDelta(delta: number): string {
  const pct = Math.round(delta * 100);
  return pct >= 0 ? `+${pct}%` : `${pct}%`;
}

function describeVoice(g: CambiumGenome): string {
  if (g.voice_serif > 0.55) return 'Serif';
  if (g.type_mono > 0.55) return 'Mono';
  return 'Sans';
}

function describeAlign(val: number): string {
  if (val > 0.68) return 'Center';
  if (val > 0.28) return 'Offset';
  return 'Left';
}

/**
 * Computes human-readable top visual shifts between `prev` and `next` genomes,
 * sorted by perceptual salience.
 */
export function computeEvolutionDiff(
  prev: CambiumGenome,
  next: CambiumGenome,
  gate?: Float32Array | null
): EvolutionDiff {
  const prevRes = resolveGenome(prev);
  const nextRes = resolveGenome(next);
  const items: ShiftItem[] = [];

  // 1. Polarity / Ground
  const dPol = next.polarity - prev.polarity;
  if (Math.abs(dPol) > 0.14) {
    const flipped = prevRes.isDark !== nextRes.isDark;
    items.push({
      id: 'polarity',
      label: flipped ? (nextRes.isDark ? 'Dark ground' : 'Light ground') : dPol > 0 ? 'Lighter' : 'Darker',
      detail: flipped
        ? `${prevRes.isDark ? 'Dark' : 'Light'} → ${nextRes.isDark ? 'Dark' : 'Light'}`
        : fmtPctDelta(dPol),
      magnitude: Math.min(1, Math.abs(dPol) * 1.15),
      direction: dPol > 0 ? 'up' : 'down',
      group: 'color',
      swatchFrom: prevRes.metrics.bgHex,
      swatchTo: nextRes.metrics.bgHex,
    });
  }

  // 2. Background hue / temperature
  const prevBgH = getBgHueDeg(prev);
  const nextBgH = getBgHueDeg(next);
  const dBgH = shortestAngleDelta(prevBgH, nextBgH);
  const maxBgC = Math.max(prev.bg_chroma, next.bg_chroma);
  if (Math.abs(dBgH) > 16 && maxBgC > 0.1) {
    const dWarm = hueWarmth(nextBgH) - hueWarmth(prevBgH);
    const label =
      Math.abs(dWarm) > 0.16
        ? dWarm > 0
          ? 'Warmer ground'
          : 'Cooler ground'
        : 'Surface hue';
    items.push({
      id: 'bg_hue',
      label,
      detail: `${Math.round(prevBgH)}° → ${Math.round(nextBgH)}°`,
      magnitude: Math.min(1, (Math.abs(dBgH) / 180) * (0.45 + 0.55 * maxBgC)),
      direction: 'shift',
      group: 'color',
      swatchFrom: prevRes.metrics.bgHex,
      swatchTo: nextRes.metrics.bgHex,
    });
  }

  // 3. Accent hue
  const prevAcH = getAccentHueDeg(prev);
  const nextAcH = getAccentHueDeg(next);
  const dAcH = shortestAngleDelta(prevAcH, nextAcH);
  const maxAcC = Math.max(prev.accent_chroma, next.accent_chroma);
  if (Math.abs(dAcH) > 16 && maxAcC > 0.14) {
    items.push({
      id: 'accent_hue',
      label: 'Accent hue',
      detail: `${Math.round(prevAcH)}° → ${Math.round(nextAcH)}°`,
      magnitude: Math.min(1, (Math.abs(dAcH) / 180) * (0.5 + 0.5 * maxAcC)),
      direction: 'shift',
      group: 'color',
      swatchFrom: prevRes.metrics.accentHex,
      swatchTo: nextRes.metrics.accentHex,
    });
  }

  // 4. Saturation / Chroma
  const dChroma = next.accent_chroma - prev.accent_chroma;
  if (Math.abs(dChroma) > 0.1) {
    items.push({
      id: 'accent_chroma',
      label: dChroma > 0 ? 'More vivid' : 'Quieter chroma',
      detail: fmtPctDelta(dChroma),
      magnitude: Math.abs(dChroma) * 0.9,
      direction: dChroma > 0 ? 'up' : 'down',
      group: 'color',
    });
  }

  // 5. Paper / Film Grain
  const dGrain = next.surface_grain - prev.surface_grain;
  if (Math.abs(dGrain) > 0.12) {
    items.push({
      id: 'grain',
      label: dGrain > 0 ? 'More grain' : 'Smoother surface',
      detail: fmtPctDelta(dGrain),
      magnitude: Math.abs(dGrain) * 0.72,
      direction: dGrain > 0 ? 'up' : 'down',
      group: 'color',
    });
  }

  // 6. Typography Voice (Serif / Sans / Mono)
  const prevVoice = describeVoice(prev);
  const nextVoice = describeVoice(next);
  const dSerif = next.voice_serif - prev.voice_serif;
  const dMono = next.type_mono - prev.type_mono;
  if (prevVoice !== nextVoice || Math.abs(dSerif) > 0.2 || Math.abs(dMono) > 0.2) {
    items.push({
      id: 'voice',
      label: prevVoice !== nextVoice ? `${prevVoice} → ${nextVoice}` : dMono > 0.2 ? 'More mono' : 'Type voice',
      detail: prevVoice !== nextVoice ? 'Font family' : fmtPctDelta(Math.abs(dMono) > Math.abs(dSerif) ? dMono : dSerif),
      magnitude: Math.min(1, Math.max(Math.abs(dSerif), Math.abs(dMono)) * 1.05),
      direction: 'shift',
      group: 'type',
    });
  }

  // 7. Organic / Playful type character
  const dOrg = next.type_organic - prev.type_organic;
  if (Math.abs(dOrg) > 0.12) {
    items.push({
      id: 'type_organic',
      label: dOrg > 0 ? 'Softer type' : 'Stricter type',
      detail: fmtPctDelta(dOrg),
      magnitude: Math.abs(dOrg) * 0.78,
      direction: dOrg > 0 ? 'up' : 'down',
      group: 'type',
    });
  }

  // 8. Display weight
  const dWeight = next.display_weight - prev.display_weight;
  if (Math.abs(dWeight) > 0.12) {
    const w0 = Math.round(lerp(260, 880, prev.display_weight));
    const w1 = Math.round(lerp(260, 880, next.display_weight));
    items.push({
      id: 'display_weight',
      label: dWeight > 0 ? 'Heavier titles' : 'Lighter titles',
      detail: `${w0} → ${w1}`,
      magnitude: Math.abs(dWeight) * 0.85,
      direction: dWeight > 0 ? 'up' : 'down',
      group: 'type',
    });
  }

  // 9. Type scale
  const dScale = next.type_scale - prev.type_scale;
  if (Math.abs(dScale) > 0.14) {
    items.push({
      id: 'type_scale',
      label: dScale > 0 ? 'Larger scale' : 'Tighter scale',
      detail: fmtPctDelta(dScale),
      magnitude: Math.abs(dScale) * 0.72,
      direction: dScale > 0 ? 'up' : 'down',
      group: 'type',
    });
  }

  // 10. Radius / Corner softness
  const dRad = next.radius - prev.radius;
  if (Math.abs(dRad) > 0.12) {
    const r0 = Math.round(lerp(0, 24, prev.radius));
    const r1 = Math.round(lerp(0, 24, next.radius));
    items.push({
      id: 'radius',
      label: dRad > 0 ? 'Rounder edges' : 'Sharper edges',
      detail: `${r0}px → ${r1}px`,
      magnitude: Math.abs(dRad) * 0.88,
      direction: dRad > 0 ? 'up' : 'down',
      group: 'geometry',
    });
  }

  // 11. Borders & Elevation
  const dBorder = next.border_weight - prev.border_weight;
  if (Math.abs(dBorder) > 0.14) {
    items.push({
      id: 'border',
      label: dBorder > 0 ? 'Bolder borders' : 'Lighter borders',
      detail: fmtPctDelta(dBorder),
      magnitude: Math.abs(dBorder) * 0.74,
      direction: dBorder > 0 ? 'up' : 'down',
      group: 'geometry',
    });
  }
  const dElev = next.elevation - prev.elevation;
  if (Math.abs(dElev) > 0.14) {
    items.push({
      id: 'elevation',
      label: dElev > 0 ? 'Deeper shadow' : 'Flatter print',
      detail: fmtPctDelta(dElev),
      magnitude: Math.abs(dElev) * 0.74,
      direction: dElev > 0 ? 'up' : 'down',
      group: 'geometry',
    });
  }

  // 12. Density / Spacing
  const dDens = next.density - prev.density;
  if (Math.abs(dDens) > 0.1) {
    items.push({
      id: 'density',
      label: dDens > 0 ? 'More spacious' : 'Tighter density',
      detail: fmtPctDelta(dDens),
      magnitude: Math.abs(dDens) * 0.92,
      direction: dDens > 0 ? 'up' : 'down',
      group: 'layout',
    });
  }

  // 13. Measure
  const dMeas = next.measure - prev.measure;
  if (Math.abs(dMeas) > 0.12) {
    const m0 = Math.round(lerp(44, 76, prev.measure));
    const m1 = Math.round(lerp(44, 76, next.measure));
    items.push({
      id: 'measure',
      label: dMeas > 0 ? 'Wider column' : 'Narrower column',
      detail: `${m0}ch → ${m1}ch`,
      magnitude: Math.abs(dMeas) * 0.8,
      direction: dMeas > 0 ? 'up' : 'down',
      group: 'layout',
    });
  }

  // 14. Alignment
  const prevAl = describeAlign(prev.alignment);
  const nextAl = describeAlign(next.alignment);
  if (prevAl !== nextAl) {
    items.push({
      id: 'alignment',
      label: `Align ${nextAl}`,
      detail: `${prevAl} → ${nextAl}`,
      magnitude: Math.abs(next.alignment - prev.alignment) * 0.9,
      direction: 'shift',
      group: 'layout',
    });
  }

  // 15. Motion Tempo / Bounce
  const dTempo = next.motion_tempo - prev.motion_tempo;
  const dBounce = next.motion_bounce - prev.motion_bounce;
  if (Math.abs(dTempo) > 0.16) {
    items.push({
      id: 'motion_tempo',
      label: dTempo > 0 ? 'Snappier motion' : 'Slower drift',
      detail: fmtPctDelta(dTempo),
      magnitude: Math.abs(dTempo) * 0.7,
      direction: dTempo > 0 ? 'up' : 'down',
      group: 'motion',
    });
  } else if (Math.abs(dBounce) > 0.18) {
    items.push({
      id: 'motion_bounce',
      label: dBounce > 0 ? 'Bouncier springs' : 'Calmer settle',
      detail: fmtPctDelta(dBounce),
      magnitude: Math.abs(dBounce) * 0.68,
      direction: dBounce > 0 ? 'up' : 'down',
      group: 'motion',
    });
  }

  // 16. New architecture, typography & material axes (indices 26..32)
  if (prevRes.layoutMode !== nextRes.layoutMode) {
    const labelMap = { single: 'Single col', split: '2-col spread', broadsheet: 'Swiss grid' } as const;
    items.push({
      id: 'layout_structure',
      label: `Layout: ${labelMap[nextRes.layoutMode]}`,
      detail: `${labelMap[prevRes.layoutMode]} → ${labelMap[nextRes.layoutMode]}`,
      magnitude: Math.min(1, 0.55 + Math.abs(next.layout_structure - prev.layout_structure) * 0.5),
      direction: 'shift',
      group: 'layout',
    });
  }

  const dWidth = next.type_width - prev.type_width;
  if (Math.abs(dWidth) > 0.16) {
    const w0 = Math.round(lerp(62, 125, prev.type_width));
    const w1 = Math.round(lerp(62, 125, next.type_width));
    items.push({
      id: 'type_width',
      label: dWidth > 0 ? 'Wider letterforms' : 'Condensed type',
      detail: `${w0}% → ${w1}%`,
      magnitude: Math.abs(dWidth) * 0.86,
      direction: dWidth > 0 ? 'up' : 'down',
      group: 'type',
    });
  }

  const prevPaired = prev.type_contrast >= 0.5;
  const nextPaired = next.type_contrast >= 0.5;
  if (prevPaired !== nextPaired) {
    items.push({
      id: 'type_contrast',
      label: nextPaired ? 'Paired font voices' : 'Unified font voice',
      detail: nextPaired ? `${nextRes.displayVoice} + ${nextRes.bodyVoice}` : nextRes.displayVoice,
      magnitude: 0.68,
      direction: 'shift',
      group: 'type',
    });
  }

  const styleLabel = (v: number) => (v <= -0.35 ? 'Uppercase' : v >= 0.35 ? 'Italic' : 'Normal');
  if (styleLabel(prev.display_style) !== styleLabel(next.display_style)) {
    items.push({
      id: 'display_style',
      label: `${styleLabel(next.display_style)} display`,
      detail: `${styleLabel(prev.display_style)} → ${styleLabel(next.display_style)}`,
      magnitude: Math.min(1, Math.abs(next.display_style - prev.display_style) * 0.55),
      direction: 'shift',
      group: 'type',
    });
  }

  const dPat = next.surface_pattern - prev.surface_pattern;
  if (Math.abs(dPat) > 0.25) {
    const patLabel = (v: number) => (v < -0.15 ? 'Drafting grid' : v > 0.15 ? 'Studio wash' : 'Flat ground');
    items.push({
      id: 'surface_pattern',
      label: patLabel(next.surface_pattern),
      detail: `${patLabel(prev.surface_pattern)} → ${patLabel(next.surface_pattern)}`,
      magnitude: Math.min(1, Math.abs(dPat) * 0.5),
      direction: 'shift',
      group: 'color',
    });
  }

  if (prevRes.cardMaterial !== nextRes.cardMaterial) {
    const matLabel = { flush: 'Flush editorial', tonal: 'Tonal sheet', placard: 'Framed placard' } as const;
    items.push({
      id: 'card_material',
      label: matLabel[nextRes.cardMaterial],
      detail: `${matLabel[prevRes.cardMaterial]} → ${matLabel[nextRes.cardMaterial]}`,
      magnitude: 0.78,
      direction: 'shift',
      group: 'geometry',
    });
  }

  const dDom = next.accent_dominance - prev.accent_dominance;
  if (Math.abs(dDom) > 0.18) {
    items.push({
      id: 'accent_dominance',
      label: dDom > 0 ? 'Bolder accent rules' : 'Quieter accent footprint',
      detail: fmtPctDelta(dDom),
      magnitude: Math.abs(dDom) * 0.82,
      direction: dDom > 0 ? 'up' : 'down',
      group: 'color',
    });
  }

  items.sort((a, b) => b.magnitude - a.magnitude);

  let movedCount = 0;
  let preservedCount = 0;
  if (gate) {
    for (let i = 0; i < gate.length; i++) {
      if (gate[i] > 0.35) movedCount++;
      else preservedCount++;
    }
  } else {
    movedCount = items.length;
    preservedCount = Math.max(0, GENOME_DIM - items.length);
  }

  return {
    prevAxes: computePerceptualAxes(prev),
    nextAxes: computePerceptualAxes(next),
    topShifts: items.slice(0, 5),
    prevBgHex: prevRes.metrics.bgHex,
    nextBgHex: nextRes.metrics.bgHex,
    prevAccentHex: prevRes.metrics.accentHex,
    nextAccentHex: nextRes.metrics.accentHex,
    movedCount,
    preservedCount,
  };
}
