import { describe, expect, it } from 'vitest';
import genomeSchema from '../../../../schema/genome.json';
import { GOLDEN_ANCHORS } from '../anchors';
import {
  GENOME_DIM,
  GENOME_KEYS,
  cloneGenome,
  genomeToVector,
  shortestAngleDelta,
  vectorToGenome,
} from '../genome';
import { interpretPromptPreview } from '../heuristicNudger';
import { planEdits, constrainEdit } from '../editPlan';
import { resolveGenome } from '../resolver';

describe('Cambium Genome & Schema Parity', () => {
  it('matches schema/genome.json dimension names and order exactly', () => {
    expect(GENOME_DIM).toBe(genomeSchema.dimensions);
    expect(GENOME_KEYS.length).toBe(genomeSchema.fields.length);
    for (let i = 0; i < GENOME_DIM; i++) {
      expect(GENOME_KEYS[i]).toBe(genomeSchema.fields[i].name);
      expect(genomeSchema.fields[i].index).toBe(i);
    }
  });

  it('round-trips genomes through Float32Array vectors without drift', () => {
    for (const anchor of GOLDEN_ANCHORS) {
      const vec = genomeToVector(anchor.genome);
      expect(vec.length).toBe(GENOME_DIM);
      const back = vectorToGenome(vec);
      for (const key of GENOME_KEYS) {
        expect(back[key]).toBeCloseTo(anchor.genome[key], 5);
      }
    }
  });

  it('computes shortest angular hue deltas across 0/360 wrap', () => {
    expect(shortestAngleDelta(355, 5)).toBeCloseTo(10, 5);
    expect(shortestAngleDelta(5, 355)).toBeCloseTo(-10, 5);
    expect(shortestAngleDelta(20, 200)).toBeCloseTo(-180, 5);
  });
});

describe('Deterministic OKLCH Contrast Guardrails', () => {
  it('guarantees AAA-level body ink and AA muted/button contrast across all 12 Golden Anchors', () => {
    for (const anchor of GOLDEN_ANCHORS) {
      const res = resolveGenome(anchor.genome);
      expect(res.metrics.inkContrast, `${anchor.name} ink`).toBeGreaterThanOrEqual(7.0);
      expect(res.metrics.mutedContrast, `${anchor.name} muted`).toBeGreaterThanOrEqual(4.5);
      expect(res.metrics.accentContrast, `${anchor.name} accent`).toBeGreaterThanOrEqual(3.15);
      expect(res.metrics.accentInkContrast, `${anchor.name} accentInk`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('never drops below WCAG AA (4.5:1) even mid-morph across a full dark <-> light sweep', () => {
    const base = cloneGenome(GOLDEN_ANCHORS[2].genome); // Nocturnal Terminal
    for (let step = 0; step <= 50; step++) {
      const g = cloneGenome(base);
      g.polarity = step / 50;
      const res = resolveGenome(g);
      expect(res.metrics.inkContrast, `polarity=${g.polarity.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
      expect(res.metrics.accentInkContrast).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('holds contrast invariants across 300 arbitrary extreme/random genomes', () => {
    // Deterministic PRNG
    let seed = 1337;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let i = 0; i < 300; i++) {
      const vec = new Float32Array(GENOME_DIM);
      for (let d = 0; d < GENOME_DIM; d++) {
        const range = genomeSchema.fields[d].range;
        vec[d] = range[0] + rand() * (range[1] - range[0]);
      }
      const g = vectorToGenome(vec);
      const res = resolveGenome(g);
      expect(res.metrics.inkContrast).toBeGreaterThanOrEqual(4.45);
      expect(res.metrics.accentInkContrast).toBeGreaterThanOrEqual(4.45);
    }
  });

  it('unlocks airy light pastel fills and tinted grounds while preserving >= 4.5:1 button contrast', () => {
    const pastel = cloneGenome(GOLDEN_ANCHORS[0].genome);
    pastel.polarity = 0.96;
    pastel.ground_depth = 0.62;
    pastel.bg_chroma = 0.72;
    pastel.accent_chroma = 0.45;
    pastel.accent_lightness = 0.86;
    const res = resolveGenome(pastel);
    expect(res.isDark).toBe(false);
    expect(res.palette.bg.c).toBeGreaterThanOrEqual(0.035);
    expect(res.palette.accentFill.l).toBeGreaterThanOrEqual(0.76);
    expect(res.palette.accentFill.c).toBeLessThanOrEqual(0.15);
    expect(res.metrics.inkContrast).toBeGreaterThanOrEqual(7.0);
    expect(res.metrics.accentContrast).toBeGreaterThanOrEqual(3.15);
    expect(res.metrics.accentInkContrast).toBeGreaterThanOrEqual(4.6);
  });

  it('resolves all 7 new expressive axes cleanly without dead states', () => {
    const swiss = GOLDEN_ANCHORS.find((a) => a.id === 'swiss-railway')!.genome;
    const swissRes = resolveGenome(swiss);
    expect(swissRes.layoutMode).toBe('broadsheet');
    expect(swissRes.displayVoice).toBe('grotesque');
    expect(swissRes.cardMaterial).toBe('placard');
    expect(swissRes.cssVars['--display-transform']).toBe('uppercase');
    expect(swissRes.cssVars['--font-display']).toContain('Archivo');

    const haute = GOLDEN_ANCHORS.find((a) => a.id === 'haute-editorial')!.genome;
    const hauteRes = resolveGenome(haute);
    expect(hauteRes.layoutMode).toBe('single');
    expect(hauteRes.displayVoice).toBe('serif');
    expect(hauteRes.bodyVoice).toBe('grotesque'); // type_contrast pairing
    expect(hauteRes.cardMaterial).toBe('flush');
    expect(hauteRes.cssVars['--display-style']).toBe('italic');

    const blueprint = GOLDEN_ANCHORS.find((a) => a.id === 'midnight-blueprint')!.genome;
    const bpRes = resolveGenome(blueprint);
    expect(Number(bpRes.cssVars['--pattern-grid-opacity'])).toBeGreaterThan(0.7);
    expect(Number(bpRes.cssVars['--pattern-wash-opacity'])).toBe(0);

    // Extreme type_width engages Archivo even on serif themes so the slider is never dead
    const wideSerif = cloneGenome(haute);
    wideSerif.type_width = 0.95;
    const wideRes = resolveGenome(wideSerif);
    expect(wideRes.displayVoice).toBe('grotesque');
    expect(wideRes.cssVars['--display-stretch']).toBe('122%');
  });
});

describe('Stateful Nudge Preservation (Part-1 Preview)', () => {
  it('preserves explicit groups including hue pairs on reroll, even against conflicting edits', () => {
    const base = GOLDEN_ANCHORS.find(a => a.id === 'swiss-railway')!.genome;
    const result = interpretPromptPreview('darker, more spacious, keep the colors and type', base, 3);
    expect(result.genome.density).toBeGreaterThan(base.density);
    for (const field of genomeSchema.fields.filter(f => ['color', 'type'].includes(f.group))) {
      const key = GENOME_KEYS[field.index];
      expect(result.genome[key]).toBe(base[key]);
    }
    expect(interpretPromptPreview('preserve the typography.', base, 7).genome).toEqual(base);
  });

  it('keeps locks out of both the edit clauses and active gate', () => {
    const plan = planEdits('Leave my fonts alone but sharpen the borders and slow the transitions');
    expect(plan.clauses).toEqual(['sharpen the borders', 'slow the transitions']);
    const base = GOLDEN_ANCHORS[0].genome;
    const next = { ...base, display_weight: 0.327, radius: 0.182 };
    const gate = new Float32Array(GENOME_DIM).fill(1);
    constrainEdit(plan, base, next, gate);
    expect(next.display_weight).toBe(base.display_weight);
    expect(next.radius).toBe(0.182);
    expect(gate[GENOME_KEYS.indexOf('display_weight')]).toBe(0);
    expect(gate[GENOME_KEYS.indexOf('radius')]).toBe(1);
  });

  it('reflects only reversed explicit edits, with negation, conflicts and locks taking priority', () => {
    const base = { ...GOLDEN_ANCHORS[0].genome, radius: 0.5, motion_tempo: 0.5 };
    for (const [request, expected] of [
      ['keep colors, sharpen the corners', 0.25],
      ['keep colors, do not sharpen the corners', 0.75],
      ['keep colors, sharper corners and rounder corners', 0.75],
      ['keep geometry, sharper corners', 0.5],
      ['preserve the layout, make the shadows sharper', 0.75],
    ] as const) {
      const out = { ...base, radius: 0.75 };
      constrainEdit(planEdits(request), base, out);
      expect(out.radius).toEqual(expected);
    }
    const out = { ...base, motion_tempo: 0.9 };
    constrainEdit(planEdits('leave type alone, slow down the transitions'), base, out);
    expect(out.motion_tempo).toBeCloseTo(0.1);
  });

  it('does not split descriptions or interpret style qualifiers as immutable groups', () => {
    for (const prompt of ['black and white', 'keep colors vivid, make the headings big', 'do not keep the layout']) {
      expect(planEdits(prompt)).toEqual({ clauses: [prompt], protectedIndices: [] });
    }
    expect(planEdits('keep my layout, black and white').clauses).toEqual(['black and white']);
    expect(planEdits('preserve motion, add space, darken, use serif, remove shadows').clauses)
      .toEqual(['add space, darken, use serif, remove shadows']);
  });

  it('nudging "warmer" on Nocturnal Terminal preserves dark polarity and monospace voice', () => {
    const terminal = GOLDEN_ANCHORS.find((a) => a.id === 'nocturnal-terminal')!.genome;
    const res = interpretPromptPreview('warmer', terminal);
    expect(res.genome.polarity).toBeLessThan(0.2);
    expect(res.genome.type_mono).toBeGreaterThan(0.9);
    expect(res.genome.voice_serif).toBeLessThan(0.2);
  });

  it('nudging "more spacious" on Swiss Railway preserves light polarity and left alignment', () => {
    const swiss = GOLDEN_ANCHORS.find((a) => a.id === 'swiss-railway')!.genome;
    const res = interpretPromptPreview('more spacious', swiss);
    expect(res.genome.polarity).toBeGreaterThan(0.9);
    expect(res.genome.alignment).toBeLessThan(0.1);
    expect(res.genome.density).toBeGreaterThan(swiss.density + 0.15);
  });
});
