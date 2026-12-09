import { describe, expect, it } from 'vitest';
import { GOLDEN_ANCHORS } from '../anchors';
import { computeEvolutionDiff, computePerceptualAxes, hueWarmth } from '../diff';
import { cloneGenome } from '../genome';

describe('Cambium Perceptual Shift Diff', () => {
  it('scores amber/terracotta hues warmer than icy blue hues', () => {
    expect(hueWarmth(55)).toBeGreaterThan(0.95);
    expect(hueWarmth(235)).toBeLessThan(0.05);
    expect(hueWarmth(42)).toBeGreaterThan(hueWarmth(210));
  });

  it('produces 8 normalized perceptual axes for any genome', () => {
    for (const anchor of GOLDEN_ANCHORS) {
      const axes = computePerceptualAxes(anchor.genome);
      expect(axes.length).toBe(8);
      for (const a of axes) {
        expect(a.value).toBeGreaterThanOrEqual(0);
        expect(a.value).toBeLessThanOrEqual(1);
      }
    }
  });

  it('returns empty topShifts when comparing identical genomes', () => {
    const g = GOLDEN_ANCHORS[0].genome;
    const diff = computeEvolutionDiff(g, cloneGenome(g));
    expect(diff.topShifts.length).toBe(0);
  });

  it('surfaces clear human shifts between Cambium Botanical and Candlelit Library', () => {
    const botanical = GOLDEN_ANCHORS.find((a) => a.id === 'cambium-botanical')!.genome;
    const library = GOLDEN_ANCHORS.find((a) => a.id === 'candlelit-library')!.genome;
    const diff = computeEvolutionDiff(botanical, library);

    expect(diff.topShifts.length).toBeGreaterThanOrEqual(3);
    expect(diff.topShifts[0].id).toBe('polarity');
    expect(diff.topShifts[0].label).toBe('Dark ground');
    expect(diff.prevAxes[0].value).toBeGreaterThan(0.8);
    expect(diff.nextAxes[0].value).toBeLessThan(0.2);
  });
});
