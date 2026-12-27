import { describe, expect, it } from 'vitest';
import { getAccentHueDeg, getBgHueDeg, shortestAngleDelta } from '../genome';
import {
  SAMPLE_MOOD_PLATES,
  analyzeImageDataToGenome,
  senseSamplePlate,
} from '../imageMood';
import { gamutMapOklch, oklchToHex, oklchToSrgb, srgbToOklch } from '../oklch';
import { resolveGenome } from '../resolver';

function hexToRgbBytes(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

describe('srgbToOklch inverse conversion accuracy', () => {
  it('round-trips accurately against oklchToHex across warm, cool, neutral, pastel, and vivid colors', () => {
    const cases = [
      { name: 'warm vermilion', l: 0.56, c: 0.2, h: 28 },
      { name: 'cool prussian blue', l: 0.28, c: 0.075, h: 252 },
      { name: 'neutral paper', l: 0.94, c: 0.004, h: 80 },
      { name: 'neutral obsidian', l: 0.16, c: 0.006, h: 240 },
      { name: 'pastel matcha', l: 0.84, c: 0.075, h: 142 },
      { name: 'pastel peach', l: 0.86, c: 0.06, h: 48 },
      { name: 'vivid amber', l: 0.74, c: 0.16, h: 72 },
      { name: 'vivid violet', l: 0.48, c: 0.19, h: 302 },
    ];

    for (const tc of cases) {
      const hex = oklchToHex(tc);
      const [r, g, b] = hexToRgbBytes(hex);
      const back = srgbToOklch(r, g, b);

      // 8-bit quantization tolerance: ~0.01 on L/C, ~3 deg on H for chromatic colors
      expect(back.l, `${tc.name} L`).toBeCloseTo(tc.l, 1);
      expect(Math.abs(back.l - tc.l), `${tc.name} |dL|`).toBeLessThan(0.012);
      expect(Math.abs(back.c - tc.c), `${tc.name} |dC|`).toBeLessThan(0.012);
      if (tc.c > 0.02) {
        expect(
          Math.abs(shortestAngleDelta(tc.h, back.h)),
          `${tc.name} |dH|`
        ).toBeLessThan(3.5);
      }

      // Also verify exact float sRGB round-trip against gamut-mapped OKLCH
      const mapped = gamutMapOklch(tc);
      const srgb = oklchToSrgb(mapped);
      const exactBack = srgbToOklch(srgb.r * 255, srgb.g * 255, srgb.b * 255);
      expect(Math.abs(exactBack.l - mapped.l)).toBeLessThan(0.0005);
      expect(Math.abs(exactBack.c - mapped.c)).toBeLessThan(0.0005);
    }
  });
});

describe('Local Perceptual Image-to-33D-Genome Micro-Encoder', () => {
  it('senses every sample plate in under 25ms', () => {
    // Best of 5: a single wall-clock sample also measures JIT warm-up and whatever the
    // other test workers are doing to the CPU.
    for (const { id } of SAMPLE_MOOD_PLATES) {
      const best = Math.min(...Array.from({ length: 5 }, () => senseSamplePlate(id).latencyMs));
      expect(best, id).toBeLessThan(25);
    }
  });

  it('analyzes all 4 procedural sample plates into distinct, semantically faithful genomes', () => {
    const kyoto = senseSamplePlate('kyoto-jazz');
    const bauhaus = senseSamplePlate('bauhaus-vermilion');
    const matcha = senseSamplePlate('pastel-matcha');
    const blueprint = senseSamplePlate('prussian-blueprint');

    for (const res of [kyoto, bauhaus, matcha, blueprint]) {
      expect(res.paletteHex.bg).toMatch(/^#[0-9a-f]{6}$/i);
      expect(res.paletteHex.accent).toMatch(/^#[0-9a-f]{6}$/i);
      expect(res.paletteHex.secondary).toMatch(/^#[0-9a-f]{6}$/i);
      expect(res.summaryTags.length).toBeGreaterThanOrEqual(3);
    }

    // 1. Kyoto Jazz Nocturne -> dark + warm amber accent + serif + high grain + studio wash
    const kyotoRes = resolveGenome(kyoto.genome);
    expect(kyotoRes.isDark).toBe(true);
    expect(kyoto.genome.polarity).toBeLessThan(0.25);
    expect(Math.abs(shortestAngleDelta(getAccentHueDeg(kyoto.genome), 68))).toBeLessThan(38);
    expect(kyoto.genome.voice_serif).toBeGreaterThan(0.55);
    expect(kyoto.genome.surface_grain).toBeGreaterThan(0.35);
    expect(kyoto.genome.surface_pattern).toBeGreaterThan(0.15);

    // 2. Bauhaus Vermilion Grid -> light + sharp radius + vermilion hue + grotesque/uppercase/placard
    const bauhausRes = resolveGenome(bauhaus.genome);
    expect(bauhausRes.isDark).toBe(false);
    expect(bauhaus.genome.polarity).toBeGreaterThan(0.8);
    expect(Math.abs(shortestAngleDelta(getAccentHueDeg(bauhaus.genome), 28))).toBeLessThan(25);
    expect(bauhaus.genome.radius).toBeLessThan(0.2);
    expect(bauhausRes.displayVoice).toBe('grotesque');
    expect(bauhaus.genome.display_style).toBeLessThan(-0.35);
    expect(bauhausRes.cardMaterial).toBe('placard');
    expect(bauhaus.genome.accent_dominance).toBeGreaterThan(0.6);

    // 3. Pastel Matcha Morning -> light + pastel fill lightness (>0.72) + airy density + soft radius
    const matchaRes = resolveGenome(matcha.genome);
    expect(matchaRes.isDark).toBe(false);
    expect(matcha.genome.polarity).toBeGreaterThan(0.85);
    expect(matcha.genome.accent_lightness).toBeGreaterThan(0.72);
    expect(matchaRes.palette.accentFill.l).toBeGreaterThan(0.72);
    expect(matcha.genome.density).toBeGreaterThan(0.65);
    expect(matcha.genome.radius).toBeGreaterThan(0.45);

    // 4. Prussian Blueprint Plate -> dark Prussian blue + drafting grid + sharp + mono
    const bpRes = resolveGenome(blueprint.genome);
    expect(bpRes.isDark).toBe(true);
    expect(blueprint.genome.polarity).toBeLessThan(0.25);
    expect(Math.abs(shortestAngleDelta(getBgHueDeg(blueprint.genome), 252))).toBeLessThan(28);
    expect(blueprint.genome.surface_pattern).toBeLessThan(-0.35);
    expect(Number(bpRes.cssVars['--pattern-grid-opacity'])).toBeGreaterThan(0.25);
    expect(blueprint.genome.radius).toBeLessThan(0.22);
    expect(blueprint.genome.type_mono).toBeGreaterThan(0.55);
  });

  it('guarantees WCAG contrast invariants (ink >= 7.0, accentInk >= 4.5) across all sample plates and synthetic edge cases', () => {
    for (const plate of SAMPLE_MOOD_PLATES) {
      const sensed = senseSamplePlate(plate.id);
      const res = resolveGenome(sensed.genome);
      expect(res.metrics.inkContrast, `${plate.name} ink`).toBeGreaterThanOrEqual(7.0);
      expect(res.metrics.mutedContrast, `${plate.name} muted`).toBeGreaterThanOrEqual(4.5);
      expect(res.metrics.accentInkContrast, `${plate.name} accentInk`).toBeGreaterThanOrEqual(4.5);
    }

    // Pure mid-grey monochrome image (must enforce clean polarity without mud!)
    const size = 48;
    const greyData = new Uint8ClampedArray(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      greyData[i * 4] = 128;
      greyData[i * 4 + 1] = 128;
      greyData[i * 4 + 2] = 128;
      greyData[i * 4 + 3] = 255;
    }
    const greySensed = analyzeImageDataToGenome({ width: size, height: size, data: greyData }, 'Mid Grey');
    const greyRes = resolveGenome(greySensed.genome);
    expect(greySensed.genome.accent_dominance).toBeLessThan(0.25);
    expect(greyRes.metrics.inkContrast).toBeGreaterThanOrEqual(7.0);
    expect(greyRes.metrics.accentInkContrast).toBeGreaterThanOrEqual(4.5);
  });

  it('maps vertical vs horizontal edge anisotropy into condensed vs extended type_width', () => {
    const w = 64;
    const h = 64;
    const vertData = new Uint8ClampedArray(w * h * 4);
    const horizData = new Uint8ClampedArray(w * h * 4);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        const vBand = Math.floor(x / 8) % 2 === 0 ? 240 : 30;
        vertData[idx] = vBand;
        vertData[idx + 1] = vBand;
        vertData[idx + 2] = vBand;
        vertData[idx + 3] = 255;

        const hBand = Math.floor(y / 8) % 2 === 0 ? 240 : 30;
        horizData[idx] = hBand;
        horizData[idx + 1] = hBand;
        horizData[idx + 2] = hBand;
        horizData[idx + 3] = 255;
      }
    }

    const tall = analyzeImageDataToGenome({ width: w, height: h, data: vertData }, 'Tall Columns');
    const wide = analyzeImageDataToGenome({ width: w, height: h, data: horizData }, 'Wide Horizon');

    expect(tall.genome.type_width).toBeLessThan(0.35);
    expect(wide.genome.type_width).toBeGreaterThan(0.65);
  });
});
