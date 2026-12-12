import { clamp, degToRad } from './genome';

export interface OklchColor {
  l: number; // [0, 1]
  c: number; // >= 0
  h: number; // degrees [0, 360)
}

export interface RgbColor {
  r: number; // [0, 1]
  g: number; // [0, 1]
  b: number; // [0, 1]
}

/** Convert OKLCH -> linear sRGB using Björn Ottosson's canonical matrices. */
export function oklchToLinearSrgb(color: OklchColor): RgbColor {
  const hRad = degToRad(color.h);
  const a = color.c * Math.cos(hRad);
  const b = color.c * Math.sin(hRad);

  const l_ = color.l + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = color.l - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = color.l - 0.0894841775 * a - 1.2914855480 * b;

  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;

  return {
    r: +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    g: -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    b: -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
  };
}

function isInSrgbGamut(lin: RgbColor, eps = 1e-4): boolean {
  return (
    lin.r >= -eps && lin.r <= 1 + eps &&
    lin.g >= -eps && lin.g <= 1 + eps &&
    lin.b >= -eps && lin.b <= 1 + eps
  );
}

function linearToGamma(c: number): number {
  const v = clamp(c, 0, 1);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

function gammaToLinear(c: number): number {
  const v = clamp(c, 0, 1);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

/**
 * Exact sRGB (0..255 per channel) -> OKLCH conversion using Björn Ottosson's
 * canonical forward matrices (inverse of oklchToLinearSrgb + gamma decode).
 */
export function srgbToOklch(r: number, g: number, b: number): OklchColor {
  const lr = gammaToLinear(r / 255);
  const lg = gammaToLinear(g / 255);
  const lb = gammaToLinear(b / 255);

  const l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
  const m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
  const s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);

  const L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
  const a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
  const b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

  const C = Math.hypot(a, b_);
  const H = C < 1e-6 ? 0 : (((Math.atan2(b_, a) * 180) / Math.PI) + 360) % 360;

  return {
    l: clamp(L, 0, 1),
    c: Math.max(0, C),
    h: H,
  };
}

/** Map any OKLCH color into the sRGB gamut by preserving L & H and binary-searching max valid chroma. */
export function gamutMapOklch(color: OklchColor): OklchColor {
  const l = clamp(color.l, 0, 1);
  const h = ((color.h % 360) + 360) % 360;
  const c = Math.max(0, color.c);

  if (l <= 0.0005 || l >= 0.9995 || c <= 0.0001) {
    return { l, c: 0, h };
  }

  if (isInSrgbGamut(oklchToLinearSrgb({ l, c, h }))) {
    return { l, c, h };
  }

  let lo = 0;
  let hi = c;
  for (let i = 0; i < 16; i++) {
    const mid = (lo + hi) * 0.5;
    if (isInSrgbGamut(oklchToLinearSrgb({ l, c: mid, h }))) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return { l, c: lo, h };
}

export function oklchToSrgb(color: OklchColor): RgbColor {
  const mapped = gamutMapOklch(color);
  const lin = oklchToLinearSrgb(mapped);
  return {
    r: linearToGamma(lin.r),
    g: linearToGamma(lin.g),
    b: linearToGamma(lin.b),
  };
}

/** WCAG 2.1 relative luminance from gamut-mapped OKLCH. */
export function relativeLuminance(color: OklchColor): number {
  const mapped = gamutMapOklch(color);
  const lin = oklchToLinearSrgb(mapped);
  const r = clamp(lin.r, 0, 1);
  const g = clamp(lin.g, 0, 1);
  const b = clamp(lin.b, 0, 1);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG 2.1 contrast ratio between two OKLCH colors (range [1, 21]). */
export function contrastRatio(a: OklchColor, b: OklchColor): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  const lighter = Math.max(la, lb);
  const darker = Math.min(la, lb);
  return (lighter + 0.05) / (darker + 0.05);
}

/**
 * Given a background color and a desired foreground (h, c, preferredL),
 * deterministically solves for a lightness L that guarantees >= minContrast
 * while staying as close as possible to preferredL in the chosen polarity direction.
 */
export function solveContrastLightness(
  bg: OklchColor,
  fgHue: number,
  fgChroma: number,
  preferredL: number,
  minContrast: number,
  preferLighter?: boolean
): OklchColor {
  const bgLum = relativeLuminance(bg);
  // Decide which side of bg has more contrast headroom unless caller specifies
  const goLighter =
    preferLighter !== undefined ? preferLighter : bgLum < 0.17912878474; // exact WCAG midpoint

  const candidate: OklchColor = gamutMapOklch({
    l: clamp(preferredL, 0, 1),
    c: fgChroma,
    h: fgHue,
  });

  // Check if preferredL already satisfies contrast AND sits on the right side
  const isRightSide = goLighter ? candidate.l >= bg.l : candidate.l <= bg.l;
  if (isRightSide && contrastRatio(candidate, bg) >= minContrast) {
    return candidate;
  }

  // Binary search along L in the target polarity direction toward extreme (1.0 or 0.0)
  const extremeL = goLighter ? 1.0 : 0.0;
  const extremeColor = gamutMapOklch({ l: extremeL, c: fgChroma * 0.4, h: fgHue });
  const extremeContrast = contrastRatio(extremeColor, bg);

  // If even pure white/black with chroma doesn't satisfy on the requested side, pick the side with higher contrast
  if (extremeContrast < minContrast) {
    const otherExtremeL = goLighter ? 0.0 : 1.0;
    const otherExtreme: OklchColor = { l: otherExtremeL, c: 0, h: fgHue };
    if (contrastRatio(otherExtreme, bg) > extremeContrast) {
      return solveContrastLightness(bg, fgHue, fgChroma, otherExtremeL, minContrast, !goLighter);
    }
    return { l: extremeL, c: 0, h: fgHue };
  }

  // Search between startL (closest valid side bound) and extremeL
  let lo = goLighter ? Math.max(bg.l, preferredL) : Math.min(bg.l, preferredL);
  let hi = extremeL;

  for (let i = 0; i < 18; i++) {
    const mid = (lo + hi) * 0.5;
    const test = gamutMapOklch({ l: mid, c: fgChroma, h: fgHue });
    if (contrastRatio(test, bg) >= minContrast) {
      hi = mid; // valid — pull back closer to preferredL
    } else {
      lo = mid; // insufficient contrast — push closer to extreme
    }
  }

  const solved = gamutMapOklch({ l: hi, c: fgChroma, h: fgHue });
  // Final safety check: if gamut chroma reduction slightly nudged contrast below threshold, taper chroma
  if (contrastRatio(solved, bg) < minContrast) {
    return gamutMapOklch({ l: hi, c: fgChroma * 0.25, h: fgHue });
  }
  return solved;
}

export function formatOklch(color: OklchColor, alpha?: number): string {
  const m = gamutMapOklch(color);
  const lPct = (m.l * 100).toFixed(2);
  const cVal = m.c.toFixed(4);
  const hVal = m.h.toFixed(1);
  if (alpha !== undefined && alpha < 0.999) {
    return `oklch(${lPct}% ${cVal} ${hVal} / ${clamp(alpha, 0, 1).toFixed(3)})`;
  }
  return `oklch(${lPct}% ${cVal} ${hVal})`;
}

export function oklchToHex(color: OklchColor): string {
  const { r, g, b } = oklchToSrgb(color);
  const toByte = (v: number) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}
