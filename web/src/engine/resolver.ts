import {
  CambiumGenome,
  clamp,
  getAccentHueDeg,
  getBgHueDeg,
  lerp,
} from './genome';
import {
  OklchColor,
  contrastRatio,
  formatOklch,
  gamutMapOklch,
  oklchToHex,
  solveContrastLightness,
} from './oklch';

export interface ResolvedPalette {
  bg: OklchColor;
  surface1: OklchColor;
  surface2: OklchColor;
  ink: OklchColor;
  inkMuted: OklchColor;
  accent: OklchColor;
  accentFill: OklchColor;
  accentInk: OklchColor;
  secondary: OklchColor;
  border: OklchColor;
}

export interface SpringParams {
  stiffness: number;
  damping: number;
}

export interface ResolvedTokens {
  cssVars: Record<string, string>;
  palette: ResolvedPalette;
  isDark: boolean;
  serifActive: boolean;
  spring: SpringParams;
  metrics: {
    inkContrast: number;
    mutedContrast: number;
    accentContrast: number;
    accentInkContrast: number;
    bgHex: string;
    accentHex: string;
  };
}

/**
 * Deterministic perceptual & layout guardrail solver.
 * Guarantees accessible contrast ratios at every point in the 26-dim genome—
 * including mid-flight transitions between dark and light polarity.
 */
export function resolveGenome(
  g: CambiumGenome,
  prevSerifActive = true
): ResolvedTokens {
  const bgHue = getBgHueDeg(g);
  const accentHue = getAccentHueDeg(g);
  const secondaryHue = (((accentHue + g.secondary_hue_shift * 180) % 360) + 360) % 360;

  // --- 1. Surface & Polarity ---
  // Smooth S-curve polarity so ground crosses the middle decisively without lingering in mud.
  const p = clamp(g.polarity, 0, 1);
  const darkBaseL = lerp(0.22, 0.115, g.ground_depth);
  const lightBaseL = lerp(0.905, 0.985, g.ground_depth);
  const bgL = lerp(darkBaseL, lightBaseL, p);

  // Subtle paper tints at low bg_chroma; fuller pastel surface headroom at high bg_chroma
  const bgChroma =
    bgL < 0.5
      ? g.bg_chroma * 0.058
      : g.bg_chroma * (0.046 + 0.036 * g.bg_chroma);
  const bg = gamutMapOklch({ l: bgL, c: bgChroma, h: bgHue });

  // Crisp polarity flip threshold for text & elevated surfaces
  const isDark = bgL < 0.54;

  // Surface ladder lifts subtly away from ground
  const surface1 = gamutMapOklch({
    l: isDark ? clamp(bgL + 0.055, 0.14, 0.36) : clamp(bgL - 0.032, 0.80, 0.965),
    c: bgChroma * 1.15,
    h: bgHue,
  });
  const surface2 = gamutMapOklch({
    l: isDark ? clamp(bgL + 0.105, 0.18, 0.44) : clamp(bgL - 0.068, 0.74, 0.935),
    c: bgChroma * 1.25,
    h: bgHue,
  });

  // --- 2. Contrast-Guaranteed Ink Hierarchy ---
  // Body ink tinted slightly with ground hue for cohesion, guaranteed >= 7.0:1 (or max available mid-flip)
  const inkChroma = Math.min(bgChroma * 0.55, 0.018);
  const preferredInkL = isDark ? 0.94 : 0.16;
  const ink = solveContrastLightness(bg, bgHue, inkChroma, preferredInkL, 7.0, isDark);

  // Muted ink guaranteed >= 4.5:1 (WCAG AA)
  const preferredMutedL = isDark ? 0.74 : 0.42;
  const inkMuted = solveContrastLightness(bg, bgHue, inkChroma * 1.2, preferredMutedL, 4.5, isDark);

  // --- 3. Expressive Accent, Pastel Fill & Secondary ---
  const pastelBlend = !isDark ? clamp((g.accent_lightness - 0.62) / 0.16, 0, 1) : 0;
  const targetAccentChroma = lerp(0.035, 0.245, g.accent_chroma);
  const preferredAccentL = isDark
    ? lerp(0.62, 0.82, g.accent_lightness)
    : lerp(0.36, 0.54, clamp(g.accent_lightness / 0.65, 0, 1));

  // Text/icon accent against background guaranteed >= 3.2:1 (graphical & large UI AA+)
  const accent = solveContrastLightness(
    bg,
    accentHue,
    lerp(targetAccentChroma, Math.min(targetAccentChroma, 0.135), pastelBlend),
    preferredAccentL,
    3.2,
    isDark
  );

  // Filled button/pill accent: unlocks airy light pastel fills (with dark ink) when accent_lightness > 0.62 in light mode
  const pastelFill = gamutMapOklch({
    l: lerp(0.75, 0.87, clamp((g.accent_lightness - 0.62) / 0.38, 0, 1)),
    c: clamp(lerp(0.052, 0.135, g.accent_chroma), 0.042, 0.14),
    h: accentHue,
  });
  const accentFill: OklchColor =
    pastelBlend > 0.001
      ? gamutMapOklch({
          l: lerp(accent.l, pastelFill.l, pastelBlend),
          c: lerp(accent.c, pastelFill.c, pastelBlend),
          h: accentHue,
        })
      : accent;
  const accentFillBorder: OklchColor =
    pastelBlend > 0.001
      ? gamutMapOklch({
          l: clamp(accentFill.l - 0.14 * pastelBlend, 0.35, 0.85),
          c: Math.min(accentFill.c * 1.15, 0.16),
          h: accentHue,
        })
      : accentFill;

  // Text sitting ON filled accent surfaces (buttons, pills) guaranteed >= 4.6:1
  const accentInk = solveContrastLightness(
    accentFill,
    bgHue,
    0.008,
    accentFill.l > 0.62 ? 0.15 : 0.97,
    4.6
  );

  const secondary = solveContrastLightness(
    bg,
    secondaryHue,
    targetAccentChroma * 0.78,
    preferredAccentL,
    3.0,
    isDark
  );

  // Border scales contrast with border_weight so heavier borders read as crisp print rules
  const borderContrastTarget = lerp(1.22, 2.8, g.border_weight);
  const border = solveContrastLightness(
    bg,
    bgHue,
    bgChroma * 1.1,
    isDark ? bgL + 0.18 : bgL - 0.18,
    borderContrastTarget,
    isDark
  );

  // --- 4. Variable Typography (Fraunces + Recursive) ---
  // Hysteresis prevents rapid family toggling around 0.5 during spring oscillation
  const serifActive = prevSerifActive ? g.voice_serif >= 0.45 : g.voice_serif > 0.55;

  const displayWeight = Math.round(lerp(260, 880, g.display_weight));
  const bodyWeight = Math.round(lerp(360, 480, g.display_weight * 0.55));
  const frauncesSoft = Math.round(lerp(0, 100, g.type_organic));
  const frauncesWonk = g.type_organic > 0.45 ? 1 : 0;
  const recursiveMono = Number(g.type_mono.toFixed(3));
  const recursiveCasl = Number(g.type_organic.toFixed(3));
  const recursiveCrsv = g.type_organic > 0.5 ? 1 : 0;

  const fontDisplay = serifActive
    ? "'Fraunces Variable', Georgia, serif"
    : "'Recursive Variable', system-ui, sans-serif";
  // Body uses Fraunces when strongly serif (> 0.72), otherwise crisp Recursive for effortless readability
  const bodySerif = g.voice_serif > 0.72;
  const fontBody = bodySerif
    ? "'Fraunces Variable', Georgia, serif"
    : "'Recursive Variable', system-ui, sans-serif";
  const fontMono = "'Recursive Variable', ui-monospace, monospace";

  const displayVariations = serifActive
    ? `"opsz" 96, "wght" ${displayWeight}, "SOFT" ${frauncesSoft}, "WONK" ${frauncesWonk}`
    : `"MONO" ${recursiveMono}, "CASL" ${recursiveCasl}, "wght" ${displayWeight}, "CRSV" ${recursiveCrsv}`;

  const bodyVariations = bodySerif
    ? `"opsz" 16, "wght" ${bodyWeight}, "SOFT" ${Math.round(frauncesSoft * 0.65)}, "WONK" ${frauncesWonk}`
    : `"MONO" ${(recursiveMono * 0.78).toFixed(3)}, "CASL" ${(recursiveCasl * 0.75).toFixed(3)}, "wght" ${bodyWeight}, "CRSV" ${recursiveCrsv}`;

  const monoVariations = `"MONO" 1, "CASL" ${(recursiveCasl * 0.4).toFixed(3)}, "wght" 460, "CRSV" 0`;

  const scaleRatio = lerp(1.14, 1.42, g.type_scale);
  const bodySizeRem = lerp(0.95, 1.14, g.density * 0.5 + g.tracking_leading * 0.5);
  const displaySizeRem = clamp(bodySizeRem * Math.pow(scaleRatio, 3.15), 2.05, 4.75);
  const headingSizeRem = clamp(bodySizeRem * Math.pow(scaleRatio, 1.55), 1.25, 2.25);

  const displayTrackingEm = lerp(-0.045, 0.025, g.tracking_leading);
  const bodyTrackingEm = lerp(-0.01, 0.028, g.tracking_leading);
  const displayLineHeight = lerp(0.96, 1.22, g.tracking_leading);
  const bodyLineHeight = lerp(1.44, 1.88, g.tracking_leading);

  // --- 5. Geometry, Cross-Coupled Elevation & Ornaments ---
  const radiusPx = lerp(0, 24, g.radius);
  const radiusSmPx = lerp(0, 12, g.radius);
  const radiusPillPx = lerp(0, 999, Math.min(1, g.radius * 1.45));
  const borderWidthPx = lerp(0, 2.5, g.border_weight);

  // Cross-coupled shadow: sharp corners -> crisp offset print shadow; soft corners -> diffused atmospheric lift
  const brutalistMix = clamp((0.45 - g.radius) / 0.45, 0, 1);
  const shadowColorSoft = isDark ? 'oklch(4% 0.01 260 / 0.55)' : 'oklch(18% 0.02 260 / 0.14)';
  const shadowColorHard = formatOklch(ink, isDark ? 0.32 : 0.78);

  const elev = g.elevation;
  let shadowCard = 'none';
  let shadowFloat = 'none';
  if (elev > 0.03) {
    const hardOffset = (lerp(2, 7, elev) * brutalistMix).toFixed(1);
    const softY = (lerp(4, 22, elev) * (1 - brutalistMix * 0.65)).toFixed(1);
    const softBlur = (lerp(10, 42, elev) * (1 - brutalistMix * 0.85)).toFixed(1);
    const softSpread = (-lerp(1, 6, elev) * (1 - brutalistMix)).toFixed(1);
    if (brutalistMix > 0.55) {
      shadowCard = `${hardOffset}px ${hardOffset}px 0px 0px ${shadowColorHard}`;
      shadowFloat = `${(Number(hardOffset) + 2).toFixed(1)}px ${(Number(hardOffset) + 2).toFixed(1)}px 0px 0px ${shadowColorHard}`;
    } else {
      shadowCard = `0 ${softY}px ${softBlur}px ${softSpread}px ${shadowColorSoft}`;
      shadowFloat = `0 ${(Number(softY) * 1.25).toFixed(1)}px ${(Number(softBlur) * 1.35).toFixed(1)}px ${softSpread}px ${shadowColorSoft}`;
    }
  }

  // --- 6. Bounded Layout & Rhythm ---
  const measureCh = lerp(44, 76, g.measure);
  const densityScale = lerp(0.76, 1.42, g.density);
  const sectionGapRem = lerp(1.75, 4.4, g.density);
  const pagePadYRem = lerp(2.2, 5.8, g.density);

  // Smooth alignment mode: 0 = left grid, 0.5 = editorial offset, 1 = ceremonial centered
  const isCentered = g.alignment > 0.68;
  const headerAlign = isCentered ? 'center' : 'left';
  // Continuous editorial indent that peaks near alignment=0.48 and settles back to 0 at 0 and 1
  const offsetBell = Math.exp(-Math.pow((g.alignment - 0.48) / 0.19, 2));
  const editorialIndentRem = Number((offsetBell * 3.4).toFixed(2));

  // --- 7. Motion Physics ---
  const stiffness = lerp(55, 320, g.motion_tempo);
  // Critical damping is 2 * sqrt(stiffness). Bounce lowers damping ratio smoothly from 1.05 -> 0.56.
  const dampingRatio = lerp(1.06, 0.56, g.motion_bounce);
  const damping = 2 * Math.sqrt(stiffness) * dampingRatio;

  const uiTransitionMs = Math.round(lerp(420, 120, g.motion_tempo));
  const morphDurationMs = Math.round(lerp(640, 210, g.motion_tempo));
  // Smooth ease-out for calm/overdamped themes; subtle overshoot curve for bouncy themes
  const morphEasing =
    g.motion_bounce > 0.55
      ? 'cubic-bezier(0.22, 1.18, 0.36, 1)'
      : 'cubic-bezier(0.22, 1, 0.36, 1)';

  const cssVars: Record<string, string> = {
    '--bg': formatOklch(bg),
    '--surface-1': formatOklch(surface1),
    '--surface-2': formatOklch(surface2),
    '--ink': formatOklch(ink),
    '--ink-muted': formatOklch(inkMuted),
    '--accent': formatOklch(accent),
    '--accent-fill': formatOklch(accentFill),
    '--accent-fill-border': formatOklch(accentFillBorder),
    '--accent-ink': formatOklch(accentInk),
    '--accent-soft': formatOklch(accentFill, isDark ? 0.17 : pastelBlend > 0.3 ? 0.28 : 0.12),
    '--secondary': formatOklch(secondary),
    '--border': formatOklch(border),
    '--grain-opacity': (g.surface_grain * (isDark ? 0.12 : 0.16)).toFixed(3),

    '--font-display': fontDisplay,
    '--font-body': fontBody,
    '--font-mono': fontMono,
    '--fvs-display': displayVariations,
    '--fvs-body': bodyVariations,
    '--fvs-mono': monoVariations,
    '--display-weight': String(displayWeight),
    '--body-weight': String(bodyWeight),
    '--text-display': `${displaySizeRem.toFixed(3)}rem`,
    '--text-heading': `${headingSizeRem.toFixed(3)}rem`,
    '--text-body': `${bodySizeRem.toFixed(3)}rem`,
    '--tracking-display': `${displayTrackingEm.toFixed(4)}em`,
    '--tracking-body': `${bodyTrackingEm.toFixed(4)}em`,
    '--leading-display': displayLineHeight.toFixed(3),
    '--leading-body': bodyLineHeight.toFixed(3),

    '--radius': `${radiusPx.toFixed(1)}px`,
    '--radius-sm': `${radiusSmPx.toFixed(1)}px`,
    '--radius-pill': `${radiusPillPx.toFixed(1)}px`,
    '--border-w': `${borderWidthPx.toFixed(2)}px`,
    '--shadow-card': shadowCard,
    '--shadow-float': shadowFloat,
    '--ornament-opacity': clamp(g.ornament_rules, 0, 1).toFixed(3),
    '--rule-scale': lerp(0.18, 1.0, g.ornament_rules).toFixed(3),
    '--dropcap-scale': lerp(1.0, 2.95, g.ornament_rules).toFixed(3),

    '--measure': `${measureCh.toFixed(1)}ch`,
    '--density': densityScale.toFixed(3),
    '--section-gap': `${sectionGapRem.toFixed(2)}rem`,
    '--page-pad-y': `${pagePadYRem.toFixed(2)}rem`,
    '--header-align': headerAlign,
    '--editorial-indent': `${editorialIndentRem}rem`,

    '--ui-transition': `${uiTransitionMs}ms`,
    '--morph-duration': `${morphDurationMs}ms`,
    '--morph-easing': morphEasing,
  };

  return {
    cssVars,
    palette: {
      bg,
      surface1,
      surface2,
      ink,
      inkMuted,
      accent,
      accentFill,
      accentInk,
      secondary,
      border,
    },
    isDark,
    serifActive,
    spring: { stiffness, damping },
    metrics: {
      inkContrast: Number(contrastRatio(ink, bg).toFixed(2)),
      mutedContrast: Number(contrastRatio(inkMuted, bg).toFixed(2)),
      accentContrast: Number(contrastRatio(accent, bg).toFixed(2)),
      accentInkContrast: Number(contrastRatio(accentInk, accentFill).toFixed(2)),
      bgHex: oklchToHex(bg),
      accentHex: oklchToHex(accentFill),
    },
  };
}

export function applyTokensToElement(
  tokens: ResolvedTokens,
  el: HTMLElement = document.documentElement
): void {
  const style = el.style;
  for (const [key, value] of Object.entries(tokens.cssVars)) {
    style.setProperty(key, value);
  }
  el.dataset.polarity = tokens.isDark ? 'dark' : 'light';
  el.dataset.voice = tokens.serifActive ? 'serif' : 'sans';
}
