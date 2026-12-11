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

export type DisplayVoice = 'serif' | 'grotesque' | 'mono';
export type LayoutStructureMode = 'single' | 'split' | 'broadsheet';
export type CardMaterialMode = 'flush' | 'tonal' | 'placard';

export interface ResolvedTokens {
  cssVars: Record<string, string>;
  palette: ResolvedPalette;
  isDark: boolean;
  serifActive: boolean;
  displayVoice: DisplayVoice;
  bodyVoice: DisplayVoice;
  layoutMode: LayoutStructureMode;
  cardMaterial: CardMaterialMode;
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
 * Guarantees accessible contrast ratios at every point in the 33-dim genome—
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

  // --- 4. Variable Typography (Fraunces + Archivo + Recursive) ---
  // Hysteresis prevents rapid family toggling around 0.5 during spring oscillation
  const serifActive = prevSerifActive ? g.voice_serif >= 0.45 : g.voice_serif > 0.55;
  const archivoWidth = Math.round(lerp(62, 125, g.type_width));
  const widthExtreme = Math.abs(g.type_width - 0.5) > 0.24;

  // 3-voice display selection:
  // - Extreme condensed/extended width engages Archivo Variable so type_width is never dead
  // - Otherwise Fraunces (serif), Recursive (mono / playful organic), or Archivo (crisp neo-grotesque)
  let displayVoice: DisplayVoice;
  if (widthExtreme && g.type_mono < 0.72) {
    displayVoice = 'grotesque';
  } else if (serifActive) {
    displayVoice = 'serif';
  } else if (g.type_mono > 0.32 || g.type_organic > 0.55) {
    displayVoice = 'mono';
  } else {
    displayVoice = 'grotesque';
  }

  // Body voice driven by type_contrast: < 0.5 unified family, >= 0.5 contrasting editorial pair
  let bodyVoice: DisplayVoice;
  if (g.type_contrast >= 0.5) {
    bodyVoice = displayVoice === 'serif' ? 'grotesque' : 'serif';
  } else if (displayVoice === 'serif') {
    bodyVoice = g.voice_serif > 0.62 ? 'serif' : 'grotesque';
  } else {
    bodyVoice = displayVoice;
  }

  const displayWeight = Math.round(lerp(260, 880, g.display_weight));
  const bodyWeight = Math.round(lerp(360, 480, g.display_weight * 0.55));
  const frauncesSoft = Math.round(lerp(0, 100, g.type_organic));
  const frauncesWonk = g.type_organic > 0.45 ? 1 : 0;
  const recursiveMono = Number(g.type_mono.toFixed(3));
  const recursiveCasl = Number(g.type_organic.toFixed(3));
  const recursiveCrsv = g.type_organic > 0.5 ? 1 : 0;

  // Display style: [-1, 1] -> architectural uppercase (-1) vs neutral (0) vs italic display (+1)
  const isUppercase = g.display_style <= -0.35;
  const isItalic = g.display_style >= 0.35;
  const uppercaseStrength = isUppercase ? clamp((-g.display_style - 0.35) / 0.65, 0, 1) : 0;
  const displayTransform = isUppercase ? 'uppercase' : 'none';
  const displayFontStyle = isItalic ? 'italic' : 'normal';
  const recursiveDisplaySlant = isItalic ? -12 : 0;

  const fontForVoice = (voice: DisplayVoice): string => {
    if (voice === 'serif') return "'Fraunces Variable', Georgia, serif";
    if (voice === 'grotesque') return "'Archivo Variable', system-ui, sans-serif";
    return "'Recursive Variable', system-ui, sans-serif";
  };

  const fontDisplay = fontForVoice(displayVoice);
  const fontBody = fontForVoice(bodyVoice);
  const fontMono = "'Recursive Variable', ui-monospace, monospace";

  const displayVariations =
    displayVoice === 'serif'
      ? `"opsz" 96, "wght" ${displayWeight}, "SOFT" ${frauncesSoft}, "WONK" ${frauncesWonk}`
      : displayVoice === 'grotesque'
        ? `"wght" ${displayWeight}, "wdth" ${archivoWidth}`
        : `"MONO" ${recursiveMono}, "CASL" ${recursiveCasl}, "wght" ${displayWeight}, "slnt" ${recursiveDisplaySlant}, "CRSV" ${isItalic ? 1 : recursiveCrsv}`;

  const bodyGrotesqueWidth = Math.round(lerp(94, 106, g.type_width));
  const bodyVariations =
    bodyVoice === 'serif'
      ? `"opsz" 16, "wght" ${bodyWeight}, "SOFT" ${Math.round(frauncesSoft * 0.65)}, "WONK" ${frauncesWonk}`
      : bodyVoice === 'grotesque'
        ? `"wght" ${bodyWeight}, "wdth" ${bodyGrotesqueWidth}`
        : `"MONO" ${(recursiveMono * 0.78).toFixed(3)}, "CASL" ${(recursiveCasl * 0.75).toFixed(3)}, "wght" ${bodyWeight}, "CRSV" ${recursiveCrsv}`;

  const monoVariations = `"MONO" 1, "CASL" ${(recursiveCasl * 0.4).toFixed(3)}, "wght" 460, "CRSV" 0`;

  const scaleRatio = lerp(1.14, 1.42, g.type_scale);
  const bodySizeRem = lerp(0.95, 1.14, g.density * 0.5 + g.tracking_leading * 0.5);
  const uppercaseScaleFactor = isUppercase ? lerp(0.94, 0.88, uppercaseStrength) : 1.0;
  const displaySizeRem = clamp(
    bodySizeRem * Math.pow(scaleRatio, 3.15) * uppercaseScaleFactor,
    1.95,
    4.75
  );
  const headingSizeRem = clamp(bodySizeRem * Math.pow(scaleRatio, 1.55), 1.25, 2.25);

  const displayTrackingEm =
    lerp(-0.045, 0.025, g.tracking_leading) + (isUppercase ? lerp(0.025, 0.075, uppercaseStrength) : 0);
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

  // --- 6. Bounded Layout, Architecture, Materiality & Dominance ---
  const measureCh = lerp(44, 76, g.measure);
  const spreadMaxRem = lerp(56, 76, g.measure);
  const densityScale = lerp(0.76, 1.42, g.density);
  const sectionGapRem = lerp(1.75, 4.4, g.density);
  const pagePadYRem = lerp(2.2, 5.8, g.density);

  const layoutMode: LayoutStructureMode =
    g.layout_structure >= 0.74 ? 'broadsheet' : g.layout_structure >= 0.38 ? 'split' : 'single';
  const cardMaterial: CardMaterialMode =
    g.card_material < 0.3 ? 'flush' : g.card_material >= 0.72 ? 'placard' : 'tonal';

  // Surface pattern: [-1, 1] -> drafting grid (-1) vs pure flat (0) vs subtle studio wash (+1)
  const gridStrength = g.surface_pattern < -0.1 ? clamp((-g.surface_pattern - 0.1) / 0.9, 0, 1) : 0;
  const washStrength = g.surface_pattern > 0.1 ? clamp((g.surface_pattern - 0.1) / 0.9, 0, 1) : 0;
  const gridBaseColor = g.accent_dominance > 0.55 ? accent : ink;
  const gridAlpha = gridStrength * (isDark ? 0.14 : 0.095);
  const patternGridColor = formatOklch(gridBaseColor, gridAlpha);
  const patternGridSizePx = Math.round(lerp(22, 34, g.density));

  const washHighlightL = isDark ? clamp(bgL + 0.085, 0.16, 0.42) : clamp(bgL + 0.035, 0.88, 0.995);
  const washEdgeL = isDark ? clamp(bgL - 0.045, 0.06, 0.24) : clamp(bgL - 0.048, 0.78, 0.95);
  const washHue = g.accent_dominance > 0.5 ? accentHue : bgHue;
  const washChroma = Math.min(0.06, bgChroma + (g.accent_dominance > 0.5 ? 0.024 : 0.012));
  const patternWashLight = formatOklch(
    gamutMapOklch({ l: washHighlightL, c: washChroma, h: washHue }),
    washStrength * (isDark ? 0.46 : 0.55)
  );
  const patternWashEdge = formatOklch(
    gamutMapOklch({ l: washEdgeL, c: washChroma * 0.85, h: bgHue }),
    washStrength * (isDark ? 0.52 : 0.42)
  );

  // Accent dominance: controls chromatic framing across rules, numerals, and placard headers
  const dom = clamp(g.accent_dominance, 0, 1);
  const strongChromatic = dom >= 0.62;
  const whisperedAccent = dom < 0.22;
  const ruleAccentColor = strongChromatic
    ? formatOklch(accent, lerp(0.55, 1.0, (dom - 0.62) / 0.38))
    : formatOklch(border);
  const dominantTextAccent = whisperedAccent ? formatOklch(inkMuted) : formatOklch(accent);
  const solidPlacardBand = cardMaterial === 'placard' && dom >= 0.74;
  const placardHeaderBg = solidPlacardBand
    ? formatOklch(accentFill)
    : dom >= 0.45
      ? formatOklch(accentFill, isDark ? 0.14 : 0.12)
      : formatOklch(surface2);
  const placardHeaderInk = solidPlacardBand ? formatOklch(accentInk) : formatOklch(ink);
  const placardHeaderAccent = solidPlacardBand ? formatOklch(accentInk) : dominantTextAccent;

  // Smooth alignment mode: 0 = left grid, 0.5 = editorial offset, 1 = ceremonial centered
  const isCentered = g.alignment > 0.68 && layoutMode === 'single';
  const headerAlign = isCentered ? 'center' : 'left';
  // Continuous editorial indent that peaks near alignment=0.48 and settles back to 0 at 0 and 1
  const offsetBell = Math.exp(-Math.pow((g.alignment - 0.48) / 0.19, 2));
  const editorialIndentRem =
    layoutMode === 'single' ? Number((offsetBell * 3.4).toFixed(2)) : 0;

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
    '--display-stretch': displayVoice === 'grotesque' ? `${archivoWidth}%` : '100%',
    '--display-transform': displayTransform,
    '--display-style': displayFontStyle,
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
    '--spread-max': `${spreadMaxRem.toFixed(1)}rem`,
    '--density': densityScale.toFixed(3),
    '--section-gap': `${sectionGapRem.toFixed(2)}rem`,
    '--page-pad-y': `${pagePadYRem.toFixed(2)}rem`,
    '--header-align': headerAlign,
    '--editorial-indent': `${editorialIndentRem}rem`,

    '--pattern-grid-opacity': gridStrength.toFixed(3),
    '--pattern-grid-color': patternGridColor,
    '--pattern-grid-size': `${patternGridSizePx}px`,
    '--pattern-wash-opacity': washStrength.toFixed(3),
    '--pattern-wash-light': patternWashLight,
    '--pattern-wash-edge': patternWashEdge,

    '--accent-dominance': dom.toFixed(3),
    '--accent-rule-color': ruleAccentColor,
    '--accent-dominant-text': dominantTextAccent,
    '--placard-header-bg': placardHeaderBg,
    '--placard-header-ink': placardHeaderInk,
    '--placard-header-accent': placardHeaderAccent,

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
    displayVoice,
    bodyVoice,
    layoutMode,
    cardMaterial,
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
  el.dataset.voice = tokens.displayVoice;
  el.dataset.layout = tokens.layoutMode;
  el.dataset.cardMaterial = tokens.cardMaterial;
}
