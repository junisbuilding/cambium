import { GOLDEN_ANCHORS } from './anchors';
import { planEdits, constrainEdit } from './editPlan';
import {
  CambiumGenome,
  clamp,
  clampGenome,
  cloneGenome,
  degToUnit,
  getAccentHueDeg,
  getBgHueDeg,
  lerp,
  shortestAngleDelta,
} from './genome';

export interface EvolutionResult {
  genome: CambiumGenome;
  mode: 'nudge' | 'anchor' | 'variation';
  summary: string;
}

function nudgeHueToward(currentDeg: number, targetDeg: number, strength: number): [number, number] {
  const delta = shortestAngleDelta(currentDeg, targetDeg);
  return degToUnit(currentDeg + delta * strength);
}

function hashSeed(input: string, seed: number): () => number {
  let h = 2166136261 ^ seed;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return () => {
    h += 0x6d2b79f5;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Part-1 transparent heuristic preview engine.
 * Lets you immediately feel stateful nudges ("warmer", "darker", "more spacious",
 * "less rounded", "switch to mono", "brutalist", etc.) and anchor recall while we
 * tune the token space before dropping in the WebGPU flow-matching model in Part 3.
 */
export function interpretPromptPreview(
  rawPrompt: string,
  current: CambiumGenome,
  variationSeed = 0
): EvolutionResult {
  const plan = planEdits(rawPrompt);
  const result = preview(plan.clauses.join(', '), current, variationSeed);
  constrainEdit(plan, current, result.genome);
  return result;
}

function preview(rawPrompt: string, current: CambiumGenome, variationSeed: number): EvolutionResult {
  const text = rawPrompt.trim().toLowerCase();
  if (!text) {
    return { genome: cloneGenome(current), mode: 'nudge', summary: 'No change' };
  }

  // 1. Check if prompt strongly names one of our Golden Anchors
  let bestAnchor = null as (typeof GOLDEN_ANCHORS)[number] | null;
  let bestScore = 0;
  const words = text.split(/[^a-z0-9]+/).filter((w) => w.length >= 3);
  for (const anchor of GOLDEN_ANCHORS) {
    const haystack = `${anchor.name} ${anchor.prompt}`.toLowerCase();
    let score = 0;
    for (const w of words) {
      if (haystack.includes(w)) score += w.length >= 5 ? 2 : 1;
    }
    if (score > bestScore) {
      bestScore = score;
      bestAnchor = anchor;
    }
  }

  const next = cloneGenome(current);
  const changes: string[] = [];

  // Negation helper
  const hasNegated = (term: string) =>
    new RegExp(`\\b(less|not|no|reduce|dial back|without|stop)\\s+(so\\s+|too\\s+)?${term}`).test(text);
  const hasWord = (re: RegExp) => re.test(text);

  // Detect explicit relative nudge cues
  let matchedNudge = false;

  // Polarity
  if (hasWord(/\b(darker|dark mode|night|nocturnal|midnight|obsidian|black)\b/) && !hasNegated('dark')) {
    next.polarity = text.includes('darker') ? clamp(next.polarity - 0.55, 0.04, 1) : 0.06;
    next.ground_depth = clamp(next.ground_depth + 0.18, 0, 1);
    changes.push('darker polarity');
    matchedNudge = true;
  } else if (hasWord(/\b(lighter|light mode|bright|brighter|paper|daylight|white)\b/) && !hasNegated('light')) {
    next.polarity = text.includes('lighter') || text.includes('brighter')
      ? clamp(next.polarity + 0.55, 0, 0.96)
      : 0.94;
    changes.push('lighter polarity');
    matchedNudge = true;
  }

  // Color temperature (warm / cool)
  if (hasWord(/\b(warm|warmer|cozy|sunlit|amber|candle|terracotta|autumn|sepia)\b/) && !hasNegated('warm')) {
    const [bc, bs] = nudgeHueToward(getBgHueDeg(next), 68, 0.58);
    const [ac, as] = nudgeHueToward(getAccentHueDeg(next), 42, 0.55);
    next.bg_hue_cos = bc;
    next.bg_hue_sin = bs;
    next.accent_hue_cos = ac;
    next.accent_hue_sin = as;
    next.bg_chroma = clamp(next.bg_chroma + 0.16, 0.12, 0.72);
    changes.push('warmer hues');
    matchedNudge = true;
  } else if (hasWord(/\b(cool|cooler|cold|icy|clinical|steel|arctic|winter|blue|indigo|cyan)\b/) && !hasNegated('cool')) {
    const [bc, bs] = nudgeHueToward(getBgHueDeg(next), 245, 0.6);
    const [ac, as] = nudgeHueToward(getAccentHueDeg(next), 228, 0.58);
    next.bg_hue_cos = bc;
    next.bg_hue_sin = bs;
    next.accent_hue_cos = ac;
    next.accent_hue_sin = as;
    next.bg_chroma = clamp(next.bg_chroma + 0.12, 0.08, 0.72);
    changes.push('cooler hues');
    matchedNudge = true;
  }

  // Specific hue nudges
  const hueTargets: Array<[RegExp, number, string]> = [
    [/\b(red|crimson|vermilion|scarlet)\b/, 26, 'vermilion'],
    [/\b(orange|tangerine|rust)\b/, 48, 'orange'],
    [/\b(gold|yellow|mustard|ochre|brass)\b/, 84, 'gold'],
    [/\b(green|sage|forest|moss|emerald|botanical|mint)\b/, 148, 'botanical green'],
    [/\b(teal|turquoise|aqua)\b/, 192, 'teal'],
    [/\b(purple|violet|plum|lavender)\b/, 302, 'violet'],
    [/\b(pink|magenta|coral|rose)\b/, 350, 'coral-magenta'],
  ];
  for (const [re, deg, label] of hueTargets) {
    if (re.test(text)) {
      const [ac, as] = nudgeHueToward(getAccentHueDeg(next), deg, 0.78);
      next.accent_hue_cos = ac;
      next.accent_hue_sin = as;
      next.accent_chroma = clamp(Math.max(next.accent_chroma, 0.58), 0, 0.96);
      changes.push(`${label} accent`);
      matchedNudge = true;
    }
  }

  // Saturation / vibrance / quiet
  if (hasWord(/\b(vivid|vibrant|neon|saturated|punchy|loud|electric|colorful)\b/) && !hasNegated('neon')) {
    next.accent_chroma = clamp(next.accent_chroma + 0.32, 0, 1);
    next.bg_chroma = clamp(next.bg_chroma + 0.12, 0, 0.85);
    changes.push('more vivid');
    matchedNudge = true;
  } else if (hasWord(/\b(quiet|quieter|muted|monochrome|minimal|calm|restrained|subtle|minimalist)\b/) || hasNegated('neon') || hasNegated('colorful')) {
    next.accent_chroma = clamp(next.accent_chroma - 0.32, 0.08, 1);
    next.bg_chroma = clamp(next.bg_chroma - 0.18, 0.04, 1);
    next.ornament_rules = clamp(next.ornament_rules - 0.28, 0.08, 1);
    next.motion_bounce = clamp(next.motion_bounce - 0.25, 0, 1);
    changes.push('quieter & restrained');
    matchedNudge = true;
  }

  // Typography voice
  if (hasWord(/\b(serif|editorial|literary|book|magazine|newspaper|classic)\b/) && !hasNegated('serif')) {
    next.voice_serif = clamp(next.voice_serif + 0.65, 0, 1);
    next.type_mono = clamp(next.type_mono - 0.45, 0, 1);
    next.ornament_rules = clamp(next.ornament_rules + 0.2, 0, 1);
    changes.push('editorial serif');
    matchedNudge = true;
  }
  if (hasWord(/\b(mono|monospace|terminal|code|technical|typewriter)\b/) && !hasNegated('mono')) {
    next.voice_serif = clamp(next.voice_serif - 0.7, 0, 1);
    next.type_mono = clamp(next.type_mono + 0.7, 0, 1);
    changes.push('monospace voice');
    matchedNudge = true;
  }
  if (hasWord(/\b(sans|modernist|swiss|clean|grotesque)\b/)) {
    next.voice_serif = clamp(next.voice_serif - 0.7, 0, 1);
    next.type_mono = clamp(next.type_mono - 0.55, 0, 1);
    next.type_organic = clamp(next.type_organic - 0.45, 0, 1);
    changes.push('linear sans');
    matchedNudge = true;
  }

  // Organic / playful vs serious / brutalist
  if (hasWord(/\b(playful|soft|softer|organic|friendly|whimsical|rounded|gentle)\b/) && !hasNegated('rounded') && !hasNegated('soft') && !hasNegated('playful')) {
    next.type_organic = clamp(next.type_organic + 0.35, 0, 1);
    next.radius = clamp(next.radius + 0.35, 0, 1);
    next.motion_bounce = clamp(next.motion_bounce + 0.3, 0, 1);
    changes.push('softer & organic');
    matchedNudge = true;
  }
  if (hasWord(/\b(brutalist|sharp|sharper|angular|harsh|raw|heavy|bold|bolder)\b/) || hasNegated('rounded') || hasNegated('soft')) {
    next.radius = clamp(next.radius - 0.45, 0, 1);
    next.border_weight = clamp(next.border_weight + 0.38, 0, 1);
    next.display_weight = clamp(next.display_weight + 0.28, 0, 1);
    next.type_organic = clamp(next.type_organic - 0.35, 0, 1);
    next.elevation = clamp(next.elevation + 0.28, 0, 1);
    changes.push('sharper & bolder');
    matchedNudge = true;
  }
  if (hasWord(/\b(serious|formal|refined|elegant|luxury|hairline|thin|delicate)\b/) && !hasNegated('serious')) {
    next.type_organic = clamp(next.type_organic - 0.38, 0, 1);
    next.display_weight = clamp(next.display_weight - 0.32, 0.06, 1);
    next.motion_bounce = clamp(next.motion_bounce - 0.35, 0, 1);
    changes.push('more refined');
    matchedNudge = true;
  } else if (hasNegated('serious') || hasWord(/\b(quirky|casual|zine|fun)\b/)) {
    next.type_organic = clamp(next.type_organic + 0.42, 0, 1);
    next.motion_bounce = clamp(next.motion_bounce + 0.28, 0, 1);
    changes.push('less serious');
    matchedNudge = true;
  }

  // Layout: spacious / dense / narrow / wide / centered / left
  if (hasWord(/\b(spacious|airy|breathing|gallery|open|roomier|looser)\b/)) {
    next.density = clamp(next.density + 0.3, 0, 1);
    next.tracking_leading = clamp(next.tracking_leading + 0.25, 0, 1);
    changes.push('more spacious');
    matchedNudge = true;
  } else if (hasWord(/\b(dense|tight|tighter|compact|packed|utilitarian)\b/)) {
    next.density = clamp(next.density - 0.3, 0, 1);
    next.tracking_leading = clamp(next.tracking_leading - 0.25, 0, 1);
    changes.push('tighter density');
    matchedNudge = true;
  }
  if (hasWord(/\b(narrow|narrower|poetic|column)\b/)) {
    next.measure = clamp(next.measure - 0.35, 0, 1);
    changes.push('narrower measure');
    matchedNudge = true;
  } else if (hasWord(/\b(wide|wider|spread|broad)\b/)) {
    next.measure = clamp(next.measure + 0.35, 0, 1);
    changes.push('wider measure');
    matchedNudge = true;
  }
  if (hasWord(/\b(center|centered|ceremonial|symmetrical)\b/)) {
    next.alignment = 0.94;
    changes.push('centered alignment');
    matchedNudge = true;
  } else if (hasWord(/\b(left|grid|aligned left|structured)\b/)) {
    next.alignment = 0.04;
    changes.push('left grid');
    matchedNudge = true;
  } else if (hasWord(/\b(offset|asymmetric|staggered)\b/)) {
    next.alignment = 0.48;
    changes.push('editorial offset');
    matchedNudge = true;
  }

  // Texture & Motion
  if (hasWord(/\b(grain|grainy|tactile|textured|paper|film|analog|vintage|retro)\b/) && !hasNegated('grain')) {
    next.surface_grain = clamp(next.surface_grain + 0.35, 0, 1);
    changes.push('tactile grain');
    matchedNudge = true;
  } else if (hasWord(/\b(smooth|flat|crisp digital|glassy)\b/) || hasNegated('grain')) {
    next.surface_grain = clamp(next.surface_grain - 0.35, 0, 1);
    changes.push('smoother surface');
    matchedNudge = true;
  }
  if (hasWord(/\b(slower|slow|meditative|dreamy|liquid|languid)\b/)) {
    next.motion_tempo = clamp(next.motion_tempo - 0.35, 0.05, 1);
    next.motion_bounce = clamp(next.motion_bounce - 0.2, 0, 1);
    changes.push('slower drift');
    matchedNudge = true;
  } else if (hasWord(/\b(faster|fast|snappy|crisp|kinetic|zippy)\b/)) {
    next.motion_tempo = clamp(next.motion_tempo + 0.35, 0, 1);
    changes.push('snappier motion');
    matchedNudge = true;
  }
  if (hasWord(/\b(bouncy|springy|elastic|lively)\b/)) {
    next.motion_bounce = clamp(next.motion_bounce + 0.38, 0, 1);
    changes.push('more bounce');
    matchedNudge = true;
  }

  // Architecture, Typography Width/Contrast/Style, Surface Pattern, Card Material, Accent Dominance
  if (hasWord(/\b(broadsheet|swiss grid|newspaper grid|structured grid)\b/)) {
    next.layout_structure = 0.92;
    changes.push('Swiss broadsheet');
    matchedNudge = true;
  } else if (hasWord(/\b(two[- ]column|split|asymmetric|spread)\b/)) {
    next.layout_structure = 0.56;
    changes.push('two-column spread');
    matchedNudge = true;
  } else if (hasWord(/\b(single[- ]column|monograph|essay column)\b/)) {
    next.layout_structure = 0.06;
    changes.push('single column');
    matchedNudge = true;
  }

  if (hasWord(/\b(condensed|narrow type|tall headlines|poster type)\b/)) {
    next.type_width = 0.12;
    changes.push('condensed type');
    matchedNudge = true;
  } else if (hasWord(/\b(extended|wide type|stretched|sci-fi display)\b/)) {
    next.type_width = 0.92;
    changes.push('extended type');
    matchedNudge = true;
  }

  if (hasWord(/\b(paired fonts|editorial pairing|contrasting fonts)\b/)) {
    next.type_contrast = 0.85;
    changes.push('paired fonts');
    matchedNudge = true;
  }

  if (hasWord(/\b(uppercase|all caps|caps)\b/)) {
    next.display_style = -0.85;
    changes.push('uppercase display');
    matchedNudge = true;
  } else if (hasWord(/\b(italic|italics|slanted)\b/)) {
    next.display_style = 0.82;
    changes.push('italic display');
    matchedNudge = true;
  }

  if (hasWord(/\b(blueprint|grid paper|drafting grid|graph paper)\b/)) {
    next.surface_pattern = -0.85;
    changes.push('drafting grid');
    matchedNudge = true;
  } else if (hasWord(/\b(vignette|studio wash|atmospheric|candlelit)\b/)) {
    next.surface_pattern = 0.78;
    changes.push('studio wash');
    matchedNudge = true;
  }

  if (hasWord(/\b(flush|borderless card|magazine rules)\b/)) {
    next.card_material = 0.08;
    changes.push('flush editorial');
    matchedNudge = true;
  } else if (hasWord(/\b(placard|framed card|boxed header)\b/)) {
    next.card_material = 0.92;
    changes.push('framed placard');
    matchedNudge = true;
  }

  if (hasWord(/\b(chromatic|bauhaus|bold accent|poster framing)\b/)) {
    next.accent_dominance = 0.9;
    changes.push('chromatic framing');
    matchedNudge = true;
  }

  // 2. If a Golden Anchor matched strongly and prompt isn't purely a single-axis nudge, blend/jump to anchor
  if (bestAnchor && bestScore >= 4 && (!matchedNudge || words.length >= 3)) {
    const base = cloneGenome(bestAnchor.genome);
    if (variationSeed > 0) {
      const rand = hashSeed(text, variationSeed);
      const [ac, as] = degToUnit(getAccentHueDeg(base) + (rand() - 0.5) * 44);
      base.accent_hue_cos = ac;
      base.accent_hue_sin = as;
      base.density = clamp(base.density + (rand() - 0.5) * 0.16, 0, 1);
      base.type_organic = clamp(base.type_organic + (rand() - 0.5) * 0.16, 0, 1);
      base.radius = clamp(base.radius + (rand() - 0.5) * 0.16, 0, 1);
    }
    return {
      genome: clampGenome(base),
      mode: variationSeed > 0 ? 'variation' : 'anchor',
      summary: `Anchor · ${bestAnchor.name}${variationSeed > 0 ? ` (var ${variationSeed})` : ''}`,
    };
  }

  // 3. Apply subtle seed variation if user explicitly re-rolls
  if (matchedNudge) {
    if (variationSeed > 0) {
      const rand = hashSeed(text, variationSeed);
      const [ac, as] = degToUnit(getAccentHueDeg(next) + (rand() - 0.5) * 32);
      next.accent_hue_cos = ac;
      next.accent_hue_sin = as;
      next.density = clamp(next.density + (rand() - 0.5) * 0.12, 0, 1);
      next.elevation = clamp(next.elevation + (rand() - 0.5) * 0.14, 0, 1);
    }
    return {
      genome: clampGenome(next),
      mode: variationSeed > 0 ? 'variation' : 'nudge',
      summary: `Nudge · ${changes.slice(0, 3).join(', ')}`,
    };
  }

  // 4. Fallback deterministic poetic hash drift so any arbitrary prompt still responds smoothly in Part 1
  const rand = hashSeed(text, variationSeed + 1);
  const pick = GOLDEN_ANCHORS[Math.floor(rand() * GOLDEN_ANCHORS.length)];
  const blended = cloneGenome(current);
  const mix = 0.62;
  blended.polarity = lerp(current.polarity, pick.genome.polarity, mix);
  blended.ground_depth = lerp(current.ground_depth, pick.genome.ground_depth, mix);
  const [bc, bs] = nudgeHueToward(getBgHueDeg(current), rand() * 360, 0.55);
  const [ac, as] = nudgeHueToward(getAccentHueDeg(current), rand() * 360, 0.72);
  blended.bg_hue_cos = bc;
  blended.bg_hue_sin = bs;
  blended.accent_hue_cos = ac;
  blended.accent_hue_sin = as;
  blended.bg_chroma = lerp(current.bg_chroma, pick.genome.bg_chroma, mix);
  blended.accent_chroma = lerp(current.accent_chroma, pick.genome.accent_chroma, mix);
  blended.voice_serif = lerp(current.voice_serif, pick.genome.voice_serif, mix);
  blended.type_mono = lerp(current.type_mono, pick.genome.type_mono, mix);
  blended.type_organic = lerp(current.type_organic, pick.genome.type_organic, mix);
  blended.display_weight = lerp(current.display_weight, pick.genome.display_weight, mix);
  blended.radius = lerp(current.radius, pick.genome.radius, mix);
  blended.density = lerp(current.density, pick.genome.density, mix);
  blended.alignment = lerp(current.alignment, pick.genome.alignment, mix);

  return {
    genome: clampGenome(blended),
    mode: 'variation',
    summary: `Preview drift (WebGPU model lands in Part 3)`,
  };
}
