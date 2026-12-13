import schema from '../../../schema/genome.json';
import { CambiumGenome, GENOME_KEYS, clamp } from './genome';

const groups: Record<string, string> = {
  color: 'color', colors: 'color', colour: 'color', colours: 'color', palette: 'color',
  typography: 'type', type: 'type', fonts: 'type', font: 'type', typeface: 'type',
  motion: 'motion', animation: 'motion', animations: 'motion', transitions: 'motion',
  layout: 'layout', 'page layout': 'layout', geometry: 'geometry', shapes: 'geometry',
};
const noun = `(?:${Object.keys(groups).join('|')})`;
const lock = new RegExp(
  `(?:^|[,;]|\\b(?:and|but)\\s+)\\s*(?:please\\s+)?` +
  `(?:keep|preserve|retain|leave|don['’]t change|do not change)\\s+(?:(?:my|the|our|current)\\s+)*` +
  `(${noun}(?:\\s+(?:and|&)\\s+(?:the\\s+)?${noun})*)` +
  `(?:\\s+(?:intact|alone|unchanged|fixed|the same|(?:exactly )?as (?:it is|they are|is)))?` +
  `(?=\\s*(?:[,;.!]|$|\\b(?:but|and|while)\\b))`, 'gi'
);
// Split independent instructions, not e.g. “black and white” or “serif and sans”.
const editBoundary = /\s*(?:[;+]|,\s*(?:and\s+)?|\band\s+(?=(?:add|remove|make|set|turn|give|switch|go|use|change|increase|decrease|slow|speed|round|sharpen|soften|more|less|move|reduce|tighten|loosen|boost|darken|lighten)\b))\s*/i;

export interface EditPlan {
  clauses: string[];
  protectedIndices: number[];
}

export function planEdits(prompt: string): EditPlan {
  const locked = new Set<string>();
  const rest = prompt.replace(lock, (_, names: string) => {
    for (const name of names.toLowerCase().split(/\s+(?:and|&)\s+(?:the\s+)?/)) locked.add(groups[name]);
    return ' ';
  });
  if (!locked.size) return { clauses: [prompt], protectedIndices: [] };
  const edit = rest.trim().replace(/^(?:[,;.!]\s*|(?:but|and|while|just)\s+)+|[,;.!]+$/gi, '').trim();
  // In typography “fixed width” means monospace, not the separate glyph stretch axis.
  const parts = edit.split(editBoundary).filter(Boolean).map(part =>
    part.replace(/\bfixed[- ](?:width|pitch)\s+(?:type|typeface|fonts?|typography)\b/gi, 'monospace')
  );
  // Bound extra encoder work. Keep long requests intact rather than dropping their tail.
  const clauses = parts.length > 3 ? [edit] : parts;
  const protectedIndices = schema.fields.filter(f => locked.has(f.group)).map(f => f.index);
  return { clauses, protectedIndices };
}

// Only unambiguous directed, non-circular axes. Never infer direction from a style adjective alone.
const directions: [keyof CambiumGenome, RegExp, RegExp][] = [
  ['radius', /\b(?:round(?:er)?(?: off)? (?:the )?corners|corners rounder)\b/i,
    /\b(?:sharp(?:en|er) (?:the )?corners|corners sharper|square off (?:the )?corners)\b/i],
  ['motion_tempo', /\b(?:speed up (?:the )?|faster )(?:animations?|transitions?|motion)\b/i,
    /\b(?:slow (?:down )?(?:the )?|slower )(?:animations?|transitions?|motion)\b/i],
  ['display_weight', /\b(?:heavier (?:headlines|titles)|(?:headlines|titles) heavier)\b/i,
    /\b(?:lighter (?:headlines|titles)|(?:headlines|titles) lighter)\b/i],
  ['density', /\b(?:more (?:whitespace|breathing room)|roomier layout)\b/i,
    /\b(?:less whitespace|denser layout|tighter spacing)\b/i],
];

export function constrainEdit(plan: EditPlan, base: CambiumGenome, result: CambiumGenome, gate?: Float32Array) {
  if (!plan.protectedIndices.length) return;
  // Reflect a reversed proposal; don't invent movement or set a minimum to pass a metric.
  // A group lock always wins. Skip ambiguous, negated and conflicting instructions.
  const text = plan.clauses.join(', ');
  if (!/\b(?:not|never|without|avoid|less than|no|don['’]t)\b/i.test(text)) {
    for (const [key, increase, decrease] of directions) {
      const up = increase.test(text);
      if (up === decrease.test(text)) continue;
      const delta = result[key] - base[key];
      if (up ? delta < 0 : delta > 0) result[key] = clamp(base[key] - delta, 0, 1);
    }
  }
  for (const i of plan.protectedIndices) {
    const key = GENOME_KEYS[i];
    result[key] = base[key];
    if (gate) gate[i] = 0;
  }
}
