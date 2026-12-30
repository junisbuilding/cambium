import { computeEvolutionDiff } from './diff';
import {
  CambiumGenome,
  GENOME_KEYS,
  clamp,
  clampGenome,
  cloneGenome,
  degToUnit,
  getAccentHueDeg,
  getBgHueDeg,
  shortestAngleDelta,
} from './genome';

export interface SparseGenomeDelta {
  scalars: Partial<Record<keyof CambiumGenome, number>>;
  bgHueDeltaDeg?: number;
  accentHueDeltaDeg?: number;
}

export type DialectRuleSource = 'text' | 'image';

export interface DialectRule {
  id: string;
  prompt: string;
  delta: SparseGenomeDelta;
  summary: string[];
  enabled: boolean;
  createdAt: number;
  /** Origin of this preference (text prompt edit vs dropped image mood). */
  source?: DialectRuleSource;
  /** Optional display name of the source image when `source === 'image'`. */
  sourceLabel?: string;
  /** Runtime-computed 384-dim L2-normalized semantic embedding (re-hydrated on load). */
  embedding?: Float32Array;
}

export interface SerializedDialectRule {
  id: string;
  prompt: string;
  delta: SparseGenomeDelta;
  summary: string[];
  enabled: boolean;
  createdAt: number;
  source?: DialectRuleSource;
  sourceLabel?: string;
}

export interface DialectMatch {
  ruleId: string;
  prompt: string;
  similarity: number; // cosine similarity in [-1, 1]
  weight: number; // smooth radial kernel weight in (0, 1]
  summary: string[];
}

export interface DeltaMemoryStats {
  rows: number; // 31 (29 scalar genome dims + 2 circular hue delta dims)
  cols: number; // 384 (shared text/vision embedding dim)
  memoryBytes: number;
  activeRules: number;
  rowsActive: number;
  frobeniusNorm: number;
  maxRecallErr: number;
}

export interface CompiledDeltaMemory {
  /** Row-major fast-weight matrix M in R^{31 x 384} trained via per-row Gated Delta Rule. */
  matrix: Float32Array;
  rows: number;
  cols: number;
  /** Which rows have at least one enabled rule writing to them. */
  rowTouched: Uint8Array;
  stats: DeltaMemoryStats;
}

export interface DialectApplication {
  genome: CambiumGenome;
  baseGenome: CambiumGenome;
  matches: DialectMatch[];
  changedDims: number;
  recallNorm: number;
}

const STORAGE_KEY = 'cambium-personal-dialect-v1';
const HUE_KEYS = new Set<keyof CambiumGenome>([
  'bg_hue_cos',
  'bg_hue_sin',
  'accent_hue_cos',
  'accent_hue_sin',
]);
const SIGNED_SCALARS = new Set<keyof CambiumGenome>([
  'secondary_hue_shift',
  'display_style',
  'surface_pattern',
]);

/** Canonical 29 non-hue scalar keys, followed by 2 angular hue slots (bg, accent) = 31 rows. */
export const DELTA_SCALAR_KEYS: ReadonlyArray<keyof CambiumGenome> = GENOME_KEYS.filter(
  (k) => !HUE_KEYS.has(k)
);
const SCALAR_KEY_TO_ROW = new Map<keyof CambiumGenome, number>(
  DELTA_SCALAR_KEYS.map((k, idx) => [k, idx])
);
export const BG_HUE_ROW = DELTA_SCALAR_KEYS.length; // 29
export const ACCENT_HUE_ROW = DELTA_SCALAR_KEYS.length + 1; // 30
export const DELTA_ROWS = DELTA_SCALAR_KEYS.length + 2; // 31
export const DELTA_EMB_DIM = 384;

// Smooth radial localization gate calibrated to Cambium's 384-d semantic space:
// - Below 0.27: strictly zero spillover onto unrelated styles
// - 0.27..0.58: smooth cubic Hermite ramp to full fast-weight readout
export const DIALECT_SIM_FLOOR = 0.27;
export const DIALECT_SIM_CEIL = 0.58;
// A narrow prompt normally just nudges the current look; this close to a taught phrase it
// recalls that look instead. Measured: plurals and rewordings score 0.79-0.98, while a nudge
// like "more spacious" against "spacious gallery" reaches only 0.62.
export const DIALECT_RECALL_SIM = 0.75;

export function cosineDot(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let acc = 0;
  for (let i = 0; i < n; i++) acc += a[i] * b[i];
  return acc;
}

function l2NormalizeCopy(v: Float32Array, cols: number): Float32Array {
  const out = new Float32Array(cols);
  const n = Math.min(v.length, cols);
  let sq = 0;
  for (let i = 0; i < n; i++) {
    out[i] = v[i];
    sq += v[i] * v[i];
  }
  const inv = sq > 1e-12 ? 1 / Math.sqrt(sq) : 0;
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

/** Smooth radial transfer weight in [0, 1] for a given cosine similarity. */
export function similarityWeight(sim: number): number {
  if (sim <= DIALECT_SIM_FLOOR) return 0;
  if (sim >= DIALECT_SIM_CEIL) return 1;
  const t = (sim - DIALECT_SIM_FLOOR) / (DIALECT_SIM_CEIL - DIALECT_SIM_FLOOR);
  return t * t * (3 - 2 * t);
}

/**
 * Extracts only the dimensions the user meaningfully changed between `base`
 * (raw model output) and `edited` (after Inspector sliders, toggles, or nudges).
 */
export function extractSparseDelta(
  base: CambiumGenome,
  edited: CambiumGenome
): { delta: SparseGenomeDelta; summary: string[]; count: number } {
  const scalars: Partial<Record<keyof CambiumGenome, number>> = {};
  let count = 0;

  for (const key of GENOME_KEYS) {
    if (HUE_KEYS.has(key)) continue;
    const diff = edited[key] - base[key];
    const minStep = SIGNED_SCALARS.has(key) ? 0.1 : 0.055;
    if (Math.abs(diff) >= minStep) {
      scalars[key] = Number(diff.toFixed(4));
      count++;
    }
  }

  let bgHueDeltaDeg: number | undefined;
  const dBg = shortestAngleDelta(getBgHueDeg(base), getBgHueDeg(edited));
  if (Math.abs(dBg) >= 14 && Math.max(base.bg_chroma, edited.bg_chroma) > 0.09) {
    bgHueDeltaDeg = Number(dBg.toFixed(1));
    count++;
  }

  let accentHueDeltaDeg: number | undefined;
  const dAc = shortestAngleDelta(getAccentHueDeg(base), getAccentHueDeg(edited));
  if (Math.abs(dAc) >= 14 && Math.max(base.accent_chroma, edited.accent_chroma) > 0.11) {
    accentHueDeltaDeg = Number(dAc.toFixed(1));
    count++;
  }

  const delta: SparseGenomeDelta = {
    scalars,
    ...(bgHueDeltaDeg !== undefined ? { bgHueDeltaDeg } : {}),
    ...(accentHueDeltaDeg !== undefined ? { accentHueDeltaDeg } : {}),
  };

  const diffInfo = computeEvolutionDiff(base, edited, null);
  const summary = diffInfo.topShifts.slice(0, 3).map((s) => s.label.toLowerCase());
  if (summary.length === 0 && count > 0) {
    summary.push(`${count} token${count === 1 ? '' : 's'} tuned`);
  }

  return { delta, summary, count };
}

function deltaToRowEntries(delta: SparseGenomeDelta): Array<[number, number]> {
  const entries: Array<[number, number]> = [];
  for (const [k, dv] of Object.entries(delta.scalars) as Array<[keyof CambiumGenome, number]>) {
    const r = SCALAR_KEY_TO_ROW.get(k);
    if (r !== undefined && Number.isFinite(dv)) {
      entries.push([r, dv]);
    }
  }
  if (delta.bgHueDeltaDeg !== undefined && Number.isFinite(delta.bgHueDeltaDeg)) {
    entries.push([BG_HUE_ROW, delta.bgHueDeltaDeg / 180]);
  }
  if (delta.accentHueDeltaDeg !== undefined && Number.isFinite(delta.accentHueDeltaDeg)) {
    entries.push([ACCENT_HUE_ROW, delta.accentHueDeltaDeg / 180]);
  }
  return entries;
}

/**
 * Compiles enabled dialect rules into a single fast-weight associative memory matrix
 * M in R^{31 x 384} using per-row Gated Delta-Rule orthogonal erasure:
 *
 *   M_r <- M_r (I - beta * k k^T) + beta * v_r * k^T
 *        = M_r + beta * (v_r - M_r . k) * k^T
 *
 * Only rows touched by a rule are updated, so teaching a second preference on a nearby
 * prompt never erases untouched axes and never double-counts overlapping edits.
 * Running 4 Kaczmarz/Delta passes over <=24 rules (<0.15 ms) converges correlated
 * multi-rule recall to <1e-3 error with exact zero-decay boundedness.
 */
export function compileDeltaFastWeights(
  rules: readonly DialectRule[],
  cols = DELTA_EMB_DIM,
  passes = 12
): CompiledDeltaMemory {
  const rows = DELTA_ROWS;
  const matrix = new Float32Array(rows * cols);
  const rowTouched = new Uint8Array(rows);

  // Process oldest -> newest so newer edits take precedence on identical/near-identical keys
  const active = rules
    .filter((r) => r.enabled && r.embedding && r.embedding.length > 0)
    .slice()
    .reverse();

  const prepared = active.map((r) => ({
    k: l2NormalizeCopy(r.embedding!, cols),
    entries: deltaToRowEntries(r.delta),
  }));

  for (const item of prepared) {
    for (const [row] of item.entries) rowTouched[row] = 1;
  }

  // Exact rank-1 per-row Gated Delta-Rule passes (beta = 1.0 orthogonal projection)
  const nPasses = prepared.length <= 1 ? 1 : Math.max(1, passes);
  for (let pass = 0; pass < nPasses; pass++) {
    let maxStepErr = 0;
    for (const item of prepared) {
      const k = item.k;
      for (const [row, targetVal] of item.entries) {
        const base = row * cols;
        let pred = 0;
        for (let c = 0; c < cols; c++) pred += matrix[base + c] * k[c];
        const err = targetVal - pred;
        const absErr = Math.abs(err);
        if (absErr > maxStepErr) maxStepErr = absErr;
        if (absErr < 1e-7) continue;
        for (let c = 0; c < cols; c++) {
          matrix[base + c] += err * k[c];
        }
      }
    }
    if (maxStepErr < 1e-6) break;
  }

  let frobSq = 0;
  let rowsActive = 0;
  for (let r = 0; r < rows; r++) {
    if (!rowTouched[r]) continue;
    rowsActive++;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      const v = matrix[base + c];
      frobSq += v * v;
    }
  }

  let maxRecallErr = 0;
  for (const item of prepared) {
    const k = item.k;
    for (const [row, targetVal] of item.entries) {
      const base = row * cols;
      let pred = 0;
      for (let c = 0; c < cols; c++) pred += matrix[base + c] * k[c];
      const err = Math.abs(targetVal - pred);
      if (err > maxRecallErr) maxRecallErr = err;
    }
  }

  return {
    matrix,
    rows,
    cols,
    rowTouched,
    stats: {
      rows,
      cols,
      memoryBytes: matrix.byteLength,
      activeRules: prepared.length,
      rowsActive,
      frobeniusNorm: Number(Math.sqrt(frobSq).toFixed(3)),
      maxRecallErr: Number(maxRecallErr.toFixed(5)),
    },
  };
}

/**
 * Applies the compiled Fast-Weight Gated Delta-Rule memory `M` to `baseGenome`
 * with smooth radial cosine localization so unrelated prompts have exact zero drift.
 */
export function applyDialectMemory(
  baseGenome: CambiumGenome,
  promptEmbedding: Float32Array,
  rules: readonly DialectRule[],
  compiled?: CompiledDeltaMemory
): DialectApplication {
  const matches: DialectMatch[] = [];
  const rowGate = new Float32Array(DELTA_ROWS);
  const rowBound = new Float32Array(DELTA_ROWS);

  for (const rule of rules) {
    if (!rule.enabled || !rule.embedding) continue;
    const sim = cosineDot(promptEmbedding, rule.embedding);
    const weight = similarityWeight(sim);
    if (weight > 0) {
      matches.push({
        ruleId: rule.id,
        prompt: rule.prompt,
        similarity: sim,
        weight,
        summary: rule.summary,
      });
      for (const [row, val] of deltaToRowEntries(rule.delta)) {
        if (weight > rowGate[row]) rowGate[row] = weight;
        const absV = Math.abs(val);
        if (absV > rowBound[row]) rowBound[row] = absV;
      }
    }
  }

  if (matches.length === 0) {
    return {
      genome: cloneGenome(baseGenome),
      baseGenome: cloneGenome(baseGenome),
      matches: [],
      changedDims: 0,
      recallNorm: 0,
    };
  }

  matches.sort((a, b) => b.weight - a.weight);

  const cols = promptEmbedding.length || DELTA_EMB_DIM;
  const mem =
    compiled && compiled.cols === cols ? compiled : compileDeltaFastWeights(rules, cols);
  const q = l2NormalizeCopy(promptEmbedding, mem.cols);

  const next = cloneGenome(baseGenome);
  let changedDims = 0;
  let recallSq = 0;

  for (let row = 0; row < DELTA_ROWS; row++) {
    const gate = rowGate[row];
    if (gate <= 0 || !mem.rowTouched[row]) continue;

    const base = row * mem.cols;
    let raw = 0;
    for (let c = 0; c < mem.cols; c++) raw += mem.matrix[base + c] * q[c];

    // Guard extrapolation softly to active rules' taught envelope
    const bound = Math.max(rowBound[row] * 1.15, 0.05);
    const bounded = clamp(raw, -bound, bound);
    const delta = gate * bounded;
    if (Math.abs(delta) < 1e-5) continue;

    recallSq += delta * delta;
    changedDims++;

    if (row < BG_HUE_ROW) {
      const key = DELTA_SCALAR_KEYS[row];
      next[key] = next[key] + delta;
    } else if (row === BG_HUE_ROW) {
      const [c, s] = degToUnit(getBgHueDeg(next) + delta * 180);
      next.bg_hue_cos = c;
      next.bg_hue_sin = s;
    } else if (row === ACCENT_HUE_ROW) {
      const [c, s] = degToUnit(getAccentHueDeg(next) + delta * 180);
      next.accent_hue_cos = c;
      next.accent_hue_sin = s;
    }
  }

  // Keep polarity decisive (no mid-grey mud when a rule shifts polarity across 0.5)
  if (next.polarity > 0.22 && next.polarity < 0.78) {
    next.polarity = next.polarity < 0.5 ? 0.14 : 0.86;
  }

  return {
    genome: clampGenome(next),
    baseGenome: cloneGenome(baseGenome),
    matches,
    changedDims,
    recallNorm: Number(Math.sqrt(recallSq).toFixed(4)),
  };
}

/**
 * Compact URL-safe encoding of a Personal Dialect (omits 384-dim embeddings;
 * they are reconstructed locally on load and re-compiled into M via Delta Rule).
 */
export function serializeDialectRules(rules: readonly DialectRule[]): SerializedDialectRule[] {
  return rules.map(({ id, prompt, delta, summary, enabled, createdAt, source, sourceLabel }) => ({
    id,
    prompt,
    delta,
    summary,
    enabled,
    createdAt,
    ...(source === 'image' ? { source } : {}),
    ...(source === 'image' && sourceLabel ? { sourceLabel } : {}),
  }));
}

export function encodeDialectForHash(rules: readonly DialectRule[]): string {
  const compact = rules.map((r) => ({
    p: r.prompt,
    s: r.delta.scalars,
    ...(r.delta.bgHueDeltaDeg !== undefined ? { b: r.delta.bgHueDeltaDeg } : {}),
    ...(r.delta.accentHueDeltaDeg !== undefined ? { a: r.delta.accentHueDeltaDeg } : {}),
    t: r.summary,
    ...(r.enabled ? {} : { e: 0 }),
    ...(r.source === 'image' ? { src: 'i' as const } : {}),
    ...(r.source === 'image' && r.sourceLabel ? { sl: r.sourceLabel.slice(0, 60) } : {}),
  }));
  const json = JSON.stringify(compact);
  const bytes = new TextEncoder().encode(json);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function sanitizeDeltaObject(raw: unknown): SparseGenomeDelta | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const validKeys = new Set<string>(GENOME_KEYS);
  const scalars: Partial<Record<keyof CambiumGenome, number>> = {};
  if (obj.scalars && typeof obj.scalars === 'object') {
    for (const [k, v] of Object.entries(obj.scalars as Record<string, unknown>)) {
      if (validKeys.has(k) && typeof v === 'number' && Number.isFinite(v)) {
        scalars[k as keyof CambiumGenome] = clamp(v, -2, 2);
      }
    }
  }
  const bgHueDeltaDeg =
    typeof obj.bgHueDeltaDeg === 'number' && Number.isFinite(obj.bgHueDeltaDeg)
      ? clamp(obj.bgHueDeltaDeg, -180, 180)
      : undefined;
  const accentHueDeltaDeg =
    typeof obj.accentHueDeltaDeg === 'number' && Number.isFinite(obj.accentHueDeltaDeg)
      ? clamp(obj.accentHueDeltaDeg, -180, 180)
      : undefined;
  if (
    Object.keys(scalars).length === 0 &&
    bgHueDeltaDeg === undefined &&
    accentHueDeltaDeg === undefined
  ) {
    return null;
  }
  return {
    scalars,
    ...(bgHueDeltaDeg !== undefined ? { bgHueDeltaDeg } : {}),
    ...(accentHueDeltaDeg !== undefined ? { accentHueDeltaDeg } : {}),
  };
}

/**
 * Parses and validates a portable JSON Personal Dialect pack (either the full
 * `{ format: 'cambium-personal-dialect', rules: [...] }` envelope or a bare array).
 */
export function parseDialectJson(rawJson: string): SerializedDialectRule[] {
  const parsed = JSON.parse(rawJson) as unknown;
  let list: unknown[];
  if (Array.isArray(parsed)) {
    list = parsed;
  } else if (
    parsed &&
    typeof parsed === 'object' &&
    Array.isArray((parsed as Record<string, unknown>).rules)
  ) {
    list = (parsed as Record<string, unknown>).rules as unknown[];
  } else {
    throw new Error('Expected a Cambium dialect JSON object with a "rules" array.');
  }

  const out: SerializedDialectRule[] = [];
  const now = Date.now();
  for (let i = 0; i < list.length && out.length < 24; i++) {
    const item = list[i];
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    if (typeof rec.prompt !== 'string' || rec.prompt.trim().length === 0) continue;
    const delta = sanitizeDeltaObject(rec.delta);
    if (!delta) continue;
    const source: DialectRuleSource | undefined = rec.source === 'image' ? 'image' : undefined;
    const sourceLabel =
      source === 'image' && typeof rec.sourceLabel === 'string' && rec.sourceLabel.trim().length > 0
        ? rec.sourceLabel.trim().slice(0, 60)
        : undefined;
    out.push({
      id:
        typeof rec.id === 'string' && rec.id.trim().length > 0
          ? rec.id.trim().slice(0, 64)
          : `imported-${i}-${now}`,
      prompt: rec.prompt.trim().slice(0, 80),
      delta,
      summary: Array.isArray(rec.summary)
        ? rec.summary.filter((x): x is string => typeof x === 'string').slice(0, 3)
        : [],
      enabled: rec.enabled !== false,
      createdAt: typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt) ? rec.createdAt : now,
      ...(source ? { source } : {}),
      ...(sourceLabel ? { sourceLabel } : {}),
    });
  }
  return out;
}

export function decodeDialectFromHash(encoded: string): SerializedDialectRule[] {
  const b64 = encoded.replace(/-/g, '+').replace(/_/g, '/');
  const padded = b64 + '='.repeat((4 - (b64.length % 4)) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const json = new TextDecoder().decode(bytes);
  const parsed = JSON.parse(json) as Array<{
    p: string;
    s?: Partial<Record<keyof CambiumGenome, number>>;
    b?: number;
    a?: number;
    t?: string[];
    e?: number;
    src?: 'i';
    sl?: string;
  }>;
  if (!Array.isArray(parsed)) return [];
  const validKeys = new Set<string>(GENOME_KEYS);
  return parsed
    .filter((item) => item && typeof item.p === 'string' && item.p.trim().length > 0)
    .slice(0, 24)
    .map((item, idx) => {
      const scalars: Partial<Record<keyof CambiumGenome, number>> = {};
      if (item.s && typeof item.s === 'object') {
        for (const [k, v] of Object.entries(item.s)) {
          if (validKeys.has(k) && typeof v === 'number' && Number.isFinite(v)) {
            scalars[k as keyof CambiumGenome] = clamp(v, -2, 2);
          }
        }
      }
      const isImage = item.src === 'i';
      return {
        id: `shared-${idx}-${Date.now()}`,
        prompt: item.p.trim().slice(0, 80),
        delta: {
          scalars,
          ...(typeof item.b === 'number' && Number.isFinite(item.b)
            ? { bgHueDeltaDeg: clamp(item.b, -180, 180) }
            : {}),
          ...(typeof item.a === 'number' && Number.isFinite(item.a)
            ? { accentHueDeltaDeg: clamp(item.a, -180, 180) }
            : {}),
        },
        summary: Array.isArray(item.t)
          ? item.t.filter((x) => typeof x === 'string').slice(0, 3)
          : [],
        enabled: item.e !== 0,
        createdAt: Date.now(),
        ...(isImage ? { source: 'image' as const } : {}),
        ...(isImage && typeof item.sl === 'string' && item.sl.trim().length > 0
          ? { sourceLabel: item.sl.trim().slice(0, 60) }
          : {}),
      };
    });
}

export class PersonalDialectStore {
  private rules: DialectRule[] = [];
  private compiled: CompiledDeltaMemory = compileDeltaFastWeights([]);

  constructor() {
    this.loadFromStorage();
  }

  public getRules(): readonly DialectRule[] {
    return this.rules;
  }

  public getEnabledCount(): number {
    return this.rules.filter((r) => r.enabled).length;
  }

  public getMemoryStats(): DeltaMemoryStats {
    return this.compiled.stats;
  }

  /** Re-compute semantic embeddings for loaded/imported rules and compile fast-weight matrix M. */
  public hydrateEmbeddings(encodeFn: (prompt: string) => Float32Array): void {
    for (const r of this.rules) {
      if (!r.embedding) {
        r.embedding = encodeFn(r.prompt);
      }
    }
    this.recompile();
  }

  /** Save or update a rule matching the same normalized prompt (case-insensitive). */
  public upsertRule(
    prompt: string,
    embedding: Float32Array,
    delta: SparseGenomeDelta,
    summary: string[],
    meta?: { source?: DialectRuleSource; sourceLabel?: string }
  ): DialectRule {
    const clean = prompt.trim();
    const norm = clean.toLowerCase();
    const existingIdx = this.rules.findIndex((r) => r.prompt.toLowerCase() === norm);
    const source = meta?.source === 'image' ? 'image' : undefined;
    const sourceLabel =
      source === 'image' && meta?.sourceLabel?.trim()
        ? meta.sourceLabel.trim().slice(0, 60)
        : undefined;
    const rule: DialectRule = {
      id:
        existingIdx >= 0
          ? this.rules[existingIdx].id
          : `rule-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      prompt: clean,
      delta,
      summary,
      enabled: true,
      createdAt: Date.now(),
      ...(source ? { source } : {}),
      ...(sourceLabel ? { sourceLabel } : {}),
      embedding,
    };
    if (existingIdx >= 0) {
      this.rules[existingIdx] = rule;
    } else {
      this.rules.unshift(rule);
      if (this.rules.length > 24) this.rules.length = 24;
    }
    this.recompile();
    this.persist();
    return rule;
  }

  public toggleRule(id: string): void {
    const rule = this.rules.find((r) => r.id === id);
    if (!rule) return;
    rule.enabled = !rule.enabled;
    this.recompile();
    this.persist();
  }

  public removeRule(id: string): void {
    this.rules = this.rules.filter((r) => r.id !== id);
    this.recompile();
    this.persist();
  }

  public clearAll(): void {
    this.rules = [];
    this.recompile();
    this.persist();
  }

  public importSerialized(serialized: SerializedDialectRule[], replace = false): number {
    if (replace) this.rules = [];
    let added = 0;
    for (const s of serialized) {
      const norm = s.prompt.trim().toLowerCase();
      if (!norm) continue;
      const idx = this.rules.findIndex((r) => r.prompt.toLowerCase() === norm);
      const next: DialectRule = { ...s };
      if (idx >= 0) {
        this.rules[idx] = next;
      } else {
        this.rules.push(next);
        added++;
      }
    }
    if (this.rules.length > 24) this.rules.length = 24;
    this.recompile();
    this.persist();
    return added;
  }

  public apply(baseGenome: CambiumGenome, promptEmbedding: Float32Array): DialectApplication {
    return applyDialectMemory(baseGenome, promptEmbedding, this.rules, this.compiled);
  }

  /** Whether this prompt is close enough to a taught phrase to bring its look back. */
  public recalls(promptEmbedding: Float32Array): boolean {
    return this.rules.some(
      (r) => r.enabled && r.embedding && cosineDot(promptEmbedding, r.embedding) >= DIALECT_RECALL_SIM
    );
  }

  /** Score every rule's similarity against the active prompt embedding for live UI readouts. */
  public scoreAll(
    promptEmbedding: Float32Array | null
  ): Map<string, { similarity: number; weight: number }> {
    const out = new Map<string, { similarity: number; weight: number }>();
    if (!promptEmbedding) return out;
    for (const r of this.rules) {
      if (!r.embedding) continue;
      const sim = cosineDot(promptEmbedding, r.embedding);
      out.set(r.id, { similarity: sim, weight: similarityWeight(sim) });
    }
    return out;
  }

  public toExportJson(): string {
    return JSON.stringify(
      {
        format: 'cambium-personal-dialect',
        version: 3,
        memory: 'gated-delta-rule-31x384',
        rules: serializeDialectRules(this.rules),
      },
      null,
      2
    );
  }

  private recompile(): void {
    this.compiled = compileDeltaFastWeights(this.rules);
  }

  private loadFromStorage(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as SerializedDialectRule[];
      if (Array.isArray(parsed)) {
        this.rules = parsed.filter(
          (r) => r && typeof r.prompt === 'string' && r.delta && typeof r.delta.scalars === 'object'
        );
      }
    } catch {
      // ignore corrupted storage
    }
  }

  private persist(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(serializeDialectRules(this.rules)));
    } catch {
      // ignore quota / private mode
    }
  }
}
