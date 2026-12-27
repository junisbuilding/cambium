import { describe, expect, it } from 'vitest';
import { GOLDEN_ANCHORS } from '../anchors';
import {
  PersonalDialectStore,
  applyDialectMemory,
  compileDeltaFastWeights,
  decodeDialectFromHash,
  encodeDialectForHash,
  extractSparseDelta,
  similarityWeight,
} from '../dialect';
import { cloneGenome } from '../genome';

function unitVec(seed: number, dim = 384): Float32Array {
  const v = new Float32Array(dim);
  let state = seed >>> 0;
  let sq = 0;
  for (let i = 0; i < dim; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const x = (state / 4294967296) * 2 - 1;
    v[i] = x;
    sq += x * x;
  }
  const inv = 1 / Math.sqrt(sq);
  for (let i = 0; i < dim; i++) v[i] *= inv;
  return v;
}

/** Construct a unit vector with exact cosine `cosTarget` to unit vector `a`. */
function correlatedUnitVec(a: Float32Array, orthoSeed: number, cosTarget: number): Float32Array {
  const b = unitVec(orthoSeed, a.length);
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  let sq = 0;
  for (let i = 0; i < a.length; i++) {
    b[i] -= dot * a[i];
    sq += b[i] * b[i];
  }
  const inv = 1 / Math.sqrt(sq);
  const sinTarget = Math.sqrt(Math.max(0, 1 - cosTarget * cosTarget));
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) {
    out[i] = cosTarget * a[i] + sinTarget * b[i] * inv;
  }
  return out;
}

describe('Fast-Weight Gated Delta-Rule Personal Dialect', () => {
  const base = cloneGenome(GOLDEN_ANCHORS[0].genome);

  it('extracts only meaningfully edited tokens into a sparse delta', () => {
    const edited = cloneGenome(base);
    edited.radius = Math.max(0, base.radius - 0.35);
    edited.density = Math.min(1, base.density + 0.25);
    edited.measure = base.measure + 0.01; // below threshold, ignored

    const { delta, count, summary } = extractSparseDelta(base, edited);
    expect(count).toBe(2);
    expect(delta.scalars.radius).toBeCloseTo(edited.radius - base.radius, 3);
    expect(delta.scalars.density).toBeCloseTo(edited.density - base.density, 3);
    expect(delta.scalars.measure).toBeUndefined();
    expect(summary.length).toBeGreaterThan(0);
  });

  it('guarantees zero spillover onto unrelated orthogonal prompts', () => {
    const kEditorial = unitVec(11);
    const kCyberpunk = correlatedUnitVec(kEditorial, 99, 0.05);
    expect(similarityWeight(0.05)).toBe(0);

    const edited = cloneGenome(base);
    edited.radius = 0.02;
    const { delta, summary } = extractSparseDelta(base, edited);

    const rules = [
      { id: 'r1', prompt: 'editorial', delta, summary, enabled: true, createdAt: 1, embedding: kEditorial },
    ];
    const res = applyDialectMemory(base, kCyberpunk, rules);
    expect(res.matches).toHaveLength(0);
    expect(res.changedDims).toBe(0);
    expect(res.genome.radius).toBeCloseTo(base.radius, 6);
  });

  it('uses Delta-Rule orthogonal erasure so correlated prompts recall exact deltas without overshoot', () => {
    const kEditorial = unitVec(7);
    // "magazine" has cosine 0.62 with "editorial" (above DIALECT_SIM_CEIL=0.58)
    const kMagazine = correlatedUnitVec(kEditorial, 42, 0.62);

    const rules = [
      // Newer rule first (store order); compiler processes oldest -> newest
      {
        id: 'r-mag',
        prompt: 'magazine',
        delta: { scalars: { radius: -0.15, density: 0.22 } },
        summary: ['sharper', 'more spacious'],
        enabled: true,
        createdAt: 2,
        embedding: kMagazine,
      },
      {
        id: 'r-ed',
        prompt: 'editorial',
        delta: { scalars: { radius: -0.4 } },
        summary: ['sharper'],
        enabled: true,
        createdAt: 1,
        embedding: kEditorial,
      },
    ];

    const compiled = compileDeltaFastWeights(rules);
    expect(compiled.stats.rowsActive).toBe(2);
    expect(compiled.stats.maxRecallErr).toBeLessThan(1e-3);

    // Querying "editorial" recalls -0.40 on radius (not diluted by "magazine"'s -0.15!)
    const atEditorial = applyDialectMemory(base, kEditorial, rules, compiled);
    expect(atEditorial.genome.radius).toBeCloseTo(Math.max(0, base.radius - 0.4), 2);

    // Querying "magazine" recalls -0.15 on radius (erased old -0.40, no double-counting!) and +0.22 on density
    const atMagazine = applyDialectMemory(base, kMagazine, rules, compiled);
    expect(atMagazine.genome.radius).toBeCloseTo(Math.max(0, base.radius - 0.15), 2);
    expect(atMagazine.genome.density).toBeCloseTo(Math.min(1, base.density + 0.22), 2);
  });

  it('transfers smoothly to an unseen nearby neighbor prompt', () => {
    const kEditorial = unitVec(17);
    const kMonograph = correlatedUnitVec(kEditorial, 73, 0.45); // mid-ramp between 0.27 and 0.58

    const rules = [
      {
        id: 'r1',
        prompt: 'editorial',
        delta: { scalars: { density: 0.3 } },
        summary: ['airier'],
        enabled: true,
        createdAt: 1,
        embedding: kEditorial,
      },
    ];
    const res = applyDialectMemory(base, kMonograph, rules);
    expect(res.matches).toHaveLength(1);
    expect(res.genome.density).toBeGreaterThan(base.density + 0.04);
    expect(res.genome.density).toBeLessThan(base.density + 0.3);
  });

  it('round-trips dialect rules cleanly through compact URL hash encoding', () => {
    const rules = [
      {
        id: 'r1',
        prompt: 'editorial',
        delta: { scalars: { radius: -0.28, display_weight: 0.2 }, accentHueDeltaDeg: 45 },
        summary: ['sharper', 'warmer accent'],
        enabled: true,
        createdAt: 123,
      },
    ];
    const encoded = encodeDialectForHash(rules);
    const decoded = decodeDialectFromHash(encoded);
    expect(decoded).toHaveLength(1);
    expect(decoded[0].prompt).toBe('editorial');
    expect(decoded[0].delta.scalars.radius).toBeCloseTo(-0.28, 4);
    expect(decoded[0].delta.accentHueDeltaDeg).toBe(45);
    expect(decoded[0].enabled).toBe(true);
  });

  it('supports upsert, toggle, remove, and live memory stats in PersonalDialectStore', () => {
    const store = new PersonalDialectStore();
    store.clearAll();
    const k = unitVec(303);
    const r = store.upsertRule('editorial', k, { scalars: { radius: -0.3 } }, ['sharper']);
    expect(store.getEnabledCount()).toBe(1);
    expect(store.getMemoryStats().rowsActive).toBe(1);

    // Overwrite same prompt replaces cleanly without duplicating
    store.upsertRule('Editorial', k, { scalars: { radius: -0.1 } }, ['slightly sharper']);
    expect(store.getRules()).toHaveLength(1);
    expect(store.apply(base, k).genome.radius).toBeCloseTo(Math.max(0, base.radius - 0.1), 2);

    store.toggleRule(r.id);
    expect(store.getEnabledCount()).toBe(0);
    expect(store.getMemoryStats().rowsActive).toBe(0);

    store.removeRule(r.id);
    expect(store.getRules()).toHaveLength(0);
  });
});
