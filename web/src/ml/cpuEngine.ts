import { SIGNED_GENOME_INDICES } from '../engine/genome';
import {
  BinaryPackManifest,
  FlowHeadMeta,
  LoadedModelAssets,
  MiniLmMeta,
  ReadoutMeta,
  sliceF16AsF32,
  sliceF32,
  sliceI8,
  sliceU8,
} from './weights';

function erfApprox(x: number): number {
  // Abramowitz & Stegun 7.1.26 (max error 1.5e-7)
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

const INV_SQRT2 = 1 / Math.sqrt(2);

function geluExact(x: number): number {
  return 0.5 * x * (1.0 + erfApprox(x * INV_SQRT2));
}

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(-x));
}

function layerNormInPlace(
  x: Float32Array,
  offset: number,
  dim: number,
  w: Float32Array,
  b: Float32Array,
  eps: number
): void {
  let mean = 0;
  for (let i = 0; i < dim; i++) mean += x[offset + i];
  mean /= dim;

  let variance = 0;
  for (let i = 0; i < dim; i++) {
    const d = x[offset + i] - mean;
    variance += d * d;
  }
  const invStd = 1.0 / Math.sqrt(variance / dim + eps);

  for (let i = 0; i < dim; i++) {
    x[offset + i] = (x[offset + i] - mean) * invStd * w[i] + b[i];
  }
}

function linearI8(
  input: Float32Array,
  seqLen: number,
  inDim: number,
  outDim: number,
  wq: Int8Array,
  scale: Float32Array,
  bias: Float32Array,
  out: Float32Array
): void {
  for (let t = 0; t < seqLen; t++) {
    const inOff = t * inDim;
    const outOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wOff = o * inDim;
      let acc = 0;
      for (let k = 0; k < inDim; k++) {
        acc += input[inOff + k] * wq[wOff + k];
      }
      out[outOff + o] = acc * scale[o] + bias[o];
    }
  }
}

function linearI4G32(
  input: Float32Array,
  seqLen: number,
  inDim: number,
  outDim: number,
  wqPacked: Uint8Array,
  scaleF32: Float32Array,
  bias: Float32Array,
  out: Float32Array
): void {
  const nGroups = inDim >>> 5;
  const rowBytes = inDim >>> 1;
  for (let t = 0; t < seqLen; t++) {
    const inOff = t * inDim;
    const outOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wRowOff = o * rowBytes;
      const sRowOff = o * nGroups;
      let acc = bias[o];
      for (let g = 0; g < nGroups; g++) {
        const s = scaleF32[sRowOff + g];
        const bOff = wRowOff + (g << 4);
        const kBase = inOff + (g << 5);
        let dot32 = 0;
        for (let b = 0; b < 16; b++) {
          const byte = wqPacked[bOff + b];
          const q0 = (byte & 0x0f) - 8;
          const q1 = (byte >>> 4) - 8;
          const k = kBase + (b << 1);
          dot32 += input[k] * q0 + input[k + 1] * q1;
        }
        acc += dot32 * s;
      }
      out[outOff + o] = acc;
    }
  }
}

function linearF32Vec(
  input: Float32Array,
  inDim: number,
  outDim: number,
  w: Float32Array,
  b: Float32Array,
  out: Float32Array
): void {
  for (let o = 0; o < outDim; o++) {
    const wOff = o * inDim;
    let acc = b[o];
    for (let k = 0; k < inDim; k++) {
      acc += input[k] * w[wOff + k];
    }
    out[o] = acc;
  }
}

export function projectGenomeVector(z: Float32Array): Float32Array {
  const dim = z.length;
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    const lo = SIGNED_GENOME_INDICES.has(i) ? -1.0 : 0.0;
    out[i] = Math.min(1.0, Math.max(lo, z[i]));
  }

  const bgNorm = Math.max(1e-6, Math.hypot(out[2], out[3]));
  out[2] /= bgNorm;
  out[3] /= bgNorm;

  const acNorm = Math.max(1e-6, Math.hypot(out[5], out[6]));
  out[5] /= acNorm;
  out[6] /= acNorm;

  // Polarity mud-repulsion matching PyTorch project_genome 1:1
  const p = out[0];
  if (p > 0.2 && p < 0.8) {
    out[0] = p < 0.5 ? 0.16 : 0.84;
  }
  return out;
}

export function sinusoidalTimeEmb(t: number, dim = 32): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  const logBase = Math.log(1000.0);
  for (let i = 0; i < half; i++) {
    const freq = Math.exp((-logBase * i) / Math.max(1, half - 1));
    const arg = t * freq * 2.0 * Math.PI;
    out[i] = Math.sin(arg);
    out[half + i] = Math.cos(arg);
  }
  return out;
}

/**
 * Exact pure-TypeScript Float32Array reference engine for both int8 MiniLM
 * and CambiumFlowModel. Serves as both the zero-WebGPU fallback and the
 * Node/Vitest parity test target against PyTorch fixtures.
 */
export class CpuCambiumEngine {
  private mm: BinaryPackManifest<MiniLmMeta>;
  private mb: ArrayBuffer;
  private fm: BinaryPackManifest<FlowHeadMeta>;
  private fb: ArrayBuffer;
  private rm?: BinaryPackManifest<ReadoutMeta>;
  private rb?: ArrayBuffer;
  private miniF16Cache = new Map<string, Float32Array>();
  private flowF32Cache = new Map<string, Float32Array>();

  constructor(assets: LoadedModelAssets) {
    this.mm = assets.minilmManifest;
    this.mb = assets.minilmBuffer;
    this.fm = assets.flowManifest;
    this.fb = assets.flowBuffer;
    this.rm = assets.readoutManifest;
    this.rb = assets.readoutBuffer;
  }

  private getMiniScale(name: string): Float32Array {
    let cached = this.miniF16Cache.get(name);
    if (!cached) {
      cached = sliceF16AsF32(this.mb, this.mm, name);
      this.miniF16Cache.set(name, cached);
    }
    return cached;
  }

  private runFlowLinear(prefix: string, input: Float32Array, out: Float32Array): void {
    const name = `${prefix}.weight`;
    const bias = sliceF32(this.fb, this.fm, `${prefix}.bias`);
    if (this.fm.meta.quant === 'i8_row') {
      linearI8(input, 1, input.length, out.length, sliceI8(this.fb, this.fm, `${name}.q`),
        sliceF32(this.fb, this.fm, `${name}.scale`), bias, out);
      return;
    }
    let weight = this.flowF32Cache.get(name);
    if (!weight) {
      weight = sliceF16AsF32(this.fb, this.fm, name);
      this.flowF32Cache.set(name, weight);
    }
    linearF32Vec(input, input.length, out.length, weight, bias, out);
  }

  private runMiniLinear(
    input: Float32Array,
    T: number,
    inDim: number,
    outDim: number,
    prefix: string,
    out: Float32Array
  ): void {
    if (this.mm.meta.quant === 'i4_g32') {
      linearI4G32(
        input,
        T,
        inDim,
        outDim,
        sliceU8(this.mb, this.mm, `${prefix}.w.q`),
        this.getMiniScale(`${prefix}.w.scale`),
        sliceF32(this.mb, this.mm, `${prefix}.b`),
        out
      );
    } else {
      linearI8(
        input,
        T,
        inDim,
        outDim,
        sliceI8(this.mb, this.mm, `${prefix}.w.q`),
        sliceF32(this.mb, this.mm, `${prefix}.w.scale`),
        sliceF32(this.mb, this.mm, `${prefix}.b`),
        out
      );
    }
  }

  public encodeTokenIds(tokenIds: number[]): Float32Array {
    const { hiddenSize: H, numHeads: NH, intermediateSize: FFN, numLayers: NL, layerNormEps: EPS } =
      this.mm.meta;
    const isI4 = this.mm.meta.quant === 'i4_g32';
    const headDim = H / NH;
    const T = Math.min(tokenIds.length, this.mm.meta.maxSeqLen);

    const posEmb = sliceF32(this.mb, this.mm, 'emb.pos');
    const type0 = sliceF32(this.mb, this.mm, 'emb.type0');
    const embLnW = sliceF32(this.mb, this.mm, 'emb.ln.w');
    const embLnB = sliceF32(this.mb, this.mm, 'emb.ln.b');

    const x = new Float32Array(T * H);
    const embRank = this.mm.meta.embRank;
    if (isI4 && embRank && this.mm.tensors['emb.word.u.q']) {
      const uPacked = sliceU8(this.mb, this.mm, 'emb.word.u.q');
      const uScale = this.getMiniScale('emb.word.u.scale');
      const vMat = this.getMiniScale('emb.word.v'); // [R, H] f16 decoded to f32
      const nGroups = embRank >>> 5;
      const rowBytes = embRank >>> 1;
      const uVec = new Float32Array(embRank);
      for (let t = 0; t < T; t++) {
        const id = tokenIds[t];
        const uOff = id * rowBytes;
        const sOff = id * nGroups;
        for (let g = 0; g < nGroups; g++) {
          const sc = uScale[sOff + g];
          const bOff = uOff + (g << 4);
          const rBase = g << 5;
          for (let b = 0; b < 16; b++) {
            const byte = uPacked[bOff + b];
            uVec[rBase + (b << 1)] = ((byte & 0x0f) - 8) * sc;
            uVec[rBase + (b << 1) + 1] = ((byte >>> 4) - 8) * sc;
          }
        }
        const pOff = t * H;
        for (let d = 0; d < H; d++) {
          let acc = posEmb[pOff + d] + type0[d];
          for (let r = 0; r < embRank; r++) {
            acc += uVec[r] * vMat[r * H + d];
          }
          x[pOff + d] = acc;
        }
        layerNormInPlace(x, pOff, H, embLnW, embLnB, EPS);
      }
    } else if (isI4) {
      const wordPacked = sliceU8(this.mb, this.mm, 'emb.word.q');
      const wordScale = this.getMiniScale('emb.word.scale');
      const nGroups = H >>> 5;
      const rowBytes = H >>> 1;
      for (let t = 0; t < T; t++) {
        const id = tokenIds[t];
        const wOff = id * rowBytes;
        const sOff = id * nGroups;
        const pOff = t * H;
        for (let g = 0; g < nGroups; g++) {
          const sc = wordScale[sOff + g];
          const bOff = wOff + (g << 4);
          const dBase = g << 5;
          for (let b = 0; b < 16; b++) {
            const byte = wordPacked[bOff + b];
            const d0 = dBase + (b << 1);
            const d1 = d0 + 1;
            x[pOff + d0] = ((byte & 0x0f) - 8) * sc + posEmb[pOff + d0] + type0[d0];
            x[pOff + d1] = ((byte >>> 4) - 8) * sc + posEmb[pOff + d1] + type0[d1];
          }
        }
        layerNormInPlace(x, pOff, H, embLnW, embLnB, EPS);
      }
    } else {
      const wordQ = sliceI8(this.mb, this.mm, 'emb.word.q');
      const wordScale = sliceF32(this.mb, this.mm, 'emb.word.scale');
      for (let t = 0; t < T; t++) {
        const id = tokenIds[t];
        const wOff = id * H;
        const sc = wordScale[id];
        const pOff = t * H;
        for (let d = 0; d < H; d++) {
          x[pOff + d] = wordQ[wOff + d] * sc + posEmb[pOff + d] + type0[d];
        }
        layerNormInPlace(x, pOff, H, embLnW, embLnB, EPS);
      }
    }

    const q = new Float32Array(T * H);
    const k = new Float32Array(T * H);
    const v = new Float32Array(T * H);
    const attnOut = new Float32Array(T * H);
    const proj = new Float32Array(T * H);
    const ffnMid = new Float32Array(T * FFN);
    const scores = new Float32Array(T);
    const invSqrtD = 1.0 / Math.sqrt(headDim);

    for (let layer = 0; layer < NL; layer++) {
      const p = `l${layer}`;
      this.runMiniLinear(x, T, H, H, `${p}.q`, q);
      this.runMiniLinear(x, T, H, H, `${p}.k`, k);
      this.runMiniLinear(x, T, H, H, `${p}.v`, v);

      // Multi-head scaled dot-product attention
      for (let h = 0; h < NH; h++) {
        const hOff = h * headDim;
        for (let tq = 0; tq < T; tq++) {
          let maxS = -Infinity;
          for (let tk = 0; tk < T; tk++) {
            let dot = 0;
            const qBase = tq * H + hOff;
            const kBase = tk * H + hOff;
            for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
            const s = dot * invSqrtD;
            scores[tk] = s;
            if (s > maxS) maxS = s;
          }
          let sumExp = 0;
          for (let tk = 0; tk < T; tk++) {
            const e = Math.exp(scores[tk] - maxS);
            scores[tk] = e;
            sumExp += e;
          }
          const outBase = tq * H + hOff;
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let tk = 0; tk < T; tk++) {
              acc += (scores[tk] / sumExp) * v[tk * H + hOff + d];
            }
            attnOut[outBase + d] = acc;
          }
        }
      }

      this.runMiniLinear(attnOut, T, H, H, `${p}.o`, proj);
      const ln1W = sliceF32(this.mb, this.mm, `${p}.ln1.w`);
      const ln1B = sliceF32(this.mb, this.mm, `${p}.ln1.b`);
      for (let t = 0; t < T; t++) {
        const off = t * H;
        for (let d = 0; d < H; d++) x[off + d] += proj[off + d];
        layerNormInPlace(x, off, H, ln1W, ln1B, EPS);
      }

      // FFN: Linear(H -> FFN) -> GELU -> Linear(FFN -> H) + Residual -> LayerNorm
      this.runMiniLinear(x, T, H, FFN, `${p}.ff1`, ffnMid);
      for (let i = 0; i < T * FFN; i++) ffnMid[i] = geluExact(ffnMid[i]);

      this.runMiniLinear(ffnMid, T, FFN, H, `${p}.ff2`, proj);
      const ln2W = sliceF32(this.mb, this.mm, `${p}.ln2.w`);
      const ln2B = sliceF32(this.mb, this.mm, `${p}.ln2.b`);
      for (let t = 0; t < T; t++) {
        const off = t * H;
        for (let d = 0; d < H; d++) x[off + d] += proj[off + d];
        layerNormInPlace(x, off, H, ln2W, ln2B, EPS);
      }
    }

    // Mean pool over T tokens + optional AttentionResidualReadout + L2 normalize
    const pooled = new Float32Array(H);
    for (let t = 0; t < T; t++) {
      const off = t * H;
      for (let d = 0; d < H; d++) pooled[d] += x[off + d];
    }
    for (let d = 0; d < H; d++) pooled[d] /= T;

    if (this.rm && this.rb) {
      const { numQueries: Q, valueDim: V, mlpDim: M, layerNormEps: REPS } = this.rm.meta;
      const z = new Float32Array(x);
      const normW = sliceF32(this.rb, this.rm, 'norm.weight');
      const normB = sliceF32(this.rb, this.rm, 'norm.bias');
      for (let t = 0; t < T; t++) {
        layerNormInPlace(z, t * H, H, normW, normB, REPS);
      }

      const zeroQ = new Float32Array(Q);
      const zeroV = new Float32Array(V);
      const zeroM = new Float32Array(M);
      const zeroH = new Float32Array(H);

      const logits = new Float32Array(T * Q);
      linearI8(
        z, T, H, Q,
        sliceI8(this.rb, this.rm, 'query.weight.q'),
        sliceF32(this.rb, this.rm, 'query.weight.scale'),
        zeroQ,
        logits
      );

      const vals = new Float32Array(T * V);
      linearI8(
        z, T, H, V,
        sliceI8(this.rb, this.rm, 'value.weight.q'),
        sliceF32(this.rb, this.rm, 'value.weight.scale'),
        zeroV,
        vals
      );

      const attnPooled = new Float32Array(Q * V);
      const weights = new Float32Array(T);
      for (let qi = 0; qi < Q; qi++) {
        let maxL = -Infinity;
        for (let t = 0; t < T; t++) {
          const lv = logits[t * Q + qi];
          if (lv > maxL) maxL = lv;
        }
        let sumE = 0;
        for (let t = 0; t < T; t++) {
          const e = Math.exp(logits[t * Q + qi] - maxL);
          weights[t] = e;
          sumE += e;
        }
        const invSum = 1.0 / sumE;
        const outBase = qi * V;
        for (let t = 0; t < T; t++) {
          const w = weights[t] * invSum;
          const vBase = t * V;
          for (let d = 0; d < V; d++) {
            attnPooled[outBase + d] += w * vals[vBase + d];
          }
        }
      }

      const state = new Float32Array(M);
      linearI8(
        attnPooled, 1, Q * V, M,
        sliceI8(this.rb, this.rm, 'hidden.weight.q'),
        sliceF32(this.rb, this.rm, 'hidden.weight.scale'),
        zeroM,
        state
      );
      for (let i = 0; i < M; i++) state[i] = geluExact(state[i]);
      layerNormInPlace(
        state, 0, M,
        sliceF32(this.rb, this.rm, 'final.weight'),
        sliceF32(this.rb, this.rm, 'final.bias'),
        REPS
      );

      const delta = new Float32Array(H);
      linearI8(
        state, 1, M, H,
        sliceI8(this.rb, this.rm, 'out.weight.q'),
        sliceF32(this.rb, this.rm, 'out.weight.scale'),
        zeroH,
        delta
      );
      for (let d = 0; d < H; d++) pooled[d] += delta[d];
    }

    let normSq = 0;
    for (let d = 0; d < H; d++) normSq += pooled[d] * pooled[d];
    const invNorm = 1.0 / Math.max(1e-12, Math.sqrt(normSq));
    for (let d = 0; d < H; d++) pooled[d] *= invNorm;
    return pooled;
  }

  public sampleFlow(
    textEmb: Float32Array,
    zCurr: Float32Array,
    noise: Float32Array,
    steps = this.fm.meta.defaultSteps,
    guidanceScale = this.fm.meta.defaultGuidanceScale ?? 1.0
  ): { zOut: Float32Array; gate: Float32Array } {
    const { emb_dim, genome_dim, cond_dim, flow_dim, time_dim, num_blocks,
      num_passes = num_blocks, time_film, gateSharpness } = this.fm.meta;
    const LN_EPS = 1e-5;
    const useCfg = Math.abs(guidanceScale - 1.0) > 1e-4;

    const encodeCond = (embVec: Float32Array | null): Float32Array => {
      const condIn = new Float32Array(emb_dim + genome_dim);
      if (embVec) condIn.set(embVec, 0);
      condIn.set(zCurr, emb_dim);

      const cond1 = new Float32Array(cond_dim);
      this.runFlowLinear('cond_fc1', condIn, cond1);
      layerNormInPlace(cond1, 0, cond_dim, sliceF32(this.fb, this.fm, 'cond_norm1.weight'), sliceF32(this.fb, this.fm, 'cond_norm1.bias'), LN_EPS);
      for (let i = 0; i < cond_dim; i++) cond1[i] = silu(cond1[i]);

      const out = new Float32Array(cond_dim);
      this.runFlowLinear('cond_fc2', cond1, out);
      layerNormInPlace(out, 0, cond_dim, sliceF32(this.fb, this.fm, 'cond_norm2.weight'), sliceF32(this.fb, this.fm, 'cond_norm2.bias'), LN_EPS);
      for (let i = 0; i < cond_dim; i++) out[i] = silu(out[i]);
      return out;
    };

    // 1. Conditioning encoder (conditional + optional unconditional for CFG)
    const cond = encodeCond(textEmb);
    const condUncond = useCfg ? encodeCond(null) : null;

    // 2. Preservation gate head (always conditioned on real prompt)
    const gHid = new Float32Array(cond_dim);
    this.runFlowLinear('gate_fc1', cond, gHid);
    layerNormInPlace(gHid, 0, cond_dim, sliceF32(this.fb, this.fm, 'gate_norm.weight'), sliceF32(this.fb, this.fm, 'gate_norm.bias'), LN_EPS);
    for (let i = 0; i < cond_dim; i++) gHid[i] = silu(gHid[i]);

    const gLogits = new Float32Array(genome_dim);
    this.runFlowLinear('gate_out', gHid, gLogits);

    const gate = new Float32Array(genome_dim);
    for (let i = 0; i < genome_dim; i++) {
      let g = sigmoid(gLogits[i] * gateSharpness);
      if (g < 0.08) g = 0;
      else if (g > 0.92) g = 1;
      gate[i] = g;
    }

    // 3. Flow velocity ODE integration (Euler + optional CFG)
    const x = new Float32Array(noise);
    const flowInVec = new Float32Array(genome_dim + time_dim + cond_dim);
    const h = new Float32Array(flow_dim);
    const tmp = new Float32Array(flow_dim);
    const tmp2 = new Float32Array(flow_dim);
    const velCond = new Float32Array(genome_dim);
    const velUncond = new Float32Array(genome_dim);

    const film = time_film ? new Float32Array(2 * flow_dim) : null;
    const evalVelocity = (condVec: Float32Array, outVel: Float32Array): void => {
      flowInVec.set(condVec, genome_dim + time_dim);

      this.runFlowLinear('flow_in', flowInVec, h);
      for (let i = 0; i < flow_dim; i++) h[i] = silu(h[i]);

      for (let pass = 0; pass < num_passes; pass++) {
        const b = pass % num_blocks;
        tmp.set(h);
        layerNormInPlace(tmp, 0, flow_dim, sliceF32(this.fb, this.fm, `blocks.${b}.norm.weight`), sliceF32(this.fb, this.fm, `blocks.${b}.norm.bias`), LN_EPS);
        if (film) {
          for (let i = 0; i < flow_dim; i++) tmp[i] = tmp[i] * (1 + film[i]) + film[flow_dim + i];
        }
        this.runFlowLinear(`blocks.${b}.fc1`, tmp, tmp2);
        for (let i = 0; i < flow_dim; i++) tmp2[i] = silu(tmp2[i]);
        this.runFlowLinear(`blocks.${b}.fc2`, tmp2, tmp);
        for (let i = 0; i < flow_dim; i++) h[i] += tmp[i];
      }

      layerNormInPlace(h, 0, flow_dim, sliceF32(this.fb, this.fm, 'flow_norm.weight'), sliceF32(this.fb, this.fm, 'flow_norm.bias'), LN_EPS);
      this.runFlowLinear('flow_out', h, outVel);
    };

    const dt = 1.0 / steps;
    for (let step = 0; step < steps; step++) {
      const tEmb = sinusoidalTimeEmb(step * dt, time_dim);
      flowInVec.set(x);
      flowInVec.set(tEmb, genome_dim);
      if (film) this.runFlowLinear('time_film', tEmb, film);
      evalVelocity(cond, velCond);
      if (useCfg && condUncond) {
        evalVelocity(condUncond, velUncond);
        for (let i = 0; i < genome_dim; i++) {
          const v = velUncond[i] + guidanceScale * (velCond[i] - velUncond[i]);
          x[i] += dt * v;
        }
      } else {
        for (let i = 0; i < genome_dim; i++) {
          x[i] += dt * velCond[i];
        }
      }
    }

    const mixed = new Float32Array(genome_dim);
    for (let i = 0; i < genome_dim; i++) {
      mixed[i] = (1.0 - gate[i]) * zCurr[i] + gate[i] * x[i];
    }

    return { zOut: projectGenomeVector(mixed), gate };
  }
}
