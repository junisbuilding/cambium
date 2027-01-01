import {
  resolveWebGpuFp16Preference,
  WebGpuCreateOptions,
  WebGpuPrecision,
} from './webgpuEngine';
import {
  BinaryPackManifest,
  f16ToF32,
  sliceF16AsF32,
  sliceF32,
  sliceI8,
  sliceU8,
} from './weights';

export interface VisionMeta {
  model: string;
  binFile: string;
  quant: 'i4_g32';
  bridgeQuant: 'f16_w' | 'i8_row';
  groupSize: number;
  imgSize: number;
  patchSize: number;
  seqLen: number;
  hiddenSize: number;
  numHeads: number;
  intermediateSize: number;
  numLayers: number;
  layerNormEps: number;
  embDim: number;
  mean: [number, number, number];
  std: [number, number, number];
  quantCosineParity: number;
  contentHash?: string;
}

export interface LoadedVisionAssets {
  manifest: BinaryPackManifest<VisionMeta>;
  buffer: ArrayBuffer;
}

const VISION_CACHE_NAME = 'cambium-vision-hashed-v1';

export async function loadVisionAssets(
  baseUrl = '/models'
): Promise<LoadedVisionAssets> {
  const manResp = await fetch(`${baseUrl}/cambium_vision_manifest.json`, { cache: 'no-store' });
  if (!manResp.ok) {
    throw new Error(`Could not load CambiumVision manifest: HTTP ${manResp.status}`);
  }
  const manifest = (await manResp.json()) as BinaryPackManifest<VisionMeta>;
  const binUrl = `${baseUrl}/${manifest.meta.binFile}?h=${manifest.meta.contentHash ?? '0'}`;

  const canCache = typeof caches !== 'undefined';
  if (canCache) {
    try {
      const cache = await caches.open(VISION_CACHE_NAME);
      const hit = await cache.match(binUrl);
      if (hit) {
        return { manifest, buffer: await hit.arrayBuffer() };
      }
    } catch {
      // ignore cache errors
    }
  }

  const resp = await fetch(binUrl);
  if (!resp.ok) {
    throw new Error(`Could not load CambiumVision weights: HTTP ${resp.status}`);
  }
  const buffer = await resp.arrayBuffer();
  if (canCache) {
    try {
      const cache = await caches.open(VISION_CACHE_NAME);
      await cache.put(binUrl, new Response(buffer.slice(0)));
    } catch {
      // ignore cache errors
    }
  }
  return { manifest, buffer };
}

/**
 * Converts a 128x128 RGB uint8 array (row-major [y, x, c]) into normalized
 * [64, 768] patches in exact PyTorch Conv2d (C, Py, Px) flattening order.
 */
export function rgbU8ToPatches(
  rgbU8: Uint8Array | Uint8ClampedArray,
  imgSize: number,
  patchSize: number,
  mean: readonly [number, number, number],
  std: readonly [number, number, number]
): Float32Array {
  const grid = imgSize / patchSize;
  const numPatches = grid * grid;
  const pArea = patchSize * patchSize;
  const patchDim = 3 * pArea;
  const out = new Float32Array(numPatches * patchDim);
  const stride = rgbU8.length === imgSize * imgSize * 4 ? 4 : 3;

  for (let py = 0; py < grid; py++) {
    for (let px = 0; px < grid; px++) {
      const pIdx = py * grid + px;
      const pOff = pIdx * patchDim;
      for (let dy = 0; dy < patchSize; dy++) {
        const y = py * patchSize + dy;
        for (let dx = 0; dx < patchSize; dx++) {
          const x = px * patchSize + dx;
          const src = (y * imgSize + x) * stride;
          const kLocal = dy * patchSize + dx;
          out[pOff + kLocal] = (rgbU8[src] / 255 - mean[0]) / std[0];
          out[pOff + pArea + kLocal] = (rgbU8[src + 1] / 255 - mean[1]) / std[1];
          out[pOff + 2 * pArea + kLocal] = (rgbU8[src + 2] / 255 - mean[2]) / std[2];
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Exact CPU Reference Engine (also serves as zero-WebGPU fallback & Vitest target)
// ---------------------------------------------------------------------------

const INV_SQRT2 = 1 / Math.sqrt(2);

function erfApprox(x: number): number {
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

function geluExact(x: number): number {
  return 0.5 * x * (1.0 + erfApprox(x * INV_SQRT2));
}

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

function layerNormRow(
  src: Float32Array,
  srcOff: number,
  dst: Float32Array,
  dstOff: number,
  dim: number,
  w: Float32Array,
  b: Float32Array,
  eps: number
): void {
  let mean = 0;
  for (let i = 0; i < dim; i++) mean += src[srcOff + i];
  mean /= dim;
  let variance = 0;
  for (let i = 0; i < dim; i++) {
    const d = src[srcOff + i] - mean;
    variance += d * d;
  }
  const invStd = 1.0 / Math.sqrt(variance / dim + eps);
  for (let i = 0; i < dim; i++) {
    dst[dstOff + i] = (src[srcOff + i] - mean) * invStd * w[i] + b[i];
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
  out: Float32Array,
  outStartRow = 0,
  mode: 0 | 1 | 2 = 0 // 0=store, 1=gelu, 2=residual add
): void {
  const nGroups = inDim >>> 5;
  const rowBytes = inDim >>> 1;
  for (let t = 0; t < seqLen; t++) {
    const inOff = t * inDim;
    const outOff = (outStartRow + t) * outDim;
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
          const k = kBase + (b << 1);
          dot32 += input[k] * ((byte & 0x0f) - 8) + input[k + 1] * ((byte >>> 4) - 8);
        }
        acc += dot32 * s;
      }
      if (mode === 1) {
        out[outOff + o] = geluExact(acc);
      } else if (mode === 2) {
        out[outOff + o] += acc;
      } else {
        out[outOff + o] = acc;
      }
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
    for (let k = 0; k < inDim; k++) acc += input[k] * w[wOff + k];
    out[o] = acc;
  }
}

function linearI8Vec(
  input: Float32Array,
  inDim: number,
  outDim: number,
  wq: Int8Array,
  scales: Float32Array,
  b: Float32Array,
  out: Float32Array
): void {
  for (let o = 0; o < outDim; o++) {
    const wOff = o * inDim;
    let dot = 0;
    for (let k = 0; k < inDim; k++) dot += input[k] * wq[wOff + k];
    out[o] = dot * scales[o] + b[o];
  }
}

export class CpuVisionEngine {
  private m: BinaryPackManifest<VisionMeta>;
  private buf: ArrayBuffer;
  private f16Cache = new Map<string, Float32Array>();

  constructor(assets: LoadedVisionAssets) {
    this.m = assets.manifest;
    this.buf = assets.buffer;
  }

  private getF16(name: string): Float32Array {
    let v = this.f16Cache.get(name);
    if (!v) {
      v = sliceF16AsF32(this.buf, this.m, name);
      this.f16Cache.set(name, v);
    }
    return v;
  }

  public encodeRgbU8(rgbU8: Uint8Array | Uint8ClampedArray): Float32Array {
    const { imgSize, patchSize, seqLen: T, hiddenSize: H, numHeads: NH, intermediateSize: FFN, numLayers: NL, layerNormEps: EPS, embDim, mean, std } =
      this.m.meta;
    const numPatches = T - 1;
    const patchDim = 3 * patchSize * patchSize;
    const headDim = H / NH;
    const invSqrtHead = 1.0 / Math.sqrt(headDim);

    const patches = rgbU8ToPatches(rgbU8, imgSize, patchSize, mean, std);
    const x = new Float32Array(T * H);
    const cls = sliceF32(this.buf, this.m, 'emb.cls');
    const pos = sliceF32(this.buf, this.m, 'emb.pos');

    x.set(cls, 0);
    linearI4G32(
      patches,
      numPatches,
      patchDim,
      H,
      sliceU8(this.buf, this.m, 'emb.patch.w.q'),
      this.getF16('emb.patch.w.scale'),
      sliceF32(this.buf, this.m, 'emb.patch.b'),
      x,
      1,
      0
    );
    for (let i = 0; i < T * H; i++) x[i] += pos[i];

    const hNorm = new Float32Array(T * H);
    const q = new Float32Array(T * H);
    const k = new Float32Array(T * H);
    const v = new Float32Array(T * H);
    const attnOut = new Float32Array(T * H);
    const ffnMid = new Float32Array(T * FFN);
    const scores = new Float32Array(T);

    for (let l = 0; l < NL; l++) {
      const p = `l${l}`;
      const ln1W = sliceF32(this.buf, this.m, `${p}.ln1.w`);
      const ln1B = sliceF32(this.buf, this.m, `${p}.ln1.b`);
      for (let t = 0; t < T; t++) layerNormRow(x, t * H, hNorm, t * H, H, ln1W, ln1B, EPS);

      linearI4G32(hNorm, T, H, H, sliceU8(this.buf, this.m, `${p}.q.w.q`), this.getF16(`${p}.q.w.scale`), sliceF32(this.buf, this.m, `${p}.q.b`), q);
      linearI4G32(hNorm, T, H, H, sliceU8(this.buf, this.m, `${p}.k.w.q`), this.getF16(`${p}.k.w.scale`), sliceF32(this.buf, this.m, `${p}.k.b`), k);
      linearI4G32(hNorm, T, H, H, sliceU8(this.buf, this.m, `${p}.v.w.q`), this.getF16(`${p}.v.w.scale`), sliceF32(this.buf, this.m, `${p}.v.b`), v);

      for (let h = 0; h < NH; h++) {
        const hOff = h * headDim;
        for (let tq = 0; tq < T; tq++) {
          let maxS = -Infinity;
          const qBase = tq * H + hOff;
          for (let tk = 0; tk < T; tk++) {
            const kBase = tk * H + hOff;
            let dot = 0;
            for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
            const s = dot * invSqrtHead;
            scores[tk] = s;
            if (s > maxS) maxS = s;
          }
          let sumExp = 0;
          for (let tk = 0; tk < T; tk++) {
            const e = Math.exp(scores[tk] - maxS);
            scores[tk] = e;
            sumExp += e;
          }
          const invSum = 1.0 / sumExp;
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let tk = 0; tk < T; tk++) acc += scores[tk] * invSum * v[tk * H + hOff + d];
            attnOut[qBase + d] = acc;
          }
        }
      }

      linearI4G32(attnOut, T, H, H, sliceU8(this.buf, this.m, `${p}.o.w.q`), this.getF16(`${p}.o.w.scale`), sliceF32(this.buf, this.m, `${p}.o.b`), x, 0, 2);

      const ln2W = sliceF32(this.buf, this.m, `${p}.ln2.w`);
      const ln2B = sliceF32(this.buf, this.m, `${p}.ln2.b`);
      for (let t = 0; t < T; t++) layerNormRow(x, t * H, hNorm, t * H, H, ln2W, ln2B, EPS);

      linearI4G32(hNorm, T, H, FFN, sliceU8(this.buf, this.m, `${p}.ff1.w.q`), this.getF16(`${p}.ff1.w.scale`), sliceF32(this.buf, this.m, `${p}.ff1.b`), ffnMid, 0, 1);
      linearI4G32(ffnMid, T, FFN, H, sliceU8(this.buf, this.m, `${p}.ff2.w.q`), this.getF16(`${p}.ff2.w.scale`), sliceF32(this.buf, this.m, `${p}.ff2.b`), x, 0, 2);
    }

    const lnFW = sliceF32(this.buf, this.m, 'ln_final.w');
    const lnFB = sliceF32(this.buf, this.m, 'ln_final.b');
    for (let t = 0; t < T; t++) layerNormRow(x, t * H, x, t * H, H, lnFW, lnFB, EPS);

    // Pool [CLS (192), mean_patches (192)] -> 384
    const pooled = new Float32Array(H * 2);
    for (let d = 0; d < H; d++) {
      pooled[d] = x[d];
      let sum = 0;
      for (let t = 1; t < T; t++) sum += x[t * H + d];
      pooled[H + d] = sum / numPatches;
    }

    // Bridge MLP (i8_row or fp16 weights) -> L2 normalize
    const bHid = new Float32Array(embDim);
    const useI8Bridge = this.m.meta.bridgeQuant === 'i8_row';
    if (useI8Bridge) {
      linearI8Vec(
        pooled,
        H * 2,
        embDim,
        sliceI8(this.buf, this.m, 'bridge.fc1.w.q'),
        sliceF32(this.buf, this.m, 'bridge.fc1.w.scale'),
        sliceF32(this.buf, this.m, 'bridge.fc1.b'),
        bHid
      );
    } else {
      linearF32Vec(pooled, H * 2, embDim, this.getF16('bridge.fc1.w'), sliceF32(this.buf, this.m, 'bridge.fc1.b'), bHid);
    }
    layerNormRow(bHid, 0, bHid, 0, embDim, sliceF32(this.buf, this.m, 'bridge.ln1.w'), sliceF32(this.buf, this.m, 'bridge.ln1.b'), 1e-5);
    for (let i = 0; i < embDim; i++) bHid[i] = silu(bHid[i]);

    const emb = new Float32Array(embDim);
    if (useI8Bridge) {
      linearI8Vec(
        bHid,
        embDim,
        embDim,
        sliceI8(this.buf, this.m, 'bridge.fc2.w.q'),
        sliceF32(this.buf, this.m, 'bridge.fc2.w.scale'),
        sliceF32(this.buf, this.m, 'bridge.fc2.b'),
        emb
      );
    } else {
      linearF32Vec(bHid, embDim, embDim, this.getF16('bridge.fc2.w'), sliceF32(this.buf, this.m, 'bridge.fc2.b'), emb);
    }
    let normSq = 0;
    for (let i = 0; i < embDim; i++) normSq += emb[i] * emb[i];
    const invNorm = 1.0 / Math.max(1e-12, Math.sqrt(normSq));
    for (let i = 0; i < embDim; i++) emb[i] *= invNorm;
    return emb;
  }
}

// Unused export reference to ensure f16ToF32 stays tree-shake clean
export { f16ToF32 };

// ---------------------------------------------------------------------------
// Custom Zero-Dependency WebGPU WGSL Vision Engine (12-layer int4_g32 DeiT-Tiny)
// ---------------------------------------------------------------------------

const UNIFORM_STRIDE_BYTES = 256;
const UNIFORM_STRIDE_U32 = UNIFORM_STRIDE_BYTES / 4;
const MAX_VISION_OPS = 256;

const VISION_WGSL_HEADER = /* wgsl */ `
struct Params {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> arena: array<f32>;

fn w_f32(idx: u32) -> f32 {
  return bitcast<f32>(weights_u32[idx]);
}

fn w_f16(u32_base: u32, elem_idx: u32) -> f32 {
  let pair = unpack2x16float(weights_u32[u32_base + (elem_idx >> 1u)]);
  return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn gelu_exact(x: f32) -> f32 {
  let s = x * 0.7071067811865476;
  let sign_s = select(1.0, -1.0, s < 0.0);
  let ax = abs(s);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
  let erf_v = sign_s * (1.0 - poly * exp(-ax * ax));
  return 0.5 * x * (1.0 + erf_v);
}

fn silu(x: f32) -> f32 {
  if (x < -60.0) { return 0.0; }
  return x / (1.0 + exp(-x));
}
`;

const VISION_WGSL_LINEAR_F32 = /* wgsl */ `
// Kernel 1: Int4 Group-32 Linear (supports GELU & residual add)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wQWordOff, p5=scaleWordOff,
// p6=biasWordOff, p7=flags (0=plain, 1=gelu, 2=add_to_out)
@compute @workgroup_size(64)
fn linear_i4(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  let t = gid.y;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let in_base = P.p0 + t * in_dim;
  let w_words_per_row = in_dim >> 3u;
  let w_row_base = P.p4 + o * w_words_per_row;
  let n_groups = in_dim >> 5u;
  let scale_row_u32 = P.p5 + o * (n_groups >> 1u);

  var acc = w_f32(P.p6 + o);
  for (var g = 0u; g < n_groups; g += 1u) {
    let sc = w_f16(scale_row_u32, g);
    let g_word_base = w_row_base + (g << 2u);
    let g_in_base = in_base + (g << 5u);
    var dot32 = 0.0;
    for (var w4 = 0u; w4 < 4u; w4 += 1u) {
      let word = weights_u32[g_word_base + w4];
      let kb = g_in_base + (w4 << 3u);
      dot32 += arena[kb] * (f32(word & 0xFu) - 8.0)
             + arena[kb + 1u] * (f32((word >> 4u) & 0xFu) - 8.0)
             + arena[kb + 2u] * (f32((word >> 8u) & 0xFu) - 8.0)
             + arena[kb + 3u] * (f32((word >> 12u) & 0xFu) - 8.0)
             + arena[kb + 4u] * (f32((word >> 16u) & 0xFu) - 8.0)
             + arena[kb + 5u] * (f32((word >> 20u) & 0xFu) - 8.0)
             + arena[kb + 6u] * (f32((word >> 24u) & 0xFu) - 8.0)
             + arena[kb + 7u] * (f32((word >> 28u) & 0xFu) - 8.0);
    }
    acc += dot32 * sc;
  }

  let out_idx = P.p1 + t * out_dim + o;
  if (P.p7 == 1u) {
    arena[out_idx] = gelu_exact(acc);
  } else if (P.p7 == 2u) {
    arena[out_idx] = arena[out_idx] + acc;
  } else {
    arena[out_idx] = acc;
  }
}
`;

const VISION_WGSL_LINEAR_F16 = /* wgsl */ `
// Kernel 1 (f16): 4-Token-Tiled Int4 Group-32 Linear with packed vec4<f16> FMA + vec4<f16> LDS cache
// p7 packs flags = (p7 & 3u) and seqLen = (p7 >> 8u). Dispatch: (ceil(outDim/64), ceil(T/4), 1)
var<workgroup> sh_in_f16: array<vec4<f16>, 64>;

@compute @workgroup_size(64)
fn linear_i4(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let o = wid.x * 64u + tid;
  let out_dim = P.p3;
  let in_bounds = o < out_dim;

  let flags = P.p7 & 3u;
  let seq_len = P.p7 >> 8u;
  let t0 = wid.y * 4u;
  let n_tok = min(4u, seq_len - t0);

  let in_dim = P.p2;
  let w_words_per_row = in_dim >> 3u;
  let safe_o = select(0u, o, in_bounds);
  let w_row_base = P.p4 + safe_o * w_words_per_row;
  let n_groups = in_dim >> 5u;
  let scale_row_u32 = P.p5 + safe_o * (n_groups >> 1u);

  let bias = select(0.0, w_f32(P.p6 + safe_o), in_bounds);
  var acc0 = bias;
  var acc1 = bias;
  var acc2 = bias;
  var acc3 = bias;

  let c8 = vec4<f16>(8.0h);
  let mask = vec4<u32>(0xFu);
  let sh_lo = vec4<u32>(0u, 4u, 8u, 12u);
  let sh_hi = vec4<u32>(16u, 20u, 24u, 28u);

  let load_tok = min(t0 + (tid >> 4u), seq_len - 1u);
  let load_vec = tid & 15u;
  let load_row_base = P.p0 + load_tok * in_dim + (load_vec << 2u);

  for (var g2 = 0u; g2 < n_groups; g2 += 2u) {
    let lb = load_row_base + (g2 << 5u);
    sh_in_f16[tid] = vec4<f16>(
      f16(arena[lb]),
      f16(arena[lb + 1u]),
      f16(arena[lb + 2u]),
      f16(arena[lb + 3u])
    );
    workgroupBarrier();

    if (in_bounds) {
      let sc_pair = bitcast<vec2<f16>>(weights_u32[scale_row_u32 + (g2 >> 1u)]);
      for (var sub = 0u; sub < 2u; sub += 1u) {
        let g = g2 + sub;
        let sc = select(f32(sc_pair.x), f32(sc_pair.y), sub != 0u);
        let g_word_base = w_row_base + (g << 2u);
        let v_sub = sub << 3u;
        var dot0 = vec4<f32>(0.0);
        var dot1 = vec4<f32>(0.0);
        var dot2 = vec4<f32>(0.0);
        var dot3 = vec4<f32>(0.0);
        for (var w4 = 0u; w4 < 4u; w4 += 1u) {
          let word = weights_u32[g_word_base + w4];
          let q_lo = vec4<f16>((vec4<u32>(word) >> sh_lo) & mask) - c8;
          let q_hi = vec4<f16>((vec4<u32>(word) >> sh_hi) & mask) - c8;
          let v = v_sub + (w4 << 1u);

          dot0 += vec4<f32>(fma(sh_in_f16[v + 1u], q_hi, sh_in_f16[v] * q_lo));
          dot1 += vec4<f32>(fma(sh_in_f16[17u + v], q_hi, sh_in_f16[16u + v] * q_lo));
          dot2 += vec4<f32>(fma(sh_in_f16[33u + v], q_hi, sh_in_f16[32u + v] * q_lo));
          dot3 += vec4<f32>(fma(sh_in_f16[49u + v], q_hi, sh_in_f16[48u + v] * q_lo));
        }
        acc0 += (dot0.x + dot0.y + dot0.z + dot0.w) * sc;
        acc1 += (dot1.x + dot1.y + dot1.z + dot1.w) * sc;
        acc2 += (dot2.x + dot2.y + dot2.z + dot2.w) * sc;
        acc3 += (dot3.x + dot3.y + dot3.z + dot3.w) * sc;
      }
    }
    workgroupBarrier();
  }

  if (!in_bounds) { return; }

  let out0 = P.p1 + t0 * out_dim + o;
  if (flags == 1u) {
    arena[out0] = gelu_exact(acc0);
    if (n_tok > 1u) { arena[out0 + out_dim] = gelu_exact(acc1); }
    if (n_tok > 2u) { arena[out0 + out_dim * 2u] = gelu_exact(acc2); }
    if (n_tok > 3u) { arena[out0 + out_dim * 3u] = gelu_exact(acc3); }
  } else if (flags == 2u) {
    arena[out0] = arena[out0] + acc0;
    if (n_tok > 1u) { arena[out0 + out_dim] = arena[out0 + out_dim] + acc1; }
    if (n_tok > 2u) { arena[out0 + out_dim * 2u] = arena[out0 + out_dim * 2u] + acc2; }
    if (n_tok > 3u) { arena[out0 + out_dim * 3u] = arena[out0 + out_dim * 3u] + acc3; }
  } else {
    arena[out0] = acc0;
    if (n_tok > 1u) { arena[out0 + out_dim] = acc1; }
    if (n_tok > 2u) { arena[out0 + out_dim * 2u] = acc2; }
    if (n_tok > 3u) { arena[out0 + out_dim * 3u] = acc3; }
  }
}
`;

const VISION_WGSL_COMMON = /* wgsl */ `

// Kernel 2: Add CLS token (row 0) and positional embeddings to all T rows
// p0=xOff, p1=T, p2=H, p3=clsWordOff, p4=posWordOff
@compute @workgroup_size(64)
fn vit_add_cls_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  let t = gid.y;
  let H = P.p2;
  if (d >= H || t >= P.p1) { return; }
  let idx = P.p0 + t * H + d;
  let pos_v = w_f32(P.p4 + t * H + d);
  if (t == 0u) {
    arena[idx] = w_f32(P.p3 + d) + pos_v;
  } else {
    arena[idx] = arena[idx] + pos_v;
  }
}

// Kernel 3: LayerNorm (supports separate inOff/outOff + optional SiLU)
// p0=inOff, p1=outOff, p2=dim, p3=wWordOff, p4=bWordOff, p5=applySilu, f0=eps
// Dispatch: (seqLen, 1, 1)
var<workgroup> sh_reduce: array<f32, 64>;
var<workgroup> sh_row: array<f32, 384>;

@compute @workgroup_size(64)
fn vit_layernorm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let D = P.p2;
  let in_base = P.p0 + t * D;
  let out_base = P.p1 + t * D;

  var local_sum = 0.0;
  var d = tid;
  while (d < D) {
    let v = arena[in_base + d];
    sh_row[d] = v;
    local_sum += v;
    d += 64u;
  }
  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(D);

  var local_var = 0.0;
  d = tid;
  while (d < D) {
    let diff = sh_row[d] - mean;
    local_var += diff * diff;
    d += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(D) + P.f0);

  d = tid;
  while (d < D) {
    var val = (sh_row[d] - mean) * inv_std * w_f32(P.p3 + d) + w_f32(P.p4 + d);
    if (P.p5 == 1u) { val = silu(val); }
    arena[out_base + d] = val;
    d += 64u;
  }
}

// Kernel 4: Multi-Head SDPA for headDim = 64, T <= 128
// p0=qOff, p1=kOff, p2=vOff, p3=outOff, p4=T, p5=H, p6=headDim, f0=invSqrtHead
// Dispatch: (numHeads, T, 1), workgroup_size(64)
var<workgroup> sh_scores: array<f32, 128>;
var<workgroup> sh_dot: array<f32, 64>;

@compute @workgroup_size(64)
fn vit_mha_sdpa(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let tq = wid.y;
  let d = lid.x;
  let T = P.p4;
  let H = P.p5;
  let hd = P.p6;
  let h_off = h * hd;
  let inv_sqrt_d = P.f0;

  let q_val = arena[P.p0 + tq * H + h_off + d];

  for (var tk = 0u; tk < T; tk += 1u) {
    let k_val = arena[P.p1 + tk * H + h_off + d];
    sh_dot[d] = q_val * k_val;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (d < stride) { sh_dot[d] += sh_dot[d + stride]; }
      workgroupBarrier();
    }
    if (d == 0u) {
      sh_scores[tk] = sh_dot[0] * inv_sqrt_d;
    }
    workgroupBarrier();
  }

  if (d == 0u) {
    var max_s = -1e30;
    for (var tk = 0u; tk < T; tk += 1u) { max_s = max(max_s, sh_scores[tk]); }
    var sum_e = 0.0;
    for (var tk = 0u; tk < T; tk += 1u) {
      let e = exp(sh_scores[tk] - max_s);
      sh_scores[tk] = e;
      sum_e += e;
    }
    let inv_sum = 1.0 / sum_e;
    for (var tk = 0u; tk < T; tk += 1u) { sh_scores[tk] *= inv_sum; }
  }
  workgroupBarrier();

  var out_v = 0.0;
  for (var tk = 0u; tk < T; tk += 1u) {
    out_v += sh_scores[tk] * arena[P.p2 + tk * H + h_off + d];
  }
  arena[P.p3 + tq * H + h_off + d] = out_v;
}

// Kernel 5: Pool [CLS, mean_patches] -> arena[outOff..outOff + 2*H]
// p0=xOff, p1=outOff, p2=T, p3=H
@compute @workgroup_size(64)
fn vit_pool_cls_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  let H = P.p3;
  if (d >= H) { return; }
  let T = P.p2;
  arena[P.p1 + d] = arena[P.p0 + d];
  var acc = 0.0;
  for (var t = 1u; t < T; t += 1u) {
    acc += arena[P.p0 + t * H + d];
  }
  arena[P.p1 + H + d] = acc / f32(T - 1u);
}

// Kernel 6: Bridge fp16 linear (1D vector matvec)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wWordOff, p5=bWordOff
@compute @workgroup_size(64)
fn linear_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }
  let in_dim = P.p2;
  let w_base = o * in_dim;
  var acc = w_f32(P.p5 + o);
  for (var k = 0u; k < in_dim; k += 1u) {
    acc += arena[P.p0 + k] * w_f16(P.p4, w_base + k);
  }
  arena[P.p1 + o] = acc;
}

// Kernel 6b: Bridge row-wise signed int8 linear (1D vector matvec)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wQByteOff, p5=scaleWordOff, p6=bWordOff
@compute @workgroup_size(64)
fn linear_i8(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }
  let in_dim = P.p2;
  let row_byte = P.p4 + o * in_dim;
  var dot_sum = 0.0;
  for (var k = 0u; k < in_dim; k += 1u) {
    let idx = row_byte + k;
    let word = weights_u32[idx >> 2u];
    let q = bitcast<i32>(word << (24u - 8u * (idx & 3u))) >> 24u;
    dot_sum += arena[P.p0 + k] * f32(q);
  }
  arena[P.p1 + o] = dot_sum * w_f32(P.p5 + o) + w_f32(P.p6 + o);
}

// Kernel 7: L2 Normalize vector in-place
// p0=xOff, p1=dim
@compute @workgroup_size(64)
fn l2_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let D = P.p1;
  var local_sq = 0.0;
  var d = tid;
  while (d < D) {
    let v = arena[P.p0 + d];
    sh_row[d] = v;
    local_sq += v * v;
    d += 64u;
  }
  sh_reduce[tid] = local_sq;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_norm = 1.0 / max(1e-12, sqrt(sh_reduce[0]));
  d = tid;
  while (d < D) {
    arena[P.p0 + d] = sh_row[d] * inv_norm;
    d += 64u;
  }
}
`;

const VISION_WGSL_F32 = `${VISION_WGSL_HEADER}\n${VISION_WGSL_LINEAR_F32}\n${VISION_WGSL_COMMON}`;
const VISION_WGSL_F16 = `enable f16;\n${VISION_WGSL_HEADER}\n${VISION_WGSL_LINEAR_F16}\n${VISION_WGSL_COMMON}`;

export class WebGpuVisionEngine {
  private device: GPUDevice;
  private m: BinaryPackManifest<VisionMeta>;
  public readonly precision: WebGpuPrecision;
  private uniformBuf: GPUBuffer;
  private weightsBuf: GPUBuffer;
  private arenaBuf: GPUBuffer;
  private readbackBuf: GPUBuffer;
  private bindGroup: GPUBindGroup;

  private pLinearI4: GPUComputePipeline;
  private pAddClsPos: GPUComputePipeline;
  private pLn: GPUComputePipeline;
  private pMha: GPUComputePipeline;
  private pPool: GPUComputePipeline;
  private pLinearF16: GPUComputePipeline;
  private pLinearI8: GPUComputePipeline;
  private pL2: GPUComputePipeline;

  /** Settles when the latest queued encode does. */
  private encodeTail: Promise<unknown> = Promise.resolve();

  private uniformCpu = new ArrayBuffer(MAX_VISION_OPS * UNIFORM_STRIDE_BYTES);
  private uniformU32 = new Uint32Array(this.uniformCpu);
  private uniformF32 = new Float32Array(this.uniformCpu);

  private readonly offPatches: number;
  private readonly offX: number;
  private readonly offNorm: number;
  private readonly offQ: number;
  private readonly offK: number;
  private readonly offV: number;
  private readonly offAttn: number;
  private readonly offFfn: number;
  private readonly offPooled: number;
  private readonly offBridgeHid: number;
  private readonly offEmb: number;

  private constructor(device: GPUDevice, assets: LoadedVisionAssets, precision: WebGpuPrecision) {
    this.device = device;
    this.m = assets.manifest;
    this.precision = precision;
    const { seqLen: T, hiddenSize: H, intermediateSize: FFN, patchSize, embDim } = this.m.meta;
    const numPatches = T - 1;
    const patchDim = 3 * patchSize * patchSize;

    let ptr = 0;
    const alloc = (n: number) => {
      const s = ptr;
      ptr += n;
      return s;
    };
    this.offPatches = alloc(numPatches * patchDim);
    this.offX = alloc(T * H);
    this.offNorm = alloc(T * H);
    this.offQ = alloc(T * H);
    this.offK = alloc(T * H);
    this.offV = alloc(T * H);
    this.offAttn = alloc(T * H);
    this.offFfn = alloc(T * FFN);
    this.offPooled = alloc(H * 2);
    this.offBridgeHid = alloc(embDim);
    this.offEmb = alloc(embDim);

    const align4 = (n: number) => (n + 3) & ~3;
    this.uniformBuf = device.createBuffer({
      size: MAX_VISION_OPS * UNIFORM_STRIDE_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.weightsBuf = device.createBuffer({
      size: align4(assets.buffer.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.weightsBuf, 0, assets.buffer);
    this.arenaBuf = device.createBuffer({
      size: ptr * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.readbackBuf = device.createBuffer({
      size: embDim * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const mod = device.createShaderModule({
      code: precision === 'f16' ? VISION_WGSL_F16 : VISION_WGSL_F32,
    });
    const mk = (ep: string) => device.createComputePipeline({ layout, compute: { module: mod, entryPoint: ep } });

    this.pLinearI4 = mk('linear_i4');
    this.pAddClsPos = mk('vit_add_cls_pos');
    this.pLn = mk('vit_layernorm');
    this.pMha = mk('vit_mha_sdpa');
    this.pPool = mk('vit_pool_cls_mean');
    this.pLinearF16 = mk('linear_f16');
    this.pLinearI8 = mk('linear_i8');
    this.pL2 = mk('l2_norm');

    this.bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE_BYTES } },
        { binding: 1, resource: { buffer: this.weightsBuf } },
        { binding: 2, resource: { buffer: this.arenaBuf } },
      ],
    });
  }

  public static async tryCreate(
    assets: LoadedVisionAssets,
    options?: WebGpuCreateOptions
  ): Promise<WebGpuVisionEngine | null> {
    if (typeof navigator === 'undefined' || !navigator.gpu) return null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const wantF16 = resolveWebGpuFp16Preference(options?.fp16);
      const supportsF16 = Boolean(adapter.features?.has('shader-f16'));

      if (wantF16 && supportsF16) {
        let f16Device: GPUDevice | null = null;
        try {
          f16Device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'] });
          const hasF16 = f16Device.features ? f16Device.features.has('shader-f16') : true;
          if (hasF16) {
            return new WebGpuVisionEngine(f16Device, assets, 'f16');
          }
          return new WebGpuVisionEngine(f16Device, assets, 'f32');
        } catch {
          f16Device?.destroy();
          // Fall back cleanly to standard f32 WebGPU device
        }
      }

      const device = await adapter.requestDevice();
      return new WebGpuVisionEngine(device, assets, 'f32');
    } catch {
      return null;
    }
  }

  public destroy(): void {
    this.device.destroy();
  }

  private w(name: string): number {
    const spec = this.m.tensors[name];
    if (!spec) throw new Error(`Missing vision tensor ${name}`);
    return spec.byteOffset >>> 2;
  }

  private wBytes(name: string): number {
    const spec = this.m.tensors[name];
    if (!spec) throw new Error(`Missing vision tensor ${name}`);
    return spec.byteOffset;
  }

  /**
   * Encodes share the arena, uniform and readback buffers, so they run one at a time
   * in call order. A failed run does not stall the queue.
   */
  public encodeRgbU8(
    rgbU8: Uint8Array | Uint8ClampedArray,
    mark?: (stage: string) => void
  ): Promise<Float32Array> {
    const run = this.encodeTail.then(() => this.runEncode(rgbU8, mark));
    this.encodeTail = run.catch(() => {});
    return run;
  }

  private async runEncode(
    rgbU8: Uint8Array | Uint8ClampedArray,
    mark?: (stage: string) => void
  ): Promise<Float32Array> {
    mark?.('encode queued');
    const { imgSize, patchSize, seqLen: T, hiddenSize: H, numHeads: NH, intermediateSize: FFN, numLayers: NL, layerNormEps: EPS, embDim, mean, std } =
      this.m.meta;
    const numPatches = T - 1;
    const patchDim = 3 * patchSize * patchSize;
    const headDim = H / NH;
    const invSqrtHead = 1.0 / Math.sqrt(headDim);

    const patches = rgbU8ToPatches(rgbU8, imgSize, patchSize, mean, std);
    this.device.queue.writeBuffer(this.arenaBuf, this.offPatches * 4, patches);

    const ops: Array<{ pipe: GPUComputePipeline; slot: number; gx: number; gy: number }> = [];
    let nextSlot = 0;
    const pushOp = (
      pipe: GPUComputePipeline,
      gx: number,
      gy: number,
      u: [number, number, number, number, number, number, number, number],
      f: [number, number, number, number] = [0, 0, 0, 0]
    ) => {
      const slot = nextSlot++;
      const base = slot * UNIFORM_STRIDE_U32;
      for (let i = 0; i < 8; i++) this.uniformU32[base + i] = u[i] >>> 0;
      for (let i = 0; i < 4; i++) this.uniformF32[base + 8 + i] = f[i];
      ops.push({ pipe, slot, gx, gy });
    };
    const ceil64 = (n: number) => Math.ceil(n / 64);
    const tileI4 = this.precision === 'f16';
    const gyFor = (n: number) => (tileI4 ? Math.ceil(n / 4) : n);
    const flagFor = (n: number, flag: number) => (tileI4 ? (n << 8) | flag : flag);

    // 1. Patch projection into x[1..65], then prepend CLS + add pos_embed
    pushOp(this.pLinearI4, ceil64(H), gyFor(numPatches), [
      this.offPatches, this.offX + H, patchDim, H, this.w('emb.patch.w.q'), this.w('emb.patch.w.scale'), this.w('emb.patch.b'), flagFor(numPatches, 0),
    ]);
    pushOp(this.pAddClsPos, ceil64(H), T, [
      this.offX, T, H, this.w('emb.cls'), this.w('emb.pos'), 0, 0, 0,
    ]);

    // 2. 12 Pre-LN Transformer blocks
    for (let l = 0; l < NL; l++) {
      const p = `l${l}`;
      pushOp(this.pLn, T, 1, [this.offX, this.offNorm, H, this.w(`${p}.ln1.w`), this.w(`${p}.ln1.b`), 0, 0, 0], [EPS, 0, 0, 0]);
      pushOp(this.pLinearI4, ceil64(H), gyFor(T), [this.offNorm, this.offQ, H, H, this.w(`${p}.q.w.q`), this.w(`${p}.q.w.scale`), this.w(`${p}.q.b`), flagFor(T, 0)]);
      pushOp(this.pLinearI4, ceil64(H), gyFor(T), [this.offNorm, this.offK, H, H, this.w(`${p}.k.w.q`), this.w(`${p}.k.w.scale`), this.w(`${p}.k.b`), flagFor(T, 0)]);
      pushOp(this.pLinearI4, ceil64(H), gyFor(T), [this.offNorm, this.offV, H, H, this.w(`${p}.v.w.q`), this.w(`${p}.v.w.scale`), this.w(`${p}.v.b`), flagFor(T, 0)]);
      pushOp(this.pMha, NH, T, [this.offQ, this.offK, this.offV, this.offAttn, T, H, headDim, 0], [invSqrtHead, 0, 0, 0]);
      pushOp(this.pLinearI4, ceil64(H), gyFor(T), [this.offAttn, this.offX, H, H, this.w(`${p}.o.w.q`), this.w(`${p}.o.w.scale`), this.w(`${p}.o.b`), flagFor(T, 2)]);

      pushOp(this.pLn, T, 1, [this.offX, this.offNorm, H, this.w(`${p}.ln2.w`), this.w(`${p}.ln2.b`), 0, 0, 0], [EPS, 0, 0, 0]);
      pushOp(this.pLinearI4, ceil64(FFN), gyFor(T), [this.offNorm, this.offFfn, H, FFN, this.w(`${p}.ff1.w.q`), this.w(`${p}.ff1.w.scale`), this.w(`${p}.ff1.b`), flagFor(T, 1)]);
      pushOp(this.pLinearI4, ceil64(H), gyFor(T), [this.offFfn, this.offX, FFN, H, this.w(`${p}.ff2.w.q`), this.w(`${p}.ff2.w.scale`), this.w(`${p}.ff2.b`), flagFor(T, 2)]);
    }

    // 3. Final LN -> [CLS, mean_patches] pool -> Bridge (i8_row or f16) -> L2 norm
    pushOp(this.pLn, T, 1, [this.offX, this.offX, H, this.w('ln_final.w'), this.w('ln_final.b'), 0, 0, 0], [EPS, 0, 0, 0]);
    pushOp(this.pPool, ceil64(H), 1, [this.offX, this.offPooled, T, H, 0, 0, 0, 0]);
    if (this.m.meta.bridgeQuant === 'i8_row') {
      pushOp(this.pLinearI8, ceil64(embDim), 1, [
        this.offPooled, this.offBridgeHid, H * 2, embDim, this.wBytes('bridge.fc1.w.q'), this.w('bridge.fc1.w.scale'), this.w('bridge.fc1.b'), 0,
      ]);
      pushOp(this.pLn, 1, 1, [this.offBridgeHid, this.offBridgeHid, embDim, this.w('bridge.ln1.w'), this.w('bridge.ln1.b'), 1, 0, 0], [1e-5, 0, 0, 0]);
      pushOp(this.pLinearI8, ceil64(embDim), 1, [
        this.offBridgeHid, this.offEmb, embDim, embDim, this.wBytes('bridge.fc2.w.q'), this.w('bridge.fc2.w.scale'), this.w('bridge.fc2.b'), 0,
      ]);
    } else {
      pushOp(this.pLinearF16, ceil64(embDim), 1, [this.offPooled, this.offBridgeHid, H * 2, embDim, this.w('bridge.fc1.w'), this.w('bridge.fc1.b'), 0, 0]);
      pushOp(this.pLn, 1, 1, [this.offBridgeHid, this.offBridgeHid, embDim, this.w('bridge.ln1.w'), this.w('bridge.ln1.b'), 1, 0, 0], [1e-5, 0, 0, 0]);
      pushOp(this.pLinearF16, ceil64(embDim), 1, [this.offBridgeHid, this.offEmb, embDim, embDim, this.w('bridge.fc2.w'), this.w('bridge.fc2.b'), 0, 0]);
    }
    pushOp(this.pL2, 1, 1, [this.offEmb, embDim, 0, 0, 0, 0, 0, 0]);

    this.device.queue.writeBuffer(this.uniformBuf, 0, new Uint32Array(this.uniformCpu, 0, nextSlot * UNIFORM_STRIDE_U32));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const op of ops) {
      pass.setPipeline(op.pipe);
      pass.setBindGroup(0, this.bindGroup, [op.slot * UNIFORM_STRIDE_BYTES]);
      pass.dispatchWorkgroups(op.gx, op.gy, 1);
    }
    pass.end();
    enc.copyBufferToBuffer(this.arenaBuf, this.offEmb * 4, this.readbackBuf, 0, embDim * 4);
    this.device.queue.submit([enc.finish()]);
    mark?.('encode submit');

    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const emb = new Float32Array(this.readbackBuf.getMappedRange().slice(0));
    this.readbackBuf.unmap();
    return emb;
  }
}

export class CambiumVisionEngine {
  private gpu: WebGpuVisionEngine | null;
  private cpu: CpuVisionEngine;
  public readonly backend: 'webgpu' | 'cpu';
  public readonly precision: WebGpuPrecision;
  public readonly imgSize: number;

  private constructor(assets: LoadedVisionAssets, gpu: WebGpuVisionEngine | null) {
    this.gpu = gpu;
    this.cpu = new CpuVisionEngine(assets);
    this.backend = gpu ? 'webgpu' : 'cpu';
    this.precision = gpu ? gpu.precision : 'f32';
    this.imgSize = assets.manifest.meta.imgSize;
  }

  private static async warmupGpu(gpu: WebGpuVisionEngine, imgSize: number): Promise<void> {
    const test = new Uint8Array(imgSize * imgSize * 3).fill(128);
    const emb = await gpu.encodeRgbU8(test);
    let normSq = 0;
    for (let i = 0; i < emb.length; i++) {
      if (!Number.isFinite(emb[i])) throw new Error('Non-finite WebGPU vision output');
      normSq += emb[i] * emb[i];
    }
    if (normSq < 0.5 || normSq > 1.5) {
      throw new Error(`Invalid WebGPU vision embedding norm^2=${normSq}`);
    }
  }

  public static async load(
    baseUrl = '/models',
    options?: WebGpuCreateOptions
  ): Promise<CambiumVisionEngine> {
    const assets = await loadVisionAssets(baseUrl);
    const imgSize = assets.manifest.meta.imgSize;
    let gpu = await WebGpuVisionEngine.tryCreate(assets, options);
    if (gpu) {
      try {
        await CambiumVisionEngine.warmupGpu(gpu, imgSize);
      } catch (err) {
        if (gpu.precision === 'f16') {
          console.warn('[CambiumVision] WebGPU f16 warm-up failed, retrying in f32:', err);
          gpu.destroy();
          gpu = await WebGpuVisionEngine.tryCreate(assets, { fp16: false });
          if (gpu) {
            try {
              await CambiumVisionEngine.warmupGpu(gpu, imgSize);
            } catch (err2) {
              console.warn('[CambiumVision] WebGPU f32 warm-up failed, falling back to CPU:', err2);
              gpu.destroy();
              gpu = null;
            }
          }
        } else {
          console.warn('[CambiumVision] WebGPU warm-up failed, falling back to CPU:', err);
          gpu.destroy();
          gpu = null;
        }
      }
    }
    return new CambiumVisionEngine(assets, gpu);
  }

  /** `mark` closes timing stages inside a WebGPU encode. */
  public async encodeRgbU8(
    rgbU8: Uint8Array | Uint8ClampedArray,
    mark?: (stage: string) => void
  ): Promise<{
    embedding: Float32Array;
    latencyMs: number;
    backend: 'webgpu' | 'cpu';
    precision: WebGpuPrecision;
  }> {
    const t0 = performance.now();
    const embedding = this.gpu ? await this.gpu.encodeRgbU8(rgbU8, mark) : this.cpu.encodeRgbU8(rgbU8);
    return {
      embedding,
      latencyMs: performance.now() - t0,
      backend: this.backend,
      precision: this.precision,
    };
  }

  /** Dev helper: compare live browser vision engine outputs directly against exported PyTorch fixtures. */
  public async verifyBrowserParity(baseUrl = '/models'): Promise<{
    backend: 'webgpu' | 'cpu';
    precision: WebGpuPrecision;
    fixtureSet: string;
    minCos: number;
    maxAbsErr: number;
    cases: Array<{ id: string; cos: number; maxAbsErr: number; latencyMs: number }>;
  }> {
    const fixtureSet = 'vision_parity_fixtures.json';
    const resp = await fetch(`${baseUrl}/${fixtureSet}`);
    const fixtures = (await resp.json()) as Array<{
      id: string;
      rgb_u8_b64: string;
      embedding_quant: number[];
    }>;

    const cases: Array<{ id: string; cos: number; maxAbsErr: number; latencyMs: number }> = [];
    let minCos = 1;
    let maxAbsErr = 0;

    for (const fx of fixtures) {
      const binStr = atob(fx.rgb_u8_b64);
      const rgb = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) rgb[i] = binStr.charCodeAt(i);

      const { embedding, latencyMs } = await this.encodeRgbU8(rgb);
      let dot = 0;
      let na = 0;
      let nb = 0;
      let caseMaxAbs = 0;
      for (let i = 0; i < embedding.length; i++) {
        const a = embedding[i];
        const b = fx.embedding_quant[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        caseMaxAbs = Math.max(caseMaxAbs, Math.abs(a - b));
      }
      const cos = dot / (Math.sqrt(na) * Math.sqrt(nb));
      minCos = Math.min(minCos, cos);
      maxAbsErr = Math.max(maxAbsErr, caseMaxAbs);
      cases.push({
        id: fx.id,
        cos: Number(cos.toFixed(6)),
        maxAbsErr: Number(caseMaxAbs.toFixed(6)),
        latencyMs: Number(latencyMs.toFixed(2)),
      });
    }

    return {
      backend: this.backend,
      precision: this.precision,
      fixtureSet,
      minCos: Number(minCos.toFixed(6)),
      maxAbsErr: Number(maxAbsErr.toFixed(6)),
      cases,
    };
  }
}
