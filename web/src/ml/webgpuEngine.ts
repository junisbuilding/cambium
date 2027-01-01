import { projectGenomeVector } from './cpuEngine';
import {
  BinaryPackManifest,
  FlowHeadMeta,
  LoadedModelAssets,
  MiniLmMeta,
  ReadoutMeta,
} from './weights';

const UNIFORM_STRIDE_BYTES = 256; // WebGPU spec guaranteed minUniformBufferOffsetAlignment
const UNIFORM_STRIDE_U32 = UNIFORM_STRIDE_BYTES / 4;
const INITIAL_OP_SLOTS = 768;

export type WebGpuPrecision = 'f16' | 'f32';

export interface WebGpuCreateOptions {
  /** Override auto shader-f16 selection (true = use f16 when supported, false = force f32). */
  fp16?: boolean;
}

/**
 * Resolves whether WebGPU engines should attempt the optional `shader-f16` path.
 * Priority: explicit `override` arg -> URL query `?fp16=0|1` -> default `true` (auto when supported).
 */
export function resolveWebGpuFp16Preference(override?: boolean): boolean {
  if (typeof override === 'boolean') return override;
  if (typeof globalThis !== 'undefined' && 'location' in globalThis) {
    try {
      const search = (globalThis as { location?: { search?: string } }).location?.search;
      if (search) {
        const param = new URLSearchParams(search).get('fp16');
        if (param === '0' || param === 'false') return false;
        if (param === '1' || param === 'true') return true;
      }
    } catch {
      // ignore malformed URL / non-browser environments
    }
  }
  return true;
}

/**
 * Single WGSL shader module housing all compute kernels for:
 *   1. Int4/Int8-quantized MiniLM BERT encoder
 *   2. AttentionResidualReadout
 *   3. Gated flow head with f32, f16 or row-scaled int8 linear weights
 *
 * All weights live in static storage buffers (`minilm_u32`, `flow_u32`, `readout_u32`),
 * and all activations stay GPU-resident inside a single scratch arena (`arena`) for a
 * single command-buffer submission + single readback per prompt.
 *
 * When `shader-f16` is enabled, `CAMBIUM_WGSL_F16` prepends `enable f16;` at the very
 * top and uses native `vec4<f16>` / `bitcast<vec2<f16>>` math in the int4/int8/f16
 * linear & SVD embedding kernels while keeping LayerNorm (`eps=1e-12`), Softmax,
 * GELU/SiLU, and 12-step Flow ODE integration strictly in `f32`.
 */
const CAMBIUM_WGSL_HEADER = /* wgsl */ `
struct Params {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> minilm_u32: array<u32>;
@group(0) @binding(2) var<storage, read> flow_u32: array<u32>;
@group(0) @binding(3) var<storage, read> token_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> arena: array<f32>;
@group(0) @binding(5) var<storage, read> readout_u32: array<u32>;

fn u32_as_f32(idx: u32) -> f32 {
  return bitcast<f32>(minilm_u32[idx]);
}

fn flow_as_f32(idx: u32) -> f32 {
  return bitcast<f32>(flow_u32[idx]);
}

fn readout_as_f32(idx: u32) -> f32 {
  return bitcast<f32>(readout_u32[idx]);
}

fn minilm_f16_at(u32_base: u32, elem_idx: u32) -> f32 {
  let pair = unpack2x16float(minilm_u32[u32_base + (elem_idx >> 1u)]);
  return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn flow_f16_at(u32_base: u32, elem_idx: u32) -> f32 {
  let pair = unpack2x16float(flow_u32[u32_base + (elem_idx >> 1u)]);
  return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

// Fast accurate erf approximation (Abramowitz & Stegun 7.1.26) matching PyTorch GELU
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

// ---------------------------------------------------------------------------
// Kernel 1: BERT Word (int8) + Pos + Type0 + LayerNorm (1 workgroup per token)
// p0=seqLen, p1=H, p2=wordQWordOff, p3=wordScaleWordOff, p4=posWordOff,
// p5=type0WordOff, p6=lnWWordOff, p7=lnBWordOff, f0=eps, f1=bitcast(outArenaOff)
// ---------------------------------------------------------------------------
var<workgroup> sh_reduce: array<f32, 64>;
var<workgroup> sh_tok: array<f32, 384>;

@compute @workgroup_size(64)
fn bert_embed_ln(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let H = P.p1;
  let token_id = token_ids[t];
  let out_off = bitcast<u32>(P.f1) + t * H;

  let w_row_words = P.p2 + token_id * (H / 4u);
  let sc = u32_as_f32(P.p3 + token_id);
  let pos_row = P.p4 + t * H;
  let type0 = P.p5;

  // Each of 64 threads processes 6 elements (H=384)
  var local_sum = 0.0;
  var d = tid;
  while (d < H) {
    let word = minilm_u32[w_row_words + (d >> 2u)];
    let shift = (d & 3u) * 8u;
    let q_val = f32(extractBits(bitcast<i32>(word), shift, 8u));
    let val = q_val * sc + u32_as_f32(pos_row + d) + u32_as_f32(type0 + d);
    sh_tok[d] = val;
    local_sum += val;
    d += 64u;
  }

  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(H);

  var local_var = 0.0;
  d = tid;
  while (d < H) {
    let diff = sh_tok[d] - mean;
    local_var += diff * diff;
    d += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(H) + P.f0);

  d = tid;
  while (d < H) {
    let normed = (sh_tok[d] - mean) * inv_std;
    arena[out_off + d] = normed * u32_as_f32(P.p6 + d) + u32_as_f32(P.p7 + d);
    d += 64u;
  }
}

// Kernel 1b: BERT Word (int4_g32) + Pos + Type0 + LayerNorm (1 workgroup per token)
@compute @workgroup_size(64)
fn bert_embed_ln_i4(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let H = P.p1;
  let token_id = token_ids[t];
  let out_off = bitcast<u32>(P.f1) + t * H;

  let w_row_words = P.p2 + token_id * (H >> 3u);
  let n_groups = H >> 5u;
  let scale_row_u32 = P.p3 + token_id * (n_groups >> 1u);
  let pos_row = P.p4 + t * H;
  let type0 = P.p5;

  var local_sum = 0.0;
  var d = tid;
  while (d < H) {
    let word = minilm_u32[w_row_words + (d >> 3u)];
    let q_val = f32((word >> ((d & 7u) * 4u)) & 0xFu) - 8.0;
    let sc = minilm_f16_at(scale_row_u32, d >> 5u);
    let val = q_val * sc + u32_as_f32(pos_row + d) + u32_as_f32(type0 + d);
    sh_tok[d] = val;
    local_sum += val;
    d += 64u;
  }

  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(H);

  var local_var = 0.0;
  d = tid;
  while (d < H) {
    let diff = sh_tok[d] - mean;
    local_var += diff * diff;
    d += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(H) + P.f0);

  d = tid;
  while (d < H) {
    let normed = (sh_tok[d] - mean) * inv_std;
    arena[out_off + d] = normed * u32_as_f32(P.p6 + d) + u32_as_f32(P.p7 + d);
    d += 64u;
  }
}
`;

const CAMBIUM_WGSL_KERNELS_F32 = /* wgsl */ `
// Kernel 1c: BERT Factorized Word (U int4_g32 [V, R] @ V f16 [R, H]) + Pos + Type0 + LayerNorm
// p0=R, p1=H, p2=uQWordOff, p3=uScaleWordOff, p4=posOff, p5=type0Off, p6=lnWOff, p7=lnBOff,
// f0=eps, f1(u32)=outOff, f2(u32)=vWordOff
var<workgroup> sh_emb_u: array<f32, 256>;

@compute @workgroup_size(64)
fn bert_embed_ln_i4_svd(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let R = P.p0;
  let H = P.p1;
  let token_id = token_ids[t];
  let out_off = bitcast<u32>(P.f1) + t * H;
  let v_base = bitcast<u32>(P.f2);

  let u_row_words = P.p2 + token_id * (R >> 3u);
  let n_groups = R >> 5u;
  let scale_row_u32 = P.p3 + token_id * (n_groups >> 1u);
  let pos_row = P.p4 + t * H;
  let type0 = P.p5;

  var r = tid;
  while (r < R) {
    let word = minilm_u32[u_row_words + (r >> 3u)];
    let q_val = f32((word >> ((r & 7u) * 4u)) & 0xFu) - 8.0;
    let sc = minilm_f16_at(scale_row_u32, r >> 5u);
    sh_emb_u[r] = q_val * sc;
    r += 64u;
  }
  workgroupBarrier();

  var local_sum = 0.0;
  var d = tid;
  while (d < H) {
    var acc = u32_as_f32(pos_row + d) + u32_as_f32(type0 + d);
    for (var k = 0u; k < R; k += 1u) {
      acc += sh_emb_u[k] * minilm_f16_at(v_base, k * H + d);
    }
    sh_tok[d] = acc;
    local_sum += acc;
    d += 64u;
  }

  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(H);

  var local_var = 0.0;
  d = tid;
  while (d < H) {
    let diff = sh_tok[d] - mean;
    local_var += diff * diff;
    d += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(H) + P.f0);

  d = tid;
  while (d < H) {
    let normed = (sh_tok[d] - mean) * inv_std;
    arena[out_off + d] = normed * u32_as_f32(P.p6 + d) + u32_as_f32(P.p7 + d);
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Int8 Quantized Linear (inDim multiple of 4)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wQWordOff, p5=scaleWordOff,
// p6=biasWordOff, p7=flags (0=plain, 1=gelu, 2=add_to_out)
// Dispatch: (ceil(outDim / 64), seqLen, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn linear_i8(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let o = gid.x;
  let t = gid.y;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let in_base = P.p0 + t * in_dim;
  let w_words_per_row = in_dim >> 2u;
  let w_row_base = P.p4 + o * w_words_per_row;

  var acc = 0.0;
  for (var k4 = 0u; k4 < w_words_per_row; k4 += 1u) {
    let word = bitcast<i32>(minilm_u32[w_row_base + k4]);
    let k = k4 << 2u;
    let q0 = f32(extractBits(word, 0u, 8u));
    let q1 = f32(extractBits(word, 8u, 8u));
    let q2 = f32(extractBits(word, 16u, 8u));
    let q3 = f32(extractBits(word, 24u, 8u));
    acc += arena[in_base + k] * q0
         + arena[in_base + k + 1u] * q1
         + arena[in_base + k + 2u] * q2
         + arena[in_base + k + 3u] * q3;
  }

  var val = acc * u32_as_f32(P.p5 + o) + u32_as_f32(P.p6 + o);
  let out_idx = P.p1 + t * out_dim + o;
  if (P.p7 == 1u) {
    val = gelu_exact(val);
    arena[out_idx] = val;
  } else if (P.p7 == 2u) {
    arena[out_idx] = arena[out_idx] + val;
  } else {
    arena[out_idx] = val;
  }
}

// Kernel 2b: Int4 Group-32 Quantized Linear (inDim multiple of 32, even group count)
@compute @workgroup_size(64)
fn linear_i4(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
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

  var acc = u32_as_f32(P.p6 + o);
  for (var g = 0u; g < n_groups; g += 1u) {
    let sc = minilm_f16_at(scale_row_u32, g);
    let g_word_base = w_row_base + (g << 2u);
    let g_in_base = in_base + (g << 5u);
    var dot32 = 0.0;
    for (var w4 = 0u; w4 < 4u; w4 += 1u) {
      let word = minilm_u32[g_word_base + w4];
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

const CAMBIUM_WGSL_KERNELS_F16 = /* wgsl */ `
// Kernel 1c (f16): BERT Factorized Word (U int4_g32 [V, R] @ V f16 [R, H]) + f32 LayerNorm
var<workgroup> sh_emb_u: array<f32, 256>;

@compute @workgroup_size(64)
fn bert_embed_ln_i4_svd(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let R = P.p0;
  let H = P.p1;
  let token_id = token_ids[t];
  let out_off = bitcast<u32>(P.f1) + t * H;
  let v_base = bitcast<u32>(P.f2);

  let u_row_words = P.p2 + token_id * (R >> 3u);
  let n_groups = R >> 5u;
  let scale_row_u32 = P.p3 + token_id * (n_groups >> 1u);
  let pos_row = P.p4 + t * H;
  let type0 = P.p5;

  var r = tid;
  while (r < R) {
    let word = minilm_u32[u_row_words + (r >> 3u)];
    let q_val = f32((word >> ((r & 7u) * 4u)) & 0xFu) - 8.0;
    let sc_pair = bitcast<vec2<f16>>(minilm_u32[scale_row_u32 + (r >> 6u)]);
    let sc = select(f32(sc_pair.x), f32(sc_pair.y), ((r >> 5u) & 1u) != 0u);
    sh_emb_u[r] = q_val * sc;
    r += 64u;
  }
  workgroupBarrier();

  var local_sum = 0.0;
  var d = tid * 2u;
  while (d < H) {
    var acc_f = vec2<f32>(
      u32_as_f32(pos_row + d) + u32_as_f32(type0 + d),
      u32_as_f32(pos_row + d + 1u) + u32_as_f32(type0 + d + 1u)
    );
    for (var k = 0u; k < R; k += 1u) {
      let v_pair = vec2<f32>(bitcast<vec2<f16>>(minilm_u32[v_base + ((k * H + d) >> 1u)]));
      acc_f = fma(vec2<f32>(sh_emb_u[k]), v_pair, acc_f);
    }
    sh_tok[d] = acc_f.x;
    sh_tok[d + 1u] = acc_f.y;
    local_sum += acc_f.x + acc_f.y;
    d += 128u;
  }

  // LayerNorm strictly in f32 (eps = 1e-12 underflows f16)
  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(H);

  var local_var = 0.0;
  var di = tid;
  while (di < H) {
    let diff = sh_tok[di] - mean;
    local_var += diff * diff;
    di += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(H) + P.f0);

  di = tid;
  while (di < H) {
    let normed = (sh_tok[di] - mean) * inv_std;
    arena[out_off + di] = normed * u32_as_f32(P.p6 + di) + u32_as_f32(P.p7 + di);
    di += 64u;
  }
}

// Kernel 2 (f16): Int8 Quantized Linear using vec4<f16> products -> f32 accumulation
@compute @workgroup_size(64)
fn linear_i8(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let o = gid.x;
  let t = gid.y;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let in_base = P.p0 + t * in_dim;
  let w_words_per_row = in_dim >> 2u;
  let w_row_base = P.p4 + o * w_words_per_row;

  var acc = 0.0;
  for (var k4 = 0u; k4 < w_words_per_row; k4 += 1u) {
    let word = bitcast<i32>(minilm_u32[w_row_base + k4]);
    let k = k4 << 2u;
    let q = vec4<f16>(
      f16(extractBits(word, 0u, 8u)),
      f16(extractBits(word, 8u, 8u)),
      f16(extractBits(word, 16u, 8u)),
      f16(extractBits(word, 24u, 8u))
    );
    let x = vec4<f16>(
      f16(arena[in_base + k]),
      f16(arena[in_base + k + 1u]),
      f16(arena[in_base + k + 2u]),
      f16(arena[in_base + k + 3u])
    );
    let prod = x * q;
    acc += f32(prod.x + prod.y) + f32(prod.z + prod.w);
  }

  var val = acc * u32_as_f32(P.p5 + o) + u32_as_f32(P.p6 + o);
  let out_idx = P.p1 + t * out_dim + o;
  if (P.p7 == 1u) {
    arena[out_idx] = gelu_exact(val);
  } else if (P.p7 == 2u) {
    arena[out_idx] = arena[out_idx] + val;
  } else {
    arena[out_idx] = val;
  }
}

// Kernel 2b (f16): 4-Token-Tiled Int4 Group-32 Linear with packed vec4<f16> FMA + vec4<f16> LDS cache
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

  let bias = select(0.0, u32_as_f32(P.p6 + safe_o), in_bounds);
  var acc0 = bias;
  var acc1 = bias;
  var acc2 = bias;
  var acc3 = bias;

  let c8 = vec4<f16>(8.0h);
  let mask = vec4<u32>(0xFu);
  let sh_lo = vec4<u32>(0u, 4u, 8u, 12u);
  let sh_hi = vec4<u32>(16u, 20u, 24u, 28u);

  // Each of the 64 threads loads one vec4<f16> (4 tokens x 16 vec4s = 64 vec4s per 2 groups)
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
      let sc_pair = bitcast<vec2<f16>>(minilm_u32[scale_row_u32 + (g2 >> 1u)]);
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
          let word = minilm_u32[g_word_base + w4];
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

const CAMBIUM_WGSL_COMMON = /* wgsl */ `

// ---------------------------------------------------------------------------
// Kernel 3: Multi-Head Scaled Dot-Product Attention (headDim = 32, T <= 64)
// p0=qOff, p1=kOff, p2=vOff, p3=outOff, p4=seqLen, p5=H, p6=headDim
// Dispatch: (numHeads, seqLen, 1), workgroup_size(32) — 1 thread per head dim
// ---------------------------------------------------------------------------
var<workgroup> sh_scores: array<f32, 64>;
var<workgroup> sh_dot: array<f32, 32>;

@compute @workgroup_size(32)
fn bert_mha_sdpa(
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

  // Compute Q[tq] . K[tk] for each tk in 0..T-1
  for (var tk = 0u; tk < T; tk += 1u) {
    let k_val = arena[P.p1 + tk * H + h_off + d];
    sh_dot[d] = q_val * k_val;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
      if (d < stride) { sh_dot[d] += sh_dot[d + stride]; }
      workgroupBarrier();
    }
    if (d == 0u) {
      sh_scores[tk] = sh_dot[0] * inv_sqrt_d;
    }
    workgroupBarrier();
  }

  // Numerically stable softmax across T scores (computed cleanly by thread 0)
  if (d == 0u) {
    var max_s = -1e30;
    for (var tk = 0u; tk < T; tk += 1u) {
      max_s = max(max_s, sh_scores[tk]);
    }
    var sum_e = 0.0;
    for (var tk = 0u; tk < T; tk += 1u) {
      let e = exp(sh_scores[tk] - max_s);
      sh_scores[tk] = e;
      sum_e += e;
    }
    let inv_sum = 1.0 / sum_e;
    for (var tk = 0u; tk < T; tk += 1u) {
      sh_scores[tk] *= inv_sum;
    }
  }
  workgroupBarrier();

  // Weighted sum over V for this head dimension d
  var out_v = 0.0;
  for (var tk = 0u; tk < T; tk += 1u) {
    out_v += sh_scores[tk] * arena[P.p2 + tk * H + h_off + d];
  }
  arena[P.p3 + tq * H + h_off + d] = out_v;
}

// ---------------------------------------------------------------------------
// Kernel 4: BERT LayerNorm in-place (weights in minilm_u32)
// p0=xOff, p1=dim, p2=wWordOff, p3=bWordOff, f0=eps
// Dispatch: (seqLen, 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn bert_layernorm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let t = wid.x;
  let tid = lid.x;
  let H = P.p1;
  let base = P.p0 + t * H;

  var local_sum = 0.0;
  var d = tid;
  while (d < H) {
    let v = arena[base + d];
    sh_tok[d] = v;
    local_sum += v;
    d += 64u;
  }
  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(H);

  var local_var = 0.0;
  d = tid;
  while (d < H) {
    let diff = sh_tok[d] - mean;
    local_var += diff * diff;
    d += 64u;
  }
  sh_reduce[tid] = local_var;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(sh_reduce[0] / f32(H) + P.f0);

  d = tid;
  while (d < H) {
    arena[base + d] = (sh_tok[d] - mean) * inv_std * u32_as_f32(P.p2 + d) + u32_as_f32(P.p3 + d);
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: Mean Pool over T tokens (+ optional L2 Normalize) -> arena[outOff..outOff+H]
// p0=xOff, p1=outOff, p2=seqLen, p3=H, p4=skipL2 (0=normalize, 1=raw mean)
// Dispatch: (1, 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn bert_mean_pool_l2(
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let T = P.p2;
  let H = P.p3;
  let inv_t = 1.0 / f32(T);

  var local_sq = 0.0;
  var d = tid;
  while (d < H) {
    var acc = 0.0;
    for (var t = 0u; t < T; t += 1u) {
      acc += arena[P.p0 + t * H + d];
    }
    let m = acc * inv_t;
    sh_tok[d] = m;
    local_sq += m * m;
    d += 64u;
  }
  if (P.p4 != 0u) {
    d = tid;
    while (d < H) {
      arena[P.p1 + d] = sh_tok[d];
      d += 64u;
    }
    return;
  }
  sh_reduce[tid] = local_sq;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let inv_norm = 1.0 / max(1e-12, sqrt(sh_reduce[0]));

  d = tid;
  while (d < H) {
    arena[P.p1 + d] = sh_tok[d] * inv_norm;
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5b: AttentionResidualReadout LayerNorm (weights in readout_u32)
// p0=inOff, p1=outOff, p2=dim (<=384), p3=wWordOff, p4=bWordOff, f0=eps
// Dispatch: (seqLen, 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn readout_layernorm(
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
    sh_tok[d] = v;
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
    let diff = sh_tok[d] - mean;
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
    arena[out_base + d] = (sh_tok[d] - mean) * inv_std * readout_as_f32(P.p3 + d) + readout_as_f32(P.p4 + d);
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5c: AttentionResidualReadout Int8 Linear (bias-free, weights in readout_u32)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wQByteOff, p5=scaleWordOff,
// p6=flags (0=plain, 1=gelu, 2=add_to_out)
// Dispatch: (ceil(outDim / 64), seqLen, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn readout_linear_i8(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let o = gid.x;
  let t = gid.y;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let in_base = P.p0 + t * in_dim;
  let row = P.p4 + o * in_dim;
  var dot_sum = 0.0;
  for (var k = 0u; k < in_dim; k += 1u) {
    let idx = row + k;
    let word = readout_u32[idx >> 2u];
    let q = bitcast<i32>(word << (24u - 8u * (idx & 3u))) >> 24u;
    dot_sum += arena[in_base + k] * f32(q);
  }
  var val = dot_sum * readout_as_f32(P.p5 + o);
  let out_idx = P.p1 + t * out_dim + o;
  if (P.p6 == 1u) {
    arena[out_idx] = gelu_exact(val);
  } else if (P.p6 == 2u) {
    arena[out_idx] = arena[out_idx] + val;
  } else {
    arena[out_idx] = val;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5d: Multi-Query Softmax Attention Pooling over T tokens
// p0=logitsOff [T, Q], p1=valsOff [T, V], p2=outOff [Q, V], p3=T, p4=Q, p5=V
// Dispatch: (Q, 1, 1), workgroup_size(64)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn readout_attn_pool(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let q = wid.x;
  let tid = lid.x;
  let T = P.p3;
  let Q = P.p4;
  let V = P.p5;

  if (tid == 0u) {
    var max_l = -1e30;
    for (var t = 0u; t < T; t += 1u) {
      max_l = max(max_l, arena[P.p0 + t * Q + q]);
    }
    var sum_e = 0.0;
    for (var t = 0u; t < T; t += 1u) {
      let e = exp(arena[P.p0 + t * Q + q] - max_l);
      sh_scores[t] = e;
      sum_e += e;
    }
    let inv_sum = 1.0 / sum_e;
    for (var t = 0u; t < T; t += 1u) {
      sh_scores[t] *= inv_sum;
    }
  }
  workgroupBarrier();

  var d = tid;
  while (d < V) {
    var acc = 0.0;
    for (var t = 0u; t < T; t += 1u) {
      acc += sh_scores[t] * arena[P.p1 + t * V + d];
    }
    arena[P.p2 + q * V + d] = acc;
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5e: In-place L2 Normalization -> arena[vecOff..vecOff+dim]
// p0=vecOff, p1=dim (<=384)
// Dispatch: (1, 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn readout_l2_norm(
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let D = P.p1;
  var local_sq = 0.0;
  var d = tid;
  while (d < D) {
    let v = arena[P.p0 + d];
    sh_tok[d] = v;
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
    arena[P.p0 + d] = sh_tok[d] * inv_norm;
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 6: Flow Head f32 Linear (1D vector matvec)
// p0=inOff, p1=outOff, p2=inDim, p3=outDim, p4=wOff, p5=bOff,
// p6=flags (0=plain, 1=silu, 2=add_to_out)
// Dispatch: (ceil(outDim / 64), 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn linear_f32(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let o = gid.x;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let w_base = P.p4 + o * in_dim;
  var acc = flow_as_f32(P.p5 + o);
  for (var k = 0u; k < in_dim; k += 1u) {
    acc += arena[P.p0 + k] * flow_as_f32(w_base + k);
  }
  if (P.p6 == 1u) {
    arena[P.p1 + o] = silu(acc);
  } else if (P.p6 == 2u) {
    arena[P.p1 + o] = arena[P.p1 + o] + acc;
  } else {
    arena[P.p1 + o] = acc;
  }
}

// Kernel 6b: Flow Head fp16-weight Linear (supports arbitrary even or odd inDim)
@compute @workgroup_size(64)
fn linear_f16(
  @builtin(global_invocation_id) gid: vec3<u32>
) {
  let o = gid.x;
  let out_dim = P.p3;
  if (o >= out_dim) { return; }

  let in_dim = P.p2;
  let w_elem_base = o * in_dim;
  var acc = flow_as_f32(P.p5 + o);
  for (var k = 0u; k < in_dim; k += 1u) {
    acc += arena[P.p0 + k] * flow_f16_at(P.p4, w_elem_base + k);
  }
  if (P.p6 == 1u) {
    arena[P.p1 + o] = silu(acc);
  } else if (P.p6 == 2u) {
    arena[P.p1 + o] = arena[P.p1 + o] + acc;
  } else {
    arena[P.p1 + o] = acc;
  }
}

// Kernel 6c: p4 is a byte offset, p7 is the f32 row-scale word offset.
// Rows are contiguous, so even the first byte of a row may be mid-word.
@compute @workgroup_size(64)
fn flow_linear_i8(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= P.p3) { return; }
  let row = P.p4 + o * P.p2;
  var dot_sum = 0.0;
  for (var k = 0u; k < P.p2; k += 1u) {
    let idx = row + k;
    let word = flow_u32[idx >> 2u];
    let q = bitcast<i32>(word << (24u - 8u * (idx & 3u))) >> 24u;
    dot_sum += arena[P.p0 + k] * f32(q);
  }
  var val = flow_as_f32(P.p5 + o) + dot_sum * flow_as_f32(P.p7 + o);
  if (P.p6 == 1u) {
    val = silu(val);
  } else if (P.p6 == 2u) {
    val += arena[P.p1 + o];
  }
  arena[P.p1 + o] = val;
}

// ---------------------------------------------------------------------------
// Kernel 7: Flow Head f32 LayerNorm (optional SiLU or time FiLM)
// p0=inOff, p1=outOff, p2=dim, p3=wOff, p4=bOff, p5=applySilu (0|1), f0=eps
// p6=arena offset of [scale, bias] for residual blocks, zero otherwise
// Dispatch: (1, 1, 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn flow_layernorm(
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let D = P.p2;

  var local_sum = 0.0;
  var d = tid;
  while (d < D) {
    // Flow widths need not fit the BERT token cache.
    local_sum += arena[P.p0 + d];
    d += 64u;
  }
  sh_reduce[tid] = local_sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_reduce[tid] += sh_reduce[tid + stride]; }
    workgroupBarrier();
  }
  let mean = sh_reduce[0] / f32(D);
  workgroupBarrier();

  var local_var = 0.0;
  d = tid;
  while (d < D) {
    let diff = arena[P.p0 + d] - mean;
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
    var val = (arena[P.p0 + d] - mean) * inv_std * flow_as_f32(P.p3 + d) + flow_as_f32(P.p4 + d);
    if (P.p6 != 0u) {
      val = val * (1.0 + arena[P.p6 + d]) + arena[P.p6 + D + d];
    }
    if (P.p5 == 1u) {
      val = silu(val);
    }
    arena[P.p1 + d] = val;
    d += 64u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 8: Flow Euler Step + Time Embedding Prep + Final Gated Mix
// mode p0:
//   0 = write sinusoidal time_emb(f0) into arena[p1..p1+p2]
//   1 = euler step: arena[p1+i] += f0 * arena[p2+i] (length p3)
//   2 = gate finalize + mix:
//       gate = snap(sigmoid(arena[p1+i] * f0))
//       arena[p4+i] = gate
//       arena[p5+i] = (1 - gate) * arena[p2+i] + gate * arena[p3+i]
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn flow_misc(
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let i = lid.x;
  if (P.p0 == 0u) {
    let half = P.p2 >> 1u;
    if (i < half) {
      let log_base = 6.907755278982137; // ln(1000)
      let freq = exp(-log_base * f32(i) / f32(max(1u, half - 1u)));
      let arg = P.f0 * freq * 6.283185307179586;
      arena[P.p1 + i] = sin(arg);
      arena[P.p1 + half + i] = cos(arg);
    }
  } else if (P.p0 == 1u) {
    if (i < P.p3) {
      arena[P.p1 + i] = arena[P.p1 + i] + P.f0 * arena[P.p2 + i];
    }
  } else if (P.p0 == 2u) {
    if (i < P.p6) {
      let z = clamp(arena[P.p1 + i] * P.f0, -60.0, 60.0);
      var g = 1.0 / (1.0 + exp(-z));
      if (g < 0.08) { g = 0.0; }
      else if (g > 0.92) { g = 1.0; }
      arena[P.p4 + i] = g;
      arena[P.p5 + i] = (1.0 - g) * arena[P.p2 + i] + g * arena[P.p3 + i];
    }
  } else if (P.p0 == 3u) {
    // CFG Euler update: x += dt * (v_uncond + w * (v_cond - v_uncond)), mirrored into both flowIn buffers
    if (i < P.p5) {
      let vc = arena[P.p3 + i];
      let vu = arena[P.p4 + i];
      let x_next = arena[P.p1 + i] + P.f0 * (vu + P.f1 * (vc - vu));
      arena[P.p1 + i] = x_next;
      arena[P.p2 + i] = x_next;
    }
  }
}
`;

const CAMBIUM_WGSL_F32 = `${CAMBIUM_WGSL_HEADER}\n${CAMBIUM_WGSL_KERNELS_F32}\n${CAMBIUM_WGSL_COMMON}`;
const CAMBIUM_WGSL_F16 = `enable f16;\n${CAMBIUM_WGSL_HEADER}\n${CAMBIUM_WGSL_KERNELS_F16}\n${CAMBIUM_WGSL_COMMON}`;

export interface GpuInference {
  zOut: Float32Array;
  gate: Float32Array;
  embedding: Float32Array;
}

/**
 * Custom zero-dependency WebGPU WGSL inference engine running both
 * quantized all-MiniLM-L6-v2 and CambiumFlowModel in a single GPU command buffer.
 */
export class WebGpuCambiumEngine {
  private device: GPUDevice;
  private mm: BinaryPackManifest<MiniLmMeta>;
  private fm: BinaryPackManifest<FlowHeadMeta>;
  private rm?: BinaryPackManifest<ReadoutMeta>;
  public readonly genomeDim: number;
  public readonly precision: WebGpuPrecision;

  private uniformBuf: GPUBuffer;
  private minilmBuf: GPUBuffer;
  private flowBuf: GPUBuffer;
  private readoutBuf: GPUBuffer;
  private tokenIdsBuf: GPUBuffer;
  private arenaBuf: GPUBuffer;
  private readbackBuf: GPUBuffer;
  private bindGroup: GPUBindGroup;
  private bindGroupLayout: GPUBindGroupLayout;

  private pEmbedLn: GPUComputePipeline;
  private pLinearI8: GPUComputePipeline;
  private pMha: GPUComputePipeline;
  private pBertLn: GPUComputePipeline;
  private pMeanPoolL2: GPUComputePipeline;
  private pReadoutLn: GPUComputePipeline;
  private pReadoutLinearI8: GPUComputePipeline;
  private pReadoutAttnPool: GPUComputePipeline;
  private pReadoutL2Norm: GPUComputePipeline;
  private pFlowLinear: GPUComputePipeline;
  private pFlowLn: GPUComputePipeline;
  private pFlowMisc: GPUComputePipeline;

  /** Settles when the latest queued inference does. */
  private inferTail: Promise<unknown> = Promise.resolve();

  private uniformCpu = new ArrayBuffer(INITIAL_OP_SLOTS * UNIFORM_STRIDE_BYTES);
  private uniformU32 = new Uint32Array(this.uniformCpu);
  private uniformF32 = new Float32Array(this.uniformCpu);

  // Arena offsets (in floats)
  private readonly offX: number;
  private readonly offQ: number;
  private readonly offK: number;
  private readonly offV: number;
  private readonly offAttn: number;
  private readonly offFfn: number;
  private readonly offCondIn: number; // [emb(384), zCurr(26)]
  private readonly offZCurr: number;
  private readonly offUncondIn: number; // [zeros(384), zCurr(26)] for CFG
  private readonly offUncondZCurr: number;
  private readonly offCond1: number;
  private readonly offCond: number;
  private readonly offGateHid: number;
  private readonly offGateLogits: number;
  private readonly offFlowIn: number; // [x(26), time(32), cond(256)]
  private readonly offTimeEmb: number;
  private readonly offTimeFilm: number;
  private readonly offFlowCond: number;
  private readonly offFlowInUncond: number; // [x(26), time(32), condUncond(256)]
  private readonly offTimeEmbUncond: number;
  private readonly offFlowCondUncond: number;
  private readonly offFlowH: number;
  private readonly offFlowTmp1: number;
  private readonly offFlowTmp2: number;
  private readonly offVel: number;
  private readonly offVelUncond: number;
  private readonly offOutPacked: number; // [zMixed(26), gate(26)] -> single 52-float readback!

  private constructor(device: GPUDevice, assets: LoadedModelAssets, precision: WebGpuPrecision) {
    this.device = device;
    this.mm = assets.minilmManifest;
    this.fm = assets.flowManifest;
    this.rm = assets.readoutManifest;
    this.genomeDim = this.fm.meta.genome_dim;
    this.precision = precision;
    const G = this.genomeDim;

    const maxT = this.mm.meta.maxSeqLen; // 64
    const H = this.mm.meta.hiddenSize; // 384
    const FFN = this.mm.meta.intermediateSize; // 1536
    const condDim = this.fm.meta.cond_dim; // 256
    const flowDim = this.fm.meta.flow_dim; // 384
    const timeDim = this.fm.meta.time_dim; // 32

    // Static arena partitioning (all offsets in floats)
    let ptr = 0;
    const alloc = (len: number) => {
      const start = ptr;
      ptr += len;
      return start;
    };
    this.offX = alloc(maxT * H);
    this.offQ = alloc(maxT * H);
    this.offK = alloc(maxT * H);
    this.offV = alloc(maxT * H);
    this.offAttn = alloc(maxT * H);
    this.offFfn = alloc(maxT * FFN);

    // Layout condIn as contiguous [emb(384), zCurr(G)] so mean_pool_l2 writes straight into condIn[0..384]
    this.offCondIn = alloc(H + G);
    this.offZCurr = this.offCondIn + H;
    this.offUncondIn = alloc(H + G);
    this.offUncondZCurr = this.offUncondIn + H;
    this.offCond1 = alloc(condDim);
    this.offCond = alloc(condDim);
    this.offGateHid = alloc(condDim);
    this.offGateLogits = alloc(G);

    // Layout flowIn as contiguous [x(G), time(32), cond(256)] (and mirror for CFG unconditional branch)
    this.offFlowIn = alloc(G + timeDim + condDim);
    this.offTimeEmb = this.offFlowIn + G;
    this.offFlowCond = this.offTimeEmb + timeDim;

    this.offFlowInUncond = alloc(G + timeDim + condDim);
    this.offTimeEmbUncond = this.offFlowInUncond + G;
    this.offFlowCondUncond = this.offTimeEmbUncond + timeDim;

    this.offTimeFilm = this.fm.meta.time_film ? alloc(2 * flowDim) : 0;
    this.offFlowH = alloc(flowDim);
    this.offFlowTmp1 = alloc(flowDim);
    this.offFlowTmp2 = alloc(flowDim);
    this.offVel = alloc(G);
    this.offVelUncond = alloc(G);
    this.offOutPacked = alloc(G * 2); // [zMixed(G), gate(G)]

    const align4 = (n: number) => (n + 3) & ~3;

    this.uniformBuf = device.createBuffer({
      size: this.uniformCpu.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.minilmBuf = device.createBuffer({
      size: align4(assets.minilmBuffer.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.minilmBuf, 0, assets.minilmBuffer);

    this.flowBuf = device.createBuffer({
      size: align4(assets.flowBuffer.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.flowBuf, 0, assets.flowBuffer);

    const readoutBytes = assets.readoutBuffer ? align4(assets.readoutBuffer.byteLength) : 4;
    this.readoutBuf = device.createBuffer({
      size: readoutBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (assets.readoutBuffer) {
      device.queue.writeBuffer(this.readoutBuf, 0, assets.readoutBuffer);
    }

    this.tokenIdsBuf = device.createBuffer({
      size: maxT * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.arenaBuf = device.createBuffer({
      size: ptr * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.readbackBuf = device.createBuffer({
      size: (G * 2 + H) * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    const mod = device.createShaderModule({
      code: precision === 'f16' ? CAMBIUM_WGSL_F16 : CAMBIUM_WGSL_F32,
    });

    const makePipe = (entryPoint: string) =>
      device.createComputePipeline({ layout, compute: { module: mod, entryPoint } });

    const isI4 = this.mm.meta.quant === 'i4_g32';
    const isSvdEmb = Boolean(isI4 && this.mm.meta.embRank && this.mm.tensors['emb.word.u.q']);
    const isF16 = this.fm.meta.quant === 'f16_w';
    this.pEmbedLn = makePipe(
      isSvdEmb ? 'bert_embed_ln_i4_svd' : isI4 ? 'bert_embed_ln_i4' : 'bert_embed_ln'
    );
    this.pLinearI8 = makePipe(isI4 ? 'linear_i4' : 'linear_i8');
    this.pMha = makePipe('bert_mha_sdpa');
    this.pBertLn = makePipe('bert_layernorm');
    this.pMeanPoolL2 = makePipe('bert_mean_pool_l2');
    this.pReadoutLn = makePipe('readout_layernorm');
    this.pReadoutLinearI8 = makePipe('readout_linear_i8');
    this.pReadoutAttnPool = makePipe('readout_attn_pool');
    this.pReadoutL2Norm = makePipe('readout_l2_norm');
    this.pFlowLinear = makePipe(this.fm.meta.quant === 'i8_row' ? 'flow_linear_i8' : isF16 ? 'linear_f16' : 'linear_f32');
    this.pFlowLn = makePipe('flow_layernorm');
    this.pFlowMisc = makePipe('flow_misc');

    this.bindGroup = this.createBindGroup();
  }

  private createBindGroup(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE_BYTES } },
        { binding: 1, resource: { buffer: this.minilmBuf } },
        { binding: 2, resource: { buffer: this.flowBuf } },
        { binding: 3, resource: { buffer: this.tokenIdsBuf } },
        { binding: 4, resource: { buffer: this.arenaBuf } },
        { binding: 5, resource: { buffer: this.readoutBuf } },
      ],
    });
  }

  // Repeated passes, CFG and caller-selected step counts can exceed the initial
  // dispatch budget. Only CPU staging has data until the final queue upload.
  private growUniformBuffer(): void {
    const size = Math.min(this.uniformCpu.byteLength * 2, this.device.limits.maxBufferSize);
    if (size < this.uniformCpu.byteLength + UNIFORM_STRIDE_BYTES) {
      throw new RangeError('Flow dispatches exceed the WebGPU buffer limit');
    }
    this.uniformCpu = new ArrayBuffer(size);
    const words = new Uint32Array(this.uniformCpu);
    words.set(this.uniformU32);
    this.uniformU32 = words;
    this.uniformF32 = new Float32Array(this.uniformCpu);
    this.uniformBuf.destroy();
    this.uniformBuf = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bindGroup = this.createBindGroup();
  }

  public static async tryCreate(
    assets: LoadedModelAssets,
    options?: WebGpuCreateOptions
  ): Promise<WebGpuCambiumEngine | null> {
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
            return new WebGpuCambiumEngine(f16Device, assets, 'f16');
          }
          return new WebGpuCambiumEngine(f16Device, assets, 'f32');
        } catch {
          f16Device?.destroy();
          // Fall back cleanly to standard f32 WebGPU device
        }
      }

      const device = await adapter.requestDevice();
      return new WebGpuCambiumEngine(device, assets, 'f32');
    } catch {
      return null;
    }
  }

  public destroy(): void {
    this.device.destroy();
  }

  private mw(name: string): number {
    const spec = this.mm.tensors[name];
    if (!spec) throw new Error(`Missing minilm tensor ${name}`);
    return spec.byteOffset >>> 2;
  }

  private fw(name: string): number {
    const spec = this.fm.tensors[name];
    if (!spec) throw new Error(`Missing flow tensor ${name}`);
    return spec.byteOffset >>> 2;
  }

  private rw(name: string): number {
    const spec = this.rm?.tensors[name];
    if (!spec) throw new Error(`Missing readout tensor ${name}`);
    return spec.byteOffset >>> 2;
  }

  private rb(name: string): number {
    const spec = this.rm?.tensors[name];
    if (!spec) throw new Error(`Missing readout tensor ${name}`);
    return spec.byteOffset;
  }

  /**
   * Inferences share the arena, uniform and readback buffers, so they run one at a time
   * in call order. A failed run does not stall the queue.
   */
  public infer(
    tokenIds: number[],
    zCurr: Float32Array,
    noise: Float32Array,
    steps?: number,
    guidanceScale?: number
  ): Promise<GpuInference> {
    const run = this.inferTail.then(() => this.runInfer(tokenIds, zCurr, noise, steps, guidanceScale));
    this.inferTail = run.catch(() => {});
    return run;
  }

  private async runInfer(
    tokenIds: number[],
    zCurr: Float32Array,
    noise: Float32Array,
    steps = this.fm.meta.defaultSteps,
    guidanceScale = this.fm.meta.defaultGuidanceScale ?? 1.0
  ): Promise<GpuInference> {
    const { hiddenSize: H, numHeads: NH, intermediateSize: FFN, numLayers: NL, layerNormEps: BERT_EPS } =
      this.mm.meta;
    const { cond_dim, flow_dim, time_dim, num_blocks, num_passes = num_blocks, quant, gateSharpness } = this.fm.meta;
    const headDim = H / NH;
    const T = Math.min(tokenIds.length, this.mm.meta.maxSeqLen);
    const FLOW_EPS = 1e-5;
    const useCfg = Math.abs(guidanceScale - 1.0) > 1e-4;

    // Upload tiny dynamic inputs: token IDs, zCurr, and initial noise x_0
    const idsU32 = new Uint32Array(this.mm.meta.maxSeqLen);
    for (let i = 0; i < T; i++) idsU32[i] = tokenIds[i];
    this.device.queue.writeBuffer(this.tokenIdsBuf, 0, idsU32);
    this.device.queue.writeBuffer(this.arenaBuf, this.offZCurr * 4, zCurr);
    this.device.queue.writeBuffer(this.arenaBuf, this.offFlowIn * 4, noise);
    if (useCfg) {
      this.device.queue.writeBuffer(this.arenaBuf, this.offUncondZCurr * 4, zCurr);
      this.device.queue.writeBuffer(this.arenaBuf, this.offFlowInUncond * 4, noise);
    }

    // Queue all compute dispatches into our dynamic uniform ring buffer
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
      if (base + UNIFORM_STRIDE_U32 > this.uniformU32.length) this.growUniformBuffer();
      for (let i = 0; i < 8; i++) this.uniformU32[base + i] = u[i] >>> 0;
      for (let i = 0; i < 4; i++) this.uniformF32[base + 8 + i] = f[i];
      ops.push({ pipe, slot, gx, gy });
    };

    const ceil64 = (n: number) => Math.ceil(n / 64);

    // --- 1. MiniLM Int4/Int8 BERT Encoder ---
    // Pass outArenaOff as bitcast u32 in f1 slot (and emb.word.v in f2 slot for factorized SVD)
    const embRank = this.mm.meta.embRank;
    if (embRank && this.mm.tensors['emb.word.u.q']) {
      pushOp(
        this.pEmbedLn,
        T,
        1,
        [embRank, H, this.mw('emb.word.u.q'), this.mw('emb.word.u.scale'), this.mw('emb.pos'), this.mw('emb.type0'), this.mw('emb.ln.w'), this.mw('emb.ln.b')],
        [BERT_EPS, 0, 0, 0]
      );
      this.uniformU32[(nextSlot - 1) * UNIFORM_STRIDE_U32 + 9] = this.offX >>> 0;
      this.uniformU32[(nextSlot - 1) * UNIFORM_STRIDE_U32 + 10] = this.mw('emb.word.v') >>> 0;
    } else {
      pushOp(
        this.pEmbedLn,
        T,
        1,
        [T, H, this.mw('emb.word.q'), this.mw('emb.word.scale'), this.mw('emb.pos'), this.mw('emb.type0'), this.mw('emb.ln.w'), this.mw('emb.ln.b')],
        [BERT_EPS, 0, 0, 0]
      );
      this.uniformU32[(nextSlot - 1) * UNIFORM_STRIDE_U32 + 9] = this.offX >>> 0;
    }

    const invSqrtHead = 1.0 / Math.sqrt(headDim);
    const isI4 = this.mm.meta.quant === 'i4_g32';
    const tileI4 = isI4 && this.precision === 'f16';
    const linearGy = tileI4 ? Math.ceil(T / 4) : T;
    const linearFlag = (flag: number) => (tileI4 ? (T << 8) | flag : flag);
    for (let l = 0; l < NL; l++) {
      const p = `l${l}`;
      pushOp(this.pLinearI8, ceil64(H), linearGy, [this.offX, this.offQ, H, H, this.mw(`${p}.q.w.q`), this.mw(`${p}.q.w.scale`), this.mw(`${p}.q.b`), linearFlag(0)]);
      pushOp(this.pLinearI8, ceil64(H), linearGy, [this.offX, this.offK, H, H, this.mw(`${p}.k.w.q`), this.mw(`${p}.k.w.scale`), this.mw(`${p}.k.b`), linearFlag(0)]);
      pushOp(this.pLinearI8, ceil64(H), linearGy, [this.offX, this.offV, H, H, this.mw(`${p}.v.w.q`), this.mw(`${p}.v.w.scale`), this.mw(`${p}.v.b`), linearFlag(0)]);
      pushOp(this.pMha, NH, T, [this.offQ, this.offK, this.offV, this.offAttn, T, H, headDim, 0], [invSqrtHead, 0, 0, 0]);
      // Output projection fused with residual add into offX
      pushOp(this.pLinearI8, ceil64(H), linearGy, [this.offAttn, this.offX, H, H, this.mw(`${p}.o.w.q`), this.mw(`${p}.o.w.scale`), this.mw(`${p}.o.b`), linearFlag(2)]);
      pushOp(this.pBertLn, T, 1, [this.offX, H, this.mw(`${p}.ln1.w`), this.mw(`${p}.ln1.b`), 0, 0, 0, 0], [BERT_EPS, 0, 0, 0]);
      // FFN1 fused with GELU -> FFN2 fused with residual add into offX -> LN2
      pushOp(this.pLinearI8, ceil64(FFN), linearGy, [this.offX, this.offFfn, H, FFN, this.mw(`${p}.ff1.w.q`), this.mw(`${p}.ff1.w.scale`), this.mw(`${p}.ff1.b`), linearFlag(1)]);
      pushOp(this.pLinearI8, ceil64(H), linearGy, [this.offFfn, this.offX, FFN, H, this.mw(`${p}.ff2.w.q`), this.mw(`${p}.ff2.w.scale`), this.mw(`${p}.ff2.b`), linearFlag(2)]);
      pushOp(this.pBertLn, T, 1, [this.offX, H, this.mw(`${p}.ln2.w`), this.mw(`${p}.ln2.b`), 0, 0, 0, 0], [BERT_EPS, 0, 0, 0]);
    }

    // Mean Pool (+ optional AttentionResidualReadout) + L2 Normalize directly into condIn[0..384]
    if (this.rm) {
      const { numQueries: Q, valueDim: V, mlpDim: M, layerNormEps: REPS } = this.rm.meta;
      // 1. Raw mean pool -> offCondIn[0..H]
      pushOp(this.pMeanPoolL2, 1, 1, [this.offX, this.offCondIn, T, H, 1, 0, 0, 0]);
      // 2. LayerNorm(x) -> offQ[0..T*H] (reuses BERT scratch buffers)
      pushOp(this.pReadoutLn, T, 1, [this.offX, this.offQ, H, this.rw('norm.weight'), this.rw('norm.bias'), 0, 0, 0], [REPS, 0, 0, 0]);
      // 3. query(z) -> offK[0..T*Q], value(z) -> offV[0..T*V]
      pushOp(this.pReadoutLinearI8, ceil64(Q), T, [this.offQ, this.offK, H, Q, this.rb('query.weight.q'), this.rw('query.weight.scale'), 0, 0]);
      pushOp(this.pReadoutLinearI8, ceil64(V), T, [this.offQ, this.offV, H, V, this.rb('value.weight.q'), this.rw('value.weight.scale'), 0, 0]);
      // 4. Multi-query masked softmax attention pooling -> offAttn[0..Q*V]
      pushOp(this.pReadoutAttnPool, Q, 1, [this.offK, this.offV, this.offAttn, T, Q, V, 0, 0]);
      // 5. GELU(hidden(pooled)) -> offAttn[Q*V .. Q*V+M]
      const offState = this.offAttn + Q * V;
      pushOp(this.pReadoutLinearI8, ceil64(M), 1, [this.offAttn, offState, Q * V, M, this.rb('hidden.weight.q'), this.rw('hidden.weight.scale'), 1, 0]);
      // 6. final LayerNorm in-place on offState[0..M]
      pushOp(this.pReadoutLn, 1, 1, [offState, offState, M, this.rw('final.weight'), this.rw('final.bias'), 0, 0, 0], [REPS, 0, 0, 0]);
      // 7. out(state) added directly onto mean in offCondIn[0..H]
      pushOp(this.pReadoutLinearI8, ceil64(H), 1, [offState, this.offCondIn, M, H, this.rb('out.weight.q'), this.rw('out.weight.scale'), 2, 0]);
      // 8. L2 normalize offCondIn[0..H] in-place
      pushOp(this.pReadoutL2Norm, 1, 1, [this.offCondIn, H, 0, 0, 0, 0, 0, 0]);
    } else {
      pushOp(this.pMeanPoolL2, 1, 1, [this.offX, this.offCondIn, T, H, 0, 0, 0, 0]);
    }

    // --- 2. Flow Head Conditioning Encoder ---
    const G = this.genomeDim;
    const linear = (name: string, input: number, output: number, width: number, rows: number, flags = 0) => {
      const weight = `${name}.weight`;
      const i8 = quant === 'i8_row';
      const w = i8 ? this.fm.tensors[`${weight}.q`].byteOffset : this.fw(weight);
      const scale = i8 ? this.fw(`${weight}.scale`) : 0;
      pushOp(this.pFlowLinear, ceil64(rows), 1, [input, output, width, rows, w, this.fw(`${name}.bias`), flags, scale]);
    };
    linear('cond_fc1', this.offCondIn, this.offCond1, H + G, cond_dim);
    pushOp(this.pFlowLn, 1, 1, [this.offCond1, this.offCond1, cond_dim, this.fw('cond_norm1.weight'), this.fw('cond_norm1.bias'), 1, 0, 0], [FLOW_EPS, 0, 0, 0]);
    linear('cond_fc2', this.offCond1, this.offCond, cond_dim, cond_dim);
    // Write final cond directly into offFlowCond (inside flowIn)!
    pushOp(this.pFlowLn, 1, 1, [this.offCond, this.offFlowCond, cond_dim, this.fw('cond_norm2.weight'), this.fw('cond_norm2.bias'), 1, 0, 0], [FLOW_EPS, 0, 0, 0]);

    if (useCfg) {
      // Unconditional conditioning branch [zeros(384), zCurr(G)] -> offFlowCondUncond
      linear('cond_fc1', this.offUncondIn, this.offCond1, H + G, cond_dim);
      pushOp(this.pFlowLn, 1, 1, [this.offCond1, this.offCond1, cond_dim, this.fw('cond_norm1.weight'), this.fw('cond_norm1.bias'), 1, 0, 0], [FLOW_EPS, 0, 0, 0]);
      linear('cond_fc2', this.offCond1, this.offCond, cond_dim, cond_dim);
      pushOp(this.pFlowLn, 1, 1, [this.offCond, this.offFlowCondUncond, cond_dim, this.fw('cond_norm2.weight'), this.fw('cond_norm2.bias'), 1, 0, 0], [FLOW_EPS, 0, 0, 0]);
    }

    // --- 3. Preservation Gate Head ---
    linear('gate_fc1', this.offFlowCond, this.offGateHid, cond_dim, cond_dim);
    pushOp(this.pFlowLn, 1, 1, [this.offGateHid, this.offGateHid, cond_dim, this.fw('gate_norm.weight'), this.fw('gate_norm.bias'), 1, 0, 0], [FLOW_EPS, 0, 0, 0]);
    linear('gate_out', this.offGateHid, this.offGateLogits, cond_dim, G);

    // --- 4. Conditional Flow Matching ODE (Euler steps + optional CFG) ---
    const flowInDim = G + time_dim + cond_dim;
    const dt = 1.0 / steps;
    const emitVelocityPass = (inOff: number, outVelOff: number) => {
      linear('flow_in', inOff, this.offFlowH, flowInDim, flow_dim, 1);
      for (let pass = 0; pass < num_passes; pass++) {
        const block = `blocks.${pass % num_blocks}`;
        pushOp(this.pFlowLn, 1, 1, [this.offFlowH, this.offFlowTmp1, flow_dim, this.fw(`${block}.norm.weight`), this.fw(`${block}.norm.bias`), 0, this.offTimeFilm, 0], [FLOW_EPS, 0, 0, 0]);
        linear(`${block}.fc1`, this.offFlowTmp1, this.offFlowTmp2, flow_dim, flow_dim, 1);
        linear(`${block}.fc2`, this.offFlowTmp2, this.offFlowH, flow_dim, flow_dim, 2);
      }
      pushOp(this.pFlowLn, 1, 1, [this.offFlowH, this.offFlowH, flow_dim, this.fw('flow_norm.weight'), this.fw('flow_norm.bias'), 0, 0, 0], [FLOW_EPS, 0, 0, 0]);
      linear('flow_out', this.offFlowH, outVelOff, flow_dim, G);
    };

    for (let step = 0; step < steps; step++) {
      pushOp(this.pFlowMisc, 1, 1, [0, this.offTimeEmb, time_dim, 0, 0, 0, 0, 0], [step * dt, 0, 0, 0]);
      if (this.offTimeFilm) {
        // Both CFG branches and every residual pass share this timestep's modulation.
        linear('time_film', this.offTimeEmb, this.offTimeFilm, time_dim, 2 * flow_dim);
      }
      emitVelocityPass(this.offFlowIn, this.offVel);
      if (useCfg) {
        pushOp(this.pFlowMisc, 1, 1, [0, this.offTimeEmbUncond, time_dim, 0, 0, 0, 0, 0], [step * dt, 0, 0, 0]);
        emitVelocityPass(this.offFlowInUncond, this.offVelUncond);
        pushOp(this.pFlowMisc, 1, 1, [3, this.offFlowIn, this.offFlowInUncond, this.offVel, this.offVelUncond, G, 0, 0], [dt, guidanceScale, 0, 0]);
      } else {
        pushOp(this.pFlowMisc, 1, 1, [1, this.offFlowIn, this.offVel, G, 0, 0, 0, 0], [dt, 0, 0, 0]);
      }
    }

    // --- 5. Final Gated Mix into offOutPacked [zMixed(G), gate(G)] ---
    pushOp(
      this.pFlowMisc,
      1,
      1,
      [2, this.offGateLogits, this.offZCurr, this.offFlowIn, this.offOutPacked + G, this.offOutPacked, G, 0],
      [gateSharpness, 0, 0, 0]
    );

    // Upload all op uniforms in ONE writeBuffer call, then submit ONE command encoder!
    this.device.queue.writeBuffer(
      this.uniformBuf,
      0,
      new Uint32Array(this.uniformCpu, 0, nextSlot * UNIFORM_STRIDE_U32)
    );

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const op of ops) {
      pass.setPipeline(op.pipe);
      pass.setBindGroup(0, this.bindGroup, [op.slot * UNIFORM_STRIDE_BYTES]);
      pass.dispatchWorkgroups(op.gx, op.gy, 1);
    }
    pass.end();
    enc.copyBufferToBuffer(this.arenaBuf, this.offOutPacked * 4, this.readbackBuf, 0, G * 2 * 4);
    enc.copyBufferToBuffer(this.arenaBuf, this.offCondIn * 4, this.readbackBuf, G * 2 * 4, H * 4);
    this.device.queue.submit([enc.finish()]);

    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(this.readbackBuf.getMappedRange().slice(0));
    this.readbackBuf.unmap();

    const zMixed = mapped.subarray(0, G);
    const gate = new Float32Array(mapped.subarray(G, G * 2));
    const embedding = new Float32Array(mapped.subarray(G * 2, G * 2 + H));
    return { zOut: projectGenomeVector(zMixed), gate, embedding };
  }
}
