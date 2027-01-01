import {
  CambiumGenome,
  GENOME_DIM,
  genomeToVector,
  vectorToGenome,
} from '../engine/genome';
import { planEdits, constrainEdit } from '../engine/editPlan';
import { CpuCambiumEngine } from './cpuEngine';
import {
  WebGpuCambiumEngine,
  WebGpuCreateOptions,
  WebGpuPrecision,
} from './webgpuEngine';
import { LoadedModelAssets, loadModelAssets } from './weights';
import { BertWordPieceTokenizer, WordPieceToken } from './wordpiece';

export type InferenceBackend = 'webgpu' | 'cpu';

export interface NeuralEvolutionResult {
  genome: CambiumGenome;
  gate: Float32Array;
  embedding: Float32Array;
  tokens: WordPieceToken[];
  salienceDelta: number; // cos(prompt, mlProto) - cos(prompt, designProto)
  backend: InferenceBackend;
  latencyMs: number;
  summary: string;
}

const DESIGN_PROTO_PROMPT =
  'typography editorial layout color palette kerning spacing warmth visual craft serif minimalist print design';
const ML_PROTO_PROMPT =
  'neural network flow matching WebGPU WGSL shaders embeddings quantization weights gradients inference latency model architecture';

function dot384(a: Float32Array, b: Float32Array): number {
  let acc = 0;
  for (let i = 0; i < a.length; i++) acc += a[i] * b[i];
  return acc;
}

export function sampleGaussianNoise(dim = GENOME_DIM, seed?: number): Float32Array {
  // Deterministic Box-Muller PRNG when seed is given, crypto/Math.random otherwise
  let state = seed !== undefined ? (seed ^ 0x9e3779b9) >>> 0 : (Math.random() * 0xffffffff) >>> 0;
  const nextU = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.max(1e-7, (state >>> 0) / 4294967296);
  };
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i += 2) {
    const u1 = nextU();
    const u2 = nextU();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const ang = 2.0 * Math.PI * u2;
    out[i] = mag * Math.cos(ang);
    if (i + 1 < dim) out[i + 1] = mag * Math.sin(ang);
  }
  return out;
}

function summarizeGate(gate: Float32Array): string {
  const groups: Array<[string, number[]]> = [
    ['color', [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30, 32]],
    ['typography', [11, 12, 13, 14, 15, 16, 27, 28, 29]],
    ['geometry', [17, 18, 19, 20, 31]],
    ['layout', [21, 22, 23, 26]],
    ['motion', [24, 25]],
  ];

  let totalActive = 0;
  for (let i = 0; i < gate.length; i++) {
    if (gate[i] > 0.35) totalActive++;
  }

  if (totalActive >= Math.round(gate.length * 0.8)) {
    return 'Evolved full aesthetic';
  }
  if (totalActive === 0) {
    return 'Held current state';
  }

  const activeGroups: string[] = [];
  for (const [label, indices] of groups) {
    let any = false;
    for (const i of indices) {
      if (i < gate.length && gate[i] > 0.35) {
        any = true;
        break;
      }
    }
    if (any) activeGroups.push(label);
  }
  return `Nudged ${activeGroups.join(', ')}`;
}

/**
 * Unified local-first browser inference engine for Cambium.
 * Prefers our custom zero-dependency WebGPU WGSL shaders, with automatic
 * bit-accurate Float32Array CPU fallback when WebGPU is unavailable.
 */
export class CambiumInferenceEngine {
  private tokenizer: BertWordPieceTokenizer;
  private gpu: WebGpuCambiumEngine | null;
  private cpu: CpuCambiumEngine;
  private hasReadout: boolean;
  private designProto: Float32Array;
  private mlProto: Float32Array;
  public readonly modelDim: number;
  public readonly backend: InferenceBackend;
  public readonly precision: WebGpuPrecision;
  public readonly textEncoderLabel: string;
  public readonly flowHeadLabel: string;

  private constructor(
    assets: LoadedModelAssets,
    gpu: WebGpuCambiumEngine | null
  ) {
    this.tokenizer = new BertWordPieceTokenizer(assets.vocab);
    this.gpu = gpu;
    this.cpu = new CpuCambiumEngine(assets);
    this.hasReadout = Boolean(assets.readoutManifest && assets.readoutBuffer);
    this.modelDim = assets.flowManifest.meta.genome_dim;
    const mm = assets.minilmManifest.meta;
    const baseTextName = mm.embRank
      ? `MiniLM-L${mm.numLayers} SVD-${mm.embRank}`
      : `all-MiniLM-L${mm.numLayers}-v2`;
    this.textEncoderLabel = this.hasReadout
      ? `${baseTextName} + attn readout`
      : baseTextName;

    let flowParams = 0;
    for (const [name, spec] of Object.entries(assets.flowManifest.tensors)) {
      if (name.endsWith('.scale')) continue;
      let prod = 1;
      for (const d of spec.shape) prod *= d;
      flowParams += prod;
    }
    const paramStr =
      flowParams >= 1_000_000
        ? `${(flowParams / 1_000_000).toFixed(2)}M`
        : `${Math.round(flowParams / 1_000)}K`;
    const fm = assets.flowManifest.meta;
    const isTied = (fm.num_passes ?? fm.num_blocks) > fm.num_blocks;
    const quantTag = fm.quant === 'i8_row' ? ' int8' : '';
    this.flowHeadLabel = `${paramStr} · ${fm.defaultSteps}-step${isTied ? ' tied' : ''}${quantTag} flow`;
    this.designProto = this.cpu.encodeTokenIds(this.tokenizer.encode(DESIGN_PROTO_PROMPT));
    this.mlProto = this.cpu.encodeTokenIds(this.tokenizer.encode(ML_PROTO_PROMPT));
    this.backend = gpu ? 'webgpu' : 'cpu';
    this.precision = gpu ? gpu.precision : 'f32';
  }

  private static async warmupGpu(
    gpu: WebGpuCambiumEngine,
    tokenizer: BertWordPieceTokenizer,
    modelDim: number
  ): Promise<void> {
    const testIds = tokenizer.encode('warm botanical');
    const neutral = new Float32Array(modelDim).fill(0.5);
    neutral[2] = 1;
    neutral[3] = 0;
    neutral[5] = 1;
    neutral[6] = 0;
    const { zOut, embedding } = await gpu.infer(testIds, neutral, sampleGaussianNoise(modelDim, 1));
    for (let i = 0; i < modelDim; i++) {
      if (!Number.isFinite(zOut[i])) throw new Error('Non-finite WebGPU output');
    }
    let normSq = 0;
    for (let i = 0; i < embedding.length; i++) {
      if (!Number.isFinite(embedding[i])) throw new Error('Non-finite WebGPU embedding');
      normSq += embedding[i] * embedding[i];
    }
    if (normSq < 0.5 || normSq > 1.5) {
      throw new Error(`Invalid WebGPU embedding norm^2=${normSq}`);
    }
  }

  public static async load(
    baseUrl = '/models',
    onProgress?: (fraction: number, statusText: string) => void,
    options?: WebGpuCreateOptions
  ): Promise<CambiumInferenceEngine> {
    const assets = await loadModelAssets(baseUrl, onProgress);

    onProgress?.(0.96, 'Compiling custom WebGPU WGSL shaders…');
    let gpu = await WebGpuCambiumEngine.tryCreate(assets, options);
    const engine = new CambiumInferenceEngine(assets, gpu);

    // Silent warm-up + numeric sanity self-test so shader compile finishes before user's first prompt
    if (gpu) {
      onProgress?.(0.98, 'Warming up WebGPU pipeline…');
      try {
        await CambiumInferenceEngine.warmupGpu(gpu, engine.tokenizer, engine.modelDim);
      } catch (err) {
        if (gpu.precision === 'f16') {
          console.warn('[Cambium] WebGPU f16 warm-up failed, retrying in f32:', err);
          gpu.destroy();
          const f32Gpu = await WebGpuCambiumEngine.tryCreate(assets, { fp16: false });
          if (f32Gpu) {
            try {
              await CambiumInferenceEngine.warmupGpu(f32Gpu, engine.tokenizer, engine.modelDim);
              onProgress?.(1.0, 'Local GPU ready');
              return new CambiumInferenceEngine(assets, f32Gpu);
            } catch (err2) {
              console.warn('[Cambium] WebGPU f32 warm-up failed, falling back to CPU engine:', err2);
              f32Gpu.destroy();
            }
          }
          onProgress?.(1.0, 'Local CPU ready');
          return new CambiumInferenceEngine(assets, null);
        }
        console.warn('[Cambium] WebGPU warm-up failed, falling back to CPU engine:', err);
        gpu.destroy();
        gpu = null;
        return new CambiumInferenceEngine(assets, null);
      }
    }

    onProgress?.(1.0, engine.backend === 'webgpu' ? 'Local GPU ready' : 'Local CPU ready');
    return engine;
  }

  public tokenize(prompt: string): WordPieceToken[] {
    return this.tokenizer.encodeWithTokens(prompt);
  }

  public encodePrompt(prompt: string): Float32Array {
    return this.cpu.encodeTokenIds(this.tokenizer.encode(prompt));
  }

  /**
   * Run CambiumFlowModel directly from an arbitrary L2-normalized 384-dim semantic
   * embedding (e.g., from CambiumVision image encoding or an image+text blend).
   */
  public evolveFromEmbedding(
    embedding: Float32Array,
    zCurrGenome: CambiumGenome,
    seed?: number,
    noiseScale = 0.45,
    guidanceScale?: number
  ): { genome: CambiumGenome; gate: Float32Array; salienceDelta: number; latencyMs: number } {
    const t0 = performance.now();
    const fullCurr = genomeToVector(zCurrGenome);
    const zCurr = fullCurr.subarray(0, this.modelDim);
    const noise = sampleGaussianNoise(this.modelDim, seed);
    if (noiseScale !== 1) {
      for (let i = 0; i < noise.length; i++) noise[i] *= noiseScale;
    }
    const res = this.cpu.sampleFlow(embedding, zCurr, noise, undefined, guidanceScale);
    const zOut = new Float32Array(fullCurr);
    zOut.set(res.zOut, 0);
    const gate = new Float32Array(GENOME_DIM);
    gate.set(res.gate, 0);
    const salienceDelta = dot384(embedding, this.mlProto) - dot384(embedding, this.designProto);
    return {
      genome: vectorToGenome(zOut),
      gate,
      salienceDelta,
      latencyMs: performance.now() - t0,
    };
  }

  public async evolve(
    prompt: string,
    zCurrGenome: CambiumGenome,
    seed?: number,
    noiseScale = 0.55,
    guidanceScale?: number
  ): Promise<NeuralEvolutionResult> {
    const t0 = performance.now();
    const plan = planEdits(prompt);
    const tokens = this.tokenizer.encodeWithTokens(prompt);
    const fullCurr = genomeToVector(zCurrGenome);
    const zCurr = fullCurr.subarray(0, this.modelDim);
    const noise = sampleGaussianNoise(this.modelDim, seed);
    if (noiseScale !== 1) {
      for (let i = 0; i < noise.length; i++) noise[i] *= noiseScale;
    }

    // Evaluate independent edits against the same state and noise, not an accumulating chain.
    // Two six-step edits cost the same number of flow passes as one full twelve-step solve.
    const steps = plan.clauses.length > 1 ? 6 : undefined;
    const zOut = new Float32Array(fullCurr);
    const gate = new Float32Array(GENOME_DIM);
    let embedding: Float32Array | undefined;
    for (const clause of plan.clauses) {
      const ids = clause === prompt ? tokens.map(t => t.id) : this.tokenizer.encode(clause);
      const result = this.gpu
        ? await this.gpu.infer(ids, zCurr, noise, steps, guidanceScale)
        : this.inferCpu(ids, zCurr, noise, steps, guidanceScale);
      if (!embedding) {
        embedding = result.embedding;
        zOut.set(result.zOut);
        gate.set(result.gate);
      } else {
        for (let i = 0; i < embedding.length; i++) embedding[i] += result.embedding[i];
        // Highest-confidence proposal wins; never splice sine and cosine across clauses.
        for (let i = 0; i < this.modelDim;) {
          const pair = i === 2 || i === 5;
          const strength = pair ? result.gate[i] + result.gate[i + 1] : result.gate[i];
          const prior = pair ? gate[i] + gate[i + 1] : gate[i];
          if (strength >= prior) {
            zOut[i] = result.zOut[i];
            gate[i] = result.gate[i];
            if (pair) {
              zOut[i + 1] = result.zOut[i + 1];
              gate[i + 1] = result.gate[i + 1];
            }
          }
          i += pair ? 2 : 1;
        }
      }
    }
    if (!embedding) embedding = new Float32Array(this.mlProto.length);
    if (plan.clauses.length > 1) {
      const norm = Math.max(Math.sqrt(dot384(embedding, embedding)), 1e-12);
      for (let i = 0; i < embedding.length; i++) embedding[i] /= norm;
    }
    const genome = plan.clauses.length ? vectorToGenome(zOut) : { ...zCurrGenome };
    constrainEdit(plan, zCurrGenome, genome, gate);
    const salienceDelta = dot384(embedding, this.mlProto) - dot384(embedding, this.designProto);
    const latencyMs = performance.now() - t0;
    const gateDesc = summarizeGate(gate);
    const backendTag = this.backend === 'webgpu' ? 'local GPU' : 'local CPU';
    return {
      genome,
      gate,
      embedding,
      tokens,
      salienceDelta,
      backend: this.backend,
      latencyMs,
      summary: `${gateDesc} · ${Math.round(latencyMs)} ms on ${backendTag}`,
    };
  }

  private inferCpu(ids: number[], current: Float32Array, noise: Float32Array, steps?: number, guidance?: number) {
    const embedding = this.cpu.encodeTokenIds(ids);
    return { embedding, ...this.cpu.sampleFlow(embedding, current, noise, steps, guidance) };
  }

  /** Dev helper: compare live browser engine outputs directly against exported PyTorch fixtures. */
  public async verifyBrowserParity(baseUrl = '/models'): Promise<{
    backend: InferenceBackend;
    precision: WebGpuPrecision;
    fixtureSet: string;
    maxMae: number;
    maxEmbErr: number;
    cases: Array<{ prompt: string; mae: number; embErr: number; latencyMs: number }>;
  }> {
    const fixtureSet = this.hasReadout ? 'readout_parity_fixtures.json' : 'parity_fixtures.json';
    const resp = await fetch(`${baseUrl}/${fixtureSet}`);
    const fixtures = (await resp.json()) as Array<{
      prompt: string;
      input_ids: number[];
      embedding_quant?: number[];
      z_curr: number[];
      noise: number[];
      guidance_scale?: number;
      expected_z_out?: number[];
      expected_z_out_e2e?: number[];
    }>;

    const cases: Array<{ prompt: string; mae: number; embErr: number; latencyMs: number }> = [];
    let maxMae = 0;
    let maxEmbErr = 0;

    for (const fx of fixtures) {
      const t0 = performance.now();
      const ids = this.tokenizer.encode(fx.prompt);
      const zCurr = new Float32Array(fx.z_curr);
      const noise = new Float32Array(fx.noise);
      const res = this.gpu
        ? await this.gpu.infer(ids, zCurr, noise, undefined, fx.guidance_scale)
        : this.inferCpu(ids, zCurr, noise, undefined, fx.guidance_scale);
      const latencyMs = performance.now() - t0;

      const expected = fx.expected_z_out_e2e ?? fx.expected_z_out ?? [];
      const dim = Math.min(res.zOut.length, expected.length);
      let mae = 0;
      for (let i = 0; i < dim; i++) {
        mae += Math.abs(res.zOut[i] - expected[i]);
      }
      mae /= Math.max(1, dim);
      maxMae = Math.max(maxMae, mae);

      let embErr = 0;
      if (fx.embedding_quant) {
        for (let i = 0; i < res.embedding.length; i++) {
          embErr = Math.max(embErr, Math.abs(res.embedding[i] - fx.embedding_quant[i]));
        }
        maxEmbErr = Math.max(maxEmbErr, embErr);
      }

      cases.push({
        prompt: fx.prompt,
        mae: Number(mae.toFixed(6)),
        embErr: Number(embErr.toFixed(6)),
        latencyMs: Number(latencyMs.toFixed(2)),
      });
    }

    return {
      backend: this.backend,
      precision: this.precision,
      fixtureSet,
      maxMae: Number(maxMae.toFixed(6)),
      maxEmbErr: Number(maxEmbErr.toFixed(6)),
      cases,
    };
  }
}
