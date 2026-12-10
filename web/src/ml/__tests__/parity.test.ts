import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuCambiumEngine } from '../cpuEngine';
import { BinaryPackManifest, FlowHeadMeta, MiniLmMeta } from '../weights';
import { BertWordPieceTokenizer } from '../wordpiece';

interface ParityFixture {
  prompt: string;
  input_ids: number[];
  embedding_f32: number[];
  z_curr: number[];
  noise: number[];
  guidance_scale?: number;
  expected_gate: number[];
  expected_z_out: number[];
}

const MODELS_DIR = resolve(__dirname, '../../../public/models');

function readArrayBuffer(filePath: string): ArrayBuffer {
  const buf = readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function cosineSim(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

describe('Cambium Custom ML Engine vs PyTorch Golden Parity', () => {
  const vocab = JSON.parse(readFileSync(resolve(MODELS_DIR, 'vocab.json'), 'utf-8')) as string[];
  const minilmManifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'minilm_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<MiniLmMeta>;
  const flowManifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'cambium_flow_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<FlowHeadMeta>;
  const minilmBuffer = readArrayBuffer(resolve(MODELS_DIR, 'minilm_int8.bin'));
  const flowBuffer = readArrayBuffer(resolve(MODELS_DIR, 'cambium_flow_f32.bin'));
  const fixtures = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'parity_fixtures.json'), 'utf-8')
  ) as ParityFixture[];

  const tokenizer = new BertWordPieceTokenizer(vocab);
  const engine = new CpuCambiumEngine({
    vocab,
    minilmManifest,
    minilmBuffer,
    flowManifest,
    flowBuffer,
  });

  it('matches HuggingFace BertTokenizer input_ids 100% identically', () => {
    for (const fx of fixtures) {
      expect(tokenizer.encode(fx.prompt), fx.prompt).toEqual(fx.input_ids);
    }
  });

  it('matches PyTorch fp32 all-MiniLM-L6-v2 embeddings at >0.999 cosine similarity', () => {
    for (const fx of fixtures) {
      const emb = engine.encodeTokenIds(fx.input_ids);
      const cos = cosineSim(emb, fx.embedding_f32);
      expect(cos, `${fx.prompt} cos=${cos.toFixed(6)}`).toBeGreaterThan(0.999);
    }
  });

  it('matches PyTorch CambiumFlowModel outputs to <1e-4 given reference embeddings', () => {
    for (const fx of fixtures) {
      const { zOut, gate } = engine.sampleFlow(
        new Float32Array(fx.embedding_f32),
        new Float32Array(fx.z_curr),
        new Float32Array(fx.noise),
        undefined,
        fx.guidance_scale
      );
      let maxGateDiff = 0;
      let maxZDiff = 0;
      for (let i = 0; i < zOut.length; i++) {
        maxGateDiff = Math.max(maxGateDiff, Math.abs(gate[i] - fx.expected_gate[i]));
        maxZDiff = Math.max(maxZDiff, Math.abs(zOut[i] - fx.expected_z_out[i]));
      }
      expect(maxGateDiff, `${fx.prompt} gate diff`).toBeLessThan(1e-4);
      expect(maxZDiff, `${fx.prompt} zOut diff`).toBeLessThan(1e-4);
    }
  });

  it('matches PyTorch end-to-end (WordPiece -> int8 MiniLM -> 12-step Flow -> Genome)', () => {
    for (const fx of fixtures) {
      const ids = tokenizer.encode(fx.prompt);
      const emb = engine.encodeTokenIds(ids);
      const { zOut } = engine.sampleFlow(
        emb,
        new Float32Array(fx.z_curr),
        new Float32Array(fx.noise),
        undefined,
        fx.guidance_scale
      );
      let meanDiff = 0;
      for (let i = 0; i < zOut.length; i++) {
        meanDiff += Math.abs(zOut[i] - fx.expected_z_out[i]);
      }
      meanDiff /= zOut.length;
      expect(meanDiff, `${fx.prompt} end-to-end MAE`).toBeLessThan(0.015);
    }
  });
});
