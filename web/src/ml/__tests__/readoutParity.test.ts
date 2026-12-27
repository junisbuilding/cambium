import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuCambiumEngine } from '../cpuEngine';
import { BinaryPackManifest, FlowHeadMeta, MiniLmMeta, ReadoutMeta } from '../weights';
import { BertWordPieceTokenizer } from '../wordpiece';

interface ReadoutParityFixture {
  prompt: string;
  input_ids: number[];
  embedding_quant: number[];
  z_curr: number[];
  noise: number[];
  guidance_scale: number;
  expected_gate_e2e: number[];
  expected_z_out_e2e: number[];
}

const MODELS_DIR = resolve(__dirname, '../../../public/models');
const READOUT_MANIFEST_PATH = resolve(MODELS_DIR, 'cambium_readout_manifest.json');
const READOUT_FIXTURES_PATH = resolve(MODELS_DIR, 'readout_parity_fixtures.json');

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

describe.skipIf(!existsSync(READOUT_MANIFEST_PATH) || !existsSync(READOUT_FIXTURES_PATH))(
  'Cambium AttentionResidualReadout int8 Parity vs PyTorch',
  () => {
    const vocab = JSON.parse(readFileSync(resolve(MODELS_DIR, 'vocab.json'), 'utf-8')) as string[];
    const minilmManifest = JSON.parse(
      readFileSync(resolve(MODELS_DIR, 'minilm_manifest.json'), 'utf-8')
    ) as BinaryPackManifest<MiniLmMeta>;
    const flowManifest = JSON.parse(
      readFileSync(resolve(MODELS_DIR, 'cambium_flow_manifest.json'), 'utf-8')
    ) as BinaryPackManifest<FlowHeadMeta>;
    const readoutManifest = JSON.parse(
      readFileSync(READOUT_MANIFEST_PATH, 'utf-8')
    ) as BinaryPackManifest<ReadoutMeta>;

    const minilmBuffer = readArrayBuffer(
      resolve(MODELS_DIR, minilmManifest.meta.binFile ?? 'minilm_int4.bin')
    );
    const flowBuffer = readArrayBuffer(
      resolve(MODELS_DIR, flowManifest.meta.binFile ?? 'cambium_flow_f16.bin')
    );
    const readoutBuffer = readArrayBuffer(
      resolve(MODELS_DIR, readoutManifest.meta.binFile ?? 'cambium_readout_int8.bin')
    );
    const fixtures = JSON.parse(
      readFileSync(READOUT_FIXTURES_PATH, 'utf-8')
    ) as ReadoutParityFixture[];

    const tokenizer = new BertWordPieceTokenizer(vocab);
    const engine = new CpuCambiumEngine({
      vocab,
      minilmManifest,
      minilmBuffer,
      flowManifest,
      flowBuffer,
      readoutManifest,
      readoutBuffer,
    });

    it('matches PyTorch int8 AttentionResidualReadout embeddings (>0.99999 cosine) and end-to-end flow (<1e-4)', () => {
      for (const fx of fixtures) {
        const ids = tokenizer.encode(fx.prompt);
        expect(ids, fx.prompt).toEqual(fx.input_ids);

        const emb = engine.encodeTokenIds(ids);
        const cos = cosineSim(emb, fx.embedding_quant);
        expect(cos, `${fx.prompt} cos=${cos.toFixed(6)}`).toBeGreaterThan(0.99999);

        const { zOut, gate } = engine.sampleFlow(
          emb,
          new Float32Array(fx.z_curr),
          new Float32Array(fx.noise),
          undefined,
          fx.guidance_scale
        );
        let maxZDiff = 0;
        let maxGateDiff = 0;
        for (let i = 0; i < zOut.length; i++) {
          maxZDiff = Math.max(maxZDiff, Math.abs(zOut[i] - fx.expected_z_out_e2e[i]));
          maxGateDiff = Math.max(maxGateDiff, Math.abs(gate[i] - fx.expected_gate_e2e[i]));
        }
        expect(maxGateDiff, `${fx.prompt} gate maxDiff=${maxGateDiff}`).toBeLessThan(1e-4);
        expect(maxZDiff, `${fx.prompt} zOut maxDiff=${maxZDiff}`).toBeLessThan(1e-4);
      }
    });

    it('flips polarity in the requested direction on identical-BoW reversed complaints', () => {
      const wantBright = fixtures.find((f) => f.prompt === 'drop the dark screen, give me bright')!;
      const wantDark = fixtures.find((f) => f.prompt === 'drop the bright screen, give me dark')!;
      const embBright = engine.encodeTokenIds(tokenizer.encode(wantBright.prompt));
      const embDark = engine.encodeTokenIds(tokenizer.encode(wantDark.prompt));
      const sharedStart = new Float32Array(wantBright.z_curr);
      const sharedNoise = new Float32Array(wantBright.noise);
      const outBright = engine.sampleFlow(embBright, sharedStart, sharedNoise, undefined, wantBright.guidance_scale);
      const outDark = engine.sampleFlow(embDark, sharedStart, sharedNoise, undefined, wantDark.guidance_scale);
      expect(outBright.zOut[0]).toBeGreaterThan(0.75);
      expect(outDark.zOut[0]).toBeLessThan(0.25);
    });
  }
);
