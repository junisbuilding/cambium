import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CpuVisionEngine, VisionMeta } from '../visionEngine';
import { BinaryPackManifest } from '../weights';

interface VisionParityFixture {
  id: string;
  width: number;
  height: number;
  rgb_u8_b64: string;
  embedding_f32: number[];
  embedding_quant: number[];
  quant_cos: number;
}

const MODELS_DIR = resolve(__dirname, '../../../public/models');
const MANIFEST_PATH = resolve(MODELS_DIR, 'cambium_vision_manifest.json');
const FIXTURES_PATH = resolve(MODELS_DIR, 'vision_parity_fixtures.json');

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

describe.skipIf(!existsSync(MANIFEST_PATH) || !existsSync(FIXTURES_PATH))(
  'CambiumVision int4_g32 + i8/fp16 Bridge Parity vs PyTorch',
  () => {
    it('matches PyTorch int4_g32 DeiT-Tiny + quantized bridge embeddings to >0.9999 cosine parity', () => {
      const manifest = JSON.parse(readFileSync(MANIFEST_PATH, 'utf-8')) as BinaryPackManifest<VisionMeta>;
      const binBuf = readFileSync(resolve(MODELS_DIR, manifest.meta.binFile));
      const buffer = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
      const fixtures = JSON.parse(readFileSync(FIXTURES_PATH, 'utf-8')) as VisionParityFixture[];
      const engine = new CpuVisionEngine({ manifest, buffer });

      for (const fx of fixtures) {
        const rgb = new Uint8Array(Buffer.from(fx.rgb_u8_b64, 'base64'));
        const emb = engine.encodeRgbU8(rgb);
        const cosQ = cosineSim(emb, fx.embedding_quant);
        const cosF32 = cosineSim(emb, fx.embedding_f32);
        expect(cosQ, `${fx.id} quant-exact cos=${cosQ.toFixed(6)}`).toBeGreaterThan(0.9999);
        expect(cosF32, `${fx.id} fp32 cos=${cosF32.toFixed(6)}`).toBeGreaterThan(0.92);
      }
    });
  }
);
