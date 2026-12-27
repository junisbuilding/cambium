import { expect, it } from 'vitest';
import { CpuCambiumEngine } from '../cpuEngine';
import type { FlowHeadMeta, TensorSpec } from '../weights';

function compactEngine(): CpuCambiumEngine {
  const meta: FlowHeadMeta = {
    quant: 'i8_row', emb_dim: 3, genome_dim: 8, cond_dim: 5, flow_dim: 7, time_dim: 4,
    num_blocks: 2, num_passes: 3, time_film: true,
    defaultSteps: 4, defaultGuidanceScale: 1.75, gateSharpness: 2,
  };
  const tensors: Record<string, TensorSpec> = {};
  const data: (Int8Array | Float32Array)[] = [];
  let byteLength = 0;
  function pack(name: string, values: Int8Array | Float32Array, shape = [values.length]) {
    // Align tensors, not individual rows (including widths 11 and 17).
    const byteOffset = (byteLength + 3) & ~3;
    const dtype = values instanceof Int8Array ? 'i8' : 'f32';
    tensors[name] = { dtype, shape, byteOffset, byteLength: values.byteLength };
    data.push(values);
    byteLength = byteOffset + values.byteLength;
  }
  const vector = (n: number, seed: number, base = 0) =>
    Float32Array.from({ length: n }, (_, i) => base + ((7 * i + 3 * seed) % 17 - 8) / 64);
  function linear(name: string, cols: number, rows: number, seed: number) {
    const q = Int8Array.from({ length: rows * cols }, (_, i) => (73 * i + 41 * seed) % 255 - 127);
    pack(`${name}.weight.q`, q, [rows, cols]);
    pack(`${name}.weight.scale`, Float32Array.from({ length: rows }, (_, i) => (i % 5 + 3) / 2048));
    pack(`${name}.bias`, vector(rows, seed));
  }
  function norm(name: string, size: number, seed: number) {
    pack(`${name}.weight`, vector(size, seed + 1, 1));
    pack(`${name}.bias`, vector(size, seed));
  }
  linear('cond_fc1', 11, 5, 1);
  norm('cond_norm1', 5, 2);
  linear('cond_fc2', 5, 5, 3);
  norm('cond_norm2', 5, 4);
  linear('gate_fc1', 5, 5, 5);
  norm('gate_norm', 5, 6);
  linear('gate_out', 5, 8, 7);
  linear('flow_in', 17, 7, 8);
  linear('time_film', 4, 14, 9);
  for (let b = 0; b < 2; b++) {
    norm(`blocks.${b}.norm`, 7, 10 + 3 * b);
    linear(`blocks.${b}.fc1`, 7, 7, 11 + 3 * b);
    linear(`blocks.${b}.fc2`, 7, 7, 12 + 3 * b);
  }
  norm('flow_norm', 7, 16);
  linear('flow_out', 7, 8, 17);

  const flowBuffer = new ArrayBuffer(byteLength);
  const bytes = new Uint8Array(flowBuffer);
  Object.values(tensors).forEach(({ byteOffset }, i) => {
    bytes.set(new Uint8Array(data[i].buffer), byteOffset);
  });
  return new CpuCambiumEngine({
    flowManifest: { meta, tensors, byteLength }, flowBuffer,
    vocab: [], minilmBuffer: new ArrayBuffer(0),
    minilmManifest: {
      byteLength: 0, tensors: {},
      meta: {
        model: 'unused', vocabSize: 0, hiddenSize: 3, numHeads: 1, intermediateSize: 3,
        numLayers: 0, maxSeqLen: 1, layerNormEps: 1e-5, int8CosineParity: 1,
      },
    },
  });
}

it('matches PyTorch for odd-width row-int8 flow with tied passes, time FiLM and CFG', () => {
  const { zOut, gate } = compactEngine().sampleFlow(
    Float32Array.of(0.6, -0.3, 0.7),
    Float32Array.of(0.9, 0.4, 0.6, -0.8, 0.5, -0.8, 0.6, 0.7),
    Float32Array.of(0.85, 0.5, 0.4, -0.3, 0.6, -0.6, 0.5, 0.4)
  );
  // PyTorch float32 reference: F.linear with q * scale[:, None], blocks 0/1/0,
  // FiLM on each normalized residual input, four guided Euler steps and genome projection.
  const expectedGate = [
    0.46553725, 0.47459397, 0.66173714, 0.45329127, 0.69503176, 0.42985132, 0.58516788, 0.34065545,
  ];
  const expectedOut = [
    0.84, 0.29736447, 0.32967764, -0.94409353, 0.23775126, -0.91948181, 0.39313251, 0.50797915,
  ];
  for (const [actual, expected] of [[gate, expectedGate], [zOut, expectedOut]] as const) {
    expect(actual).toHaveLength(expected.length);
    expected.forEach((value, i) => expect(Math.abs(actual[i] - value)).toBeLessThan(1e-5));
  }
});
