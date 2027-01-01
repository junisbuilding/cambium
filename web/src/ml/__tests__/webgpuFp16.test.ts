import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  resolveWebGpuFp16Preference,
  WebGpuCambiumEngine,
} from '../webgpuEngine';
import { VisionMeta, WebGpuVisionEngine } from '../visionEngine';
import {
  BinaryPackManifest,
  FlowHeadMeta,
  LoadedModelAssets,
  MiniLmMeta,
  ReadoutMeta,
} from '../weights';

const MODELS_DIR = resolve(__dirname, '../../../public/models');

function readArrayBuffer(filePath: string): ArrayBuffer {
  const buf = readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function loadRealTextAssets(): LoadedModelAssets {
  const vocab = JSON.parse(readFileSync(resolve(MODELS_DIR, 'vocab.json'), 'utf-8')) as string[];
  const minilmManifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'minilm_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<MiniLmMeta>;
  const flowManifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'cambium_flow_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<FlowHeadMeta>;
  const readoutManifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'cambium_readout_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<ReadoutMeta>;

  return {
    vocab,
    minilmManifest,
    minilmBuffer: readArrayBuffer(resolve(MODELS_DIR, minilmManifest.meta.binFile ?? 'minilm_int4.bin')),
    flowManifest,
    flowBuffer: readArrayBuffer(resolve(MODELS_DIR, flowManifest.meta.binFile ?? 'cambium_flow_int8.bin')),
    readoutManifest,
    readoutBuffer: readArrayBuffer(resolve(MODELS_DIR, readoutManifest.meta.binFile)),
  };
}

function loadRealVisionAssets() {
  const manifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'cambium_vision_manifest.json'), 'utf-8')
  ) as BinaryPackManifest<VisionMeta>;
  return {
    manifest,
    buffer: readArrayBuffer(resolve(MODELS_DIR, manifest.meta.binFile)),
  };
}

function createMockGpu(opts: {
  adapterFeatures: string[];
  failF16DeviceRequest?: boolean;
}) {
  const shaderCodes: string[] = [];
  const requestedDescriptors: Array<{ requiredFeatures?: string[] } | undefined> = [];

  const makeDevice = (features: string[]) => ({
    features: new Set(features),
    limits: { maxBufferSize: 256 * 1024 * 1024 },
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn(),
    },
    createBuffer: vi.fn(() => ({
      mapAsync: vi.fn(),
      getMappedRange: vi.fn(() => new ArrayBuffer(0)),
      unmap: vi.fn(),
      destroy: vi.fn(),
    })),
    createShaderModule: vi.fn(({ code }: { code: string }) => {
      shaderCodes.push(code);
      return {};
    }),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createComputePipeline: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(),
    destroy: vi.fn(),
  });

  const adapter = {
    features: new Set(opts.adapterFeatures),
    requestDevice: vi.fn(async (desc?: { requiredFeatures?: string[] }) => {
      requestedDescriptors.push(desc);
      const wantsF16 = Boolean(desc?.requiredFeatures?.includes('shader-f16'));
      if (wantsF16 && opts.failF16DeviceRequest) {
        throw new Error('Simulated shader-f16 requestDevice failure');
      }
      return makeDevice(wantsF16 ? ['shader-f16'] : []);
    }),
  };

  const gpu = {
    requestAdapter: vi.fn(async () => adapter),
  };

  return { gpu, adapter, shaderCodes, requestedDescriptors };
}

describe('WebGPU shader-f16 feature detection, query override & fallback', () => {
  const origGpuDescriptor = Object.getOwnPropertyDescriptor(globalThis.navigator, 'gpu');
  const origLocationDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'location');
  const origBufferUsage = (globalThis as Record<string, unknown>).GPUBufferUsage;
  const origShaderStage = (globalThis as Record<string, unknown>).GPUShaderStage;

  function installGpuGlobals(gpu: unknown) {
    Object.defineProperty(globalThis.navigator, 'gpu', {
      value: gpu,
      configurable: true,
      writable: true,
    });
    (globalThis as Record<string, unknown>).GPUBufferUsage = {
      MAP_READ: 1,
      COPY_SRC: 4,
      COPY_DST: 8,
      UNIFORM: 64,
      STORAGE: 128,
    };
    (globalThis as Record<string, unknown>).GPUShaderStage = {
      COMPUTE: 4,
    };
  }

  function setSearch(search: string) {
    Object.defineProperty(globalThis, 'location', {
      value: { search },
      configurable: true,
      writable: true,
    });
  }

  afterEach(() => {
    if (origGpuDescriptor) {
      Object.defineProperty(globalThis.navigator, 'gpu', origGpuDescriptor);
    } else {
      delete (globalThis.navigator as { gpu?: unknown }).gpu;
    }
    if (origLocationDescriptor) {
      Object.defineProperty(globalThis, 'location', origLocationDescriptor);
    } else {
      delete (globalThis as { location?: unknown }).location;
    }
    (globalThis as Record<string, unknown>).GPUBufferUsage = origBufferUsage;
    (globalThis as Record<string, unknown>).GPUShaderStage = origShaderStage;
  });

  it('resolves fp16 preference from explicit override and URL ?fp16=0|1', () => {
    setSearch('');
    expect(resolveWebGpuFp16Preference()).toBe(true);
    expect(resolveWebGpuFp16Preference(false)).toBe(false);
    expect(resolveWebGpuFp16Preference(true)).toBe(true);

    setSearch('?fp16=0');
    expect(resolveWebGpuFp16Preference()).toBe(false);
    expect(resolveWebGpuFp16Preference(true)).toBe(true);

    setSearch('?foo=bar&fp16=false');
    expect(resolveWebGpuFp16Preference()).toBe(false);

    setSearch('?fp16=1');
    expect(resolveWebGpuFp16Preference()).toBe(true);
    expect(resolveWebGpuFp16Preference(false)).toBe(false);

    setSearch('?fp16=invalid');
    expect(resolveWebGpuFp16Preference()).toBe(true);
  });

  it('auto-enables shader-f16 when supported and prepends enable f16; at module start', async () => {
    setSearch('');
    const mock = createMockGpu({ adapterFeatures: ['shader-f16'] });
    installGpuGlobals(mock.gpu);

    const textEngine = await WebGpuCambiumEngine.tryCreate(loadRealTextAssets());
    expect(textEngine?.precision).toBe('f16');

    const visionEngine = await WebGpuVisionEngine.tryCreate(loadRealVisionAssets());
    expect(visionEngine?.precision).toBe('f16');

    expect(mock.requestedDescriptors).toEqual([
      { requiredFeatures: ['shader-f16'] },
      { requiredFeatures: ['shader-f16'] },
    ]);
    expect(mock.shaderCodes).toHaveLength(2);
    for (const code of mock.shaderCodes) {
      expect(code.startsWith('enable f16;\n')).toBe(true);
    }
  });

  it('forces f32 when ?fp16=0 is set even if shader-f16 is supported', async () => {
    setSearch('?fp16=0');
    const mock = createMockGpu({ adapterFeatures: ['shader-f16'] });
    installGpuGlobals(mock.gpu);

    const textEngine = await WebGpuCambiumEngine.tryCreate(loadRealTextAssets());
    const visionEngine = await WebGpuVisionEngine.tryCreate(loadRealVisionAssets());

    expect(textEngine?.precision).toBe('f32');
    expect(visionEngine?.precision).toBe('f32');
    expect(mock.requestedDescriptors).toEqual([undefined, undefined]);
    for (const code of mock.shaderCodes) {
      expect(code.includes('enable f16;')).toBe(false);
    }
  });

  it('falls back cleanly to f32 when shader-f16 is unavailable or device request fails', async () => {
    setSearch('?fp16=1');
    const noF16 = createMockGpu({ adapterFeatures: [] });
    installGpuGlobals(noF16.gpu);

    const textNoF16 = await WebGpuCambiumEngine.tryCreate(loadRealTextAssets());
    const visionNoF16 = await WebGpuVisionEngine.tryCreate(loadRealVisionAssets());
    expect(textNoF16?.precision).toBe('f32');
    expect(visionNoF16?.precision).toBe('f32');
    expect(noF16.requestedDescriptors).toEqual([undefined, undefined]);

    const failingF16 = createMockGpu({
      adapterFeatures: ['shader-f16'],
      failF16DeviceRequest: true,
    });
    installGpuGlobals(failingF16.gpu);

    const textFallback = await WebGpuCambiumEngine.tryCreate(loadRealTextAssets());
    const visionFallback = await WebGpuVisionEngine.tryCreate(loadRealVisionAssets());
    expect(textFallback?.precision).toBe('f32');
    expect(visionFallback?.precision).toBe('f32');
    expect(failingF16.requestedDescriptors).toEqual([
      { requiredFeatures: ['shader-f16'] },
      undefined,
      { requiredFeatures: ['shader-f16'] },
      undefined,
    ]);
  });
});
