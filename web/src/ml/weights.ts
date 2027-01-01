export interface TensorSpec {
  dtype: 'f32' | 'f16' | 'i8' | 'i4';
  shape: number[];
  byteOffset: number;
  byteLength: number;
}

export interface BinaryPackManifest<TMeta = Record<string, unknown>> {
  meta: TMeta;
  byteLength: number;
  tensors: Record<string, TensorSpec>;
}

export interface MiniLmMeta {
  model: string;
  binFile?: string;
  quant?: 'i4_g32' | 'i8_row';
  groupSize?: number;
  vocabSize: number;
  embRank?: number;
  hiddenSize: number;
  numHeads: number;
  intermediateSize: number;
  numLayers: number;
  maxSeqLen: number;
  layerNormEps: number;
  int8CosineParity: number;
  quantCosineParity?: number;
  contentHash?: string;
}

export interface FlowHeadMeta {
  binFile?: string;
  quant?: 'f16_w' | 'i8_row' | 'f32';
  emb_dim: number;
  genome_dim: number;
  cond_dim: number;
  flow_dim: number;
  time_dim: number;
  num_blocks: number;
  num_passes?: number;
  time_film?: boolean;
  defaultSteps: number;
  gateSharpness: number;
  defaultGuidanceScale?: number;
  contentHash?: string;
}

export interface ReadoutMeta {
  kind: 'readout_attn_pool';
  binFile?: string;
  quant?: 'i8_row';
  hiddenSize: number;
  numQueries: number;
  valueDim: number;
  mlpDim: number;
  layerNormEps: number;
  contentHash?: string;
}

export interface LoadedModelAssets {
  vocab: string[];
  minilmManifest: BinaryPackManifest<MiniLmMeta>;
  minilmBuffer: ArrayBuffer;
  flowManifest: BinaryPackManifest<FlowHeadMeta>;
  flowBuffer: ArrayBuffer;
  readoutManifest?: BinaryPackManifest<ReadoutMeta>;
  readoutBuffer?: ArrayBuffer;
}

const CACHE_NAME = 'cambium-models-hashed-v1';

async function fetchWithCacheAndProgress(
  url: string,
  onBytes?: (loaded: number, total: number) => void
): Promise<ArrayBuffer> {
  const canCache = typeof caches !== 'undefined';
  if (canCache) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        onBytes?.(buf.byteLength, buf.byteLength);
        return buf;
      }
    } catch {
      // Cache API unavailable (e.g. opaque origin / private mode)
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  }

  const total = Number(resp.headers.get('content-length') ?? 0);
  if (!resp.body || !onBytes) {
    const buf = await resp.arrayBuffer();
    onBytes?.(buf.byteLength, total || buf.byteLength);
    if (canCache) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(url, new Response(buf.slice(0)));
      } catch {
        // ignore cache write failure
      }
    }
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onBytes(loaded, total || loaded);
    }
  }

  const merged = new Uint8Array(loaded);
  let pos = 0;
  for (const c of chunks) {
    merged.set(c, pos);
    pos += c.byteLength;
  }

  if (canCache) {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(merged.buffer.slice(0)));
    } catch {
      // ignore
    }
  }
  return merged.buffer;
}

export async function loadModelAssets(
  baseUrl = '/models',
  onProgress?: (fraction: number, statusText: string) => void
): Promise<LoadedModelAssets> {
  onProgress?.(0.02, 'Fetching manifests…');
  const [vocabResp, minilmManResp, flowManResp, readoutManResp] = await Promise.all([
    fetch(`${baseUrl}/vocab.json`, { cache: 'no-store' }),
    fetch(`${baseUrl}/minilm_manifest.json`, { cache: 'no-store' }),
    fetch(`${baseUrl}/cambium_flow_manifest.json`, { cache: 'no-store' }),
    fetch(`${baseUrl}/cambium_readout_manifest.json`, { cache: 'no-store' }).catch(() => null),
  ]);

  if (!vocabResp.ok || !minilmManResp.ok || !flowManResp.ok) {
    throw new Error('Could not load Cambium model manifests');
  }

  const [vocab, minilmManifest, flowManifest, readoutManifest] = (await Promise.all([
    vocabResp.json(),
    minilmManResp.json(),
    flowManResp.json(),
    readoutManResp && readoutManResp.ok ? readoutManResp.json() : Promise.resolve(undefined),
  ])) as [
    string[],
    BinaryPackManifest<MiniLmMeta>,
    BinaryPackManifest<FlowHeadMeta>,
    BinaryPackManifest<ReadoutMeta> | undefined,
  ];

  const totalExpected =
    minilmManifest.byteLength + flowManifest.byteLength + (readoutManifest?.byteLength ?? 0);
  let loadedMini = 0;
  let loadedFlow = 0;
  let loadedReadout = 0;

  const report = () => {
    const loaded = loadedMini + loadedFlow + loadedReadout;
    const frac = Math.min(0.95, 0.05 + 0.9 * (loaded / Math.max(1, totalExpected)));
    const mb = (loaded / (1024 * 1024)).toFixed(1);
    const totMb = (totalExpected / (1024 * 1024)).toFixed(1);
    onProgress?.(frac, `Downloading weights (${mb} / ${totMb} MB)…`);
  };

  const miniHash = minilmManifest.meta.contentHash ?? '0';
  const flowHash = flowManifest.meta.contentHash ?? '0';
  const miniBin = minilmManifest.meta.binFile ?? 'minilm_int8.bin';
  const flowBin = flowManifest.meta.binFile ?? 'cambium_flow_f32.bin';

  const readoutPromise = readoutManifest
    ? fetchWithCacheAndProgress(
        `${baseUrl}/${readoutManifest.meta.binFile ?? 'cambium_readout_int8.bin'}?h=${readoutManifest.meta.contentHash ?? '0'}`,
        (n) => {
          loadedReadout = n;
          report();
        }
      )
    : Promise.resolve(undefined);

  const [minilmBuffer, flowBuffer, readoutBuffer] = await Promise.all([
    fetchWithCacheAndProgress(`${baseUrl}/${miniBin}?h=${miniHash}`, (n) => {
      loadedMini = n;
      report();
    }),
    fetchWithCacheAndProgress(`${baseUrl}/${flowBin}?h=${flowHash}`, (n) => {
      loadedFlow = n;
      report();
    }),
    readoutPromise,
  ]);

  return { vocab, minilmManifest, minilmBuffer, flowManifest, flowBuffer, readoutManifest, readoutBuffer };
}

export function f16ToF32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : s ? -Infinity : Infinity;
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export function sliceF32(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Float32Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  return new Float32Array(buffer, spec.byteOffset, spec.byteLength / 4);
}

export function sliceF16AsF32(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Float32Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  if (spec.dtype === 'f32') {
    return new Float32Array(buffer, spec.byteOffset, spec.byteLength / 4);
  }
  const u16 = new Uint16Array(buffer, spec.byteOffset, spec.byteLength / 2);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    out[i] = f16ToF32(u16[i]);
  }
  return out;
}

export function sliceI8(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Int8Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  return new Int8Array(buffer, spec.byteOffset, spec.byteLength);
}

export function sliceU8(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Uint8Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  return new Uint8Array(buffer, spec.byteOffset, spec.byteLength);
}
