export interface TensorSpec {
  dtype: 'f32' | 'i8';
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
  vocabSize: number;
  hiddenSize: number;
  numHeads: number;
  intermediateSize: number;
  numLayers: number;
  maxSeqLen: number;
  layerNormEps: number;
  int8CosineParity: number;
  contentHash?: string;
}

export interface FlowHeadMeta {
  emb_dim: number;
  genome_dim: number;
  cond_dim: number;
  flow_dim: number;
  time_dim: number;
  num_blocks: number;
  defaultSteps: number;
  gateSharpness: number;
  defaultGuidanceScale?: number;
  contentHash?: string;
}

export interface LoadedModelAssets {
  vocab: string[];
  minilmManifest: BinaryPackManifest<MiniLmMeta>;
  minilmBuffer: ArrayBuffer;
  flowManifest: BinaryPackManifest<FlowHeadMeta>;
  flowBuffer: ArrayBuffer;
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
  const [vocabResp, minilmManResp, flowManResp] = await Promise.all([
    fetch(`${baseUrl}/vocab.json`, { cache: 'no-store' }),
    fetch(`${baseUrl}/minilm_manifest.json`, { cache: 'no-store' }),
    fetch(`${baseUrl}/cambium_flow_manifest.json`, { cache: 'no-store' }),
  ]);

  if (!vocabResp.ok || !minilmManResp.ok || !flowManResp.ok) {
    throw new Error('Could not load Cambium model manifests');
  }

  const [vocab, minilmManifest, flowManifest] = (await Promise.all([
    vocabResp.json(),
    minilmManResp.json(),
    flowManResp.json(),
  ])) as [string[], BinaryPackManifest<MiniLmMeta>, BinaryPackManifest<FlowHeadMeta>];

  const totalExpected = minilmManifest.byteLength + flowManifest.byteLength;
  let loadedMini = 0;
  let loadedFlow = 0;

  const report = () => {
    const frac = Math.min(0.95, 0.05 + 0.9 * ((loadedMini + loadedFlow) / Math.max(1, totalExpected)));
    const mb = ((loadedMini + loadedFlow) / (1024 * 1024)).toFixed(1);
    const totMb = (totalExpected / (1024 * 1024)).toFixed(1);
    onProgress?.(frac, `Downloading weights (${mb} / ${totMb} MB)…`);
  };

  const miniHash = minilmManifest.meta.contentHash ?? '0';
  const flowHash = flowManifest.meta.contentHash ?? '0';

  const [minilmBuffer, flowBuffer] = await Promise.all([
    fetchWithCacheAndProgress(`${baseUrl}/minilm_int8.bin?h=${miniHash}`, (n) => {
      loadedMini = n;
      report();
    }),
    fetchWithCacheAndProgress(`${baseUrl}/cambium_flow_f32.bin?h=${flowHash}`, (n) => {
      loadedFlow = n;
      report();
    }),
  ]);

  return { vocab, minilmManifest, minilmBuffer, flowManifest, flowBuffer };
}

export function sliceF32(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Float32Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  return new Float32Array(buffer, spec.byteOffset, spec.byteLength / 4);
}

export function sliceI8(buffer: ArrayBuffer, manifest: BinaryPackManifest<unknown>, name: string): Int8Array {
  const spec = manifest.tensors[name];
  if (!spec) throw new Error(`Missing tensor ${name}`);
  return new Int8Array(buffer, spec.byteOffset, spec.byteLength);
}
