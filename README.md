# Cambium

An exploration of web interfaces that reinvent themselves in real time. Rather than asking an LLM to regenerate HTML or CSS, Cambium steers a fixed **33-dimensional continuous design genome** (OKLCH color & polarity, variable-font axes, layout structure, card material, surface texture, spacing, corners, and motion) from plain-text prompts or dropped images—running locally in the browser on hand-written WebGPU (`WGSL`) shaders with a pure TypeScript CPU fallback and zero ML framework runtime.

- **Live demo:** [cambium.junisbuilding.workers.dev](https://cambium.junisbuilding.workers.dev)
- **Model weights (v5.5, 9.01 MiB total):** [huggingface.co/burrowdweller/cambium-v5](https://huggingface.co/burrowdweller/cambium-v5)
- **Demo video (MP4):** [Watch Cambium v5 in action](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-demo.mp4)

## Screenshots

| Default (`Cambium Botanical`) | Plain-Text Prompt (`midnight Tokyo jazz bar`) | Image Steering (`Bauhaus Vermilion Grid`) |
| --- | --- | --- |
| [![Default botanical daylight state](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-default.png)](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-demo.mp4) | [![Dark amber jazz bar state from text prompt](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-prompt.png)](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-demo.mp4) | [![Bauhaus vermilion grid state from dropped image](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-vision.png)](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-demo.mp4) |

<sub>Click any screenshot to open the full <a href="https://huggingface.co/burrowdweller/cambium-v5/resolve/main/assets/cambium-v5-demo.mp4">16s v5 demo video (MP4)</a>.</sub>

## How It Works

```text
Plain-text prompt ──▶ minilm_int4.bin (5.94 MiB, 4L SVD-128) + readout (0.28 MiB) ──┐
                                                                                     ├──▶ 384-d shared space
Dropped image     ──▶ cambium_vision_int4.bin (2.39 MiB, 8-layer DeiT-Tiny) ─────────┘         │
                       + local OKLCH color anchor                                               ▼
                                                               cambium_flow_int8.bin (0.39 MiB, tied int8)
                                                               12-step CFG rectified flow + per-axis gates
                                                                                                │
                                                                                                ▼
                                              33-dim genome + personal Delta-Rule memory ──▶ WCAG-safe CSS
```

1. **Continuous genome (`schema/genome.json`):** 33 bounded tokens shared identically between training and the browser resolver.
2. **Local inference (`web/src/ml/`):** Hand-written WGSL compute shaders with automatic WebGPU `shader-f16` acceleration (4-token-tiled `vec4<f16>` int4/int8/SVD-f16 kernels, strict `f32` LayerNorm/Softmax/Flow ODE, `?fp16=0` override, and automatic `f32`/CPU fallback) plus a matching TypeScript CPU engine (`>0.99999` parity against PyTorch) running a dual-teacher distilled 4-layer INT4 `MiniLM` with rank-128 factorized embeddings (`5.94 MiB`) + INT8 attention readout (`0.28 MiB`), an 8-layer pruned INT4 `DeiT-Tiny` vision encoder (`i8_row` bridge, `2.39 MiB`) distilled from `SigLIP`, and a weight-tied INT8 rectified-flow + gating head (`386K` params, `0.39 MiB`).
3. **Adaptive surface (`web/src/`):** OKLCH contrast solver, spring-interpolated CSS custom properties, growth-ring state history, token/model inspector, subtle audience-adaptive stretchtext, and an in-browser fast-weight Gated Delta-Rule **Personal Dialect** memory (`31 × 384`, `46.5 KB`) trainable from both text prompts and dropped images, with portable `.json` and URL-hash dialect packs.

## Repo Layout

| Directory | Contents |
| --- | --- |
| [`schema/`](schema/) | Canonical 33-token genome schema (`genome.json`) and 12 anchor presets (`anchors.json`) |
| [`web/`](web/) | Vite + TypeScript app, OKLCH resolver, spring engine, and zero-dependency WebGPU/CPU inference |
| [`web/public/models/`](web/public/models/) | Tracked manifests, WordPiece vocab, and parity fixtures (binary `.bin` weights live on [Hugging Face](https://huggingface.co/burrowdweller/cambium-v5)) |
| [`ml/`](ml/) | Synthetic dataset generation, joint LoRA + CFG flow training, vision distillation, evaluation suites, and WebGPU exporter |

## Running Locally

Binary model packs (`*.bin`) are excluded from git and hosted on [Hugging Face (`burrowdweller/cambium-v5`)](https://huggingface.co/burrowdweller/cambium-v5).

```bash
# 1. Fetch the binary packs into web/public/models/
hf download burrowdweller/cambium-v5 \
  webgpu/minilm_int4.bin \
  webgpu/cambium_readout_int8.bin \
  webgpu/cambium_flow_int8.bin \
  webgpu/cambium_vision_int4.bin \
  --local-dir .hf-tmp
mv .hf-tmp/webgpu/*.bin web/public/models/
rm -rf .hf-tmp

# 2. Run the app and parity tests
cd web
npm install
npm test
npm run dev
```

See [`web/public/models/README.md`](web/public/models/README.md) for direct download links and SHA-256 digests.

## License

Apache-2.0. Upstream model backbones: `sentence-transformers/all-MiniLM-L6-v2` and `facebook/deit-tiny-patch16-224` (Apache-2.0).
