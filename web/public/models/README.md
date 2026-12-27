# Browser Model Weights

Binary weight packs (`*.bin`) are excluded from git and hosted on Hugging Face:

**[`burrowdweller/cambium-v5`](https://huggingface.co/burrowdweller/cambium-v5)** (under [`webgpu/`](https://huggingface.co/burrowdweller/cambium-v5/tree/main/webgpu))

The manifests (`*_manifest.json`), WordPiece vocabulary (`vocab.json`), and PyTorch parity fixtures (`*parity_fixtures.json`) remain tracked here so changes stay inspectable and diffable.

## Required Files

Place these binary packs in this directory (`web/public/models/`):

| File | Size | Format | SHA-256 (prefix) | Direct Download |
| --- | --- | --- | --- | --- |
| `minilm_int4.bin` | 12.20 MiB | `i4_g32` + `f16` scales | `279236e69c26` | [Download](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/webgpu/minilm_int4.bin) |
| `cambium_readout_int8.bin` | 0.28 MiB | `i8_row` (optional attn readout) | `f9f4d883caba` | [Download](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/webgpu/cambium_readout_int8.bin) |
| `cambium_flow_f16.bin` | 3.10 MiB | `f16_w` | `f2e99251f16d` | [Download](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/webgpu/cambium_flow_f16.bin) |
| `cambium_vision_int4.bin` | 3.66 MiB | `i4_g32` + `f16` bridge | `2efd6ef9ba62` | [Download](https://huggingface.co/burrowdweller/cambium-v5/resolve/main/webgpu/cambium_vision_int4.bin) |

## Fetch with `hf` CLI

From the repo root:

```bash
hf download burrowdweller/cambium-v5 \
  webgpu/minilm_int4.bin \
  webgpu/cambium_readout_int8.bin \
  webgpu/cambium_flow_f16.bin \
  webgpu/cambium_vision_int4.bin \
  --local-dir .hf-tmp
mv .hf-tmp/webgpu/*.bin web/public/models/
rm -rf .hf-tmp
```

Verify everything matches the manifests and golden fixtures with:

```bash
cd web && npm test
```
