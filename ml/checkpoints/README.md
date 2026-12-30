# ML Checkpoints

PyTorch training checkpoints (`*.pt`, `minilm_tuned/`) are gitignored and not committed to this repository.

- **Pre-exported v5.4 browser weights (`14.61 MiB` total, WebGPU / CPU):** Hosted on Hugging Face at **[`burrowdweller/cambium-v5`](https://huggingface.co/burrowdweller/cambium-v5)** (see [`web/public/models/README.md`](../../web/public/models/README.md) for download instructions).
- **Reproducing checkpoints locally:** Run the dataset synthesis, flow/LoRA training, vision distillation, and exporter modules in [`ml/cambium_ml/`](../cambium_ml/).
