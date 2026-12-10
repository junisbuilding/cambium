from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .embed_cache import DEFAULT_ENCODER, mean_pool_and_normalize
from .flow_model import CambiumFlowModel
from .genome import GENOME_DIM, load_golden_anchors


class BinaryPacker:
    """Packs named tensors into a single 4-byte-aligned binary blob + JSON offset manifest."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0
        self.tensors: dict[str, dict[str, Any]] = {}

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        self._append(name, raw, "f32", list(a.shape))

    def add_i8_symmetric_rows(self, name: str, arr: np.ndarray) -> None:
        """Per-row symmetric int8 quantization: W[r, c] ~= int8[r, c] * scale[r]."""
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"Expected 2D weight for {name}, got {a.shape}"
        max_abs = np.max(np.abs(a), axis=1, keepdims=True)
        scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
        self._append(f"{name}.q", q.tobytes(), "i8", list(q.shape))
        self._append(f"{name}.scale", scale.reshape(-1).tobytes(), "f32", [int(a.shape[0])])

    def _append(self, name: str, raw: bytes, dtype: str, shape: list[int]) -> None:
        # Align every tensor start to 4 bytes for clean WebGPU GPUBuffer / TypedArray views
        pad = (4 - (self.offset % 4)) % 4
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.offset += pad
        self.tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "byteOffset": self.offset,
            "byteLength": len(raw),
        }
        self.chunks.append(raw)
        self.offset += len(raw)

    def write(self, bin_path: Path, manifest_path: Path, meta: dict[str, Any]) -> int:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        blob = b"".join(self.chunks)
        content_hash = hashlib.sha256(blob).hexdigest()[:12]
        bin_path.write_bytes(blob)
        manifest = {
            "meta": {**meta, "contentHash": content_hash},
            "byteLength": len(blob),
            "tensors": self.tensors,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return len(blob)


@torch.no_grad()
def dequant_check_minilm(model: AutoModel, tokenizer: AutoTokenizer) -> float:
    """Verify cosine similarity between fp32 MiniLM and int8 per-row quantized weights."""
    test_prompts = [
        "1970s Japanese Hi-Fi manual",
        "warmer and more spacious",
        "rainy Lisbon tram ticket",
        "keep the colors, switch to monospace",
        "nocturnal obsidian terminal",
    ]
    enc = tokenizer(test_prompts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    ref = mean_pool_and_normalize(model(**enc).last_hidden_state, enc["attention_mask"]).numpy()

    # Simulate exact per-row int8 quantization on embeddings + linear layers
    q_model = copy.deepcopy(model).cpu()
    q_model.eval()
    for name, p in q_model.named_parameters():
        if p.ndim == 2 and ("embeddings.word_embeddings" in name or "weight" in name):
            w = p.detach().numpy()
            s = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / 127.0, 1e-8)
            q = np.clip(np.round(w / s), -127, 127) * s
            p.copy_(torch.from_numpy(q.astype(np.float32)))
    got = mean_pool_and_normalize(q_model(**enc).last_hidden_state, enc["attention_mask"]).numpy()
    cos = float(np.mean(np.sum(ref * got, axis=1)))
    return cos


def export_minilm(out_dir: Path, model_name: str = DEFAULT_ENCODER) -> tuple[AutoModel, AutoTokenizer, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True)
    model.eval()

    cos_sim = dequant_check_minilm(model, tokenizer)
    print(f"MiniLM int8 per-row quantization parity: mean cosine similarity = {cos_sim:.6f}")
    assert cos_sim > 0.998, f"Quantization degraded too much: {cos_sim}"

    packer = BinaryPacker()
    sd = model.state_dict()

    # Embeddings
    packer.add_i8_symmetric_rows("emb.word", sd["embeddings.word_embeddings.weight"].numpy())
    packer.add_f32("emb.pos", sd["embeddings.position_embeddings.weight"][:64].numpy())
    packer.add_f32("emb.type0", sd["embeddings.token_type_embeddings.weight"][0].numpy())
    packer.add_f32("emb.ln.w", sd["embeddings.LayerNorm.weight"].numpy())
    packer.add_f32("emb.ln.b", sd["embeddings.LayerNorm.bias"].numpy())

    num_layers = model.config.num_hidden_layers
    for i in range(num_layers):
        p = f"encoder.layer.{i}"
        # Store Linear weights in [out, in] shape (PyTorch native) for easy row-dot WGSL matvec
        for short, full in (
            ("q", f"{p}.attention.self.query"),
            ("k", f"{p}.attention.self.key"),
            ("v", f"{p}.attention.self.value"),
            ("o", f"{p}.attention.output.dense"),
            ("ff1", f"{p}.intermediate.dense"),
            ("ff2", f"{p}.output.dense"),
        ):
            packer.add_i8_symmetric_rows(f"l{i}.{short}.w", sd[f"{full}.weight"].numpy())
            packer.add_f32(f"l{i}.{short}.b", sd[f"{full}.bias"].numpy())

        packer.add_f32(f"l{i}.ln1.w", sd[f"{p}.attention.output.LayerNorm.weight"].numpy())
        packer.add_f32(f"l{i}.ln1.b", sd[f"{p}.attention.output.LayerNorm.bias"].numpy())
        packer.add_f32(f"l{i}.ln2.w", sd[f"{p}.output.LayerNorm.weight"].numpy())
        packer.add_f32(f"l{i}.ln2.b", sd[f"{p}.output.LayerNorm.bias"].numpy())

    n_bytes = packer.write(
        out_dir / "minilm_int8.bin",
        out_dir / "minilm_manifest.json",
        meta={
            "model": model_name,
            "vocabSize": int(model.config.vocab_size),
            "hiddenSize": int(model.config.hidden_size),
            "numHeads": int(model.config.num_attention_heads),
            "intermediateSize": int(model.config.intermediate_size),
            "numLayers": int(num_layers),
            "maxSeqLen": 64,
            "layerNormEps": float(model.config.layer_norm_eps),
            "int8CosineParity": round(cos_sim, 6),
        },
    )

    # Export ordered WordPiece vocab array for zero-dependency TS tokenizer
    vocab_dict = tokenizer.get_vocab()
    vocab_list = [""] * len(vocab_dict)
    for tok, tid in vocab_dict.items():
        vocab_list[tid] = tok
    (out_dir / "vocab.json").write_text(json.dumps(vocab_list, ensure_ascii=False), encoding="utf-8")
    print(f"Exported MiniLM int8 pack: {n_bytes / (1024 * 1024):.2f} MB + vocab.json ({len(vocab_list)} tokens)")
    return model, tokenizer, {"bytes": n_bytes, "cosineParity": cos_sim}


def export_flow_head(
    ckpt_path: Path,
    out_dir: Path,
    guidance_scale: float = 1.0,
) -> tuple[CambiumFlowModel, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = CambiumFlowModel(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    packer = BinaryPacker()
    for name, tensor in model.state_dict().items():
        packer.add_f32(name, tensor.numpy())

    n_bytes = packer.write(
        out_dir / "cambium_flow_f32.bin",
        out_dir / "cambium_flow_manifest.json",
        meta={
            **cfg,
            "defaultSteps": 12,
            "gateSharpness": 1.5,
            "defaultGuidanceScale": guidance_scale,
            "valMetrics": ckpt.get("metrics", {}),
        },
    )
    print(f"Exported CambiumFlowModel f32 pack: {n_bytes / (1024 * 1024):.2f} MB (guidance={guidance_scale})")
    return model, n_bytes


@torch.no_grad()
def export_parity_fixtures(
    enc_model: AutoModel,
    tokenizer: AutoTokenizer,
    flow_model: CambiumFlowModel,
    out_dir: Path,
    guidance_scale: float = 1.0,
) -> None:
    """Export deterministic golden inputs & outputs to test WGSL + JS inference parity in Part 4."""
    anchors = load_golden_anchors()
    z_botanical = anchors[0]["vector"]
    z_terminal = anchors[2]["vector"]

    cases = [
        ("1970s Japanese Hi-Fi manual", z_botanical),
        ("warmer", z_terminal),
        ("more spacious", z_botanical),
        ("rainy Lisbon tram ticket", z_botanical),
        ("keep the colors, switch to monospace", z_botanical),
    ]

    fixtures = []
    for idx, (prompt, z_curr_np) in enumerate(cases):
        enc = tokenizer(prompt, padding=False, truncation=True, max_length=64, return_tensors="pt")
        emb = mean_pool_and_normalize(enc_model(**enc).last_hidden_state, enc["attention_mask"])
        z_curr = torch.from_numpy(z_curr_np).unsqueeze(0)
        gen = torch.Generator().manual_seed(2026 + idx)
        noise = torch.randn((1, GENOME_DIM), generator=gen)
        z_out, gate = flow_model.sample(emb, z_curr, noise=noise, steps=12, guidance_scale=guidance_scale)
        fixtures.append(
            {
                "prompt": prompt,
                "input_ids": enc["input_ids"][0].tolist(),
                "embedding_f32": [round(float(x), 6) for x in emb[0].tolist()],
                "z_curr": [round(float(x), 6) for x in z_curr[0].tolist()],
                "noise": [round(float(x), 6) for x in noise[0].tolist()],
                "guidance_scale": guidance_scale,
                "expected_gate": [round(float(x), 6) for x in gate[0].tolist()],
                "expected_z_out": [round(float(x), 6) for x in z_out[0].tolist()],
            }
        )

    (out_dir / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Exported {len(fixtures)} golden parity fixtures to {out_dir / 'parity_fixtures.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Cambium WebGPU binary weight packs.")
    parser.add_argument("--ckpt", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints" / "cambium_flow.pt")
    parser.add_argument("--encoder", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[2] / "web" / "public" / "models")
    args = parser.parse_args()

    enc_model, tokenizer, _ = export_minilm(args.out_dir, model_name=args.encoder)
    flow_model, _ = export_flow_head(args.ckpt, args.out_dir, guidance_scale=args.guidance_scale)
    export_parity_fixtures(enc_model, tokenizer, flow_model, args.out_dir, guidance_scale=args.guidance_scale)


if __name__ == "__main__":
    main()
