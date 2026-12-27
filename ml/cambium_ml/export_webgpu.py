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

    def add_f16(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        raw = a.tobytes()
        self._append(name, raw, "f16", list(a.shape))

    def add_i8_symmetric_rows(self, name: str, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-row symmetric int8 quantization: W[r, c] ~= int8[r, c] * scale[r]."""
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"Expected 2D weight for {name}, got {a.shape}"
        max_abs = np.max(np.abs(a), axis=1, keepdims=True)
        scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
        self._append(f"{name}.q", q.tobytes(), "i8", list(q.shape))
        self._append(f"{name}.scale", scale.reshape(-1).tobytes(), "f32", [int(a.shape[0])])
        return q, scale

    def add_i4_symmetric_groups(self, name: str, arr: np.ndarray, group_size: int = 32) -> None:
        """Group-wise symmetric int4 quantization ([-7, 7], offset +8) with fp16 group scales.
        Packs 2 nibbles per byte (low nibble = even col, high nibble = odd col).
        """
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"Expected 2D weight for {name}, got {a.shape}"
        rows, cols = a.shape
        assert cols % group_size == 0, f"{name} cols={cols} not divisible by group_size={group_size}"
        n_groups = cols // group_size
        assert n_groups % 2 == 0, f"{name} n_groups={n_groups} must be even for f16 u32 alignment"

        g = a.reshape(rows, n_groups, group_size)
        max_abs = np.max(np.abs(g), axis=2, keepdims=True)
        scale_f16 = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
        scale_f32 = scale_f16.astype(np.float32)
        q = np.clip(np.round(g / scale_f32), -7, 7).astype(np.int8)
        u = (q + 8).astype(np.uint8).reshape(rows, cols // 2, 2)
        packed = (u[:, :, 0] | (u[:, :, 1] << 4)).astype(np.uint8)

        self._append(f"{name}.q", packed.tobytes(), "i4", [rows, cols])
        self._append(f"{name}.scale", scale_f16.reshape(rows, n_groups).tobytes(), "f16", [rows, n_groups])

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
        # Ensure final blob length is 4-byte aligned for u32 WebGPU buffer reads
        tail_pad = (4 - (self.offset % 4)) % 4
        if tail_pad:
            self.chunks.append(b"\x00" * tail_pad)
            self.offset += tail_pad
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


def _dequantize_i4_g32(w: np.ndarray, group_size: int = 32) -> np.ndarray:
    rows, cols = w.shape
    n_groups = cols // group_size
    g = w.reshape(rows, n_groups, group_size)
    max_abs = np.max(np.abs(g), axis=2, keepdims=True)
    scale_f16 = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.round(g / scale_f32), -7, 7).astype(np.float32)
    return (q * scale_f32).reshape(rows, cols)


def build_quantized_minilm_sim(model: AutoModel, quant: str = "i4_g32") -> AutoModel:
    """Return a CPU copy of MiniLM with exact simulated i4_g32 or i8_row dequantized weights."""
    q_model = copy.deepcopy(model).cpu()
    q_model.eval()
    with torch.no_grad():
        for name, p in q_model.named_parameters():
            if p.ndim == 2 and (name == "embeddings.word_embeddings.weight" or name.startswith("encoder.layer.")):
                w = p.detach().numpy().astype(np.float32)
                if quant == "i4_g32":
                    dq = _dequantize_i4_g32(w, group_size=32)
                else:
                    s = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / 127.0, 1e-8)
                    dq = np.clip(np.round(w / s), -127, 127) * s
                p.copy_(torch.from_numpy(dq.astype(np.float32)))
    return q_model


@torch.no_grad()
def dequant_check_minilm(model: AutoModel, tokenizer: AutoTokenizer, quant: str = "i4_g32") -> tuple[float, AutoModel]:
    """Verify cosine similarity between fp32 MiniLM and quantized weights."""
    test_prompts = [
        "1970s Japanese Hi-Fi manual",
        "warmer and more spacious",
        "rainy Lisbon tram ticket",
        "keep the colors, switch to monospace",
        "nocturnal obsidian terminal",
    ]
    enc = tokenizer(test_prompts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    ref = mean_pool_and_normalize(model(**enc).last_hidden_state, enc["attention_mask"]).numpy()
    q_model = build_quantized_minilm_sim(model, quant=quant)
    got = mean_pool_and_normalize(q_model(**enc).last_hidden_state, enc["attention_mask"]).numpy()
    cos = float(np.mean(np.sum(ref * got, axis=1)))
    return cos, q_model


def export_minilm(
    out_dir: Path,
    model_name: str = DEFAULT_ENCODER,
    quant: str = "i4_g32",
) -> tuple[AutoModel, AutoModel, AutoTokenizer, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True, use_kernels=False)
    model.eval()

    cos_sim, q_model = dequant_check_minilm(model, tokenizer, quant=quant)
    print(f"MiniLM {quant} quantization parity: mean cosine similarity = {cos_sim:.6f}")
    min_cos = 0.94 if quant == "i4_g32" else 0.998
    assert cos_sim > min_cos, f"Quantization degraded too much: {cos_sim}"

    packer = BinaryPacker()
    sd = model.state_dict()
    add_2d = (
        (lambda n, a: packer.add_i4_symmetric_groups(n, a, group_size=32))
        if quant == "i4_g32"
        else packer.add_i8_symmetric_rows
    )

    # Embeddings
    add_2d("emb.word", sd["embeddings.word_embeddings.weight"].numpy())
    packer.add_f32("emb.pos", sd["embeddings.position_embeddings.weight"][:64].numpy())
    packer.add_f32("emb.type0", sd["embeddings.token_type_embeddings.weight"][0].numpy())
    packer.add_f32("emb.ln.w", sd["embeddings.LayerNorm.weight"].numpy())
    packer.add_f32("emb.ln.b", sd["embeddings.LayerNorm.bias"].numpy())

    num_layers = model.config.num_hidden_layers
    for i in range(num_layers):
        p = f"encoder.layer.{i}"
        for short, full in (
            ("q", f"{p}.attention.self.query"),
            ("k", f"{p}.attention.self.key"),
            ("v", f"{p}.attention.self.value"),
            ("o", f"{p}.attention.output.dense"),
            ("ff1", f"{p}.intermediate.dense"),
            ("ff2", f"{p}.output.dense"),
        ):
            add_2d(f"l{i}.{short}.w", sd[f"{full}.weight"].numpy())
            packer.add_f32(f"l{i}.{short}.b", sd[f"{full}.bias"].numpy())

        packer.add_f32(f"l{i}.ln1.w", sd[f"{p}.attention.output.LayerNorm.weight"].numpy())
        packer.add_f32(f"l{i}.ln1.b", sd[f"{p}.attention.output.LayerNorm.bias"].numpy())
        packer.add_f32(f"l{i}.ln2.w", sd[f"{p}.output.LayerNorm.weight"].numpy())
        packer.add_f32(f"l{i}.ln2.b", sd[f"{p}.output.LayerNorm.bias"].numpy())

    bin_name = "minilm_int4.bin" if quant == "i4_g32" else "minilm_int8.bin"
    n_bytes = packer.write(
        out_dir / bin_name,
        out_dir / "minilm_manifest.json",
        meta={
            "model": model_name,
            "binFile": bin_name,
            "quant": quant,
            "groupSize": 32 if quant == "i4_g32" else 0,
            "vocabSize": int(model.config.vocab_size),
            "hiddenSize": int(model.config.hidden_size),
            "numHeads": int(model.config.num_attention_heads),
            "intermediateSize": int(model.config.intermediate_size),
            "numLayers": int(num_layers),
            "maxSeqLen": 64,
            "layerNormEps": float(model.config.layer_norm_eps),
            "int8CosineParity": round(cos_sim, 6),
            "quantCosineParity": round(cos_sim, 6),
        },
    )

    # Export ordered WordPiece vocab array for zero-dependency TS tokenizer
    vocab_dict = tokenizer.get_vocab()
    vocab_list = [""] * len(vocab_dict)
    for tok, tid in vocab_dict.items():
        vocab_list[tid] = tok
    (out_dir / "vocab.json").write_text(json.dumps(vocab_list, ensure_ascii=False), encoding="utf-8")
    print(f"Exported MiniLM {quant} pack ({bin_name}): {n_bytes / (1024 * 1024):.2f} MiB + vocab.json ({len(vocab_list)} tokens)")
    return model, q_model, tokenizer, {"bytes": n_bytes, "cosineParity": cos_sim}


def export_flow_head(
    ckpt_path: Path,
    out_dir: Path,
    guidance_scale: float = 1.6,
    quant: str = "f16_w",
) -> tuple[CambiumFlowModel, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = CambiumFlowModel(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    packer = BinaryPacker()
    for name, tensor in model.state_dict().items():
        arr = tensor.numpy()
        if quant == "i8_row" and arr.ndim == 2:
            q, scale = packer.add_i8_symmetric_rows(name, arr)
            # state_dict tensors share storage with the model used to generate fixtures.
            np.multiply(q, scale, out=arr)
        elif quant == "f16_w" and arr.ndim == 2:
            packer.add_f16(name, arr)
            # Mirror exact f16 weight rounding into model so parity fixtures match fp16 weights 1:1
            with torch.no_grad():
                tensor.copy_(torch.from_numpy(arr.astype(np.float16).astype(np.float32)))
        else:
            packer.add_f32(name, arr)

    suffix = {"f16_w": "f16", "i8_row": "int8", "f32": "f32"}[quant]
    bin_name = f"cambium_flow_{suffix}.bin"
    n_bytes = packer.write(
        out_dir / bin_name,
        out_dir / "cambium_flow_manifest.json",
        meta={
            **cfg,
            "num_passes": model.num_passes,
            "time_film": model.time_film is not None,
            "binFile": bin_name,
            "quant": quant,
            "defaultSteps": 12,
            "gateSharpness": 1.5,
            "defaultGuidanceScale": guidance_scale,
            "valMetrics": ckpt.get("metrics", {}),
        },
    )
    print(f"Exported CambiumFlowModel {quant} pack ({bin_name}): {n_bytes / (1024 * 1024):.2f} MiB (guidance={guidance_scale})")
    return model, n_bytes


@torch.no_grad()
def export_parity_fixtures(
    enc_model_f32: AutoModel,
    enc_model_q: AutoModel,
    tokenizer: AutoTokenizer,
    flow_model: CambiumFlowModel,
    out_dir: Path,
    guidance_scale: float = 1.6,
) -> None:
    """Export deterministic golden inputs & outputs to test WGSL + JS inference parity."""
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
        emb_f32 = mean_pool_and_normalize(enc_model_f32(**enc).last_hidden_state, enc["attention_mask"])
        emb_q = mean_pool_and_normalize(enc_model_q(**enc).last_hidden_state, enc["attention_mask"])
        z_curr = torch.from_numpy(z_curr_np).unsqueeze(0)
        gen = torch.Generator().manual_seed(2026 + idx)
        noise = torch.randn((1, GENOME_DIM), generator=gen)
        z_out_f32, gate_f32 = flow_model.sample(emb_f32, z_curr, noise=noise, steps=12, guidance_scale=guidance_scale)
        z_out_q, gate_q = flow_model.sample(emb_q, z_curr, noise=noise, steps=12, guidance_scale=guidance_scale)
        fixtures.append(
            {
                "prompt": prompt,
                "input_ids": enc["input_ids"][0].tolist(),
                "embedding_f32": [round(float(x), 6) for x in emb_f32[0].tolist()],
                "embedding_quant": [round(float(x), 6) for x in emb_q[0].tolist()],
                "z_curr": [round(float(x), 6) for x in z_curr[0].tolist()],
                "noise": [round(float(x), 6) for x in noise[0].tolist()],
                "guidance_scale": guidance_scale,
                "expected_gate": [round(float(x), 6) for x in gate_f32[0].tolist()],
                "expected_z_out": [round(float(x), 6) for x in z_out_f32[0].tolist()],
                "expected_gate_e2e": [round(float(x), 6) for x in gate_q[0].tolist()],
                "expected_z_out_e2e": [round(float(x), 6) for x in z_out_q[0].tolist()],
            }
        )

    (out_dir / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Exported {len(fixtures)} golden parity fixtures to {out_dir / 'parity_fixtures.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Cambium WebGPU binary weight packs.")
    parser.add_argument("--ckpt", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints" / "cambium_flow.pt")
    parser.add_argument("--encoder", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--guidance-scale", type=float, default=1.6)
    parser.add_argument("--minilm-quant", choices=["i4_g32", "i8_row"], default="i4_g32")
    parser.add_argument("--flow-quant", choices=["f16_w", "i8_row", "f32"], default="f16_w")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[2] / "web" / "public" / "models")
    args = parser.parse_args()

    enc_f32, enc_q, tokenizer, _ = export_minilm(args.out_dir, model_name=args.encoder, quant=args.minilm_quant)
    flow_model, _ = export_flow_head(args.ckpt, args.out_dir, guidance_scale=args.guidance_scale, quant=args.flow_quant)
    export_parity_fixtures(enc_f32, enc_q, tokenizer, flow_model, args.out_dir, guidance_scale=args.guidance_scale)


if __name__ == "__main__":
    main()
