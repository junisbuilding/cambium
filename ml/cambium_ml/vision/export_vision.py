from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .model import (
    DEIT_TINY_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VISION_IMG_SIZE,
    VISION_PATCH_SIZE,
    VISION_SEQ_LEN,
    CambiumVisionModel,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
CKPT_PATH = ROOT_DIR / "ml" / "checkpoints" / "cambium_vision.pt"
EVAL_DIR = ROOT_DIR / "ml" / "eval" / "vision_bench"
OUT_DIR = ROOT_DIR / "web" / "public" / "models"


class VisionBinaryPacker:
    """4-byte aligned binary packer matching export_webgpu.py's exact int4_g32 + f16 format."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0
        self.tensors: dict[str, dict[str, Any]] = {}

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self._append(name, a.tobytes(), "f32", list(a.shape))

    def add_f16(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        self._append(name, a.tobytes(), "f16", list(a.shape))

    def add_i8_row(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"Expected 2D weight for {name}, got {a.shape}"
        max_abs = np.max(np.abs(a), axis=1, keepdims=True)
        scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
        self._append(f"{name}.q", q.tobytes(), "i8", list(a.shape))
        self._append(f"{name}.scale", scale.reshape(-1).tobytes(), "f32", [a.shape[0]])

    def add_i4_g32(self, name: str, arr: np.ndarray, group_size: int = 32) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"Expected 2D weight for {name}, got {a.shape}"
        rows, cols = a.shape
        assert cols % group_size == 0, f"{name} cols={cols} not divisible by {group_size}"
        n_groups = cols // group_size
        assert n_groups % 2 == 0, f"{name} n_groups={n_groups} must be even"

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

    def write(self, bin_path: Path, manifest_path: Path, meta: dict[str, Any]) -> tuple[int, str]:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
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
        return len(blob), content_hash


def _dequant_i4_g32(w: np.ndarray, group_size: int = 32) -> np.ndarray:
    rows, cols = w.shape
    n_groups = cols // group_size
    g = w.reshape(rows, n_groups, group_size)
    max_abs = np.max(np.abs(g), axis=2, keepdims=True)
    scale_f16 = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.round(g / scale_f32), -7, 7).astype(np.float32)
    return (q * scale_f32).reshape(rows, cols)


def _dequant_i8_row(w: np.ndarray) -> np.ndarray:
    max_abs = np.max(np.abs(w), axis=1, keepdims=True)
    scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.float32)
    return q * scale


def build_quantized_vision_sim(model: CambiumVisionModel, bridge_quant: str = "f16_w") -> CambiumVisionModel:
    """Exact bit-accurate Python simulation of exported int4_g32 DeiT-Tiny + f16/i8_row bridge weights."""
    q_model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        # Patch projection [192, 3, 16, 16] -> reshape [192, 768] -> int4_g32
        pw = q_model.vit.embeddings.patch_embeddings.projection.weight
        pw_dq = _dequant_i4_g32(pw.detach().numpy().reshape(pw.shape[0], -1).astype(np.float32))
        pw.copy_(torch.from_numpy(pw_dq.reshape(pw.shape)))

        for name, p in q_model.named_parameters():
            if name.startswith("vit.layers.") and p.ndim == 2:
                w_dq = _dequant_i4_g32(p.detach().numpy().astype(np.float32))
                p.copy_(torch.from_numpy(w_dq))
            elif name in ("bridge_fc1.weight", "bridge_fc2.weight"):
                arr = p.detach().numpy().astype(np.float32)
                w_dq = _dequant_i8_row(arr) if bridge_quant == "i8_row" else arr.astype(np.float16).astype(np.float32)
                p.copy_(torch.from_numpy(w_dq))
    return q_model


def load_image_tensor(path: Path) -> tuple[torch.Tensor, np.ndarray]:
    im = Image.open(path).convert("RGB").resize((VISION_IMG_SIZE, VISION_IMG_SIZE), Image.Resampling.BICUBIC)
    rgb_u8 = np.asarray(im, dtype=np.uint8)
    arr = rgb_u8.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std  # [H, W, 3]
    ten = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)  # [1, 3, 128, 128]
    return ten, rgb_u8


def export_vision(
    ckpt_path: Path = CKPT_PATH,
    out_dir: Path = OUT_DIR,
    bridge_quant: str = "f16_w",
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = CambiumVisionModel(
        backbone_id=cfg.get("backbone_id", DEIT_TINY_ID),
        img_size=int(cfg.get("img_size", VISION_IMG_SIZE)),
        emb_dim=int(cfg.get("emb_dim", 384)),
        pretrained=False,
    )
    sd_in = ckpt["state_dict"]
    layer_indices = sorted(
        {int(k.split(".")[2]) for k in sd_in if k.startswith("vit.layers.")}
    )
    if layer_indices and len(layer_indices) != len(model.vit.layers):
        model.vit.layers = torch.nn.ModuleList([model.vit.layers[i] for i in range(len(layer_indices))])
        model.vit.config.num_hidden_layers = len(layer_indices)
    model.load_state_dict(sd_in, strict=True)
    model.eval()

    q_model = build_quantized_vision_sim(model, bridge_quant=bridge_quant)

    # Parity check on held-out eval images if present, else deterministic noise
    test_imgs: list[tuple[str, torch.Tensor, np.ndarray]] = []
    eval_manifest = EVAL_DIR / "eval_manifest.json"
    if eval_manifest.exists():
        recs = json.loads(eval_manifest.read_text(encoding="utf-8"))
        picks = [recs[0], recs[min(12, len(recs) - 1)], recs[-1]]
        for r in picks:
            ten, u8 = load_image_tensor(EVAL_DIR / r["image_file"])
            test_imgs.append((r["id"], ten, u8))
    else:
        rng = np.random.default_rng(7)
        u8 = rng.integers(0, 256, size=(VISION_IMG_SIZE, VISION_IMG_SIZE, 3), dtype=np.uint8)
        arr = (u8.astype(np.float32) / 255.0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
        test_imgs.append(("synthetic-0", torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0), u8))

    cos_list: list[float] = []
    fixtures: list[dict[str, Any]] = []
    with torch.no_grad():
        for name, ten, u8 in test_imgs:
            e_f32 = model(ten)[0].numpy()
            e_q = q_model(ten)[0].numpy()
            cos = float(np.dot(e_f32, e_q))
            cos_list.append(cos)
            # Store compact 16x16-tiled or flat downsampled seed? Store exact RGB bytes base64 for 100% deterministic TS test!
            import base64

            fixtures.append(
                {
                    "id": name,
                    "width": VISION_IMG_SIZE,
                    "height": VISION_IMG_SIZE,
                    "rgb_u8_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
                    "embedding_f32": [round(float(x), 6) for x in e_f32.tolist()],
                    "embedding_quant": [round(float(x), 6) for x in e_q.tolist()],
                    "quant_cos": round(cos, 6),
                }
            )
    mean_cos = float(np.mean(cos_list))
    print(f"CambiumVision int4_g32 quantization parity: mean cosine = {mean_cos:.6f}")

    # Pack weights
    sd = model.state_dict()
    packer = VisionBinaryPacker()

    # Patch embedding: [192, 3, 16, 16] -> [192, 768] (C, Py, Px order matches Conv2d!)
    patch_w = sd["vit.embeddings.patch_embeddings.projection.weight"].numpy().reshape(192, 768)
    packer.add_i4_g32("emb.patch.w", patch_w)
    packer.add_f32("emb.patch.b", sd["vit.embeddings.patch_embeddings.projection.bias"].numpy())
    packer.add_f32("emb.cls", sd["vit.embeddings.cls_token"].numpy().reshape(192))
    packer.add_f32("emb.pos", sd["vit.embeddings.position_embeddings"].numpy().reshape(VISION_SEQ_LEN, 192))

    num_layers = int(model.vit.config.num_hidden_layers)
    for i in range(num_layers):
        p = f"vit.layers.{i}"
        packer.add_f32(f"l{i}.ln1.w", sd[f"{p}.layernorm_before.weight"].numpy())
        packer.add_f32(f"l{i}.ln1.b", sd[f"{p}.layernorm_before.bias"].numpy())
        for short, full in (
            ("q", f"{p}.attention.q_proj"),
            ("k", f"{p}.attention.k_proj"),
            ("v", f"{p}.attention.v_proj"),
            ("o", f"{p}.attention.o_proj"),
            ("ff1", f"{p}.mlp.fc1"),
            ("ff2", f"{p}.mlp.fc2"),
        ):
            packer.add_i4_g32(f"l{i}.{short}.w", sd[f"{full}.weight"].numpy())
            packer.add_f32(f"l{i}.{short}.b", sd[f"{full}.bias"].numpy())
        packer.add_f32(f"l{i}.ln2.w", sd[f"{p}.layernorm_after.weight"].numpy())
        packer.add_f32(f"l{i}.ln2.b", sd[f"{p}.layernorm_after.bias"].numpy())

    packer.add_f32("ln_final.w", sd["vit.layernorm.weight"].numpy())
    packer.add_f32("ln_final.b", sd["vit.layernorm.bias"].numpy())

    # Bridge head (f16 or i8_row 2D weights + f32 biases/LN)
    if bridge_quant == "i8_row":
        packer.add_i8_row("bridge.fc1.w", sd["bridge_fc1.weight"].numpy())
    else:
        packer.add_f16("bridge.fc1.w", sd["bridge_fc1.weight"].numpy())
    packer.add_f32("bridge.fc1.b", sd["bridge_fc1.bias"].numpy())
    packer.add_f32("bridge.ln1.w", sd["bridge_norm1.weight"].numpy())
    packer.add_f32("bridge.ln1.b", sd["bridge_norm1.bias"].numpy())
    if bridge_quant == "i8_row":
        packer.add_i8_row("bridge.fc2.w", sd["bridge_fc2.weight"].numpy())
    else:
        packer.add_f16("bridge.fc2.w", sd["bridge_fc2.weight"].numpy())
    packer.add_f32("bridge.fc2.b", sd["bridge_fc2.bias"].numpy())

    bin_name = "cambium_vision_int4.bin"
    n_bytes, content_hash = packer.write(
        out_dir / bin_name,
        out_dir / "cambium_vision_manifest.json",
        meta={
            "model": DEIT_TINY_ID,
            "binFile": bin_name,
            "quant": "i4_g32",
            "bridgeQuant": bridge_quant,
            "groupSize": 32,
            "imgSize": VISION_IMG_SIZE,
            "patchSize": VISION_PATCH_SIZE,
            "seqLen": VISION_SEQ_LEN,
            "hiddenSize": int(model.vit.config.hidden_size),
            "numHeads": int(model.vit.config.num_attention_heads),
            "intermediateSize": int(model.vit.config.intermediate_size),
            "numLayers": num_layers,
            "layerNormEps": float(model.vit.config.layer_norm_eps),
            "embDim": 384,
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "quantCosineParity": round(mean_cos, 6),
            "valMetrics": ckpt.get("metrics", {}),
        },
    )
    (out_dir / "vision_parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Exported {bin_name}: {n_bytes / (1024 * 1024):.2f} MiB (hash={content_hash}) + {len(fixtures)} parity fixtures")
    return {"bytes": n_bytes, "contentHash": content_hash, "quantCosineParity": mean_cos}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CambiumVision int4_g32 + f16/i8_row WebGPU pack.")
    parser.add_argument("--ckpt", type=Path, default=CKPT_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--bridge-quant", choices=("f16_w", "i8_row"), default="f16_w")
    args = parser.parse_args()
    export_vision(args.ckpt, args.out_dir, bridge_quant=args.bridge_quant)


if __name__ == "__main__":
    main()
