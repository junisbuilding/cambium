from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export_webgpu import BinaryPacker
from .flow_model import CambiumFlowModel


class AttentionResidualReadout(nn.Module):
    """
    Lightweight residual attention-pooling readout (~286K params, 0.279 MiB in int8)
    that sits on top of frozen contextual MiniLM layer-6 token states:

        emb = L2Normalize(mean_pool(x) + out(LayerNorm(GELU(hidden(AttnPool(LayerNorm(x)))))))

    Zero-initialized output projection preserves standard prompt semantics while exposing
    contextual negation and clause-order cues that plain Abelian mean-pooling discards.
    """

    def __init__(
        self,
        hidden_size: int = 384,
        num_queries: int = 4,
        value_dim: int = 148,
        mlp_dim: int = 232,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_queries = num_queries
        self.value_dim = value_dim
        self.mlp_dim = mlp_dim
        self.layer_norm_eps = layer_norm_eps

        self.norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.query = nn.Linear(hidden_size, num_queries, bias=False)
        self.value = nn.Linear(hidden_size, value_dim, bias=False)
        self.hidden = nn.Linear(num_queries * value_dim, mlp_dim, bias=False)
        self.final = nn.LayerNorm(mlp_dim, eps=layer_norm_eps)
        self.out = nn.Linear(mlp_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x_f = x.float()
        if mask is None:
            mean = x_f.mean(dim=1)
        else:
            m = mask.to(dtype=torch.bool)
            lengths = m.sum(dim=1, keepdim=True).clamp_min(1)
            mean = (x_f * m.unsqueeze(-1)).sum(dim=1) / lengths

        z = self.norm(x_f)
        logits = self.query(z).float()
        if mask is not None:
            logits = logits.masked_fill(~mask.to(dtype=torch.bool).unsqueeze(-1), -torch.inf)
        weights = logits.softmax(dim=1)
        pooled = torch.matmul(weights.transpose(1, 2), self.value(z))  # [B, Q, V]
        state = F.gelu(self.hidden(pooled.flatten(1)))
        delta = self.out(self.final(state.float())).float()
        return F.normalize(mean + delta, p=2, dim=-1)


def _dequantize_minilm_from_pack(
    models_dir: Path,
) -> tuple[list[str], dict[str, Any], dict[str, torch.Tensor]]:
    """Decode the shipped quantized MiniLM pack into FP32 PyTorch tensors for exact parity."""
    vocab = json.loads((models_dir / "vocab.json").read_text(encoding="utf-8"))
    manifest = json.loads((models_dir / "minilm_manifest.json").read_text(encoding="utf-8"))
    raw = (models_dir / manifest["meta"]["binFile"]).read_bytes()
    meta = manifest["meta"]
    quant = meta.get("quant", "i8_row")
    group_size = int(meta.get("groupSize", 32))

    def read_f32(name: str) -> torch.Tensor:
        spec = manifest["tensors"][name]
        arr = np.frombuffer(raw, dtype="<f4", offset=spec["byteOffset"], count=int(np.prod(spec["shape"]))).copy()
        return torch.from_numpy(arr.reshape(spec["shape"]))

    def read_quant(prefix: str) -> torch.Tensor:
        q_spec = manifest["tensors"][f"{prefix}.q"]
        s_spec = manifest["tensors"][f"{prefix}.scale"]
        rows, cols = q_spec["shape"][0], int(meta["hiddenSize"]) if prefix == "emb.word" else q_spec["shape"][1]
        if quant == "i4_g32":
            packed = np.frombuffer(raw, dtype=np.uint8, offset=q_spec["byteOffset"], count=q_spec["byteLength"])
            rows, cols = q_spec["shape"]
            half_cols = cols // 2
            packed = packed.reshape(rows, half_cols)
            lo = (packed & 0x0F).astype(np.int8) - 8
            hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
            q = np.empty((rows, cols), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
            scales = np.frombuffer(raw, dtype="<f2", offset=s_spec["byteOffset"], count=int(np.prod(s_spec["shape"]))).astype(np.float32)
            scales = scales.reshape(rows, cols // group_size)
            w = (q.reshape(rows, cols // group_size, group_size) * scales[:, :, None]).reshape(rows, cols)
            return torch.from_numpy(w)
        q = np.frombuffer(raw, dtype=np.int8, offset=q_spec["byteOffset"], count=q_spec["byteLength"]).astype(np.float32).reshape(q_spec["shape"])
        s = np.frombuffer(raw, dtype="<f4", offset=s_spec["byteOffset"], count=int(np.prod(s_spec["shape"]))).reshape(-1, 1)
        return torch.from_numpy(q * s)

    tensors: dict[str, torch.Tensor] = {
        "emb.word": read_quant("emb.word"),
        "emb.pos": read_f32("emb.pos"),
        "emb.type0": read_f32("emb.type0"),
        "emb.ln.w": read_f32("emb.ln.w"),
        "emb.ln.b": read_f32("emb.ln.b"),
    }
    for layer in range(int(meta["numLayers"])):
        p = f"l{layer}"
        for sub in ("q", "k", "v", "o", "ff1", "ff2"):
            tensors[f"{p}.{sub}.w"] = read_quant(f"{p}.{sub}.w")
            tensors[f"{p}.{sub}.b"] = read_f32(f"{p}.{sub}.b")
        for ln in ("ln1", "ln2"):
            tensors[f"{p}.{ln}.w"] = read_f32(f"{p}.{ln}.w")
            tensors[f"{p}.{ln}.b"] = read_f32(f"{p}.{ln}.b")
    return vocab, meta, tensors


@torch.no_grad()
def encode_minilm_pack_tokens(
    token_ids: list[int],
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Run exact quantized MiniLM pack up through layer-6 token states [1, T, H]."""
    h_dim = int(meta["hiddenSize"])
    n_heads = int(meta["numHeads"])
    head_dim = h_dim // n_heads
    eps = float(meta["layerNormEps"])
    ids = torch.tensor(token_ids[: int(meta["maxSeqLen"])], dtype=torch.long)
    t_len = int(ids.shape[0])

    x = tensors["emb.word"][ids] + tensors["emb.pos"][:t_len] + tensors["emb.type0"]
    x = F.layer_norm(x, (h_dim,), tensors["emb.ln.w"], tensors["emb.ln.b"], eps)

    scale = head_dim ** -0.5
    for layer in range(int(meta["numLayers"])):
        p = f"l{layer}"
        q = F.linear(x, tensors[f"{p}.q.w"], tensors[f"{p}.q.b"]).view(t_len, n_heads, head_dim).transpose(0, 1)
        k = F.linear(x, tensors[f"{p}.k.w"], tensors[f"{p}.k.b"]).view(t_len, n_heads, head_dim).transpose(0, 1)
        v = F.linear(x, tensors[f"{p}.v.w"], tensors[f"{p}.v.b"]).view(t_len, n_heads, head_dim).transpose(0, 1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(t_len, h_dim)
        x = x + F.linear(ctx, tensors[f"{p}.o.w"], tensors[f"{p}.o.b"])
        x = F.layer_norm(x, (h_dim,), tensors[f"{p}.ln1.w"], tensors[f"{p}.ln1.b"], eps)
        mid = F.gelu(F.linear(x, tensors[f"{p}.ff1.w"], tensors[f"{p}.ff1.b"]))
        x = x + F.linear(mid, tensors[f"{p}.ff2.w"], tensors[f"{p}.ff2.b"])
        x = F.layer_norm(x, (h_dim,), tensors[f"{p}.ln2.w"], tensors[f"{p}.ln2.b"], eps)

    return x.unsqueeze(0)


def _load_flow_from_pack(models_dir: Path) -> tuple[CambiumFlowModel, dict[str, Any]]:
    manifest = json.loads((models_dir / "cambium_flow_manifest.json").read_text(encoding="utf-8"))
    meta = manifest["meta"]
    raw = (models_dir / meta["binFile"]).read_bytes()
    model = CambiumFlowModel(
        emb_dim=int(meta["emb_dim"]),
        genome_dim=int(meta["genome_dim"]),
        cond_dim=int(meta["cond_dim"]),
        flow_dim=int(meta["flow_dim"]),
        time_dim=int(meta["time_dim"]),
        num_blocks=int(meta["num_blocks"]),
        num_passes=meta.get("num_passes"),
        time_film=bool(meta.get("time_film", False)),
    )
    sd: dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        if name in manifest["tensors"]:
            spec = manifest["tensors"][name]
            if spec["dtype"] == "f16":
                arr = np.frombuffer(raw, dtype="<f2", offset=spec["byteOffset"], count=int(np.prod(spec["shape"]))).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype="<f4", offset=spec["byteOffset"], count=int(np.prod(spec["shape"]))).copy()
            sd[name] = torch.from_numpy(arr.reshape(spec["shape"]))
        else:
            q_spec = manifest["tensors"][f"{name}.q"]
            s_spec = manifest["tensors"][f"{name}.scale"]
            q = np.frombuffer(raw, dtype=np.int8, offset=q_spec["byteOffset"], count=q_spec["byteLength"]).astype(np.float32).reshape(q_spec["shape"])
            s = np.frombuffer(raw, dtype="<f4", offset=s_spec["byteOffset"], count=int(np.prod(s_spec["shape"]))).reshape(-1, 1)
            sd[name] = torch.from_numpy(q * s)
    model.load_state_dict(sd)
    model.eval()
    return model, meta


def _wordpiece_encode(text: str, vocab: list[str], max_len: int = 64) -> list[int]:
    """Minimal BERT BasicTokenizer + WordPiece matching web/src/ml/wordpiece.ts."""
    import unicodedata

    vocab_map = {tok: i for i, tok in enumerate(vocab)}
    cls_id = vocab_map["[CLS]"]
    sep_id = vocab_map["[SEP]"]
    unk_id = vocab_map["[UNK]"]

    cleaned = []
    for ch in text.lower():
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or unicodedata.category(ch).startswith("C"):
            continue
        if ch.isspace():
            cleaned.append(" ")
        else:
            # strip accents
            decomposed = unicodedata.normalize("NFD", ch)
            for d in decomposed:
                if unicodedata.category(d) != "Mn":
                    cleaned.append(d)
    norm = "".join(cleaned)

    basic: list[str] = []
    buf: list[str] = []
    for ch in norm:
        cat = unicodedata.category(ch)
        is_punct = (33 <= ord(ch) <= 47) or (58 <= ord(ch) <= 64) or (91 <= ord(ch) <= 96) or (123 <= ord(ch) <= 126) or cat.startswith("P")
        if ch == " ":
            if buf:
                basic.append("".join(buf))
                buf = []
        elif is_punct:
            if buf:
                basic.append("".join(buf))
                buf = []
            basic.append(ch)
        else:
            buf.append(ch)
    if buf:
        basic.append("".join(buf))

    ids = [cls_id]
    for tok in basic:
        if len(tok) > 100:
            ids.append(unk_id)
            continue
        start = 0
        sub: list[int] = []
        bad = False
        while start < len(tok):
            end = len(tok)
            found = None
            while start < end:
                piece = tok[start:end] if start == 0 else "##" + tok[start:end]
                if piece in vocab_map:
                    found = vocab_map[piece]
                    break
                end -= 1
            if found is None:
                bad = True
                break
            sub.append(found)
            start = end
        ids.extend([unk_id] if bad else sub)
    ids = ids[: max_len - 1] + [sep_id]
    return ids


@torch.no_grad()
def export_readout(
    ckpt_path: Path,
    out_dir: Path,
    *,
    models_dir: Path | None = None,
    write_fixtures: bool = True,
) -> dict[str, Any]:
    """Export AttentionResidualReadout to per-row symmetric int8 pack + manifest + parity fixtures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt

    hidden_size = int(state_dict["norm.weight"].shape[0])
    num_queries = int(state_dict["query.weight"].shape[0])
    value_dim = int(state_dict["value.weight"].shape[0])
    mlp_dim = int(state_dict["hidden.weight"].shape[0])

    model = AttentionResidualReadout(
        hidden_size=hidden_size,
        num_queries=num_queries,
        value_dim=value_dim,
        mlp_dim=mlp_dim,
    )
    model.load_state_dict(state_dict)
    model.eval()

    packer = BinaryPacker()
    for name, tensor in model.state_dict().items():
        arr = tensor.numpy()
        if arr.ndim == 2:
            q, scale = packer.add_i8_symmetric_rows(name, arr)
            np.multiply(q, scale, out=arr)
        else:
            packer.add_f32(name, arr)

    bin_name = "cambium_readout_int8.bin"
    bin_path = out_dir / bin_name
    manifest_path = out_dir / "cambium_readout_manifest.json"
    n_bytes = packer.write(
        bin_path,
        manifest_path,
        meta={
            "kind": "readout_attn_pool",
            "binFile": bin_name,
            "quant": "i8_row",
            "hiddenSize": hidden_size,
            "numQueries": num_queries,
            "valueDim": value_dim,
            "mlpDim": mlp_dim,
            "layerNormEps": model.layer_norm_eps,
        },
    )
    sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()[:12]
    print(f"Exported AttentionResidualReadout ({bin_name}): {n_bytes:,} bytes ({n_bytes / (1024 * 1024):.3f} MiB, hash={sha})")

    if write_fixtures:
        m_dir = models_dir or out_dir
        vocab, mini_meta, mini_tensors = _dequantize_minilm_from_pack(m_dir)
        flow_model, flow_meta = _load_flow_from_pack(m_dir)
        guidance_scale = float(flow_meta.get("defaultGuidanceScale", 1.6))
        steps = int(flow_meta.get("defaultSteps", 12))
        g_dim = int(flow_meta["genome_dim"])

        test_prompts = [
            "midnight Tokyo jazz bar",
            "warm editorial paper",
            "warmer",
            "drop the dark screen, give me bright",
            "drop the bright screen, give me dark",
            "Who signed off on dark? We agreed on bright in the meeting.",
            "Who signed off on bright? We agreed on dark in the meeting.",
        ]

        rng = np.random.default_rng(20261227)
        fixtures = []
        for prompt in test_prompts:
            ids = _wordpiece_encode(prompt, vocab, max_len=int(mini_meta["maxSeqLen"]))
            tok_states = encode_minilm_pack_tokens(ids, mini_meta, mini_tensors)
            emb = model(tok_states)

            z_curr = rng.uniform(0.15, 0.85, size=(1, g_dim)).astype(np.float32)
            for c_idx, s_idx in ((2, 3), (5, 6)):
                ang = rng.uniform(0, 2 * np.pi)
                z_curr[0, c_idx] = np.cos(ang)
                z_curr[0, s_idx] = np.sin(ang)
            z_curr[0, 9] = rng.uniform(-0.8, 0.8)
            z_curr[0, 29] = rng.uniform(-0.8, 0.8)
            z_curr[0, 30] = rng.uniform(-0.8, 0.8)
            noise = rng.standard_normal(size=(1, g_dim)).astype(np.float32)

            z_out, gate = flow_model.sample(
                emb,
                torch.from_numpy(z_curr),
                noise=torch.from_numpy(noise),
                steps=steps,
                guidance_scale=guidance_scale,
            )
            fixtures.append(
                {
                    "prompt": prompt,
                    "input_ids": ids,
                    "embedding_quant": [round(float(v), 6) for v in emb[0].tolist()],
                    "z_curr": [round(float(v), 6) for v in z_curr[0].tolist()],
                    "noise": [round(float(v), 6) for v in noise[0].tolist()],
                    "guidance_scale": guidance_scale,
                    "expected_gate_e2e": [round(float(v), 6) for v in gate[0].tolist()],
                    "expected_z_out_e2e": [round(float(v), 6) for v in z_out[0].tolist()],
                }
            )
        (out_dir / "readout_parity_fixtures.json").write_text(
            json.dumps(fixtures, indent=2), encoding="utf-8"
        )
        print(f"Exported {len(fixtures)} golden readout parity fixtures -> {out_dir / 'readout_parity_fixtures.json'}")

    return {"bytes": n_bytes, "contentHash": sha}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Cambium AttentionResidualReadout to int8 WebGPU pack.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "web" / "public" / "models",
    )
    parser.add_argument("--no-fixtures", action="store_true")
    args = parser.parse_args()
    export_readout(args.ckpt, args.out_dir, write_fixtures=not args.no_fixtures)


if __name__ == "__main__":
    main()
