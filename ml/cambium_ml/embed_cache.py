from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pool_and_normalize(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts
    return F.normalize(pooled, p=2, dim=-1)


@torch.no_grad()
def encode_prompts(
    prompts: list[str],
    model_name: str = DEFAULT_ENCODER,
    batch_size: int = 256,
    max_length: int = 64,
    device: str | None = None,
) -> np.ndarray:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True, use_kernels=False).to(dev)
    model.eval()

    all_embs: list[np.ndarray] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(dev)
        out = model(**enc)
        emb = mean_pool_and_normalize(out.last_hidden_state, enc["attention_mask"])
        all_embs.append(emb.cpu().numpy().astype(np.float32))

    return np.concatenate(all_embs, axis=0)


def collect_unique_prompts(data_dir: Path) -> list[str]:
    seen: dict[str, int] = {}
    for split_name in ("train.jsonl", "val.jsonl"):
        p = data_dir / split_name
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                prompt = json.loads(line)["prompt"]
                if prompt not in seen:
                    seen[prompt] = len(seen)

    probes_path = data_dir / "eval_probes.json"
    if probes_path.exists():
        probes = json.loads(probes_path.read_text(encoding="utf-8"))
        for item in probes.get("unseen_absolute", []):
            seen.setdefault(item["prompt"], len(seen))
        for p_text in probes.get("multimodal_probes", []):
            seen.setdefault(p_text, len(seen))
        for item in probes.get("nudge_probes", []):
            seen.setdefault(item["prompt"], len(seen))

    return list(seen.keys())


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute MiniLM embeddings for Cambium dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--model", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    prompts = collect_unique_prompts(args.data_dir)
    print(f"Encoding {len(prompts)} unique prompts with {args.model} on {'cuda' if torch.cuda.is_available() else 'cpu'}...")
    embeddings = encode_prompts(prompts, model_name=args.model, batch_size=args.batch_size)

    out_path = args.data_dir / "embeddings_minilm.npz"
    np.savez_compressed(
        out_path,
        prompts=np.array(prompts, dtype=object),
        embeddings=embeddings.astype(np.float16),
    )
    print(f"Saved {embeddings.shape} embeddings (fp16) to {out_path}")


if __name__ == "__main__":
    main()
