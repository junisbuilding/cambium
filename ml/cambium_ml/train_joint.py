from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .embed_cache import DEFAULT_ENCODER, mean_pool_and_normalize
from .flow_model import CambiumFlowModel
from .train import compute_loss, load_embedding_map


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper over a frozen nn.Linear that merges cleanly back to standard nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling
        return out + delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
        )
        w = self.base.weight.detach().float() + (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scaling
        merged.weight.copy_(w)
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias.detach().float())
        return merged


def inject_lora_top_layers(
    bert: nn.Module,
    start_layer: int = 3,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> list[nn.Parameter]:
    """Freeze all base params and inject LoRA into all 6 Linear projections of top MiniLM layers."""
    for p in bert.parameters():
        p.requires_grad = False

    lora_params: list[nn.Parameter] = []
    layers = bert.encoder.layer
    for idx in range(start_layer, len(layers)):
        layer = layers[idx]
        targets = [
            (layer.attention.self, "query"),
            (layer.attention.self, "key"),
            (layer.attention.self, "value"),
            (layer.attention.output, "dense"),
            (layer.intermediate, "dense"),
            (layer.output, "dense"),
        ]
        for parent, attr in targets:
            orig = getattr(parent, attr)
            wrapped = LoRALinear(orig, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, attr, wrapped)
            lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def merge_lora_back(bert: nn.Module, start_layer: int = 3) -> nn.Module:
    """Replace every LoRALinear with a merged standard nn.Linear for standard HF save & WebGPU export."""
    merged = copy.deepcopy(bert).cpu()
    layers = merged.encoder.layer
    for idx in range(start_layer, len(layers)):
        layer = layers[idx]
        targets = [
            (layer.attention.self, "query"),
            (layer.attention.self, "key"),
            (layer.attention.self, "value"),
            (layer.attention.output, "dense"),
            (layer.intermediate, "dense"),
            (layer.output, "dense"),
        ]
        for parent, attr in targets:
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merged_linear())
    return merged


def encode_top_layers_fast(
    bert: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    start_layer: int = 3,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Forward MiniLM in bf16 (bottom layers are frozen so only top-layer LoRAs receive weight grads)."""
    _ = start_layer
    enabled = use_bf16 and input_ids.device.type == "cuda"
    with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=enabled):
        out = bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
    return mean_pool_and_normalize(hidden.float(), attention_mask)


class TokenizedCambiumDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: AutoTokenizer,
        prompt_to_ref_emb: dict[str, np.ndarray],
        max_length: int = 40,
    ) -> None:
        prompts: list[str] = []
        z_currs: list[list[float]] = []
        z_targets: list[list[float]] = []
        masks: list[list[int]] = []

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                prompts.append(r["prompt"])
                z_currs.append(r["z_curr"])
                z_targets.append(r["z_target"])
                masks.append(r["touched_mask"])

        unique_prompts = list(dict.fromkeys(prompts))
        p2idx = {p: i for i, p in enumerate(unique_prompts)}
        enc = tokenizer(
            unique_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.unique_input_ids = enc["input_ids"]
        self.unique_attn_mask = enc["attention_mask"]
        self.unique_ref_emb = torch.from_numpy(
            np.stack([prompt_to_ref_emb[p] for p in unique_prompts]).astype(np.float32)
        )
        self.prompt_idx = torch.tensor([p2idx[p] for p in prompts], dtype=torch.long)
        self.z_curr = torch.tensor(z_currs, dtype=torch.float32)
        self.z_target = torch.tensor(z_targets, dtype=torch.float32)
        self.mask = torch.tensor(masks, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.prompt_idx)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pi = int(self.prompt_idx[idx])
        return (
            self.unique_input_ids[pi],
            self.unique_attn_mask[pi],
            self.unique_ref_emb[pi],
            self.z_curr[idx],
            self.z_target[idx],
            self.mask[idx],
        )


@torch.no_grad()
def evaluate_joint_val(
    bert: nn.Module,
    flow: CambiumFlowModel,
    val_ds: TokenizedCambiumDataset,
    device: torch.device,
    start_layer: int,
    guidance_scale: float = 1.6,
) -> dict[str, float]:
    bert.eval()
    flow.eval()
    n = len(val_ds)
    bsz = 256
    rng_gen = torch.Generator(device=device).manual_seed(1234)

    target_abs_errs: list[float] = []
    preserve_abs_errs: list[float] = []
    abs_prompt_errs: list[float] = []
    cos_anchors: list[float] = []
    gate_acc_sum = 0.0
    gate_total = 0

    for start in range(0, n, bsz):
        end = min(n, start + bsz)
        p_idx = val_ds.prompt_idx[start:end]
        ids = val_ds.unique_input_ids[p_idx].to(device)
        amask = val_ds.unique_attn_mask[p_idx].to(device)
        ref_emb = val_ds.unique_ref_emb[p_idx].to(device)
        z_curr = val_ds.z_curr[start:end].to(device)
        z_target = val_ds.z_target[start:end].to(device)
        mask = val_ds.mask[start:end].to(device)

        emb = encode_top_layers_fast(bert, ids, amask, start_layer=start_layer)
        cos_anchors.append(float((emb * ref_emb).sum(dim=-1).mean().item()))

        noise = torch.randn(z_target.shape, generator=rng_gen, device=device) * 0.55
        z_pred, gate = flow.sample(emb, z_curr, noise=noise, steps=12, guidance_scale=guidance_scale)

        gate_pred_bin = (gate >= 0.5).float()
        gate_acc_sum += float((gate_pred_bin == mask).float().sum().item())
        gate_total += mask.numel()

        err = (z_pred - z_target).abs()
        is_abs = mask.mean(dim=-1) > 0.99
        if is_abs.any():
            abs_prompt_errs.append(float(err[is_abs].mean().item()))
        is_nudge = ~is_abs
        if is_nudge.any():
            nm = mask[is_nudge]
            ne = err[is_nudge]
            touched_sum = nm.sum().clamp(min=1.0)
            untouched_sum = (1.0 - nm).sum().clamp(min=1.0)
            target_abs_errs.append(float((ne * nm).sum().item() / touched_sum.item()))
            preserve_abs_errs.append(float((ne * (1.0 - nm)).sum().item() / untouched_sum.item()))

    return {
        "val_gate_acc": round(gate_acc_sum / max(1, gate_total), 4),
        "val_abs_mae": round(float(np.mean(abs_prompt_errs)) if abs_prompt_errs else 0.0, 4),
        "val_nudge_target_mae": round(float(np.mean(target_abs_errs)) if target_abs_errs else 0.0, 4),
        "val_nudge_preserve_mae": round(float(np.mean(preserve_abs_errs)) if preserve_abs_errs else 0.0, 5),
        "val_ref_cosine": round(float(np.mean(cos_anchors)) if cos_anchors else 1.0, 4),
    }


def main() -> None:
    ml_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Joint Cosine-Anchored MiniLM LoRA + CFG CambiumFlowModel training.")
    parser.add_argument("--data-dir", type=Path, default=ml_dir / "data")
    parser.add_argument("--init-flow", type=Path, default=ml_dir / "checkpoints" / "cambium_flow.pt")
    parser.add_argument("--out-dir", type=Path, default=ml_dir / "checkpoints")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--start-layer", type=int, default=3)
    parser.add_argument("--lr-lora", type=float, default=2.0e-4)
    parser.add_argument("--lr-flow", type=float, default=3.0e-4)
    parser.add_argument("--anchor-weight", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Joint LoRA + CFG training on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_ENCODER, local_files_only=True)
    bert = AutoModel.from_pretrained(DEFAULT_ENCODER, local_files_only=True, use_kernels=False)
    lora_params = inject_lora_top_layers(bert, start_layer=args.start_layer, r=args.lora_r, alpha=args.lora_alpha)
    bert = bert.to(device)
    print(f"Injected LoRA (r={args.lora_r}, layers {args.start_layer}..5): {sum(p.numel() for p in lora_params):,} trainable encoder params")

    ckpt = torch.load(args.init_flow, map_location=device, weights_only=True)
    flow = CambiumFlowModel(**ckpt["config"]).to(device)
    flow.load_state_dict(ckpt["state_dict"])
    ema_flow = copy.deepcopy(flow).to(device)

    prompt_to_ref = load_embedding_map(args.data_dir / "embeddings_minilm.npz")
    train_ds = TokenizedCambiumDataset(args.data_dir / "train.jsonl", tokenizer, prompt_to_ref)
    val_ds = TokenizedCambiumDataset(args.data_dir / "val.jsonl", tokenizer, prompt_to_ref)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-4},
            {"params": flow.parameters(), "lr": args.lr_flow, "weight_decay": 1e-4},
        ]
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    best_score = float("inf")
    best_bert_state: dict[str, torch.Tensor] | None = None
    best_flow_path = args.out_dir / "cambium_flow_joint.pt"
    best_metrics: dict[str, Any] = {}

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        bert.train()
        flow.train()
        f_sum = g_sum = a_sum = 0.0
        steps = 0
        for ids, amask, ref_emb, z_curr, z_target, mask in train_loader:
            ids = ids.to(device)
            amask = amask.to(device)
            ref_emb = ref_emb.to(device)
            z_curr = z_curr.to(device)
            z_target = z_target.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            emb = encode_top_layers_fast(bert, ids, amask, start_layer=args.start_layer)
            core_loss, f_val, g_val = compute_loss(flow, emb, z_curr, z_target, mask, cfg_drop_prob=0.14)
            anchor_loss = (1.0 - (emb * ref_emb).sum(dim=-1)).mean()
            loss = core_loss + args.anchor_weight * anchor_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + list(flow.parameters()), 1.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_flow.parameters(), flow.parameters()):
                    p_ema.mul_(0.992).add_(p, alpha=0.008)

            f_sum += f_val
            g_sum += g_val
            a_sum += float(anchor_loss.item())
            steps += 1

        metrics = evaluate_joint_val(bert, ema_flow, val_ds, device, start_layer=args.start_layer, guidance_scale=1.6)
        score = metrics["val_abs_mae"] + metrics["val_nudge_target_mae"] + 2.0 * metrics["val_nudge_preserve_mae"]
        marker = ""
        if score < best_score:
            best_score = score
            best_metrics = metrics
            best_bert_state = {k: v.detach().cpu().clone() for k, v in bert.state_dict().items()}
            torch.save(
                {
                    "state_dict": ema_flow.state_dict(),
                    "config": ckpt["config"],
                    "metrics": metrics,
                    "epoch": epoch,
                },
                best_flow_path,
            )
            marker = " *best*"

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.time() - t0:.0f}s) | "
            f"flow={f_sum/steps:.4f} gate={g_sum/steps:.4f} anch={a_sum/steps:.4f} | "
            f"gate_acc={metrics['val_gate_acc']:.4f} abs_mae={metrics['val_abs_mae']:.4f} "
            f"nudge_mae={metrics['val_nudge_target_mae']:.4f} pres={metrics['val_nudge_preserve_mae']:.5f} "
            f"ref_cos={metrics['val_ref_cosine']:.4f}{marker}"
        )

    assert best_bert_state is not None
    bert.load_state_dict(best_bert_state)
    merged_bert = merge_lora_back(bert, start_layer=args.start_layer)
    tuned_dir = args.out_dir / "minilm_tuned"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    merged_bert.save_pretrained(tuned_dir)
    tokenizer.save_pretrained(tuned_dir)
    print(f"\nSaved merged fine-tuned MiniLM to {tuned_dir} and flow head to {best_flow_path} in {time.time() - t0:.1f}s")
    print(f"Best val metrics: {json.dumps(best_metrics)}")


if __name__ == "__main__":
    main()
