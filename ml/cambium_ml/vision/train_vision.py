from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import (
    DEIT_TINY_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VISION_IMG_SIZE,
    CambiumVisionModel,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "ml" / "data" / "vision"
CKPT_PATH = ROOT_DIR / "ml" / "checkpoints" / "cambium_vision.pt"


class VisionDistillDataset(Dataset):
    def __init__(self, images_npy: Path, targets_npy: Path, augment: bool = False) -> None:
        self.images = np.load(images_npy)  # [N, H, W, 3] uint8
        self.targets = np.load(targets_npy)  # [N, 384] float32
        self.augment = augment
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float().div_(255.0)  # [3, H, W]
        _, h, w = img.shape

        if self.augment:
            # Mild scale crop (preserves color mood while regularizing geometry & framing)
            scale = float(torch.empty(1).uniform_(0.72, 1.0).item())
            ch = max(32, int(round(h * scale)))
            cw = max(32, int(round(w * scale)))
            top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
            left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
            img = img[:, top : top + ch, left : left + cw]
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            # Gentle brightness/contrast jitter (avoid hue shifts so color stays faithful)
            if torch.rand(1).item() < 0.4:
                gain = float(torch.empty(1).uniform_(0.93, 1.07).item())
                img = (img * gain).clamp_(0.0, 1.0)

        img = F.interpolate(
            img.unsqueeze(0),
            size=(VISION_IMG_SIZE, VISION_IMG_SIZE),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).clamp_(0.0, 1.0)
        img = (img - self.mean) / self.std
        target = torch.from_numpy(self.targets[idx])
        return img, target


@torch.no_grad()
def evaluate(model: CambiumVisionModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds_all: list[torch.Tensor] = []
    targs_all: list[torch.Tensor] = []
    for imgs, targs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = model(imgs)
        preds_all.append(p.float().cpu())
        targs_all.append(targs.float())

    preds = torch.cat(preds_all, dim=0)
    targs = torch.cat(targs_all, dim=0)
    cos = (preds * targs).sum(dim=-1)
    # Retrieval top-1 / top-5 over validation set
    sim_mat = preds @ targs.T
    ranks = sim_mat.argsort(dim=-1, descending=True)
    gt = torch.arange(preds.shape[0]).unsqueeze(1)
    top1 = (ranks[:, :1] == gt).any(dim=1).float().mean().item()
    top5 = (ranks[:, :5] == gt).any(dim=1).float().mean().item()
    # Pairwise std check to ensure embeddings aren't collapsed
    mean_pairwise_cos = float((preds @ preds.T).fill_diagonal_(0.0).mean().item())
    return {
        "val_cos": round(float(cos.mean().item()), 5),
        "val_cos_p10": round(float(torch.quantile(cos, 0.10).item()), 5),
        "val_top1": round(float(top1), 4),
        "val_top5": round(float(top5), 4),
        "mean_pairwise_cos": round(mean_pairwise_cos, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill DeiT-Tiny into Cambium's 384-dim semantic space.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-backbone", type=float, default=1.2e-4)
    parser.add_argument("--lr-head", type=float, default=8e-4)
    parser.add_argument("--contrastive-weight", type=float, default=0.22)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = VisionDistillDataset(DATA_DIR / "train_images.npy", DATA_DIR / "train_targets.npy", augment=True)
    val_ds = VisionDistillDataset(DATA_DIR / "val_images.npy", DATA_DIR / "val_targets.npy", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CambiumVisionModel(backbone_id=DEIT_TINY_ID, img_size=VISION_IMG_SIZE, pretrained=True).to(device)
    backbone_params = list(model.vit.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("vit.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.02},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ]
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(20, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_cos = -1.0
    best_metrics: dict[str, float] = {}
    t_start = time.time()
    print(f"Training CambiumVisionModel ({len(train_ds)} train / {len(val_ds)} val) on {device}...")

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for imgs, targs in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targs = targs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                preds = model(imgs)
                cos_loss = (1.0 - (preds * targs).sum(dim=-1)).mean()
                # Symmetric in-batch InfoNCE prevents mean-vector collapse
                logits = (preds @ targs.T) / 0.08
                labels = torch.arange(preds.shape[0], device=device)
                nce_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss = cos_loss + args.contrastive_weight * nce_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            step += 1

        metrics = evaluate(model, val_loader, device)
        avg_loss = loss_sum / max(1, len(train_loader))
        elapsed = time.time() - t_start
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_cos={metrics['val_cos']:.4f} (p10={metrics['val_cos_p10']:.4f}) | "
            f"top1={metrics['val_top1']:.3f} top5={metrics['val_top5']:.3f} | "
            f"pair_cos={metrics['mean_pairwise_cos']:.3f} | {elapsed:.1f}s"
        )

        if metrics["val_cos"] > best_cos:
            best_cos = metrics["val_cos"]
            best_metrics = dict(metrics)
            CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": {
                        "backbone_id": DEIT_TINY_ID,
                        "img_size": VISION_IMG_SIZE,
                        "emb_dim": 384,
                    },
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "metrics": best_metrics,
                },
                CKPT_PATH,
            )

    print(f"Best CambiumVision checkpoint saved to {CKPT_PATH}: {best_metrics}")
    (DATA_DIR / "train_metrics.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
