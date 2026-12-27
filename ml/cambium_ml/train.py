from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .flow_model import CambiumFlowModel
from .optim import MP2SOptimizer, wsd_sqrt_lr_scale
from .genome import GENOME_KEYS, KEY_TO_IDX, audit_vector_perceptual, unit_to_deg


class CambiumDataset(Dataset):
    def __init__(self, jsonl_path: Path, prompt_to_emb: dict[str, np.ndarray]) -> None:
        prompts: list[str] = []
        embs: list[np.ndarray] = []
        z_currs: list[list[float]] = []
        z_targets: list[list[float]] = []
        masks: list[list[int]] = []
        kinds: list[str] = []

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                prompts.append(r["prompt"])
                embs.append(prompt_to_emb[r["prompt"]])
                z_currs.append(r["z_curr"])
                z_targets.append(r["z_target"])
                masks.append(r["touched_mask"])
                kinds.append(r["kind"])

        self.prompts = prompts
        self.kinds = kinds
        self.embs = torch.from_numpy(np.stack(embs).astype(np.float32))
        self.z_curr = torch.tensor(z_currs, dtype=torch.float32)
        self.z_target = torch.tensor(z_targets, dtype=torch.float32)
        self.mask = torch.tensor(masks, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.embs[idx], self.z_curr[idx], self.z_target[idx], self.mask[idx]


def load_embedding_map(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    prompts = data["prompts"]
    embeddings = data["embeddings"].astype(np.float32)
    return {str(p): embeddings[i] for i, p in enumerate(prompts)}


def compute_loss(
    model: CambiumFlowModel,
    emb: torch.Tensor,
    z_curr: torch.Tensor,
    z_target: torch.Tensor,
    mask: torch.Tensor,
    cfg_drop_prob: float = 0.14,
) -> tuple[torch.Tensor, float, float]:
    bsz = emb.shape[0]
    # Isotropic unit-sphere embedding jitter improves zero-shot generalization on unseen phrasings
    if model.training:
        emb = F.normalize(emb + 0.045 * torch.randn_like(emb), p=2, dim=-1)
    cond = model.encode_cond(emb, z_curr)

    # 1. Preservation gate loss (BCE on touched_mask — always conditioned on real prompt!)
    gate_logits = model.predict_gate_logits(cond)
    gate_loss = F.binary_cross_entropy_with_logits(gate_logits, mask)
    if model.training:
        # OOD absolute prior: far-from-nudge unit-sphere embeddings default to gate=1
        ood_n = max(8, bsz // 8)
        ood_emb = F.normalize(torch.randn(ood_n, emb.shape[-1], device=emb.device, dtype=emb.dtype), p=2, dim=-1)
        ood_cond = model.encode_cond(ood_emb, z_curr[:ood_n])
        ood_logits = model.predict_gate_logits(ood_cond)
        ood_gate_loss = F.binary_cross_entropy_with_logits(ood_logits, torch.ones_like(ood_logits))
        gate_loss = gate_loss + 0.18 * ood_gate_loss

    # 2. Classifier-Free Guidance (CFG) unconditional conditioning dropout on flow velocity branch
    if model.training and cfg_drop_prob > 0.0:
        drop_mask = (torch.rand(bsz, 1, device=emb.device) < cfg_drop_prob).to(emb.dtype)
        flow_emb = emb * (1.0 - drop_mask)
        flow_cond = model.encode_cond(flow_emb, z_curr)
    else:
        flow_cond = cond

    # 3. Conditional Flow Matching (OT-CFM linear interpolation path x_t = (1 - t) * x_0 + t * z_target)
    x_0 = torch.randn_like(z_target)
    t = torch.rand(bsz, device=emb.device, dtype=emb.dtype)
    t_view = t.unsqueeze(-1)
    x_t = (1.0 - t_view) * x_0 + t_view * z_target
    v_target = z_target - x_0
    v_pred = model.predict_velocity(x_t, t, flow_cond)

    # Extra weight on high-salience perceptual dims (polarity, hues, accent, voice, and 33D structural/typographic dims)
    perceptual_boost = torch.ones_like(z_target)
    perceptual_boost[:, 0] = 1.65  # polarity
    perceptual_boost[:, 4] = 1.30  # bg_chroma
    perceptual_boost[:, 5] = 1.65  # accent_hue_cos
    perceptual_boost[:, 6] = 1.65  # accent_hue_sin
    perceptual_boost[:, 7] = 1.50  # accent_chroma
    perceptual_boost[:, 8] = 1.50  # accent_lightness
    perceptual_boost[:, 10] = 1.20 # surface_grain
    perceptual_boost[:, 11] = 1.40 # voice_serif
    perceptual_boost[:, 12] = 1.40 # type_mono
    perceptual_boost[:, 21] = 1.25 # density
    if z_target.shape[-1] >= 33:
        perceptual_boost[:, 26] = 1.45  # layout_structure
        perceptual_boost[:, 27] = 1.45  # type_width
        perceptual_boost[:, 28] = 1.45  # type_contrast
        perceptual_boost[:, 29] = 1.45  # display_style
        perceptual_boost[:, 30] = 1.45  # surface_pattern
        perceptual_boost[:, 31] = 1.45  # card_material
        perceptual_boost[:, 32] = 1.45  # accent_dominance

    dim_weights = (0.15 + 0.85 * mask) * perceptual_boost
    flow_loss = ((v_pred - v_target) ** 2 * dim_weights).mean()

    total = flow_loss + 0.35 * gate_loss
    return total, float(flow_loss.item()), float(gate_loss.item())


@torch.no_grad()
def evaluate_validation(
    model: CambiumFlowModel,
    val_ds: CambiumDataset,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    bsz = 512
    n = len(val_ds)
    rng_gen = torch.Generator(device=device).manual_seed(1234)

    target_abs_errs: list[float] = []
    preserve_abs_errs: list[float] = []
    abs_prompt_errs: list[float] = []
    gate_acc_sum = 0.0
    gate_total = 0

    for start in range(0, n, bsz):
        end = min(n, start + bsz)
        emb = val_ds.embs[start:end].to(device)
        z_curr = val_ds.z_curr[start:end].to(device)
        z_target = val_ds.z_target[start:end].to(device)
        mask = val_ds.mask[start:end].to(device)

        noise = torch.randn(z_target.shape, generator=rng_gen, device=device, dtype=z_target.dtype)
        z_pred, gate = model.sample(emb, z_curr, noise=noise, steps=12)

        gate_pred_bin = (gate >= 0.5).float()
        gate_acc_sum += float((gate_pred_bin == mask).float().sum().item())
        gate_total += mask.numel()

        err = (z_pred - z_target).abs()
        for i in range(end - start):
            kind = val_ds.kinds[start + i]
            m = mask[i]
            if kind.startswith("nudge_"):
                touched = m > 0.5
                untouched = ~touched
                if touched.any():
                    target_abs_errs.append(float(err[i][touched].mean().item()))
                if untouched.any():
                    preserve_abs_errs.append(float((z_pred[i] - z_curr[i]).abs()[untouched].mean().item()))
            elif kind in ("absolute", "multimodal", "blend") or kind.startswith("compositional"):
                abs_prompt_errs.append(float(err[i].mean().item()))

    return {
        "val_gate_acc": round(gate_acc_sum / max(1, gate_total), 4),
        "val_abs_mae": round(float(np.mean(abs_prompt_errs)) if abs_prompt_errs else 0.0, 4),
        "val_nudge_target_mae": round(float(np.mean(target_abs_errs)) if target_abs_errs else 0.0, 4),
        "val_nudge_preserve_mae": round(float(np.mean(preserve_abs_errs)) if preserve_abs_errs else 0.0, 5),
    }


@torch.no_grad()
def evaluate_probes(
    model: CambiumFlowModel,
    probes_path: Path,
    prompt_to_emb: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    probes = json.loads(probes_path.read_text(encoding="utf-8"))

    # 1. Unseen absolute prompts
    z_neutral = torch.full((1, len(GENOME_KEYS)), 0.5, device=device)
    z_neutral[0, KEY_TO_IDX["bg_hue_cos"]] = 1.0
    z_neutral[0, KEY_TO_IDX["bg_hue_sin"]] = 0.0
    z_neutral[0, KEY_TO_IDX["accent_hue_cos"]] = 1.0
    z_neutral[0, KEY_TO_IDX["accent_hue_sin"]] = 0.0
    z_neutral[0, KEY_TO_IDX["secondary_hue_shift"]] = 0.0
    z_neutral[0, KEY_TO_IDX["display_style"]] = 0.0
    z_neutral[0, KEY_TO_IDX["surface_pattern"]] = 0.0

    unseen_results = []
    polarity_matches = 0
    polarity_checked = 0
    for idx, item in enumerate(probes["unseen_absolute"]):
        emb = torch.from_numpy(prompt_to_emb[item["prompt"]]).unsqueeze(0).to(device)
        gen = torch.Generator(device=device).manual_seed(100 + idx)
        noise = torch.randn((1, len(GENOME_KEYS)), generator=gen, device=device)
        z_out, gate = model.sample(emb, z_neutral, noise=noise, steps=12)
        v = z_out[0].cpu().numpy()
        audit = audit_vector_perceptual(v)
        pred_dark = bool(audit["is_dark"])
        if item["expected_dark"] is not None:
            polarity_checked += 1
            if pred_dark == bool(item["expected_dark"]):
                polarity_matches += 1
        unseen_results.append(
            {
                "prompt": item["prompt"],
                "pred_dark": pred_dark,
                "expected_dark": item["expected_dark"],
                "polarity": round(float(v[KEY_TO_IDX["polarity"]]), 3),
                "serif": round(float(v[KEY_TO_IDX["voice_serif"]]), 3),
                "mono": round(float(v[KEY_TO_IDX["type_mono"]]), 3),
                "bg_hue_deg": round(unit_to_deg(float(v[KEY_TO_IDX["bg_hue_cos"]]), float(v[KEY_TO_IDX["bg_hue_sin"]])), 1),
                "accent_hue_deg": round(unit_to_deg(float(v[KEY_TO_IDX["accent_hue_cos"]]), float(v[KEY_TO_IDX["accent_hue_sin"]])), 1),
                "mean_gate": round(float(gate.mean().item()), 3),
                "mud": bool(audit["in_mid_grey_mud"]),
            }
        )

    # 2. Multi-modal diversity across 8 noise seeds
    mm_results = []
    for idx, concept in enumerate(probes["multimodal_probes"]):
        emb = torch.from_numpy(prompt_to_emb[concept]).unsqueeze(0).repeat(8, 1).to(device)
        zc = z_neutral.repeat(8, 1)
        gen = torch.Generator(device=device).manual_seed(500 + idx)
        noise = torch.randn((8, len(GENOME_KEYS)), generator=gen, device=device)
        z_out, _ = model.sample(emb, zc, noise=noise, steps=12)
        arr = z_out.cpu().numpy()
        # Mean pairwise L2 distance across 8 samples proves real multi-modal spread
        dists = []
        for i in range(8):
            for j in range(i + 1, 8):
                dists.append(float(np.linalg.norm(arr[i] - arr[j])))
        mud_rate = float(np.mean([audit_vector_perceptual(row)["in_mid_grey_mud"] for row in arr]))
        mm_results.append(
            {
                "concept": concept,
                "mean_pairwise_l2": round(float(np.mean(dists)), 3),
                "dark_fraction": round(float(np.mean(arr[:, KEY_TO_IDX["polarity"]] < 0.5)), 2),
                "mud_rate": round(mud_rate, 3),
            }
        )

    # 3. Stateful nudge preservation probes
    nudge_results = []
    nudge_pass_count = 0
    for idx, item in enumerate(probes["nudge_probes"]):
        emb = torch.from_numpy(prompt_to_emb[item["prompt"]]).unsqueeze(0).to(device)
        zc = torch.tensor(item["z_curr"], dtype=torch.float32, device=device).unsqueeze(0)
        gen = torch.Generator(device=device).manual_seed(900 + idx)
        noise = torch.randn((1, len(GENOME_KEYS)), generator=gen, device=device)
        z_out, gate = model.sample(emb, zc, noise=noise, steps=12)
        v_in = zc[0].cpu().numpy()
        v_out = z_out[0].cpu().numpy()

        pres_errs = [abs(float(v_out[KEY_TO_IDX[k]] - v_in[KEY_TO_IDX[k]])) for k in item["expect_preserve"]]
        max_pres_err = max(pres_errs) if pres_errs else 0.0

        dir_ok = True
        for k in item.get("expect_increase", []):
            if v_out[KEY_TO_IDX[k]] <= v_in[KEY_TO_IDX[k]] + 0.08:
                dir_ok = False
        for k in item.get("expect_decrease", []):
            if v_out[KEY_TO_IDX[k]] >= v_in[KEY_TO_IDX[k]] - 0.08:
                dir_ok = False
        for k in item.get("expect_change", []):
            pass
        if "expect_change" in item:
            ch_delta = sum(abs(float(v_out[KEY_TO_IDX[k]] - v_in[KEY_TO_IDX[k]])) for k in item["expect_change"])
            if ch_delta < 0.15:
                dir_ok = False

        passed = dir_ok and (max_pres_err < 0.05)
        if passed:
            nudge_pass_count += 1
        nudge_results.append(
            {
                "name": item["name"],
                "prompt": item["prompt"],
                "passed": passed,
                "direction_ok": dir_ok,
                "max_preserved_drift": round(max_pres_err, 5),
            }
        )

    return {
        "unseen_polarity_accuracy": f"{polarity_matches}/{polarity_checked}",
        "unseen_absolute": unseen_results,
        "multimodal_diversity": mm_results,
        "nudge_pass_rate": f"{nudge_pass_count}/{len(nudge_results)}",
        "nudge_probes": nudge_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cambium Gated State-Conditioned Flow Matching Head.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizer", choices=("mp2s", "adamw"), default="mp2s")
    parser.add_argument("--cond-dim", type=int, default=256)
    parser.add_argument("--flow-dim", type=int, default=384)
    parser.add_argument("--num-blocks", type=int, help="Distinct residual blocks (default 4, or 1 with --tied-blocks)")
    parser.add_argument("--flow-passes", type=int, help="Total block applications, cycling through distinct blocks")
    parser.add_argument("--tied-blocks", action="store_true", help="Reuse blocks (default: one block, three passes)")
    parser.add_argument("--time-film", action="store_true", help="Modulate normalized flow states with time")
    args = parser.parse_args()
    if args.num_blocks is None:
        args.num_blocks = 1 if args.tied_blocks else 4
    if args.tied_blocks and args.flow_passes is None:
        args.flow_passes = 3 * args.num_blocks
    if min(args.cond_dim, args.flow_dim, args.num_blocks) < 1:
        parser.error("Dimensions and block count must be positive")
    if args.flow_passes is not None and args.flow_passes < args.num_blocks + int(args.tied_blocks):
        parser.error("--flow-passes must cover all blocks and reuse at least one with --tied-blocks")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    prompt_to_emb = load_embedding_map(args.data_dir / "embeddings_minilm.npz")
    train_ds = CambiumDataset(args.data_dir / "train.jsonl", prompt_to_emb)
    val_ds = CambiumDataset(args.data_dir / "val.jsonl", prompt_to_emb)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = CambiumFlowModel(
        cond_dim=args.cond_dim, flow_dim=args.flow_dim, num_blocks=args.num_blocks,
        num_passes=args.flow_passes, time_film=args.time_film,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CambiumFlowModel parameters: {n_params:,}")

    total_steps = args.epochs * len(train_loader)
    if args.optimizer == "mp2s":
        optimizer = MP2SOptimizer(
            model, lr_muon=0.004, lr_adam=args.lr, weight_decay=1e-4, precond_interval=40,
        )
        print(optimizer.summary_str())
        scheduler = None
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_score = float("inf")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.out_dir / "cambium_flow.pt"

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        flow_sum = 0.0
        gate_sum = 0.0
        steps = 0
        for emb, z_curr, z_target, mask in train_loader:
            emb = emb.to(device)
            z_curr = z_curr.to(device)
            z_target = z_target.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss, f_val, g_val = compute_loss(model, emb, z_curr, z_target, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if isinstance(optimizer, MP2SOptimizer):
                step = (epoch - 1) * len(train_loader) + steps + 1
                optimizer.set_lr_scale(wsd_sqrt_lr_scale(step, total_steps, warmup=total_steps // 20))
            optimizer.step()

            # EMA update
            ema_decay = 0.992 if epoch > 5 else 0.95
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            flow_sum += f_val
            gate_sum += g_val
            steps += 1

        if scheduler is not None:
            scheduler.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            metrics = evaluate_validation(ema_model, val_ds, device)
            score = metrics["val_abs_mae"] + metrics["val_nudge_target_mae"] + 2.0 * metrics["val_nudge_preserve_mae"]
            marker = ""
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "state_dict": ema_model.state_dict(),
                        "config": {
                            "emb_dim": model.emb_dim,
                            "genome_dim": model.genome_dim,
                            "cond_dim": model.cond_dim,
                            "flow_dim": model.flow_dim,
                            "time_dim": model.time_dim,
                            "num_blocks": model.num_blocks,
                            "num_passes": model.num_passes,
                            "time_film": model.time_film is not None,
                        },
                        "metrics": metrics,
                        "epoch": epoch,
                    },
                    best_path,
                )
                marker = " *best*"
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"flow={flow_sum/steps:.4f} gate={gate_sum/steps:.4f} | "
                f"gate_acc={metrics['val_gate_acc']:.4f} abs_mae={metrics['val_abs_mae']:.4f} "
                f"nudge_mae={metrics['val_nudge_target_mae']:.4f} pres_mae={metrics['val_nudge_preserve_mae']:.5f}{marker}"
            )

    elapsed = time.time() - t0
    print(f"\nFinished training in {elapsed:.1f}s. Evaluating best EMA checkpoint on eval_probes.json...")

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    ema_model.load_state_dict(ckpt["state_dict"])
    probe_report = evaluate_probes(ema_model, args.data_dir / "eval_probes.json", prompt_to_emb, device)
    report_path = args.out_dir / "eval_report.json"
    report_path.write_text(
        json.dumps({"val_metrics": ckpt["metrics"], "probes": probe_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(probe_report, indent=2))


if __name__ == "__main__":
    main()
