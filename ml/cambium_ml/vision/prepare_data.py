from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFilter
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from ..archetypes import build_all_archetypes
from ..embed_cache import mean_pool_and_normalize
from ..genome import friendly_to_vector
from ..resolver import resolve_genome
from .concept_bank import build_concept_bank

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "ml" / "data" / "vision"
EVAL_DIR = ROOT_DIR / "ml" / "eval" / "vision_bench"
TUNED_MINILM_DIR = ROOT_DIR / "ml" / "checkpoints" / "minilm_tuned"
SIGLIP_ID = "google/siglip-base-patch16-224"


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_synthetic_graphic_plate(arch: Any, rng: random.Random, size: int = 160) -> Image.Image:
    """
    Render a stylized graphic/UI/editorial specimen image from a Cambium archetype so
    CambiumVision learns to recognize flat graphic design, posters, terminals, blueprints,
    and editorial layouts in addition to real photographs and fine art.
    """
    vec = friendly_to_vector(arch.genome)
    res = resolve_genome(vec)
    bg = _hex_to_rgb(res.metrics["bg_hex"])
    surf = _hex_to_rgb(res.metrics["surface1_hex"])
    ink = _hex_to_rgb(res.metrics["ink_hex"])
    acc = _hex_to_rgb(res.metrics["accent_hex"])
    acc_ink = _hex_to_rgb(res.metrics["accent_ink_hex"])
    g = res.genome

    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # Background pattern: drafting grid vs studio wash
    if g["surface_pattern"] < -0.25:
        step = rng.choice([12, 16, 20])
        grid_col = tuple(int(0.84 * bg[c] + 0.16 * ink[c]) for c in range(3))
        for x in range(0, size, step):
            draw.line([(x, 0), (x, size)], fill=grid_col, width=1)
        for y in range(0, size, step):
            draw.line([(0, y), (size, y)], fill=grid_col, width=1)
    elif g["surface_pattern"] > 0.25:
        cx, cy = rng.uniform(0.35, 0.65) * size, rng.uniform(0.25, 0.55) * size
        for r_frac in (0.72, 0.48, 0.28):
            rad = int(size * r_frac)
            blend = 0.14 if res.is_dark else 0.10
            c_wash = tuple(int((1 - blend) * bg[c] + blend * acc[c]) for c in range(3))
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=c_wash)
        img = img.filter(ImageFilter.GaussianBlur(radius=10))
        draw = ImageDraw.Draw(img)

    pad = int(size * (0.06 + 0.08 * g["density"]))
    rad_px = int(16 * g["radius"])
    bw = max(1, int(round(g["border_weight"] * 3)))
    layout_mode = res.layout_mode
    card_mat = res.card_material

    # Simulate single / split / broadsheet visual composition
    if layout_mode == "broadsheet":
        # Top rule + vertical split + framed blocks
        draw.line([(pad, pad), (size - pad, pad)], fill=acc if g["accent_dominance"] > 0.55 else ink, width=bw)
        mid_x = int(size * rng.uniform(0.42, 0.54))
        draw.line([(mid_x, pad + 6), (mid_x, size - pad)], fill=ink, width=1)
        # Left display block
        draw.rectangle([pad, pad + 10, mid_x - 8, pad + 26], fill=ink)
        draw.rectangle([pad, pad + 32, mid_x - 16, pad + 42], fill=ink)
        for row in range(4):
            y = pad + 54 + row * 12
            if y < size - pad - 8:
                draw.rectangle([pad, y, mid_x - 10 - rng.randint(0, 14), y + 4], fill=ink)
        # Right placard
        box = [mid_x + 8, pad + 10, size - pad, size - pad - 12]
        if g["elevation"] > 0.45 and g["radius"] < 0.35:
            draw.rectangle([box[0] + 4, box[1] + 4, box[2] + 4, box[3] + 4], fill=ink)
        draw.rectangle(box, fill=surf, outline=acc if g["accent_dominance"] > 0.6 else ink, width=bw)
        if card_mat == "placard":
            draw.rectangle([box[0], box[1], box[2], box[1] + 18], fill=acc)
            draw.rectangle([box[0] + 6, box[1] + 6, box[0] + 34, box[1] + 11], fill=acc_ink)
        draw.rounded_rectangle([box[0] + 8, box[1] + 28, box[0] + 40, box[1] + 42], radius=min(6, rad_px), fill=acc)
    elif layout_mode == "split":
        mid_x = int(size * 0.46)
        draw.rectangle([pad, pad + 6, mid_x - 8, pad + 22], fill=ink)
        for row in range(3):
            y = pad + 32 + row * 11
            draw.rectangle([pad, y, mid_x - 10 - rng.randint(0, 12), y + 4], fill=ink)
        box = [mid_x + 4, pad + 4, size - pad, size - pad - 8]
        if g["elevation"] > 0.45 and g["radius"] < 0.35:
            draw.rectangle([box[0] + 4, box[1] + 4, box[2] + 4, box[3] + 4], fill=ink)
        draw.rounded_rectangle(box, radius=rad_px, fill=surf if card_mat != "flush" else bg, outline=ink, width=bw)
        if card_mat == "placard":
            draw.rectangle([box[0], box[1], box[2], box[1] + 16], fill=acc)
        draw.rounded_rectangle([box[0] + 8, box[1] + 24, box[0] + 42, box[1] + 38], radius=min(6, rad_px), fill=acc)
    else:
        # Single-column monograph / editorial card
        centered = g["alignment"] > 0.62
        hx0 = int(size * 0.22) if centered else pad
        hx1 = int(size * 0.78) if centered else int(size * 0.72)
        h_thick = max(4, int(5 + 9 * g["display_weight"]))
        draw.rectangle([hx0, pad + 4, hx1, pad + 4 + h_thick], fill=ink)
        rule_y = pad + 14 + h_thick
        draw.line([(pad, rule_y), (size - pad, rule_y)], fill=acc if g["accent_dominance"] > 0.6 else ink, width=1)
        box = [pad, rule_y + 10, size - pad, size - pad - 8]
        if card_mat == "flush":
            draw.line([(box[0], box[1]), (box[2], box[1])], fill=ink, width=bw)
            draw.line([(box[0], box[3]), (box[2], box[3])], fill=ink, width=1)
        else:
            if g["elevation"] > 0.45 and g["radius"] < 0.35:
                draw.rectangle([box[0] + 4, box[1] + 4, box[2] + 4, box[3] + 4], fill=ink)
            draw.rounded_rectangle(box, radius=rad_px, fill=surf, outline=ink, width=bw)
            if card_mat == "placard":
                draw.rectangle([box[0], box[1], box[2], box[1] + 15], fill=acc)
        # Simulated prose bars + CTA button
        cta_y = box[1] + (22 if card_mat == "placard" else 12)
        draw.rounded_rectangle([box[0] + 10, cta_y, box[0] + 52, cta_y + 14], radius=min(7, rad_px), fill=acc)
        for row in range(3):
            y = cta_y + 22 + row * 10
            if y < box[3] - 6:
                draw.rectangle([box[0] + 10, y, box[2] - 12 - rng.randint(0, 22), y + 3], fill=ink)

    # Optional organic film grain
    if g["surface_grain"] > 0.25:
        arr = np.asarray(img, dtype=np.float32)
        sigma = 4.0 + 14.0 * g["surface_grain"]
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0.0, sigma, size=arr.shape)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    return img


def render_builtin_sample_plates(size: int = 160) -> list[tuple[str, str, Image.Image]]:
    """Python mirrors of Cambium's 4 procedural sample plates for eval consistency."""
    plates: list[tuple[str, str, Image.Image]] = []

    # 1. Kyoto Jazz Nocturne
    arr = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dist = np.hypot(xx - 0.5, yy - 0.48)
    vig = np.clip(1.0 - dist * 1.15, 0.0, 1.0)
    b1 = np.exp(-((xx - 0.34) ** 2 + (yy - 0.38) ** 2) / 0.035)
    b2 = np.exp(-((xx - 0.68) ** 2 + (yy - 0.45) ** 2) / 0.045)
    b3 = np.exp(-((xx - 0.48) ** 2 + (yy - 0.72) ** 2) / 0.05)
    glow = np.clip(0.85 * b1 + 0.75 * b2 + 0.45 * b3, 0.0, 1.2)
    arr[:, :, 0] = 24 + 26 * vig + 185 * glow
    arr[:, :, 1] = 20 + 20 * vig + 115 * glow
    arr[:, :, 2] = 28 + 18 * vig + 42 * glow
    rng = np.random.default_rng(101)
    arr += rng.normal(0.0, 9.0, size=arr.shape)
    plates.append(("sample-kyoto-jazz", "Kyoto Jazz Nocturne", Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))))

    # 2. Bauhaus Vermilion Grid
    im2 = Image.new("RGB", (size, size), (244, 243, 242))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([0, 0, int(size * 0.56), int(size * 0.60)], fill=(198, 28, 18))
    d2.rectangle([int(size * 0.60), int(size * 0.64), size, size], fill=(28, 86, 200))
    d2.rectangle([int(size * 0.56), 0, int(size * 0.60), size], fill=(18, 18, 20))
    d2.rectangle([0, int(size * 0.60), size, int(size * 0.64)], fill=(18, 18, 20))
    d2.rectangle([int(size * 0.14), int(size * 0.74), int(size * 0.42), int(size * 0.88)], fill=(18, 18, 20))
    plates.append(("sample-bauhaus-vermilion", "Bauhaus Vermilion Grid", im2))

    # 3. Pastel Matcha Morning
    arr3 = np.zeros((size, size, 3), dtype=np.float32)
    arr3[:, :, 0] = 242
    arr3[:, :, 1] = 244
    arr3[:, :, 2] = 238
    g1 = np.exp(-((xx - 0.36) ** 2 + (yy - 0.56) ** 2) / 0.085)
    g2 = np.exp(-((xx - 0.70) ** 2 + (yy - 0.36) ** 2) / 0.075)
    arr3[:, :, 0] += -48 * g1 + 10 * g2
    arr3[:, :, 1] += -12 * g1 - 24 * g2
    arr3[:, :, 2] += -38 * g1 - 36 * g2
    plates.append(("sample-pastel-matcha", "Pastel Matcha Morning", Image.fromarray(np.clip(arr3, 0, 255).astype(np.uint8))))

    # 4. Prussian Blueprint Plate
    im4 = Image.new("RGB", (size, size), (14, 42, 82))
    d4 = ImageDraw.Draw(im4)
    for pos in range(0, size, 16):
        d4.line([(pos, 0), (pos, size)], fill=(38, 92, 152), width=1)
        d4.line([(0, pos), (size, pos)], fill=(38, 92, 152), width=1)
    p = int(size * 0.14)
    d4.rectangle([p, p, size - p, size - p], outline=(185, 232, 255), width=2)
    d4.line([(p, size // 2), (size - p, size // 2)], fill=(140, 215, 255), width=2)
    d4.line([(size // 2, p), (size // 2, size - p)], fill=(140, 215, 255), width=2)
    plates.append(("sample-prussian-blueprint", "Prussian Blueprint Plate", im4))

    return plates


def resize_center_crop(img: Image.Image, size: int = 160) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return im.resize((size, size), Image.Resampling.BICUBIC)


@torch.no_grad()
def encode_concept_bank(
    concepts: list[dict[str, Any]],
    siglip_model: AutoModel,
    siglip_proc: AutoProcessor,
    minilm_model: AutoModel,
    minilm_tok: AutoTokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    sig_texts = [c["siglip_text"] for c in concepts]
    cam_texts = [c["cambium_text"] for c in concepts]

    sig_chunks: list[torch.Tensor] = []
    for i in range(0, len(sig_texts), 64):
        inp = siglip_proc(text=sig_texts[i : i + 64], padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feat = siglip_model.get_text_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
        sig_chunks.append(F.normalize(feat.float(), p=2, dim=-1))
    t_siglip = torch.cat(sig_chunks, dim=0)

    cam_chunks: list[torch.Tensor] = []
    for i in range(0, len(cam_texts), 64):
        enc = minilm_tok(cam_texts[i : i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = minilm_model(**enc)
        emb = mean_pool_and_normalize(out.last_hidden_state.float(), enc["attention_mask"])
        cam_chunks.append(emb)
    t_cambium = torch.cat(cam_chunks, dim=0)

    return t_siglip, t_cambium


@torch.no_grad()
def project_images_with_siglip(
    images: list[Image.Image],
    siglip_model: AutoModel,
    siglip_proc: AutoProcessor,
    t_siglip: torch.Tensor,
    t_cambium: torch.Tensor,
    concepts: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
    top_k: int = 12,
    temperature: float = 28.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    embs: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inp = siglip_proc(images=batch, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = siglip_model.get_image_features(**inp)
            if not isinstance(v, torch.Tensor):
                v = v.pooler_output
        v = F.normalize(v.float(), p=2, dim=-1)  # [B, 768]
        sims = v @ t_siglip.T  # [B, M]
        top_vals, top_idx = torch.topk(sims, k=min(top_k, sims.shape[1]), dim=-1)
        weights = F.softmax(top_vals * temperature, dim=-1)  # [B, K]
        chosen = t_cambium[top_idx]  # [B, K, 384]
        proj = torch.einsum("bk,bkd->bd", weights, chosen)
        proj = F.normalize(proj, p=2, dim=-1)
        embs.append(proj.cpu().numpy().astype(np.float32))

        top_idx_cpu = top_idx.cpu().tolist()
        top_vals_cpu = top_vals.cpu().tolist()
        for row_idx, row_vals in zip(top_idx_cpu, top_vals_cpu):
            meta.append(
                {
                    "top_concepts": [
                        {
                            "id": concepts[ci]["id"],
                            "cambium_text": concepts[ci]["cambium_text"],
                            "siglip_cos": round(float(cv), 4),
                        }
                        for ci, cv in zip(row_idx[:3], row_vals[:3])
                    ]
                }
            )
    return np.concatenate(embs, axis=0), meta


def select_diverse_eval_indices(embs: np.ndarray, k: int) -> list[int]:
    """Greedy farthest-point sampling in 384-dim Cambium space for maximal aesthetic spread."""
    n = embs.shape[0]
    if n <= k:
        return list(range(n))
    # Start from the item farthest from the mean
    mean_v = embs.mean(axis=0)
    mean_v /= max(1e-8, float(np.linalg.norm(mean_v)))
    first = int(np.argmin(embs @ mean_v))
    chosen = [first]
    max_sim = embs @ embs[first]
    for _ in range(k - 1):
        max_sim[chosen] = 2.0
        nxt = int(np.argmin(max_sim))
        chosen.append(nxt)
        max_sim = np.maximum(max_sim, embs @ embs[nxt])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CambiumVision distillation data & real-image eval bench.")
    parser.add_argument("--flickr-train", type=int, default=4000)
    parser.add_argument("--wikiart-train", type=int, default=2500)
    parser.add_argument("--synth-train", type=int, default=1200)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "images").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Preparing CambiumVision dataset on {device}...")

    concepts = build_concept_bank()
    print(f"Loaded {len(concepts)} visual-aesthetic bridge concepts (disjoint from Holdout).")

    siglip_proc = AutoProcessor.from_pretrained(SIGLIP_ID)
    siglip_model = AutoModel.from_pretrained(SIGLIP_ID, use_kernels=False).to(device).eval()
    minilm_tok = AutoTokenizer.from_pretrained(str(TUNED_MINILM_DIR), local_files_only=True)
    minilm_model = AutoModel.from_pretrained(str(TUNED_MINILM_DIR), local_files_only=True, use_kernels=False).to(device).eval()

    t_siglip, t_cambium = encode_concept_bank(concepts, siglip_model, siglip_proc, minilm_model, minilm_tok, device)

    # --- 1. Build strictly disjoint 28-image Real-Image Eval Suite FIRST ---
    print("Streaming held-out candidates for Real-Image Eval Suite...")
    flickr_test_imgs: list[Image.Image] = []
    flickr_test_caps: list[str] = []
    for idx, row in enumerate(load_dataset("jxie/flickr8k", split="test", streaming=True)):
        if idx >= 180:
            break
        flickr_test_imgs.append(resize_center_crop(row["image"], args.img_size))
        flickr_test_caps.append(str(row.get("caption_0", "")).strip())

    wiki_eval_imgs: list[Image.Image] = []
    wiki_eval_meta: list[str] = []
    for idx, row in enumerate(load_dataset("huggan/wikiart", split="train", streaming=True)):
        if idx >= 240:
            break
        wiki_eval_imgs.append(resize_center_crop(row["image"], args.img_size))
        wiki_eval_meta.append(f"style={row.get('style')} genre={row.get('genre')}")

    f_embs, f_meta = project_images_with_siglip(flickr_test_imgs, siglip_model, siglip_proc, t_siglip, t_cambium, concepts, device)
    w_embs, w_meta = project_images_with_siglip(wiki_eval_imgs, siglip_model, siglip_proc, t_siglip, t_cambium, concepts, device)

    f_pick = select_diverse_eval_indices(f_embs, 12)
    w_pick = select_diverse_eval_indices(w_embs, 12)
    sample_plates = render_builtin_sample_plates(args.img_size)
    s_embs, s_meta = project_images_with_siglip([im for _, _, im in sample_plates], siglip_model, siglip_proc, t_siglip, t_cambium, concepts, device)

    eval_records: list[dict[str, Any]] = []
    eval_target_embs: list[np.ndarray] = []

    def _add_eval(eid: str, source: str, label: str, img: Image.Image, target_emb: np.ndarray, meta_info: dict[str, Any]) -> None:
        out_path = EVAL_DIR / "images" / f"{eid}.png"
        img.save(out_path)
        eval_records.append(
            {
                "id": eid,
                "source": source,
                "label": label,
                "image_file": f"images/{eid}.png",
                "teacher_top_concepts": meta_info["top_concepts"],
            }
        )
        eval_target_embs.append(target_emb)

    for rank, i in enumerate(f_pick):
        cap = flickr_test_caps[i][:68]
        _add_eval(f"photo-{rank:02d}", "flickr8k_test", cap or f"Photo {rank:02d}", flickr_test_imgs[i], f_embs[i], f_meta[i])
    for rank, i in enumerate(w_pick):
        top_c = w_meta[i]["top_concepts"][0]["cambium_text"][:54]
        _add_eval(f"art-{rank:02d}", "wikiart_holdout", f"Artwork {rank:02d} ({wiki_eval_meta[i]})", wiki_eval_imgs[i], w_embs[i], w_meta[i])
    for j, (sid, sname, simg) in enumerate(sample_plates):
        _add_eval(sid, "sample_plate", sname, simg, s_embs[j], s_meta[j])

    np.save(EVAL_DIR / "teacher_targets.npy", np.stack(eval_target_embs, axis=0).astype(np.float32))
    (EVAL_DIR / "eval_manifest.json").write_text(json.dumps(eval_records, indent=2), encoding="utf-8")
    print(f"Saved {len(eval_records)} disjoint real-image eval cases to {EVAL_DIR}")

    # --- 2. Build Training & Val Pool (strictly skipping WikiArt 0..399 & Flickr8k test) ---
    train_imgs: list[Image.Image] = []
    train_sources: list[str] = []
    synth_prompts: list[str | None] = []

    print(f"Streaming {args.flickr_train} Flickr8k train photos...")
    for idx, row in enumerate(load_dataset("jxie/flickr8k", split="train", streaming=True)):
        if idx >= args.flickr_train:
            break
        train_imgs.append(resize_center_crop(row["image"], args.img_size))
        train_sources.append("flickr8k")
        synth_prompts.append(None)

    print(f"Streaming {args.wikiart_train} WikiArt artworks (skipping 0..399 holdout)...")
    w_count = 0
    for idx, row in enumerate(load_dataset("huggan/wikiart", split="train", streaming=True)):
        if idx < 400:
            continue
        if w_count >= args.wikiart_train:
            break
        train_imgs.append(resize_center_crop(row["image"], args.img_size))
        train_sources.append("wikiart")
        synth_prompts.append(None)
        w_count += 1

    print(f"Rendering {args.synth_train} synthetic graphic/UI specimen plates...")
    rng = random.Random(args.seed)
    archetypes = build_all_archetypes()
    for i in range(args.synth_train):
        arch = archetypes[i % len(archetypes)]
        phrase = arch.phrases[rng.randrange(len(arch.phrases))]
        train_imgs.append(render_synthetic_graphic_plate(arch, rng, size=args.img_size))
        train_sources.append("synthetic_ui")
        synth_prompts.append(phrase)

    print(f"Encoding {len(train_imgs)} training images with SigLIP teacher...")
    targets, _ = project_images_with_siglip(
        train_imgs, siglip_model, siglip_proc, t_siglip, t_cambium, concepts, device, batch_size=64
    )

    # Blend exact archetype MiniLM embedding for synthetic UI/poster plates (0.65 exact + 0.35 visual SigLIP)
    synth_indices = [i for i, p in enumerate(synth_prompts) if p is not None]
    if synth_indices:
        s_texts = [synth_prompts[i] for i in synth_indices]
        s_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(s_texts), 128):
                enc = minilm_tok(s_texts[i : i + 128], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                out = minilm_model(**enc)
                emb = mean_pool_and_normalize(out.last_hidden_state.float(), enc["attention_mask"])
                s_chunks.append(emb.cpu().numpy().astype(np.float32))
        exact_embs = np.concatenate(s_chunks, axis=0)
        for j, idx in enumerate(synth_indices):
            blended = 0.65 * exact_embs[j] + 0.35 * targets[idx]
            blended /= max(1e-8, float(np.linalg.norm(blended)))
            targets[idx] = blended

    # Pack images as uint8 [N, H, W, 3] + shuffled train/val split (92% / 8%)
    n_total = len(train_imgs)
    img_arr = np.empty((n_total, args.img_size, args.img_size, 3), dtype=np.uint8)
    for i, im in enumerate(train_imgs):
        img_arr[i] = np.asarray(im, dtype=np.uint8)

    perm = np.random.default_rng(args.seed).permutation(n_total)
    n_val = max(320, int(n_total * 0.08))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    np.save(DATA_DIR / "train_images.npy", img_arr[tr_idx])
    np.save(DATA_DIR / "train_targets.npy", targets[tr_idx])
    np.save(DATA_DIR / "val_images.npy", img_arr[val_idx])
    np.save(DATA_DIR / "val_targets.npy", targets[val_idx])

    summary = {
        "n_train": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
        "n_eval": int(len(eval_records)),
        "img_size": args.img_size,
        "sources": {
            "flickr8k": args.flickr_train,
            "wikiart": w_count,
            "synthetic_ui": args.synth_train,
        },
        "n_concepts": len(concepts),
    }
    (DATA_DIR / "vision_dataset_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! {summary}")


if __name__ == "__main__":
    main()
