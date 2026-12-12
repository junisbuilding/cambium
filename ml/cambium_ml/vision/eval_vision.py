from __future__ import annotations

import base64
import html
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..flow_model import CambiumFlowModel
from ..genome import GENOME_DIM, KEY_TO_IDX, clamp, clamp_vector, deg_to_unit, load_golden_anchors
from ..resolver import resolve_genome
from .export_vision import build_quantized_vision_sim, load_image_tensor
from .model import DEIT_TINY_ID, VISION_IMG_SIZE, CambiumVisionModel

ROOT_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT_DIR / "ml" / "eval" / "vision_bench"
VISION_CKPT = ROOT_DIR / "ml" / "checkpoints" / "cambium_vision.pt"
FLOW_CKPT = ROOT_DIR / "ml" / "checkpoints" / "cambium_flow_joint.pt"
WEB_FONTS = ROOT_DIR / "web" / "node_modules"


def _srgb_to_oklch_batch(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sRGB uint8 [H, W, 3] -> OKLCH (L, C, H_deg)."""
    v = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    ok_l = np.clip(0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_, 0.0, 1.0)
    ok_a = 1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_
    ok_b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_
    ok_c = np.hypot(ok_a, ok_b)
    ok_h = (np.degrees(np.arctan2(ok_b, ok_a)) + 360.0) % 360.0
    return ok_l, ok_c, ok_h


def extract_oklch_color_anchor(img: Image.Image) -> dict[str, float]:
    """Lightweight OKLCH ground/accent color anchor mirroring imageMood.ts color extraction."""
    small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.uint8)
    L, C, H = _srgb_to_oklch_batch(rgb)

    h, w = L.shape
    mask_border = np.zeros((h, w), dtype=np.float32)
    bx, by = max(2, w // 6), max(2, h // 6)
    mask_border[:by, :] = 2.4
    mask_border[-by:, :] = 2.4
    mask_border[:, :bx] = 2.4
    mask_border[:, -bx:] = 2.4
    weights = np.where(mask_border > 0, 2.4, 1.0) / (1.0 + C * 3.5)

    # Ground lightness mode
    bins = np.clip((L * 24).astype(np.int32), 0, 23)
    hist = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=24).astype(np.float32)
    smooth = 0.25 * np.roll(hist, 1) + 0.5 * hist + 0.25 * np.roll(hist, -1)
    smooth[0] = 0.75 * hist[0] + 0.25 * hist[1]
    smooth[-1] = 0.75 * hist[-1] + 0.25 * hist[-2]
    best_b = int(np.argmax(smooth))
    bg_l_raw = (best_b + 0.5) / 24.0
    bg_mask = np.abs(L - bg_l_raw) < 0.14
    bw = weights * bg_mask
    bw_sum = float(bw.sum()) + 1e-6
    bg_l = float((L * bw).sum() / bw_sum)
    bg_c = float((C * bw).sum() / bw_sum)
    rad = np.radians(H)
    bg_cos = float((np.cos(rad) * C * bw).sum())
    bg_sin = float((np.sin(rad) * C * bw).sum())
    bg_hue = (math.degrees(math.atan2(bg_sin, bg_cos)) + 360.0) % 360.0 if math.hypot(bg_cos, bg_sin) > 1e-5 else 78.0

    is_dark = bg_l < 0.50
    polarity = 0.06 if is_dark else 0.94
    ground_depth = clamp((0.28 - bg_l) / 0.18, 0.0, 1.0) if is_dark else clamp((bg_l - 0.80) / 0.19, 0.0, 1.0)

    # Salient accent hue/chroma/lightness
    c95 = float(np.quantile(C, 0.95))
    is_mono = c95 < 0.028 and float(C.mean()) < 0.015
    if is_mono:
        ac_hue = bg_hue
        ac_chroma = 0.08
        ac_light = 0.72 if is_dark else 0.36
    else:
        # Weight pixels by chroma & perceptual contrast away from ground
        l_sep = np.abs(L - bg_l)
        ac_w = (C ** 1.6) * (0.45 + 1.5 * l_sep)
        h_bins = np.clip((H / 10.0).astype(np.int32), 0, 35)
        h_hist = np.bincount(h_bins.ravel(), weights=ac_w.ravel(), minlength=36).astype(np.float32)
        best_hb = int(np.argmax(h_hist))
        ac_hue = (best_hb + 0.5) * 10.0
        # Refine hue & chroma around winning 30deg sector
        ang_diff = np.abs(((H - ac_hue + 180.0) % 360.0) - 180.0)
        sec = (ang_diff <= 22.0) & (C > 0.025)
        if sec.any():
            sw = ac_w * sec
            sw_s = float(sw.sum()) + 1e-6
            ac_l_raw = float((L * sw).sum() / sw_s)
            ac_c_raw = float(np.quantile(C[sec], 0.80))
        else:
            ac_l_raw = 0.55
            ac_c_raw = c95
        ac_chroma = clamp((ac_c_raw - 0.025) / 0.21, 0.14, 0.98)
        if not is_dark and ac_l_raw > 0.66 and ac_c_raw < 0.14:
            ac_light = clamp(0.74 + (ac_l_raw - 0.66) * 0.55, 0.72, 0.90)
        else:
            ac_light = clamp(ac_l_raw, 0.28, 0.82)

    return {
        "polarity": polarity,
        "ground_depth": ground_depth,
        "bg_hue_deg": bg_hue,
        "bg_chroma": 0.04 if is_mono else clamp(bg_c / 0.068, 0.06, 0.92),
        "accent_hue_deg": ac_hue,
        "accent_chroma": ac_chroma,
        "accent_lightness": ac_light,
        "is_mono": 1.0 if is_mono else 0.0,
    }


def fuse_semantic_and_color_anchor(z_sem: np.ndarray, anchor: dict[str, float]) -> np.ndarray:
    """
    Hybrid Option B fusion:
    - CambiumVision -> CambiumFlowModel drives ALL typography, layout, card material,
      display style, ornament, density, elevation, grain, pattern, and motion.
    - Exact OKLCH pixel extractor anchors ground/accent hues, polarity, and pastel/mono fidelity.
    """
    out = np.array(z_sem, dtype=np.float32, copy=True)
    out[KEY_TO_IDX["polarity"]] = anchor["polarity"]
    out[KEY_TO_IDX["ground_depth"]] = 0.65 * anchor["ground_depth"] + 0.35 * out[KEY_TO_IDX["ground_depth"]]
    bc, bs = deg_to_unit(anchor["bg_hue_deg"])
    ac, as_ = deg_to_unit(anchor["accent_hue_deg"])
    out[KEY_TO_IDX["bg_hue_cos"]] = bc
    out[KEY_TO_IDX["bg_hue_sin"]] = bs
    out[KEY_TO_IDX["bg_chroma"]] = 0.75 * anchor["bg_chroma"] + 0.25 * out[KEY_TO_IDX["bg_chroma"]]
    out[KEY_TO_IDX["accent_hue_cos"]] = ac
    out[KEY_TO_IDX["accent_hue_sin"]] = as_
    out[KEY_TO_IDX["accent_chroma"]] = 0.80 * anchor["accent_chroma"] + 0.20 * out[KEY_TO_IDX["accent_chroma"]]
    out[KEY_TO_IDX["accent_lightness"]] = 0.78 * anchor["accent_lightness"] + 0.22 * out[KEY_TO_IDX["accent_lightness"]]
    if anchor["is_mono"] > 0.5:
        out[KEY_TO_IDX["bg_chroma"]] = min(out[KEY_TO_IDX["bg_chroma"]], 0.08)
        out[KEY_TO_IDX["accent_chroma"]] = min(out[KEY_TO_IDX["accent_chroma"]], 0.14)
        out[KEY_TO_IDX["accent_dominance"]] = min(out[KEY_TO_IDX["accent_dominance"]], 0.24)
    return clamp_vector(out)


def _img_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _font_data_uri(rel_path: str) -> str:
    p = WEB_FONTS / rel_path
    return "data:font/woff2;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def render_contact_sheet(rows: list[dict[str, Any]], out_html: Path, out_png: Path, summary: dict[str, Any]) -> None:
    font_css = f"""
    @font-face {{ font-family: 'Fraunces Variable'; font-style: normal; font-weight: 100 900; src: url('{_font_data_uri('@fontsource-variable/fraunces/files/fraunces-latin-full-normal.woff2')}') format('woff2'); }}
    @font-face {{ font-family: 'Fraunces Variable'; font-style: italic; font-weight: 100 900; src: url('{_font_data_uri('@fontsource-variable/fraunces/files/fraunces-latin-full-italic.woff2')}') format('woff2'); }}
    @font-face {{ font-family: 'Archivo Variable'; font-style: normal; font-weight: 100 900; font-stretch: 62% 125%; src: url('{_font_data_uri('@fontsource-variable/archivo/files/archivo-latin-wdth-normal.woff2')}') format('woff2'); }}
    @font-face {{ font-family: 'Archivo Variable'; font-style: italic; font-weight: 100 900; font-stretch: 62% 125%; src: url('{_font_data_uri('@fontsource-variable/archivo/files/archivo-latin-wdth-italic.woff2')}') format('woff2'); }}
    @font-face {{ font-family: 'Recursive Variable'; font-style: normal; font-weight: 300 900; src: url('{_font_data_uri('@fontsource-variable/recursive/files/recursive-latin-full-normal.woff2')}') format('woff2'); }}
    """

    cards_html: list[str] = []
    for r in rows:
        res = r["resolved"]
        cv = res.css_vars
        style_inline = "; ".join(f"{k}: {v}" for k, v in cv.items())
        is_placard = res.card_material == "placard"
        is_flush = res.card_material == "flush"
        spec_cls = "spec spec--placard" if is_placard else ("spec spec--flush" if is_flush else "spec")
        grid_op = float(cv.get("--pattern-grid-opacity", "0"))
        wash_op = float(cv.get("--pattern-wash-opacity", "0"))
        pattern_bg = ""
        if grid_op > 0.05:
            gc = cv["--pattern-grid-color"]
            gs = cv["--pattern-grid-size"]
            pattern_bg = f"background-image: linear-gradient(to right, {gc} 1px, transparent 1px), linear-gradient(to bottom, {gc} 1px, transparent 1px); background-size: {gs} {gs};"
        elif wash_op > 0.05:
            pattern_bg = f"background-image: radial-gradient(ellipse 80% 60% at 50% 10%, {cv['--accent-soft']}, transparent 72%);"

        cards_html.append(f"""
        <div class="card">
          <div class="card-top">
            <img class="thumb" src="{r['thumb_uri']}" alt="" />
            <div class="meta">
              <div class="title">{html.escape(r['label'])}</div>
              <div class="sub">
                <span>{html.escape(r['source'])}</span>
                <span>cos(q,teacher)={r['cos_quant_teacher']:.3f}</span>
                <span>cos(q,f32)={r['cos_quant_f32']:.3f}</span>
              </div>
              <div class="teacher">Teacher: {html.escape(r['teacher_top'])}</div>
            </div>
          </div>
          <div class="{spec_cls}" style="{style_inline}; {pattern_bg}">
            <div class="spec-bar">
              <span>{res.layout_mode.upper()} · {res.display_voice.upper()} · {res.card_material.upper()}</span>
              <span>{cv['--display-transform'] if cv['--display-transform'] != 'none' else cv['--display-style']} · w{res.metrics['archivo_width']}%</span>
            </div>
            <div class="spec-body">
              <div class="spec-h">Cambium grows.</div>
              <div class="spec-p">Sensed directly from pixels into 33 continuous tokens.</div>
              <div class="spec-btns">
                <span class="btn-p">Apply</span>
                <span class="btn-s">Reset</span>
                <span class="sw" style="background:{res.metrics['bg_hex']}"></span>
                <span class="sw" style="background:{res.metrics['accent_hex']}"></span>
              </div>
            </div>
          </div>
        </div>
        """)

    doc = f"""<!doctype html>
    <html><head><meta charset="utf-8"><style>
    {font_css}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 24px; background: #141416; color: #eceae4; font-family: system-ui, sans-serif; }}
    header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 18px; border-bottom: 1px solid #2d2d32; padding-bottom: 12px; }}
    header h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
    header .stats {{ font-family: monospace; font-size: 13px; color: #b7b4aa; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }}
    .card {{ background: #1d1d21; border: 1px solid #2c2c32; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }}
    .card-top {{ display: flex; gap: 9px; align-items: center; }}
    .thumb {{ width: 58px; height: 58px; object-fit: cover; border-radius: 4px; border: 1px solid #35353c; flex-shrink: 0; }}
    .meta {{ min-width: 0; flex: 1; }}
    .title {{ font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .sub {{ font-family: monospace; font-size: 10px; color: #9c988e; display: flex; gap: 6px; flex-wrap: wrap; margin-top: 2px; }}
    .teacher {{ font-size: 10px; color: #8c96a4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }}
    .spec {{ background: var(--bg); color: var(--ink); border: max(1px, var(--border-w)) solid var(--border); border-radius: var(--radius); overflow: hidden; box-shadow: var(--shadow-card); }}
    .spec--flush {{ border-left: none; border-right: none; border-radius: 0; border-top: max(1px, var(--border-w)) solid var(--accent-rule-color); }}
    .spec-bar {{ display: flex; justify-content: space-between; font-family: var(--font-mono); font-size: 9px; padding: 4px 8px; color: var(--ink-muted); border-bottom: 1px solid var(--border); }}
    .spec--placard .spec-bar {{ background: var(--placard-header-bg); color: var(--placard-header-ink); border-bottom-color: var(--accent-rule-color); }}
    .spec-body {{ padding: 10px 10px 11px; }}
    .spec-h {{ font-family: var(--font-display); font-variation-settings: var(--fvs-display); font-stretch: var(--display-stretch); font-style: var(--display-style); text-transform: var(--display-transform); font-size: 20px; line-height: 1.08; color: var(--ink); margin-bottom: 5px; }}
    .spec-p {{ font-family: var(--font-body); font-variation-settings: var(--fvs-body); font-size: 11px; line-height: 1.42; color: var(--ink-muted); margin-bottom: 8px; }}
    .spec-btns {{ display: flex; align-items: center; gap: 6px; }}
    .btn-p {{ background: var(--accent-fill); color: var(--accent-ink); border: 1px solid var(--accent-fill-border); border-radius: var(--radius-sm); padding: 3px 8px; font-size: 10px; font-family: var(--font-body); font-weight: 600; }}
    .btn-s {{ background: var(--surface-2); color: var(--ink); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 3px 8px; font-size: 10px; }}
    .sw {{ width: 12px; height: 12px; border-radius: 50%; border: 1px solid rgba(128,128,128,0.45); display: inline-block; }}
    </style></head><body>
    <header>
      <h1>CambiumVision (Option B · int4 DeiT-Tiny → 384d → Flow v4 + OKLCH Anchor) · 28 Disjoint Real Images</h1>
      <div class="stats">mean cos(int4, teacher)={summary['mean_cos_quant_teacher']:.3f} · mean cos(int4, f32)={summary['mean_cos_quant_f32']:.4f} · voice mix: {summary['voice_counts']}</div>
    </header>
    <div class="grid">{''.join(cards_html)}</div>
    </body></html>
    """
    out_html.write_text(doc, encoding="utf-8")

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if chrome.exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            url = out_html.resolve().as_uri()
            subprocess.run(
                [
                    str(chrome),
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    f"--user-data-dir={tmpdir}",
                    "--window-size=1680,1920",
                    f"--screenshot={out_png}",
                    url,
                ],
                check=False,
                timeout=60,
            )


@torch.no_grad()
def main() -> None:
    ckpt = torch.load(VISION_CKPT, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model_f32 = CambiumVisionModel(
        backbone_id=cfg.get("backbone_id", DEIT_TINY_ID),
        img_size=int(cfg.get("img_size", VISION_IMG_SIZE)),
        emb_dim=384,
        pretrained=False,
    )
    model_f32.load_state_dict(ckpt["state_dict"])
    model_f32.eval()
    model_q = build_quantized_vision_sim(model_f32)

    flow_ckpt = torch.load(FLOW_CKPT, map_location="cpu", weights_only=True)
    flow = CambiumFlowModel(**flow_ckpt["config"])
    flow.load_state_dict(flow_ckpt["state_dict"])
    flow.eval()

    anchors = load_golden_anchors()
    z_curr = torch.from_numpy(anchors[0]["vector"]).unsqueeze(0)

    records = json.loads((EVAL_DIR / "eval_manifest.json").read_text(encoding="utf-8"))
    teacher_targets = np.load(EVAL_DIR / "teacher_targets.npy")

    rows: list[dict[str, Any]] = []
    cos_qt_list: list[float] = []
    cos_qf_list: list[float] = []
    voice_counts: dict[str, int] = {}
    layout_counts: dict[str, int] = {}

    for idx, rec in enumerate(records):
        img_path = EVAL_DIR / rec["image_file"]
        ten, _ = load_image_tensor(img_path)
        e_f32 = model_f32(ten)
        e_q = model_q(ten)
        e_teacher = torch.from_numpy(teacher_targets[idx]).unsqueeze(0)

        cos_qt = float((e_q * e_teacher).sum().item())
        cos_qf = float((e_q * e_f32).sum().item())
        cos_qt_list.append(cos_qt)
        cos_qf_list.append(cos_qf)

        gen = torch.Generator().manual_seed(42 + idx)
        noise = torch.randn((1, GENOME_DIM), generator=gen) * 0.45
        z_sem_t, _ = flow.sample(e_q, z_curr, noise=noise, steps=12, guidance_scale=1.6)
        z_sem = z_sem_t[0].numpy()

        anchor = extract_oklch_color_anchor(Image.open(img_path))
        z_final = fuse_semantic_and_color_anchor(z_sem, anchor)
        resolved = resolve_genome(z_final)

        voice_counts[resolved.display_voice] = voice_counts.get(resolved.display_voice, 0) + 1
        layout_counts[resolved.layout_mode] = layout_counts.get(resolved.layout_mode, 0) + 1

        rows.append(
            {
                "id": rec["id"],
                "source": rec["source"],
                "label": rec["label"],
                "thumb_uri": _img_data_uri(img_path),
                "teacher_top": rec["teacher_top_concepts"][0]["cambium_text"],
                "cos_quant_teacher": cos_qt,
                "cos_quant_f32": cos_qf,
                "resolved": resolved,
            }
        )

    summary = {
        "n_eval": len(rows),
        "mean_cos_quant_teacher": round(float(np.mean(cos_qt_list)), 4),
        "min_cos_quant_teacher": round(float(np.min(cos_qt_list)), 4),
        "mean_cos_quant_f32": round(float(np.mean(cos_qf_list)), 4),
        "voice_counts": voice_counts,
        "layout_counts": layout_counts,
    }
    print(json.dumps(summary, indent=2))
    (EVAL_DIR / "vision_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_contact_sheet(
        rows,
        EVAL_DIR / "vision_contact_sheet.html",
        EVAL_DIR / "vision_contact_sheet.png",
        summary,
    )
    print(f"Contact sheet written to {EVAL_DIR / 'vision_contact_sheet.png'}")


if __name__ == "__main__":
    main()
