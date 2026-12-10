from __future__ import annotations

import argparse
import html
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .archetypes import build_all_archetypes
from .embed_cache import DEFAULT_ENCODER, mean_pool_and_normalize
from .flow_model import CambiumFlowModel
from .genome import GENOME_DIM, KEY_TO_IDX, clamp_vector, load_golden_anchors
from .resolver import ResolvedGenome, resolve_genome


def _hue_in_ranges(h: float, ranges: list[list[float]]) -> bool:
    h_mod = h % 360.0
    for lo, hi in ranges:
        if lo <= h_mod <= hi:
            return True
    return False


def get_metric_value(res: ResolvedGenome, metric: str) -> Any:
    if metric == "is_dark":
        return res.is_dark
    if metric == "serif_active":
        return res.serif_active
    if metric == "body_serif":
        return res.body_serif
    if metric in res.metrics:
        return res.metrics[metric]
    if metric in res.genome:
        return res.genome[metric]
    raise KeyError(f"Unknown eval metric: {metric}")


def check_trait(res: ResolvedGenome, trait: dict[str, Any]) -> tuple[bool, str]:
    metric = trait["metric"]
    val = get_metric_value(res, metric)

    if "eq" in trait:
        ok = val == trait["eq"]
        return ok, f"{metric}={val} (want {trait['eq']})"

    if "hue_ranges" in trait:
        ok = _hue_in_ranges(float(val), trait["hue_ranges"])
        ranges_str = " or ".join(f"{lo}-{hi}°" for lo, hi in trait["hue_ranges"])
        return ok, f"{metric}={val:.1f}° (want {ranges_str})"

    lo = trait.get("min")
    hi = trait.get("max")
    fval = float(val)
    ok = True
    if lo is not None and fval < lo:
        ok = False
    if hi is not None and fval > hi:
        ok = False
    bounds = []
    if lo is not None:
        bounds.append(f">={lo}")
    if hi is not None:
        bounds.append(f"<={hi}")
    return ok, f"{metric}={fval:.3f} (want {' & '.join(bounds)})"


def build_reachability_pool(n_samples: int = 8000, seed: int = 12345) -> list[ResolvedGenome]:
    """Sample valid genomes across the full 26-dim schema (including extremes) to test resolver ceilings."""
    rng = np.random.default_rng(seed)
    pool: list[ResolvedGenome] = []
    for i in range(n_samples):
        v = rng.uniform(0.0, 1.0, size=GENOME_DIM).astype(np.float32)
        # Include crisp dark/light and extreme corners in the first 25%
        is_light = (i % 2 == 0)
        v[KEY_TO_IDX["polarity"]] = float(rng.uniform(0.84, 1.0)) if is_light else float(rng.uniform(0.0, 0.16))
        if i < n_samples // 4:
            for key in ("bg_chroma", "accent_chroma", "accent_lightness", "ground_depth"):
                if rng.random() < 0.5:
                    v[KEY_TO_IDX[key]] = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]))
        v[KEY_TO_IDX["secondary_hue_shift"]] = float(rng.uniform(-1.0, 1.0))
        a1 = float(rng.uniform(0.0, 2.0 * np.pi))
        a2 = float(rng.uniform(0.0, 2.0 * np.pi))
        v[KEY_TO_IDX["bg_hue_cos"]], v[KEY_TO_IDX["bg_hue_sin"]] = np.cos(a1), np.sin(a1)
        v[KEY_TO_IDX["accent_hue_cos"]], v[KEY_TO_IDX["accent_hue_sin"]] = np.cos(a2), np.sin(a2)
        pool.append(resolve_genome(clamp_vector(v)))
    return pool


def check_reachability(
    traits: list[dict[str, Any]], pool: list[ResolvedGenome]
) -> tuple[bool, list[str]]:
    """Return (jointly_reachable, list_of_unreachable_trait_labels)."""
    unreachable_traits: list[str] = []
    for trait in traits:
        if not any(check_trait(r, trait)[0] for r in pool):
            unreachable_traits.append(trait["label"])
    if unreachable_traits:
        return False, unreachable_traits
    joint_ok = any(all(check_trait(r, t)[0] for t in traits) for r in pool)
    return joint_ok, unreachable_traits


@torch.no_grad()
def encode_texts_offline(
    texts: list[str],
    device: torch.device,
    model_name: str = DEFAULT_ENCODER,
    batch_size: int = 128,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=64, return_tensors="pt"
        ).to(device)
        out = model(**enc)
        emb = mean_pool_and_normalize(out.last_hidden_state, enc["attention_mask"])
        chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def build_archetype_index(
    device: torch.device,
    model_name: str = DEFAULT_ENCODER,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Embed every phrase across the archetypes so we can inspect MiniLM nearest neighbors."""
    archetypes = build_all_archetypes()
    entries: list[dict[str, Any]] = []
    phrases: list[str] = []
    for arch in archetypes:
        is_dark = float(arch.genome["polarity"]) < 0.5
        for phrase in arch.phrases:
            entries.append(
                {
                    "arch_id": arch.id,
                    "arch_name": arch.name,
                    "phrase": phrase,
                    "is_dark": is_dark,
                }
            )
            phrases.append(phrase)
    embs = encode_texts_offline(phrases, device=device, model_name=model_name)
    return entries, embs


def top_archetype_neighbors(
    query_emb: np.ndarray,
    arch_entries: list[dict[str, Any]],
    arch_embs: np.ndarray,
    k: int = 3,
) -> list[dict[str, Any]]:
    sims = arch_embs @ query_emb
    order = np.argsort(-sims)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx in order:
        e = arch_entries[int(idx)]
        if e["arch_id"] in seen:
            continue
        seen.add(e["arch_id"])
        out.append(
            {
                "arch_id": e["arch_id"],
                "arch_name": e["arch_name"],
                "phrase": e["phrase"],
                "is_dark": e["is_dark"],
                "cosine": round(float(sims[int(idx)]), 3),
            }
        )
        if len(out) >= k:
            break
    return out


def diagnose_failure(
    prompt_item: dict[str, Any],
    trait_results: list[dict[str, Any]],
    joint_reachable: bool,
    unreachable_traits: list[str],
    neighbors: list[dict[str, Any]],
) -> str:
    failed = [t for t in trait_results if not t["passed"]]
    if not failed:
        return "PASS"
    if unreachable_traits or not joint_reachable:
        return "RESOLVER_CEILING"
    # Check if top-1 MiniLM neighbor disagrees on expected polarity
    for t in failed:
        if t["metric"] == "is_dark" and neighbors:
            want_dark = t.get("expected_eq")
            if want_dark is not None and neighbors[0]["is_dark"] != want_dark:
                return "MINILM_HIJACK"
    return "DATA_OR_FLOW"


def evaluate_counterfactuals(
    pairs: list[dict[str, Any]],
    prompt_to_emb: dict[str, np.ndarray],
    model: CambiumFlowModel,
    z_start: np.ndarray,
    device: torch.device,
    guidance_scale: float = 1.0,
    noise_scale: float = 0.55,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    z_curr_t = torch.from_numpy(z_start).float().unsqueeze(0).to(device)
    gen = torch.Generator(device=device).manual_seed(2026)
    shared_noise = torch.randn(1, GENOME_DIM, generator=gen, device=device) * noise_scale

    for pair in pairs:
        base_emb = torch.from_numpy(prompt_to_emb[pair["base"]]).float().unsqueeze(0).to(device)
        mod_emb = torch.from_numpy(prompt_to_emb[pair["modified"]]).float().unsqueeze(0).to(device)
        z_base, _ = model.sample(base_emb, z_curr_t, noise=shared_noise, steps=12, guidance_scale=guidance_scale)
        z_mod, _ = model.sample(mod_emb, z_curr_t, noise=shared_noise, steps=12, guidance_scale=guidance_scale)
        r_base = resolve_genome(z_base[0].cpu().numpy())
        r_mod = resolve_genome(z_mod[0].cpu().numpy())

        checks_out: list[dict[str, Any]] = []
        for chk in pair["checks"]:
            m = chk["metric"]
            vb = get_metric_value(r_base, m)
            vm = get_metric_value(r_mod, m)
            ctype = chk["type"]
            if ctype == "same_bool":
                ok = bool(vb) == bool(vm)
                detail = f"base={vb} -> mod={vm}"
            elif ctype == "base_eq":
                ok = vb == chk["eq"]
                detail = f"base={vb} (want {chk['eq']})"
            elif ctype == "modified_eq":
                ok = vm == chk["eq"]
                detail = f"mod={vm} (want {chk['eq']})"
            elif ctype == "modified_min":
                ok = float(vm) >= float(chk["min"])
                detail = f"mod={float(vm):.3f} (want >={chk['min']})"
            elif ctype == "modified_max":
                ok = float(vm) <= float(chk["max"])
                detail = f"mod={float(vm):.3f} (want <={chk['max']})"
            elif ctype == "modified_hue":
                ok = _hue_in_ranges(float(vm), chk["hue_ranges"])
                detail = f"mod={float(vm):.1f}°"
            elif ctype == "delta_min":
                delta = float(vm) - float(vb)
                ok = delta >= float(chk["min_delta"])
                detail = f"{float(vb):.3f} -> {float(vm):.3f} (Δ={delta:+.3f}, want >={chk['min_delta']:+.2f})"
            else:
                raise ValueError(f"Unknown counterfactual check type: {ctype}")
            checks_out.append({"label": chk["label"], "passed": ok, "detail": detail})

        results.append(
            {
                "id": pair["id"],
                "base": pair["base"],
                "modified": pair["modified"],
                "passed": all(c["passed"] for c in checks_out),
                "checks": checks_out,
                "base_bg": r_base.metrics["bg_hex"],
                "mod_bg": r_mod.metrics["bg_hex"],
                "base_accent": r_base.metrics["accent_hex"],
                "mod_accent": r_mod.metrics["accent_hex"],
            }
        )
    return results


def evaluate_unseen_nudges(
    nudges: list[dict[str, Any]],
    prompt_to_emb: dict[str, np.ndarray],
    anchors_by_id: dict[str, dict[str, Any]],
    model: CambiumFlowModel,
    device: torch.device,
    guidance_scale: float = 1.0,
    noise_scale: float = 0.55,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for i, item in enumerate(nudges):
        z_curr_np = anchors_by_id[item["anchor_id"]]["vector"]
        z_curr_t = torch.from_numpy(z_curr_np).float().unsqueeze(0).to(device)
        emb_t = torch.from_numpy(prompt_to_emb[item["prompt"]]).float().unsqueeze(0).to(device)
        gen = torch.Generator(device=device).manual_seed(4000 + i)
        noise = torch.randn(1, GENOME_DIM, generator=gen, device=device) * noise_scale
        z_out_t, gate_t = model.sample(emb_t, z_curr_t, noise=noise, steps=12, guidance_scale=guidance_scale)
        z_out = z_out_t[0].cpu().numpy()
        gate = gate_t[0].cpu().numpy()

        dir_details: list[str] = []
        dir_ok = True
        for k in item.get("expect_increase", []):
            idx = KEY_TO_IDX[k]
            delta = float(z_out[idx] - z_curr_np[idx])
            ok = delta >= 0.06
            dir_ok = dir_ok and ok
            dir_details.append(f"{k}: {delta:+.3f} ({'ok' if ok else 'FAIL'})")
        for k in item.get("expect_decrease", []):
            idx = KEY_TO_IDX[k]
            delta = float(z_out[idx] - z_curr_np[idx])
            ok = delta <= -0.06
            dir_ok = dir_ok and ok
            dir_details.append(f"{k}: {delta:+.3f} ({'ok' if ok else 'FAIL'})")

        pres_errs = {
            k: round(abs(float(z_out[KEY_TO_IDX[k]] - z_curr_np[KEY_TO_IDX[k]])), 4)
            for k in item.get("expect_preserve", [])
        }
        max_pres = max(pres_errs.values()) if pres_errs else 0.0
        pres_ok = max_pres < 0.08

        results.append(
            {
                "id": item["id"],
                "anchor_id": item["anchor_id"],
                "prompt": item["prompt"],
                "passed": dir_ok and pres_ok,
                "direction_ok": dir_ok,
                "preserve_ok": pres_ok,
                "max_preserved_drift": max_pres,
                "mean_gate": round(float(gate.mean()), 3),
                "directions": dir_details,
                "preserved_errors": pres_errs,
            }
        )
    return results


def render_contact_sheet_html(
    report: dict[str, Any],
    prompt_cards: list[tuple[dict[str, Any], ResolvedGenome]],
    out_html: Path,
    fonts_root: Path,
) -> None:
    fraunces_uri = (
        fonts_root / "fraunces" / "files" / "fraunces-latin-full-normal.woff2"
    ).resolve().as_uri()
    recursive_uri = (
        fonts_root / "recursive" / "files" / "recursive-latin-full-normal.woff2"
    ).resolve().as_uri()

    summary = report["summary"]
    cards_html: list[str] = []

    for item, res in prompt_cards:
        diag = item["diagnosis"]
        badge_cls = {
            "PASS": "badge-pass",
            "RESOLVER_CEILING": "badge-resolver",
            "MINILM_HIJACK": "badge-hijack",
            "DATA_OR_FLOW": "badge-data",
        }.get(diag, "badge-data")
        badge_label = {
            "PASS": f"PASS {item['traits_passed']}/{item['traits_total']}",
            "RESOLVER_CEILING": "RESOLVER CEILING",
            "MINILM_HIJACK": "MINILM HIJACK",
            "DATA_OR_FLOW": f"FAIL {item['traits_passed']}/{item['traits_total']}",
        }.get(diag, diag)

        style_inline = "; ".join(f"{k}: {v}" for k, v in res.css_vars.items())
        m = res.metrics
        g = res.genome
        voice_tag = "Fraunces" if res.serif_active else ("Mono" if g["type_mono"] > 0.5 else "Sans")
        top_nn = item["minilm_neighbors"][0]

        failed_lines = [
            f"<div class='fail-line'>✗ {html.escape(t['label'])} · <span>{html.escape(t['detail'])}</span></div>"
            for t in item["traits"]
            if not t["passed"]
        ]
        if not failed_lines:
            failed_lines = [
                f"<div class='ok-line'>✓ All {item['traits_total']} traits passed ({item['seeds_passed']}/3 seeds)</div>"
            ]

        cards_html.append(
            f"""
            <article class="eval-cell">
              <div class="cell-head">
                <div class="cell-prompt">“{html.escape(item['prompt'])}”</div>
                <span class="badge {badge_cls}">{html.escape(badge_label)}</span>
              </div>
              <div class="specimen-stage" style="{html.escape(style_inline)}">
                <div class="specimen-card">
                  <div class="sp-eyebrow">{html.escape(item['category'].replace('_', ' '))} · {voice_tag}</div>
                  <div class="sp-title">Cambium grows.</div>
                  <div class="sp-body">Interfaces that shift smoothly with plain-text intent across 26 tokens.</div>
                  <div class="sp-actions">
                    <span class="sp-btn-primary">Apply style</span>
                    <span class="sp-btn-secondary">Reset</span>
                    <span class="sp-chip">warm</span>
                  </div>
                </div>
              </div>
              <div class="cell-meta">
                <div class="swatches">
                  <span class="sw" style="background:{m['bg_hex']}" title="bg"></span>
                  <span class="sw" style="background:{m['surface1_hex']}" title="surface1"></span>
                  <span class="sw" style="background:{m['accent_hex']}" title="accent"></span>
                  <span class="sw-text">bg L{m['bg_l']:.2f} C{m['bg_c']:.3f} H{m['bg_h']:.0f}° · ac L{m['accent_l']:.2f} C{m['accent_c']:.2f} H{m['accent_h']:.0f}°</span>
                </div>
                <div class="nn-line">MiniLM #1: <b>{html.escape(top_nn['arch_id'])}</b> ({top_nn['cosine']:.2f})</div>
                <div class="trait-notes">{''.join(failed_lines[:3])}</div>
              </div>
            </article>
            """
        )

    cf_rows = []
    for cf in report["counterfactuals"]:
        cls = "cf-pass" if cf["passed"] else "cf-fail"
        details = " · ".join(
            f"{'✓' if c['passed'] else '✗'} {html.escape(c['label'])} ({html.escape(c['detail'])})"
            for c in cf["checks"]
        )
        cf_rows.append(
            f"""
            <div class="cf-row {cls}">
              <div class="cf-pair">
                <span class="cf-dot" style="background:{cf['base_bg']}; border-color:{cf['base_accent']}"></span>
                <b>{html.escape(cf['base'])}</b> →
                <span class="cf-dot" style="background:{cf['mod_bg']}; border-color:{cf['mod_accent']}"></span>
                <b>{html.escape(cf['modified'])}</b>
              </div>
              <div class="cf-detail">{details}</div>
            </div>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cambium Baseline Eval Contact Sheet</title>
<style>
  @font-face {{
    font-family: 'Fraunces Variable';
    src: url('{fraunces_uri}') format('woff2');
    font-weight: 100 900;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'Recursive Variable';
    src: url('{recursive_uri}') format('woff2');
    font-weight: 300 1000;
    font-style: normal;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 28px 32px;
    background: #141416;
    color: #eaeaf0;
    font-family: 'Recursive Variable', system-ui, sans-serif;
    font-size: 12px;
  }}
  .sheet-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1px solid #2b2b31;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .sheet-header h1 {{
    margin: 0 0 4px;
    font-family: 'Fraunces Variable', Georgia, serif;
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
  }}
  .sheet-sub {{ color: #9c9ca8; font-size: 12px; }}
  .kpi-strip {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .kpi {{
    background: #1e1e23;
    border: 1px solid #2e2e36;
    border-radius: 8px;
    padding: 7px 12px;
    text-align: right;
  }}
  .kpi-val {{ font-size: 16px; font-weight: 700; color: #fff; }}
  .kpi-lbl {{ font-size: 10px; color: #9c9ca8; text-transform: uppercase; letter-spacing: 0.05em; }}

  .grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
  }}
  .eval-cell {{
    background: #1b1b20;
    border: 1px solid #2c2c34;
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .cell-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    border-bottom: 1px solid #282830;
  }}
  .cell-prompt {{
    font-size: 11.5px;
    font-weight: 600;
    color: #f3f3f7;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .badge {{
    font-size: 9.5px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 99px;
    white-space: nowrap;
    letter-spacing: 0.03em;
  }}
  .badge-pass {{ background: #193b29; color: #6ee7a8; }}
  .badge-resolver {{ background: #472d12; color: #fbbf24; }}
  .badge-hijack {{ background: #3f1d45; color: #e879f9; }}
  .badge-data {{ background: #451a1d; color: #fca5a5; }}

  .specimen-stage {{
    background: var(--bg);
    padding: 12px;
    color: var(--ink);
  }}
  .specimen-card {{
    background: var(--surface-1);
    border: max(var(--border-w), 0.75px) solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-card);
    padding: 12px 13px;
    text-align: var(--header-align);
  }}
  .sp-eyebrow {{
    font-family: var(--font-mono);
    font-variation-settings: var(--fvs-mono);
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--accent);
    margin-bottom: 4px;
  }}
  .sp-title {{
    font-family: var(--font-display);
    font-variation-settings: var(--fvs-display);
    font-size: 20px;
    line-height: var(--leading-display);
    letter-spacing: var(--tracking-display);
    color: var(--ink);
    margin-bottom: 5px;
  }}
  .sp-body {{
    font-family: var(--font-body);
    font-variation-settings: var(--fvs-body);
    font-size: 10.5px;
    line-height: var(--leading-body);
    letter-spacing: var(--tracking-body);
    color: var(--ink-muted);
    margin-bottom: 9px;
  }}
  .sp-actions {{
    display: flex;
    gap: 6px;
    align-items: center;
    justify-content: flex-start;
  }}
  .specimen-card[style*="center"] .sp-actions {{ justify-content: center; }}
  .sp-btn-primary {{
    background: var(--accent-fill);
    color: var(--accent-ink);
    border: 1px solid var(--accent-fill-border);
    border-radius: var(--radius-sm);
    padding: 3.5px 9px;
    font-size: 10px;
    font-weight: 600;
  }}
  .sp-btn-secondary {{
    background: var(--surface-2);
    color: var(--ink);
    border: max(var(--border-w), 0.75px) solid var(--border);
    border-radius: var(--radius-sm);
    padding: 3px 8px;
    font-size: 10px;
  }}
  .sp-chip {{
    background: var(--accent-soft);
    color: var(--accent);
    border-radius: var(--radius-pill);
    padding: 2px 7px;
    font-size: 9.5px;
  }}

  .cell-meta {{
    padding: 7px 10px 9px;
    font-size: 10px;
    color: #a8a8b4;
    display: flex;
    flex-direction: column;
    gap: 3px;
    flex: 1;
  }}
  .swatches {{ display: flex; align-items: center; gap: 4px; }}
  .sw {{
    width: 11px; height: 11px; border-radius: 3px;
    border: 1px solid rgba(255,255,255,0.2); flex-shrink: 0;
  }}
  .sw-text {{ font-family: 'Recursive Variable', monospace; font-size: 9.2px; color: #9c9ca8; }}
  .nn-line {{ font-size: 9.5px; color: #8c8c9a; }}
  .nn-line b {{ color: #d1d1dc; font-weight: 600; }}
  .trait-notes {{ margin-top: 2px; display: flex; flex-direction: column; gap: 2px; }}
  .fail-line {{ color: #fca5a5; font-size: 9.5px; line-height: 1.25; }}
  .fail-line span {{ color: #c49a9a; }}
  .ok-line {{ color: #6ee7a8; font-size: 9.5px; }}

  .cf-section {{
    margin-top: 18px;
    background: #1b1b20;
    border: 1px solid #2c2c34;
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .cf-section h2 {{
    margin: 0 0 8px;
    font-size: 13px;
    font-weight: 700;
    color: #f3f3f7;
    letter-spacing: 0.02em;
  }}
  .cf-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }}
  .cf-row {{
    padding: 7px 9px;
    border-radius: 7px;
    border: 1px solid #2e2e36;
    background: #16161a;
  }}
  .cf-pass {{ border-left: 3px solid #34d399; }}
  .cf-fail {{ border-left: 3px solid #f87171; }}
  .cf-pair {{ display: flex; align-items: center; gap: 6px; margin-bottom: 3px; font-size: 11px; }}
  .cf-dot {{ width: 11px; height: 11px; border-radius: 99px; border: 2px solid; display: inline-block; }}
  .cf-detail {{ font-size: 9.8px; color: #a8a8b4; line-height: 1.3; }}
</style>
</head>
<body>
  <header class="sheet-header">
    <div>
      <h1>Cambium · Out-of-Distribution Eval Contact Sheet</h1>
      <div class="sheet-sub">Paired MiniLM-L6-v2 (frozen) + CambiumFlowModel (1.56M) + OKLCH Resolver · Seed 0 rendered with live Fraunces &amp; Recursive variable fonts</div>
    </div>
    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">{summary['prompts_passed']}/{summary['prompts_total']}</div><div class="kpi-lbl">Prompts Pass</div></div>
      <div class="kpi"><div class="kpi-val">{summary['traits_pass_rate']:.1%}</div><div class="kpi-lbl">Trait Score</div></div>
      <div class="kpi"><div class="kpi-val">{summary['counterfactuals_passed']}/{summary['counterfactuals_total']}</div><div class="kpi-lbl">Counterfactuals</div></div>
      <div class="kpi"><div class="kpi-val">{summary['nudges_passed']}/{summary['nudges_total']}</div><div class="kpi-lbl">Unseen Nudges</div></div>
      <div class="kpi"><div class="kpi-val">{summary['resolver_ceiling_count']}</div><div class="kpi-lbl">Resolver Ceilings</div></div>
    </div>
  </header>

  <section class="grid">
    {''.join(cards_html)}
  </section>

  <section class="cf-section">
    <h2>Counterfactual Minimal Pairs ({summary['counterfactuals_passed']}/{summary['counterfactuals_total']} passed)</h2>
    <div class="cf-grid">
      {''.join(cf_rows)}
    </div>
  </section>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def render_png_with_chrome(html_path: Path, png_path: Path) -> bool:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in candidates if p.exists()), None)
    if browser is None:
        return False

    with tempfile.TemporaryDirectory(prefix="cambium_chrome_") as tmpdir:
        cmd = [
            str(browser),
            "--headless=new",
            f"--user-data-dir={tmpdir}",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1.5",
            "--window-size=1640,2680",
            f"--screenshot={png_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        return res.returncode == 0 and png_path.exists()


def main() -> None:
    ml_dir = Path(__file__).resolve().parents[1]
    root_dir = ml_dir.parent

    parser = argparse.ArgumentParser(description="Run Cambium out-of-distribution perceptual eval & render contact sheet.")
    parser.add_argument("--suite", type=Path, default=ml_dir / "eval" / "benchmark_suite.json")
    parser.add_argument("--checkpoint", type=Path, default=ml_dir / "checkpoints" / "cambium_flow.pt")
    parser.add_argument("--encoder", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=0.55)
    parser.add_argument("--out-dir", type=Path, default=ml_dir / "eval")
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))

    # Collect all prompts to encode in one fast offline batch
    all_texts: list[str] = []
    for p in suite["prompts"]:
        all_texts.append(p["prompt"])
    for cf in suite["counterfactual_pairs"]:
        all_texts.append(cf["base"])
        all_texts.append(cf["modified"])
    for n in suite["unseen_nudges"]:
        all_texts.append(n["prompt"])
    unique_texts = list(dict.fromkeys(all_texts))

    print(f"Encoding {len(unique_texts)} eval prompts + archetype index with {args.encoder} on {device} (CFG={args.guidance_scale}, sigma={args.noise_scale})...")
    prompt_embs = encode_texts_offline(unique_texts, device=device, model_name=args.encoder)
    prompt_to_emb = {t: prompt_embs[i] for i, t in enumerate(unique_texts)}
    arch_entries, arch_embs = build_archetype_index(device=device, model_name=args.encoder)

    # Load trained flow model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = CambiumFlowModel(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    anchors = load_golden_anchors()
    anchors_by_id = {a["id"]: a for a in anchors}
    z_start = anchors_by_id["cambium-botanical"]["vector"]
    z_start_t = torch.from_numpy(z_start).float().unsqueeze(0).to(device)

    print("Sampling 8,000 valid genomes for resolver reachability audit...")
    reach_pool = build_reachability_pool(n_samples=8000)

    prompt_results: list[dict[str, Any]] = []
    prompt_cards: list[tuple[dict[str, Any], ResolvedGenome]] = []
    total_traits = 0
    passed_traits = 0
    diagnosis_counts: dict[str, int] = {"PASS": 0, "RESOLVER_CEILING": 0, "MINILM_HIJACK": 0, "DATA_OR_FLOW": 0}

    for idx, item in enumerate(suite["prompts"]):
        emb_np = prompt_to_emb[item["prompt"]]
        emb_t = torch.from_numpy(emb_np).float().unsqueeze(0).to(device)
        neighbors = top_archetype_neighbors(emb_np, arch_entries, arch_embs, k=3)
        joint_reach, unreachable = check_reachability(item["traits"], reach_pool)

        # Evaluate 3 deterministic seeds (seed 0 rendered on contact sheet)
        seed0_res: ResolvedGenome | None = None
        seed0_traits: list[dict[str, Any]] = []
        seeds_passed = 0
        for s in range(3):
            gen = torch.Generator(device=device).manual_seed(1000 + idx * 17 + s)
            noise = torch.randn(1, GENOME_DIM, generator=gen, device=device) * args.noise_scale
            z_out_t, _ = model.sample(emb_t, z_start_t, noise=noise, steps=12, guidance_scale=args.guidance_scale)
            res = resolve_genome(z_out_t[0].cpu().numpy())
            t_res = []
            for tr in item["traits"]:
                ok, detail = check_trait(res, tr)
                t_res.append(
                    {
                        "label": tr["label"],
                        "metric": tr["metric"],
                        "expected_eq": tr.get("eq"),
                        "passed": ok,
                        "detail": detail,
                    }
                )
            if all(t["passed"] for t in t_res):
                seeds_passed += 1
            if s == 0:
                seed0_res = res
                seed0_traits = t_res

        assert seed0_res is not None
        diag = diagnose_failure(item, seed0_traits, joint_reach, unreachable, neighbors)
        diagnosis_counts[diag] = diagnosis_counts.get(diag, 0) + 1
        n_ok = sum(1 for t in seed0_traits if t["passed"])
        total_traits += len(seed0_traits)
        passed_traits += n_ok

        rec = {
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "passed": n_ok == len(seed0_traits),
            "diagnosis": diag,
            "traits_passed": n_ok,
            "traits_total": len(seed0_traits),
            "seeds_passed": seeds_passed,
            "resolver_joint_reachable": joint_reach,
            "resolver_unreachable_traits": unreachable,
            "minilm_neighbors": neighbors,
            "resolved_metrics": seed0_res.metrics,
            "traits": seed0_traits,
        }
        prompt_results.append(rec)
        prompt_cards.append((rec, seed0_res))

    cf_results = evaluate_counterfactuals(
        suite["counterfactual_pairs"], prompt_to_emb, model, z_start, device,
        guidance_scale=args.guidance_scale, noise_scale=args.noise_scale,
    )
    nudge_results = evaluate_unseen_nudges(
        suite["unseen_nudges"], prompt_to_emb, anchors_by_id, model, device,
        guidance_scale=args.guidance_scale, noise_scale=args.noise_scale,
    )

    prompts_passed = sum(1 for r in prompt_results if r["passed"])
    cf_passed = sum(1 for r in cf_results if r["passed"])
    nudges_passed = sum(1 for r in nudge_results if r["passed"])

    # Per-category breakdown
    cat_stats: dict[str, dict[str, int]] = {}
    for r in prompt_results:
        c = r["category"]
        cat_stats.setdefault(c, {"passed": 0, "total": 0})
        cat_stats[c]["total"] += 1
        if r["passed"]:
            cat_stats[c]["passed"] += 1

    report = {
        "tag": args.tag,
        "summary": {
            "prompts_passed": prompts_passed,
            "prompts_total": len(prompt_results),
            "traits_passed": passed_traits,
            "traits_total": total_traits,
            "traits_pass_rate": round(passed_traits / max(1, total_traits), 4),
            "counterfactuals_passed": cf_passed,
            "counterfactuals_total": len(cf_results),
            "nudges_passed": nudges_passed,
            "nudges_total": len(nudge_results),
            "diagnosis_counts": diagnosis_counts,
            "resolver_ceiling_count": diagnosis_counts.get("RESOLVER_CEILING", 0),
            "minilm_hijack_count": diagnosis_counts.get("MINILM_HIJACK", 0),
            "data_or_flow_count": diagnosis_counts.get("DATA_OR_FLOW", 0),
            "by_category": cat_stats,
        },
        "prompts": prompt_results,
        "counterfactuals": cf_results,
        "unseen_nudges": nudge_results,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / f"{args.tag}_report.json"
    html_path = args.out_dir / f"{args.tag}_contact_sheet.html"
    png_path = args.out_dir / f"{args.tag}_contact_sheet.png"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fonts_root = root_dir / "web" / "node_modules" / "@fontsource-variable"
    render_contact_sheet_html(report, prompt_cards, html_path, fonts_root)

    png_ok = False
    if not args.no_png:
        png_ok = render_png_with_chrome(html_path, png_path)

    print("\n=== CAMBIUM OOD EVAL SUMMARY ===")
    print(f"Prompts passed:      {prompts_passed}/{len(prompt_results)} ({passed_traits}/{total_traits} traits = {report['summary']['traits_pass_rate']:.1%})")
    print(f"Counterfactuals:     {cf_passed}/{len(cf_results)}")
    print(f"Unseen nudges:       {nudges_passed}/{len(nudge_results)}")
    print(f"Failure breakdown:   {diagnosis_counts}")
    print("By category:         " + ", ".join(f"{k}={v['passed']}/{v['total']}" for k, v in cat_stats.items()))
    print(f"Saved report:        {report_path}")
    print(f"Saved HTML sheet:    {html_path}")
    if png_ok:
        print(f"Saved PNG sheet:     {png_path}")
    elif not args.no_png:
        print("PNG render skipped/failed (open HTML directly or run outside sandbox).")

    print("\n--- Failing Prompts ---")
    for r in prompt_results:
        if not r["passed"]:
            fails = "; ".join(f"{t['label']} [{t['detail']}]" for t in r["traits"] if not t["passed"])
            nn0 = r["minilm_neighbors"][0]
            print(f"  [{r['diagnosis']:16s}] \"{r['prompt']}\" (MiniLM#1={nn0['arch_id']} {nn0['cosine']:.2f}) -> {fails}")

    print("\n--- Failing Counterfactuals ---")
    for cf in cf_results:
        if not cf["passed"]:
            fails = "; ".join(f"{c['label']} [{c['detail']}]" for c in cf["checks"] if not c["passed"])
            print(f"  [CF] \"{cf['base']}\" -> \"{cf['modified']}\" -> {fails}")

    print("\n--- Failing Unseen Nudges ---")
    for n in nudge_results:
        if not n["passed"]:
            print(f"  [NUDGE] \"{n['prompt']}\" on {n['anchor_id']} -> dirs={n['directions']} max_pres={n['max_preserved_drift']}")


if __name__ == "__main__":
    main()
