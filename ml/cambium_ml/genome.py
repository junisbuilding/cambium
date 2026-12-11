from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT_DIR / "schema" / "genome.json"
ANCHORS_PATH = ROOT_DIR / "schema" / "anchors.json"

with SCHEMA_PATH.open("r", encoding="utf-8") as _f:
    GENOME_SCHEMA: dict[str, Any] = json.load(_f)

GENOME_DIM: int = int(GENOME_SCHEMA["dimensions"])
GENOME_KEYS: list[str] = [field["name"] for field in GENOME_SCHEMA["fields"]]
KEY_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(GENOME_KEYS)}
FIELD_RANGES: list[tuple[float, float]] = [
    (float(field["range"][0]), float(field["range"][1]))
    for field in GENOME_SCHEMA["fields"]
]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def deg_to_unit(deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return math.cos(rad), math.sin(rad)


def unit_to_deg(cos_v: float, sin_v: float) -> float:
    if abs(cos_v) < 1e-6 and abs(sin_v) < 1e-6:
        return 0.0
    return (math.degrees(math.atan2(sin_v, cos_v)) + 360.0) % 360.0


def shortest_angle_delta(from_deg: float, to_deg: float) -> float:
    return ((to_deg - from_deg) % 360.0 + 540.0) % 360.0 - 180.0


def lerp_angle(a_deg: float, b_deg: float, t: float) -> float:
    return (a_deg + shortest_angle_delta(a_deg, b_deg) * t) % 360.0


def normalize_unit(cos_v: float, sin_v: float) -> tuple[float, float]:
    length = math.hypot(cos_v, sin_v)
    if length < 1e-6:
        return 1.0, 0.0
    return cos_v / length, sin_v / length


NEUTRAL_DEFAULTS: dict[str, float] = {
    "layout_structure": 0.08,
    "type_width": 0.5,
    "type_contrast": 0.25,
    "display_style": 0.0,
    "surface_pattern": 0.0,
    "card_material": 0.5,
    "accent_dominance": 0.45,
}


def friendly_to_vector(d: dict[str, float]) -> np.ndarray:
    """Pack a friendly dict (with bg_hue_deg / accent_hue_deg) into a GENOME_DIM-float vector."""
    vec = np.zeros(GENOME_DIM, dtype=np.float32)
    bg_cos, bg_sin = deg_to_unit(d["bg_hue_deg"])
    ac_cos, ac_sin = deg_to_unit(d["accent_hue_deg"])
    expanded = dict(d)
    expanded["bg_hue_cos"] = bg_cos
    expanded["bg_hue_sin"] = bg_sin
    expanded["accent_hue_cos"] = ac_cos
    expanded["accent_hue_sin"] = ac_sin
    for i, key in enumerate(GENOME_KEYS):
        if key in expanded:
            vec[i] = float(expanded[key])
        elif key in NEUTRAL_DEFAULTS:
            vec[i] = NEUTRAL_DEFAULTS[key]
        else:
            raise KeyError(f"Missing required genome key: {key}")
    return clamp_vector(vec)


def clamp_vector(vec: np.ndarray) -> np.ndarray:
    """Enforce schema ranges and unit-circle normalization for hue pairs."""
    out = np.array(vec, dtype=np.float32, copy=True)
    for i, (lo, hi) in enumerate(FIELD_RANGES):
        out[i] = clamp(float(out[i]), lo, hi)
    bg_c, bg_s = normalize_unit(float(out[KEY_TO_IDX["bg_hue_cos"]]), float(out[KEY_TO_IDX["bg_hue_sin"]]))
    ac_c, ac_s = normalize_unit(float(out[KEY_TO_IDX["accent_hue_cos"]]), float(out[KEY_TO_IDX["accent_hue_sin"]]))
    out[KEY_TO_IDX["bg_hue_cos"]] = bg_c
    out[KEY_TO_IDX["bg_hue_sin"]] = bg_s
    out[KEY_TO_IDX["accent_hue_cos"]] = ac_c
    out[KEY_TO_IDX["accent_hue_sin"]] = ac_s
    return out


def vector_to_friendly(vec: np.ndarray) -> dict[str, float]:
    v = clamp_vector(vec)
    out = {key: float(v[i]) for i, key in enumerate(GENOME_KEYS)}
    out["bg_hue_deg"] = unit_to_deg(out.pop("bg_hue_cos"), out.pop("bg_hue_sin"))
    out["accent_hue_deg"] = unit_to_deg(out.pop("accent_hue_cos"), out.pop("accent_hue_sin"))
    return out


def blend_vectors(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Perceptually smooth blend across scalar axes + shortest-arc circular hues."""
    out = (1.0 - t) * a + t * b
    bg_a = unit_to_deg(float(a[KEY_TO_IDX["bg_hue_cos"]]), float(a[KEY_TO_IDX["bg_hue_sin"]]))
    bg_b = unit_to_deg(float(b[KEY_TO_IDX["bg_hue_cos"]]), float(b[KEY_TO_IDX["bg_hue_sin"]]))
    ac_a = unit_to_deg(float(a[KEY_TO_IDX["accent_hue_cos"]]), float(a[KEY_TO_IDX["accent_hue_sin"]]))
    ac_b = unit_to_deg(float(b[KEY_TO_IDX["accent_hue_cos"]]), float(b[KEY_TO_IDX["accent_hue_sin"]]))
    out[KEY_TO_IDX["bg_hue_cos"]], out[KEY_TO_IDX["bg_hue_sin"]] = deg_to_unit(lerp_angle(bg_a, bg_b, t))
    out[KEY_TO_IDX["accent_hue_cos"]], out[KEY_TO_IDX["accent_hue_sin"]] = deg_to_unit(lerp_angle(ac_a, ac_b, t))
    return clamp_vector(out)


def load_golden_anchors() -> list[dict[str, Any]]:
    with ANCHORS_PATH.open("r", encoding="utf-8") as f:
        anchors = json.load(f)
    for a in anchors:
        a["vector"] = friendly_to_vector(a["genome"])
    return anchors


# --- Perceptual OKLCH & WCAG Contrast Audit (mirrors web/src/engine/oklch.ts) ---

def _oklch_to_linear_srgb(l: float, c: float, h_deg: float) -> tuple[float, float, float]:
    hr = math.radians(h_deg)
    a = c * math.cos(hr)
    b = c * math.sin(hr)
    l_ = l + 0.3963377774 * a + 0.2158037573 * b
    m_ = l - 0.1055613458 * a - 0.0638541728 * b
    s_ = l - 0.0894841775 * a - 1.2914855480 * b
    ll = l_ * l_ * l_
    mm = m_ * m_ * m_
    ss = s_ * s_ * s_
    return (
        +4.0767416621 * ll - 3.3077115913 * mm + 0.2309699292 * ss,
        -1.2684380046 * ll + 2.6097574011 * mm - 0.3413193965 * ss,
        -0.0041960863 * ll - 0.7034186147 * mm + 1.7076147010 * ss,
    )


def _in_srgb(r: float, g: float, b: float, eps: float = 1e-4) -> bool:
    return (-eps <= r <= 1.0 + eps) and (-eps <= g <= 1.0 + eps) and (-eps <= b <= 1.0 + eps)


def gamut_map_oklch(l: float, c: float, h_deg: float) -> tuple[float, float, float]:
    l = clamp(l, 0.0, 1.0)
    h = (h_deg % 360.0 + 360.0) % 360.0
    c = max(0.0, c)
    if l <= 0.0005 or l >= 0.9995 or c <= 0.0001:
        return (l, 0.0, h)
    if _in_srgb(*_oklch_to_linear_srgb(l, c, h)):
        return (l, c, h)
    lo, hi = 0.0, c
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if _in_srgb(*_oklch_to_linear_srgb(l, mid, h)):
            lo = mid
        else:
            hi = mid
    return (l, lo, h)


def relative_luminance(l: float, c: float, h_deg: float) -> float:
    ml, mc, mh = gamut_map_oklch(l, c, h_deg)
    r, g, b = _oklch_to_linear_srgb(ml, mc, mh)
    return 0.2126 * clamp(r, 0.0, 1.0) + 0.7152 * clamp(g, 0.0, 1.0) + 0.0722 * clamp(b, 0.0, 1.0)


def contrast_ratio(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    l1 = relative_luminance(*c1)
    l2 = relative_luminance(*c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def audit_vector_perceptual(vec: np.ndarray) -> dict[str, float | bool]:
    """Quick perceptual audit matching resolver.ts polarity/ground/chroma bounds."""
    v = clamp_vector(vec)
    p = float(v[KEY_TO_IDX["polarity"]])
    gd = float(v[KEY_TO_IDX["ground_depth"]])
    bg_h = unit_to_deg(float(v[KEY_TO_IDX["bg_hue_cos"]]), float(v[KEY_TO_IDX["bg_hue_sin"]]))
    bg_l = (1.0 - p) * (0.22 + (0.115 - 0.22) * gd) + p * (0.905 + (0.985 - 0.905) * gd)
    max_bg_c = 0.055 if bg_l < 0.5 else 0.048
    bg_c = float(v[KEY_TO_IDX["bg_chroma"]]) * max_bg_c
    bg = gamut_map_oklch(bg_l, bg_c, bg_h)
    is_dark = bg_l < 0.54
    extreme_ink = (0.98, 0.0, bg_h) if is_dark else (0.08, 0.0, bg_h)
    max_ink_contrast = contrast_ratio(bg, extreme_ink)
    return {
        "bg_l": bg_l,
        "is_dark": is_dark,
        "max_ink_contrast": max_ink_contrast,
        "in_mid_grey_mud": 0.34 < bg_l < 0.74,
        "finite": bool(np.all(np.isfinite(v))),
    }
