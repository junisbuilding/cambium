from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .genome import (
    KEY_TO_IDX,
    clamp,
    clamp_vector,
    deg_to_unit,
    shortest_angle_delta,
    unit_to_deg,
)


@dataclass(frozen=True)
class NudgeOp:
    id: str
    conflict_group: str
    phrases: tuple[str, ...]
    modifier_phrases: tuple[str, ...]  # phrasing when composing onto an archetype
    touched_keys: tuple[str, ...]
    apply_fn: Callable[[np.ndarray, np.random.Generator, float], np.ndarray]


def _shift_hue(vec: np.ndarray, cos_key: str, sin_key: str, target_deg: float, strength: float) -> None:
    ci, si = KEY_TO_IDX[cos_key], KEY_TO_IDX[sin_key]
    cur = unit_to_deg(float(vec[ci]), float(vec[si]))
    delta = shortest_angle_delta(cur, target_deg)
    c, s = deg_to_unit(cur + delta * strength)
    vec[ci], vec[si] = c, s


def _add(vec: np.ndarray, key: str, delta: float, lo: float = 0.0, hi: float = 1.0) -> None:
    i = KEY_TO_IDX[key]
    vec[i] = clamp(float(vec[i]) + delta, lo, hi)


def _set_toward(vec: np.ndarray, key: str, target: float, strength: float, lo: float = 0.0, hi: float = 1.0) -> None:
    i = KEY_TO_IDX[key]
    cur = float(vec[i])
    vec[i] = clamp(cur + (target - cur) * strength, lo, hi)


# --- Polarity & Ground ---

def _op_darker(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    p_idx = KEY_TO_IDX["polarity"]
    # Decisive dark mode snap (never land in mid-grey mud)
    if out[p_idx] > 0.5:
        out[p_idx] = float(rng.uniform(0.03, 0.12))
        out[KEY_TO_IDX["accent_lightness"]] = float(rng.uniform(0.66, 0.84))
    else:
        out[p_idx] = clamp(float(out[p_idx]) - 0.04 * s, 0.02, 0.14)
        _add(out, "ground_depth", 0.24 * s, 0.0, 1.0)
    return clamp_vector(out)


def _op_lighter(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    p_idx = KEY_TO_IDX["polarity"]
    if out[p_idx] < 0.5:
        out[p_idx] = float(rng.uniform(0.88, 0.97))
        if float(out[KEY_TO_IDX["accent_lightness"]]) > 0.62:
            out[KEY_TO_IDX["accent_lightness"]] = float(rng.uniform(0.42, 0.56))
    else:
        out[p_idx] = clamp(float(out[p_idx]) + 0.04 * s, 0.84, 0.99)
        _add(out, "ground_depth", 0.24 * s, 0.0, 1.0)
    return clamp_vector(out)


def _op_neon(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "accent_chroma", float(rng.uniform(0.88, 1.0)), clamp(0.92 * s, 0.78, 1.0))
    if float(out[KEY_TO_IDX["polarity"]]) < 0.5:
        _set_toward(out, "accent_lightness", float(rng.uniform(0.70, 0.86)), clamp(0.85 * s, 0.65, 1.0))
    else:
        _set_toward(out, "accent_lightness", float(rng.uniform(0.46, 0.56)), clamp(0.85 * s, 0.65, 1.0))
    # If starting accent was desaturated, pick a vivid neon hue (electric lime, cyan, magenta, acid yellow)
    if float(z[KEY_TO_IDX["accent_chroma"]]) < 0.35:
        neon_hues = (138.0, 198.0, 328.0, 108.0, 268.0)
        nh = neon_hues[int(rng.integers(0, len(neon_hues)))] + float(rng.uniform(-12.0, 12.0))
        _shift_hue(out, "accent_hue_cos", "accent_hue_sin", nh, 0.9)
    return clamp_vector(out)


def _op_pastel(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    # Pastel lives on airy tinted light grounds with high-lightness, gentle-chroma accent fills
    if float(out[KEY_TO_IDX["polarity"]]) < 0.5:
        out[KEY_TO_IDX["polarity"]] = float(rng.uniform(0.92, 0.98))
    _set_toward(out, "ground_depth", float(rng.uniform(0.46, 0.70)), clamp(0.80 * s, 0.65, 1.0))
    _set_toward(out, "bg_chroma", float(rng.uniform(0.72, 0.92)), clamp(0.94 * s, 0.85, 1.0))
    _set_toward(out, "accent_chroma", float(rng.uniform(0.36, 0.56)), clamp(0.88 * s, 0.75, 1.0))
    _set_toward(out, "accent_lightness", float(rng.uniform(0.84, 0.96)), clamp(0.94 * s, 0.82, 1.0))
    # If the starting ground had near-zero tint, pick a pleasant pastel hue sector
    if float(z[KEY_TO_IDX["bg_chroma"]]) < 0.16:
        pastel_hues = (346.0, 296.0, 162.0, 224.0, 46.0)
        bh = pastel_hues[int(rng.integers(0, len(pastel_hues)))] + float(rng.uniform(-14.0, 14.0))
        ah = (bh + float(rng.choice([-35.0, 0.0, 35.0, 145.0]))) % 360.0
        _shift_hue(out, "bg_hue_cos", "bg_hue_sin", bh, 0.92)
        _shift_hue(out, "accent_hue_cos", "accent_hue_sin", ah, 0.85)
    return clamp_vector(out)


def _op_softer_ground(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "ground_depth", -0.35 * s, 0.08, 0.96)
    _add(out, "bg_chroma", 0.12 * s, 0.0, 0.75)
    return clamp_vector(out)


# --- Temperature & Color ---

def _op_warmer(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    target_bg = float(rng.uniform(54.0, 80.0))
    target_ac = float(rng.uniform(32.0, 62.0))
    _shift_hue(out, "bg_hue_cos", "bg_hue_sin", target_bg, clamp(0.62 * s, 0.35, 0.88))
    _shift_hue(out, "accent_hue_cos", "accent_hue_sin", target_ac, clamp(0.55 * s, 0.3, 0.82))
    _add(out, "bg_chroma", 0.18 * s, 0.14, 0.72)
    return clamp_vector(out)


def _op_cooler(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    target_bg = float(rng.uniform(222.0, 260.0))
    target_ac = float(rng.uniform(205.0, 255.0))
    _shift_hue(out, "bg_hue_cos", "bg_hue_sin", target_bg, clamp(0.62 * s, 0.35, 0.88))
    _shift_hue(out, "accent_hue_cos", "accent_hue_sin", target_ac, clamp(0.55 * s, 0.3, 0.82))
    _add(out, "bg_chroma", 0.14 * s, 0.10, 0.72)
    return clamp_vector(out)


def _op_more_vivid(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "accent_chroma", 0.34 * s, 0.0, 1.0)
    _add(out, "bg_chroma", 0.14 * s, 0.0, 0.85)
    return clamp_vector(out)


def _op_quieter_muted(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "accent_chroma", -0.34 * s, 0.06, 1.0)
    _add(out, "bg_chroma", -0.22 * s, 0.04, 1.0)
    _add(out, "ornament_rules", -0.26 * s, 0.06, 1.0)
    _add(out, "motion_bounce", -0.26 * s, 0.0, 1.0)
    return clamp_vector(out)


def _op_monochrome(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "bg_chroma", 0.04, clamp(0.85 * s, 0.6, 1.0))
    _set_toward(out, "accent_chroma", 0.08, clamp(0.85 * s, 0.6, 1.0))
    _set_toward(out, "secondary_hue_shift", 0.0, clamp(0.85 * s, 0.6, 1.0), -1.0, 1.0)
    _set_toward(out, "accent_dominance", 0.14, clamp(0.85 * s, 0.6, 1.0))
    return clamp_vector(out)


def _make_accent_hue_op(
    target_deg: float,
    spread: float = 10.0,
    tint_bg: bool = False,
    pastel_fill: bool = False,
) -> Callable[[np.ndarray, np.random.Generator, float], np.ndarray]:
    def _fn(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
        out = z.copy()
        deg = target_deg + float(rng.uniform(-spread, spread))
        _shift_hue(out, "accent_hue_cos", "accent_hue_sin", deg, clamp(0.92 * s, 0.78, 1.0))
        if tint_bg:
            _shift_hue(out, "bg_hue_cos", "bg_hue_sin", deg, clamp(0.75 * s, 0.55, 0.95))
            bg_c_idx = KEY_TO_IDX["bg_chroma"]
            out[bg_c_idx] = clamp(max(float(out[bg_c_idx]), 0.42), 0.0, 0.88)
        idx = KEY_TO_IDX["accent_chroma"]
        if pastel_fill:
            out[idx] = clamp(float(rng.uniform(0.38, 0.58)), 0.0, 1.0)
            if float(out[KEY_TO_IDX["polarity"]]) > 0.5:
                out[KEY_TO_IDX["accent_lightness"]] = float(rng.uniform(0.80, 0.94))
        else:
            out[idx] = clamp(max(float(out[idx]), 0.64), 0.0, 0.96)
        return clamp_vector(out)
    return _fn


# --- Variable Typography ---

def _op_more_serif(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "voice_serif", 0.92, clamp(0.85 * s, 0.68, 1.0))
    _set_toward(out, "type_mono", 0.04, clamp(0.8 * s, 0.6, 1.0))
    _add(out, "ornament_rules", 0.16 * s)
    return clamp_vector(out)


def _op_more_mono(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "voice_serif", 0.06, clamp(0.88 * s, 0.72, 1.0))
    _set_toward(out, "type_mono", 0.94, clamp(0.88 * s, 0.72, 1.0))
    return clamp_vector(out)


def _op_more_sans(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "voice_serif", 0.08, clamp(0.88 * s, 0.72, 1.0))
    _set_toward(out, "type_mono", 0.05, clamp(0.85 * s, 0.65, 1.0))
    _add(out, "type_organic", -0.25 * s)
    return clamp_vector(out)


def _op_softer_playful(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "type_organic", 0.42 * s)
    _add(out, "radius", 0.36 * s)
    _add(out, "motion_bounce", 0.34 * s)
    return clamp_vector(out)


def _op_serious_refined(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "type_organic", -0.4 * s)
    _add(out, "display_weight", -0.26 * s, 0.08, 1.0)
    _add(out, "motion_bounce", -0.38 * s)
    return clamp_vector(out)


def _op_heavier_display(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "display_weight", 0.36 * s)
    _add(out, "type_scale", 0.18 * s)
    return clamp_vector(out)


def _op_delicate_display(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "display_weight", -0.38 * s, 0.06, 1.0)
    _add(out, "tracking_leading", 0.18 * s)
    return clamp_vector(out)


def _op_dramatic_scale(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "type_scale", 0.38 * s)
    return clamp_vector(out)


def _op_airy_leading(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "tracking_leading", 0.34 * s)
    return clamp_vector(out)


def _op_tight_tracking(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "tracking_leading", -0.34 * s)
    return clamp_vector(out)


# --- Geometry & Tactility ---

def _op_sharper_corners(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "radius", -0.48 * s)
    _add(out, "type_organic", -0.22 * s)
    return clamp_vector(out)


def _op_rounder_corners(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "radius", 0.44 * s)
    return clamp_vector(out)


def _op_more_brutalist(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "radius", 0.0, clamp(0.88 * s, 0.7, 1.0))
    _add(out, "border_weight", 0.44 * s)
    _add(out, "elevation", 0.42 * s)
    _add(out, "display_weight", 0.32 * s)
    _add(out, "type_organic", -0.38 * s)
    return clamp_vector(out)


def _op_heavier_borders(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "border_weight", 0.44 * s)
    return clamp_vector(out)


def _op_borderless(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "border_weight", 0.04, clamp(0.88 * s, 0.7, 1.0))
    return clamp_vector(out)


def _op_more_elevation(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "elevation", 0.44 * s)
    return clamp_vector(out)


def _op_flat_print(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "elevation", 0.0, clamp(0.9 * s, 0.72, 1.0))
    return clamp_vector(out)


def _op_more_grain(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "surface_grain", 0.42 * s)
    return clamp_vector(out)


def _op_less_grain(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "surface_grain", 0.03, clamp(0.88 * s, 0.7, 1.0))
    return clamp_vector(out)


def _op_more_ornament(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "ornament_rules", 0.4 * s)
    return clamp_vector(out)


def _op_less_ornament(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "ornament_rules", -0.44 * s)
    return clamp_vector(out)


# --- Layout & Rhythm ---

def _op_more_spacious(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "density", 0.34 * s)
    _add(out, "tracking_leading", 0.22 * s)
    return clamp_vector(out)


def _op_tighter_dense(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "density", -0.34 * s)
    _add(out, "tracking_leading", -0.22 * s)
    return clamp_vector(out)


def _op_narrower(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "measure", -0.36 * s)
    return clamp_vector(out)


def _op_wider(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "measure", 0.36 * s)
    return clamp_vector(out)


def _op_centered(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "alignment", 0.94, clamp(0.9 * s, 0.75, 1.0))
    return clamp_vector(out)


def _op_left_grid(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "alignment", 0.04, clamp(0.9 * s, 0.75, 1.0))
    return clamp_vector(out)


def _op_editorial_offset(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "alignment", 0.48, clamp(0.9 * s, 0.75, 1.0))
    return clamp_vector(out)


# --- Motion Physics ---

def _op_slower_motion(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "motion_tempo", -0.4 * s, 0.05, 1.0)
    _add(out, "motion_bounce", -0.22 * s)
    return clamp_vector(out)


def _op_snappier_motion(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "motion_tempo", 0.4 * s)
    return clamp_vector(out)


def _op_bouncier(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _add(out, "motion_bounce", 0.45 * s)
    return clamp_vector(out)


def _op_calmer_motion(z: np.ndarray, _rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "motion_bounce", 0.02, clamp(0.88 * s, 0.7, 1.0))
    _add(out, "motion_tempo", -0.22 * s, 0.08, 1.0)
    return clamp_vector(out)


# --- 33D Layout Structure, Variable Width, Pairing, Display Style, Surface Pattern, Material & Dominance ---

def _op_layout_single(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "layout_structure", float(rng.uniform(0.02, 0.14)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_layout_split(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "layout_structure", float(rng.uniform(0.54, 0.66)), clamp(0.94 * s, 0.82, 1.0))
    return clamp_vector(out)


def _op_layout_broadsheet(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "layout_structure", float(rng.uniform(0.84, 0.98)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_type_condensed(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "type_width", float(rng.uniform(0.04, 0.18)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_type_extended(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "type_width", float(rng.uniform(0.84, 0.98)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_type_normal_width(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "type_width", float(rng.uniform(0.46, 0.54)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_type_paired(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "type_contrast", float(rng.uniform(0.84, 0.98)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_type_unified(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "type_contrast", float(rng.uniform(0.02, 0.16)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_style_uppercase(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "display_style", float(rng.uniform(-0.98, -0.78)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_style_italic(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "display_style", float(rng.uniform(0.76, 0.96)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_style_sentence(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "display_style", float(rng.uniform(-0.08, 0.08)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_pattern_grid(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "surface_pattern", float(rng.uniform(-0.98, -0.76)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_pattern_wash(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "surface_pattern", float(rng.uniform(0.74, 0.96)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_pattern_flat(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "surface_pattern", float(rng.uniform(-0.05, 0.05)), clamp(0.92 * s, 0.78, 1.0), -1.0, 1.0)
    return clamp_vector(out)


def _op_card_flush(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "card_material", float(rng.uniform(0.02, 0.14)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_card_tonal(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "card_material", float(rng.uniform(0.46, 0.56)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_card_placard(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "card_material", float(rng.uniform(0.86, 0.98)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_accent_chromatic(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "accent_dominance", float(rng.uniform(0.84, 0.98)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


def _op_accent_whispered(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    _set_toward(out, "accent_dominance", float(rng.uniform(0.03, 0.15)), clamp(0.92 * s, 0.78, 1.0))
    return clamp_vector(out)


NUDGE_OPS: list[NudgeOp] = [
    NudgeOp(
        id="darker",
        conflict_group="polarity",
        phrases=(
            "darker",
            "switch to dark mode",
            "make it dark",
            "night mode",
            "dim the background to dark",
            "turn off the lights",
            "dark theme version",
            "go dark",
        ),
        modifier_phrases=("dark mode", "nocturnal dark", "dark charcoal", "in dark mode", "night edition", "dark theme", "dark"),
        touched_keys=("polarity", "ground_depth", "accent_lightness"),
        apply_fn=_op_darker,
    ),
    NudgeOp(
        id="lighter",
        conflict_group="polarity",
        phrases=(
            "lighter",
            "switch to light mode",
            "make it light",
            "brighter paper background",
            "daylight mode",
            "bring up the lights",
            "light theme version",
            "not dark",
        ),
        modifier_phrases=("light mode", "bright daylight", "clean white daytime", "daylight white", "crisp white", "sunlit morning", "clean corporate light", "on light paper"),
        touched_keys=("polarity", "ground_depth", "accent_lightness"),
        apply_fn=_op_lighter,
    ),
    NudgeOp(
        id="neon",
        conflict_group="color_quality",
        phrases=(
            "neon",
            "more neon",
            "make it neon",
            "electric neon accents",
            "fluorescent neon glow",
            "punchy neon colors",
        ),
        modifier_phrases=("neon", "electric neon", "fluorescent neon", "vivid neon"),
        touched_keys=("accent_chroma", "accent_lightness", "accent_hue_cos", "accent_hue_sin"),
        apply_fn=_op_neon,
    ),
    NudgeOp(
        id="pastel",
        conflict_group="color_quality",
        phrases=(
            "pastel",
            "more pastel",
            "make it pastel",
            "make it more pastel",
            "soft pastel palette",
            "airy chalky pastel colors",
            "gentle pastel tones",
        ),
        modifier_phrases=("pastel", "soft pastel", "airy pastel", "chalky pastel"),
        touched_keys=("polarity", "ground_depth", "bg_chroma", "accent_chroma", "accent_lightness", "bg_hue_cos", "bg_hue_sin", "accent_hue_cos", "accent_hue_sin"),
        apply_fn=_op_pastel,
    ),
    NudgeOp(
        id="softer_ground",
        conflict_group="ground",
        phrases=(
            "softer background",
            "less stark background",
            "gentler tinted paper",
            "not so harsh white or black",
            "mellow out the background contrast",
        ),
        modifier_phrases=("with softer muted ground", "on mellow tinted paper"),
        touched_keys=("ground_depth", "bg_chroma"),
        apply_fn=_op_softer_ground,
    ),
    NudgeOp(
        id="warmer",
        conflict_group="temperature",
        phrases=(
            "warmer",
            "warm it up",
            "make the colors warmer",
            "warmer tones",
            "lean warmer and cozier",
            "add warmth to the palette",
            "less cold, warmer hues",
            "slightly warmer paper and ink",
        ),
        modifier_phrases=("warmer", "with warm amber tones", "sun-warmed"),
        touched_keys=("bg_hue_cos", "bg_hue_sin", "accent_hue_cos", "accent_hue_sin", "bg_chroma"),
        apply_fn=_op_warmer,
    ),
    NudgeOp(
        id="cooler",
        conflict_group="temperature",
        phrases=(
            "cooler",
            "cool it down",
            "make the palette cooler",
            "more wintry blue tones",
            "lean colder and crisper",
            "less warm, cooler hues",
            "chilly slate tones",
        ),
        modifier_phrases=("cooler", "with icy slate hues", "crisp cool-toned"),
        touched_keys=("bg_hue_cos", "bg_hue_sin", "accent_hue_cos", "accent_hue_sin", "bg_chroma"),
        apply_fn=_op_cooler,
    ),
    NudgeOp(
        id="more_vivid",
        conflict_group="saturation",
        phrases=(
            "more vivid",
            "more colorful",
            "boost the saturation",
            "punchier accents",
            "make the colors pop more",
            "livelier brighter hues",
        ),
        modifier_phrases=("with punchier vivid accents", "high-saturation"),
        touched_keys=("accent_chroma", "bg_chroma"),
        apply_fn=_op_more_vivid,
    ),
    NudgeOp(
        id="quieter_muted",
        conflict_group="saturation",
        phrases=(
            "quieter",
            "quiet it down",
            "more muted and restrained",
            "dial back the neon",
            "less loud and colorful",
            "calm down the accents",
            "more subtle and understated",
        ),
        modifier_phrases=("quieter and muted", "understated subtle", "restrained"),
        touched_keys=("accent_chroma", "bg_chroma", "ornament_rules", "motion_bounce"),
        apply_fn=_op_quieter_muted,
    ),
    NudgeOp(
        id="monochrome",
        conflict_group="saturation",
        phrases=(
            "monochrome",
            "strip out the color",
            "make it grayscale",
            "black and white only",
            "desaturate everything",
            "no color accents",
        ),
        modifier_phrases=("monochrome", "monochrome black and white", "black and white", "grayscale", "achromatic", "stripped of color"),
        touched_keys=("bg_chroma", "accent_chroma", "secondary_hue_shift", "accent_dominance"),
        apply_fn=_op_monochrome,
    ),
    NudgeOp(
        id="accent_vermilion",
        conflict_group="accent_hue",
        phrases=("vermilion red accent", "shift accent to crimson red", "make the accent scarlet", "try a bold red accent", "blood red highlights"),
        modifier_phrases=("vermilion red", "crimson red", "blood red", "scarlet red", "red", "with crimson red accent"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(24.0, spread=9.0),
    ),
    NudgeOp(
        id="accent_orange_peach",
        conflict_group="accent_hue",
        phrases=("burnt orange accent", "warm peach terracotta highlights", "shift accent to tangerine orange", "apricot orange accent"),
        modifier_phrases=("peach", "warm apricot", "tangerine orange", "terracotta orange", "burnt orange", "coral orange"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(50.0, spread=10.0),
    ),
    NudgeOp(
        id="accent_gold",
        conflict_group="accent_hue",
        phrases=("amber gold accent", "shift accent to ochre gold", "warm brass yellow accent", "try golden highlights", "mustard yellow accent", "safety yellow accent"),
        modifier_phrases=("warm amber", "glowing amber", "amber", "mustard yellow", "safety yellow", "ochre yellow", "bright yellow", "golden brass", "with amber highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(80.0, spread=9.0),
    ),
    NudgeOp(
        id="accent_olive",
        conflict_group="accent_hue",
        phrases=("olive green accent", "muted olive drab highlights", "shift accent to moss khaki green", "earthy olive tones"),
        modifier_phrases=("olive green", "olive drab", "muted olive", "moss green", "khaki olive", "earthy olive"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(124.0, spread=12.0),
    ),
    NudgeOp(
        id="accent_green",
        conflict_group="accent_hue",
        phrases=("forest green accent", "shift accent to sage emerald", "botanical green highlights", "make accents mint green", "mint matcha green"),
        modifier_phrases=("forest green", "mint green", "mint matcha", "sage green", "emerald green", "botanical green", "with botanical green accent"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(152.0, spread=14.0),
    ),
    NudgeOp(
        id="accent_teal",
        conflict_group="accent_hue",
        phrases=("cyan teal accent", "shift accent to ocean turquoise", "try an electric cyan accent", "make accents teal"),
        modifier_phrases=("electric cyan", "cyan teal", "turquoise", "aqua cyan", "with cyan teal accent"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(198.0, spread=12.0),
    ),
    NudgeOp(
        id="accent_cobalt",
        conflict_group="accent_hue",
        phrases=("cobalt blue accent", "shift accent to navy indigo blue", "make the accent royal blue", "try cobalt highlights", "glacier blue palette", "sky blue accent"),
        modifier_phrases=("cobalt blue", "navy blue", "royal blue", "glacier blue", "icy blue", "baby blue", "sky blue", "deep blue", "with electric cobalt accent"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma", "bg_hue_cos", "bg_hue_sin", "bg_chroma"),
        apply_fn=_make_accent_hue_op(246.0, spread=14.0, tint_bg=True),
    ),
    NudgeOp(
        id="accent_violet",
        conflict_group="accent_hue",
        phrases=("violet purple accent", "shift accent to plum lavender", "try an ultraviolet accent", "make accents purple", "soft lavender lilac"),
        modifier_phrases=("purple", "violet", "lavender", "lilac violet", "ultraviolet purple", "with plum violet highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma", "bg_hue_cos", "bg_hue_sin", "bg_chroma"),
        apply_fn=_make_accent_hue_op(298.0, spread=12.0, tint_bg=True),
    ),
    NudgeOp(
        id="accent_coral",
        conflict_group="accent_hue",
        phrases=("hot pink accent", "coral pink accent", "shift accent to fluorescent magenta rose", "try a warm flamingo coral accent", "make accents pink", "blush rose pink"),
        modifier_phrases=("hot pink", "electric pink", "magenta pink", "blush pink", "strawberry pink", "coral pink", "dusty rose", "pink", "with rose pink highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma", "accent_lightness"),
        apply_fn=_make_accent_hue_op(346.0, spread=12.0, pastel_fill=False),
    ),
    NudgeOp(
        id="more_serif",
        conflict_group="voice",
        phrases=(
            "switch to serif",
            "more editorial serif typography",
            "give it a literary bookish font",
            "use Fraunces serif headings",
            "make the typography more magazine-like",
        ),
        modifier_phrases=("serif", "editorial serif", "with editorial serif typography", "serif bookish"),
        touched_keys=("voice_serif", "type_mono", "ornament_rules"),
        apply_fn=_op_more_serif,
    ),
    NudgeOp(
        id="more_mono",
        conflict_group="voice",
        phrases=(
            "switch to monospace",
            "make it monospace",
            "typewriter code font",
            "feel more like a terminal",
            "technical fixed-width typography",
        ),
        modifier_phrases=("monospace", "fixed-width monospace", "with technical monospace type", "monospace terminal"),
        touched_keys=("voice_serif", "type_mono"),
        apply_fn=_op_more_mono,
    ),
    NudgeOp(
        id="more_sans",
        conflict_group="voice",
        phrases=(
            "switch to clean sans-serif",
            "modernist sans typography",
            "drop the serif for crisp sans",
            "use clean geometric grotesque",
        ),
        modifier_phrases=("with clean modernist sans", "grotesque sans-serif"),
        touched_keys=("voice_serif", "type_mono", "type_organic"),
        apply_fn=_op_more_sans,
    ),
    NudgeOp(
        id="softer_playful",
        conflict_group="tone",
        phrases=(
            "less serious",
            "more playful",
            "softer and friendlier",
            "more organic and whimsical",
            "loosen it up, make it fun",
            "warmer handcrafted personality",
        ),
        modifier_phrases=("softer and more playful", "whimsical organic"),
        touched_keys=("type_organic", "radius", "motion_bounce"),
        apply_fn=_op_softer_playful,
    ),
    NudgeOp(
        id="serious_refined",
        conflict_group="tone",
        phrases=(
            "more serious",
            "more refined and formal",
            "less playful",
            "not so quirky",
            "make it crisp and buttoned-up",
            "more austere and dignified",
        ),
        modifier_phrases=("more refined and serious", "formal austere"),
        touched_keys=("type_organic", "display_weight", "motion_bounce"),
        apply_fn=_op_serious_refined,
    ),
    NudgeOp(
        id="heavier_display",
        conflict_group="weight",
        phrases=("heavier headlines", "bolder chunkier display type", "thicker stronger titles", "turn up the headline weight"),
        modifier_phrases=("with heavy bold headlines", "chunky display weight"),
        touched_keys=("display_weight", "type_scale"),
        apply_fn=_op_heavier_display,
    ),
    NudgeOp(
        id="delicate_display",
        conflict_group="weight",
        phrases=("lighter hairline headlines", "more delicate thin display type", "less heavy titles", "whisper-thin typography"),
        modifier_phrases=("with delicate hairline titles", "featherweight display type"),
        touched_keys=("display_weight", "tracking_leading"),
        apply_fn=_op_delicate_display,
    ),
    NudgeOp(
        id="dramatic_scale",
        conflict_group="scale",
        phrases=("bigger more dramatic headlines", "increase the type scale", "more poster-like title hierarchy", "more contrast in font sizes"),
        modifier_phrases=("with dramatic poster scale", "oversized display hierarchy"),
        touched_keys=("type_scale",),
        apply_fn=_op_dramatic_scale,
    ),
    NudgeOp(
        id="airy_leading",
        conflict_group="rhythm_type",
        phrases=("airier line spacing", "looser tracking and leading", "let the lines breathe more", "open up the typography"),
        modifier_phrases=("with airy open leading",),
        touched_keys=("tracking_leading",),
        apply_fn=_op_airy_leading,
    ),
    NudgeOp(
        id="tight_tracking",
        conflict_group="rhythm_type",
        phrases=("tighter tracking", "tighter poster typography", "pull the lines closer together", "more compact letter spacing"),
        modifier_phrases=("with tight poster tracking",),
        touched_keys=("tracking_leading",),
        apply_fn=_op_tight_tracking,
    ),
    NudgeOp(
        id="sharper_corners",
        conflict_group="radius",
        phrases=("sharper corners", "less rounded", "square off the edges", "razor sharp 0px corners", "not rounded"),
        modifier_phrases=("with razor sharp corners", "squared-off edges"),
        touched_keys=("radius", "type_organic"),
        apply_fn=_op_sharper_corners,
    ),
    NudgeOp(
        id="rounder_corners",
        conflict_group="radius",
        phrases=(
            "rounder corners",
            "more rounded pill shapes",
            "soften the corners",
            "soften sharp corners",
            "round off the sharp edges",
            "less sharp, rounder corners",
            "curvier gentler shapes",
        ),
        modifier_phrases=("soft rounded", "with soft rounded corners", "pill-like curves"),
        touched_keys=("radius",),
        apply_fn=_op_rounder_corners,
    ),
    NudgeOp(
        id="more_brutalist",
        conflict_group="brutalism",
        phrases=(
            "more brutalist",
            "make it raw and brutalist",
            "heavier ink borders and hard offset shadows",
            "sharper bolder punchier print style",
        ),
        modifier_phrases=("with a brutalist edge", "raw high-contrast brutalist"),
        touched_keys=("radius", "border_weight", "elevation", "display_weight", "type_organic"),
        apply_fn=_op_more_brutalist,
    ),
    NudgeOp(
        id="heavier_borders",
        conflict_group="borders",
        phrases=("heavier borders", "stronger ink rules", "add crisp structural outlines", "thicker dividing lines"),
        modifier_phrases=("with bold ink borders",),
        touched_keys=("border_weight",),
        apply_fn=_op_heavier_borders,
    ),
    NudgeOp(
        id="borderless",
        conflict_group="borders",
        phrases=("borderless", "remove the borders", "no harsh outlines", "pure tonal surfaces without lines"),
        modifier_phrases=("borderless", "with clean tonal surfaces"),
        touched_keys=("border_weight",),
        apply_fn=_op_borderless,
    ),
    NudgeOp(
        id="more_elevation",
        conflict_group="elevation",
        phrases=("more shadow and depth", "lift the cards off the page", "add stronger elevation", "more tactile depth"),
        modifier_phrases=("with deeper lifted elevation",),
        touched_keys=("elevation",),
        apply_fn=_op_more_elevation,
    ),
    NudgeOp(
        id="flat_print",
        conflict_group="elevation",
        phrases=("flat print", "remove shadows", "no drop shadows", "completely flat matte ink on paper"),
        modifier_phrases=("completely flat with no shadows",),
        touched_keys=("elevation",),
        apply_fn=_op_flat_print,
    ),
    NudgeOp(
        id="more_grain",
        conflict_group="grain",
        phrases=("more paper grain", "add tactile film texture", "rougher analog surface", "more grainy vintage feel"),
        modifier_phrases=("with tactile analog grain", "textured paper", "sepia archival paper", "aged vintage paper"),
        touched_keys=("surface_grain",),
        apply_fn=_op_more_grain,
    ),
    NudgeOp(
        id="less_grain",
        conflict_group="grain",
        phrases=("smoother surface", "remove the grain", "clean digital glass finish", "no paper noise"),
        modifier_phrases=("smooth digital finish",),
        touched_keys=("surface_grain",),
        apply_fn=_op_less_grain,
    ),
    NudgeOp(
        id="more_ornament",
        conflict_group="ornament",
        phrases=("more editorial ornaments", "prominent drop caps and dividers", "add bookish flourishes and rules"),
        modifier_phrases=("with prominent drop caps and editorial rules",),
        touched_keys=("ornament_rules",),
        apply_fn=_op_more_ornament,
    ),
    NudgeOp(
        id="less_ornament",
        conflict_group="ornament",
        phrases=("strip away the ornaments", "remove drop caps and decorative rules", "bare minimal uncluttered flow"),
        modifier_phrases=("bare without ornament",),
        touched_keys=("ornament_rules",),
        apply_fn=_op_less_ornament,
    ),
    NudgeOp(
        id="more_spacious",
        conflict_group="density",
        phrases=(
            "more spacious",
            "more whitespace",
            "give it room to breathe",
            "more breathable",
            "a bit more breathable and airy",
            "museum gallery spacing",
            "less cramped, airier layout",
            "open up the margins",
        ),
        modifier_phrases=("with generous gallery whitespace", "spacious airy"),
        touched_keys=("density", "tracking_leading"),
        apply_fn=_op_more_spacious,
    ),
    NudgeOp(
        id="tighter_dense",
        conflict_group="density",
        phrases=(
            "tighter",
            "more compact and dense",
            "information-dense layout",
            "reduce the whitespace",
            "tighten the spacing",
            "more utilitarian compact rhythm",
        ),
        modifier_phrases=("dense", "compact dense", "compact information-dense", "tighter utilitarian"),
        touched_keys=("density", "tracking_leading"),
        apply_fn=_op_tighter_dense,
    ),
    NudgeOp(
        id="narrower",
        conflict_group="measure",
        phrases=("narrower column", "poetic narrow measure", "make the reading column slimmer", "tighter line width"),
        modifier_phrases=("in a narrow poetic column",),
        touched_keys=("measure",),
        apply_fn=_op_narrower,
    ),
    NudgeOp(
        id="wider",
        conflict_group="measure",
        phrases=("wider column", "broader editorial spread", "widen the text measure", "use more horizontal width"),
        modifier_phrases=("across a wide editorial spread",),
        touched_keys=("measure",),
        apply_fn=_op_wider,
    ),
    NudgeOp(
        id="centered",
        conflict_group="alignment",
        phrases=(
            "center everything",
            "center the layout",
            "centered alignment",
            "make it centered",
            "center the text and headings",
            "ceremonial symmetrical layout",
            "align to center",
        ),
        modifier_phrases=("centered ceremonially", "symmetrically centered"),
        touched_keys=("alignment",),
        apply_fn=_op_centered,
    ),
    NudgeOp(
        id="left_grid",
        conflict_group="alignment",
        phrases=(
            "align left",
            "left align the layout",
            "strict left grid",
            "flush left modernist alignment",
            "stop centering, left align",
            "push everything to the left",
        ),
        modifier_phrases=("flush-left grid aligned",),
        touched_keys=("alignment",),
        apply_fn=_op_left_grid,
    ),
    NudgeOp(
        id="editorial_offset",
        conflict_group="alignment",
        phrases=("asymmetric editorial offset", "staggered essay indentation", "offset book margin alignment"),
        modifier_phrases=("with asymmetric editorial offset",),
        touched_keys=("alignment",),
        apply_fn=_op_editorial_offset,
    ),
    NudgeOp(
        id="slower_motion",
        conflict_group="motion_tempo",
        phrases=(
            "slower transitions",
            "slow down the motion",
            "slower calmer springs",
            "meditative liquid drift",
            "make animations slower",
            "languid dreamy pace",
        ),
        modifier_phrases=("with slow meditative motion",),
        touched_keys=("motion_tempo", "motion_bounce"),
        apply_fn=_op_slower_motion,
    ),
    NudgeOp(
        id="snappier_motion",
        conflict_group="motion_tempo",
        phrases=(
            "snappier motion",
            "speed up the motion",
            "faster crisp mechanical response",
            "speed up the springs",
            "make transitions faster",
            "instant zippy feel",
        ),
        modifier_phrases=("with crisp snappy motion",),
        touched_keys=("motion_tempo",),
        apply_fn=_op_snappier_motion,
    ),
    NudgeOp(
        id="bouncier",
        conflict_group="motion_bounce",
        phrases=("more bouncy", "elastic springy physics", "add playful overshoot to motion"),
        modifier_phrases=("with lively bouncy springs",),
        touched_keys=("motion_bounce",),
        apply_fn=_op_bouncier,
    ),
    NudgeOp(
        id="calmer_motion",
        conflict_group="motion_bounce",
        phrases=("less bouncy", "calm overdamped settle", "no spring overshoot", "serene steady motion"),
        modifier_phrases=("with calm zero-overshoot settle",),
        touched_keys=("motion_bounce", "motion_tempo"),
        apply_fn=_op_calmer_motion,
    ),
    # --- 33D Architecture, Typography Width/Contrast/Style, Surface Pattern, Card Material & Accent Dominance ---
    NudgeOp(
        id="layout_single",
        conflict_group="layout_structure",
        phrases=(
            "single column",
            "switch to single column",
            "one-column monograph layout",
            "collapse back to a single reading column",
            "simple single column page",
        ),
        modifier_phrases=("single-column", "one-column monograph", "single column"),
        touched_keys=("layout_structure",),
        apply_fn=_op_layout_single,
    ),
    NudgeOp(
        id="layout_split",
        conflict_group="layout_structure",
        phrases=(
            "switch to two-column",
            "two-column editorial spread",
            "asymmetric two-column layout",
            "split into two columns",
            "magazine spread two columns",
        ),
        modifier_phrases=("two-column spread", "two-column", "split two-column", "asymmetric two-column"),
        touched_keys=("layout_structure",),
        apply_fn=_op_layout_split,
    ),
    NudgeOp(
        id="layout_broadsheet",
        conflict_group="layout_structure",
        phrases=(
            "broadsheet grid",
            "switch to a Swiss broadsheet grid",
            "multi-column newspaper broadsheet",
            "structured multi-column Swiss grid",
            "multi-column broadsheet layout",
        ),
        modifier_phrases=("broadsheet grid", "multi-column broadsheet", "Swiss broadsheet", "multi-column Swiss grid"),
        touched_keys=("layout_structure",),
        apply_fn=_op_layout_broadsheet,
    ),
    NudgeOp(
        id="type_condensed",
        conflict_group="type_width",
        phrases=(
            "condensed headlines",
            "make headlines condensed",
            "narrow compressed display type",
            "tall condensed grotesque lettering",
            "tighten the font width to condensed",
            "compressed narrow display font",
        ),
        modifier_phrases=("condensed", "narrow condensed", "tall condensed grotesque", "compressed narrow"),
        touched_keys=("type_width",),
        apply_fn=_op_type_condensed,
    ),
    NudgeOp(
        id="type_extended",
        conflict_group="type_width",
        phrases=(
            "extended wide type",
            "wide extended headlines",
            "stretch the display type wider",
            "ultra-wide expanded grotesque",
            "wide horizontal display typography",
            "make the headings wide and extended",
        ),
        modifier_phrases=("extended wide", "ultra-wide extended", "wide stretched", "expanded wide"),
        touched_keys=("type_width",),
        apply_fn=_op_type_extended,
    ),
    NudgeOp(
        id="type_normal_width",
        conflict_group="type_width",
        phrases=(
            "normal width type",
            "reset font width to standard",
            "standard proportional width headlines",
        ),
        modifier_phrases=("standard-width",),
        touched_keys=("type_width",),
        apply_fn=_op_type_normal_width,
    ),
    NudgeOp(
        id="type_paired",
        conflict_group="type_contrast",
        phrases=(
            "pair serif and sans",
            "use contrasting display and body fonts",
            "paired editorial typography",
            "mix serif headlines with clean sans body",
            "contrast the heading and body typefaces",
            "add display-to-body font contrast",
        ),
        modifier_phrases=("paired serif and sans", "contrasting display and body", "paired contrasting", "mixing serif and sans"),
        touched_keys=("type_contrast",),
        apply_fn=_op_type_paired,
    ),
    NudgeOp(
        id="type_unified",
        conflict_group="type_contrast",
        phrases=(
            "unified single font",
            "one font family throughout",
            "match display and body font voice",
            "single unified typeface across the page",
            "drop the font pairing, keep one voice",
        ),
        modifier_phrases=("unified single-font", "single-voice", "one-typeface unified"),
        touched_keys=("type_contrast",),
        apply_fn=_op_type_unified,
    ),
    NudgeOp(
        id="style_uppercase",
        conflict_group="display_style",
        phrases=(
            "uppercase headings",
            "all caps headlines",
            "make titles uppercase",
            "tracked architectural uppercase display",
            "switch headlines to all caps",
            "capitalized poster headings",
        ),
        modifier_phrases=("uppercase", "all-caps", "tracked uppercase", "capitalized"),
        touched_keys=("display_style",),
        apply_fn=_op_style_uppercase,
    ),
    NudgeOp(
        id="style_italic",
        conflict_group="display_style",
        phrases=(
            "italic display",
            "make headlines italic",
            "expressive italic titles",
            "slanted cursive display typography",
            "switch headings to italic",
            "use italic serif display",
        ),
        modifier_phrases=("italic", "expressive italic", "slanted italic", "cursive italic"),
        touched_keys=("display_style",),
        apply_fn=_op_style_italic,
    ),
    NudgeOp(
        id="style_sentence",
        conflict_group="display_style",
        phrases=(
            "normal sentence case",
            "upright mixed case headings",
            "remove all-caps and italic from headlines",
        ),
        modifier_phrases=("upright sentence-case",),
        touched_keys=("display_style",),
        apply_fn=_op_style_sentence,
    ),
    NudgeOp(
        id="pattern_grid",
        conflict_group="surface_pattern",
        phrases=(
            "add blueprint grid",
            "architectural drafting grid background",
            "graph paper grid lines",
            "put a technical drafting grid behind the page",
            "drafting grid pattern",
            "add subtle engineering grid lines",
        ),
        modifier_phrases=("drafting grid", "graph-paper grid", "millimeter grid", "with architectural drafting grid"),
        touched_keys=("surface_pattern",),
        apply_fn=_op_pattern_grid,
    ),
    NudgeOp(
        id="pattern_wash",
        conflict_group="surface_pattern",
        phrases=(
            "soft studio vignette",
            "add tonal atmospheric wash",
            "subtle spotlight vignette backdrop",
            "warm ambient gradient wash on background",
            "studio lighting vignette background",
            "tonal spotlight wash",
        ),
        modifier_phrases=("studio vignette", "tonal wash", "atmospheric spotlight wash", "with soft studio vignette"),
        touched_keys=("surface_pattern",),
        apply_fn=_op_pattern_wash,
    ),
    NudgeOp(
        id="pattern_flat",
        conflict_group="surface_pattern",
        phrases=(
            "clean flat background",
            "remove background grid and vignette",
            "pure solid flat surface",
            "no background pattern",
        ),
        modifier_phrases=("clean flat", "clean solid", "flat unpatterned"),
        touched_keys=("surface_pattern",),
        apply_fn=_op_pattern_flat,
    ),
    NudgeOp(
        id="card_flush",
        conflict_group="card_material",
        phrases=(
            "flush editorial card",
            "unboxed rule-bound editorial sections",
            "remove card boxes, flush to the page",
            "flat unboxed flush layout",
            "open flush editorial rules instead of cards",
        ),
        modifier_phrases=("unboxed flush", "flush editorial", "flush rule-bound", "unboxed borderless"),
        touched_keys=("card_material",),
        apply_fn=_op_card_flush,
    ),
    NudgeOp(
        id="card_tonal",
        conflict_group="card_material",
        phrases=(
            "tonal elevated sheet",
            "soft tonal card surfaces",
            "standard subtle tonal cards",
        ),
        modifier_phrases=("tonal sheet",),
        touched_keys=("card_material",),
        apply_fn=_op_card_tonal,
    ),
    NudgeOp(
        id="card_placard",
        conflict_group="card_material",
        phrases=(
            "framed placard",
            "architectural bordered placard cards",
            "add exhibition placard header bands",
            "boxed framed placard modules",
            "make cards look like museum wall placards",
        ),
        modifier_phrases=("framed placard", "exhibition placard", "boxed architectural placard", "framed plaque"),
        touched_keys=("card_material",),
        apply_fn=_op_card_placard,
    ),
    NudgeOp(
        id="accent_chromatic",
        conflict_group="accent_dominance",
        phrases=(
            "bold chromatic rules",
            "strong accent color framing",
            "poster-level chromatic dominance",
            "use accent color boldly across dividers and headers",
            "crank up chromatic accent framing",
            "strong colorful poster rules",
        ),
        modifier_phrases=("bold chromatic framing", "chromatic poster rules", "with strong accent framing", "bold chromatic"),
        touched_keys=("accent_dominance",),
        apply_fn=_op_accent_chromatic,
    ),
    NudgeOp(
        id="accent_whispered",
        conflict_group="accent_dominance",
        phrases=(
            "whispered accent",
            "minimal CTA-only accent",
            "restrained quiet accent presence",
            "keep accent color subtle and whispered",
            "understated accent only on primary actions",
            "quiet restrained accent framing",
        ),
        modifier_phrases=("whispered minimal accent", "understated quiet accent", "whispered accent", "with restrained CTA-only accent"),
        touched_keys=("accent_dominance",),
        apply_fn=_op_accent_whispered,
    ),
]

NUDGE_BY_ID: dict[str, NudgeOp] = {op.id: op for op in NUDGE_OPS}
