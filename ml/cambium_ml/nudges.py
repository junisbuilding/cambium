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
    else:
        out[p_idx] = clamp(float(out[p_idx]) - 0.04 * s, 0.02, 0.14)
        _add(out, "ground_depth", 0.24 * s, 0.0, 1.0)
    return clamp_vector(out)


def _op_lighter(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
    out = z.copy()
    p_idx = KEY_TO_IDX["polarity"]
    if out[p_idx] < 0.5:
        out[p_idx] = float(rng.uniform(0.88, 0.97))
    else:
        out[p_idx] = clamp(float(out[p_idx]) + 0.04 * s, 0.84, 0.99)
        _add(out, "ground_depth", 0.24 * s, 0.0, 1.0)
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
    return clamp_vector(out)


def _make_accent_hue_op(target_deg: float, spread: float = 10.0) -> Callable[[np.ndarray, np.random.Generator, float], np.ndarray]:
    def _fn(z: np.ndarray, rng: np.random.Generator, s: float) -> np.ndarray:
        out = z.copy()
        deg = target_deg + float(rng.uniform(-spread, spread))
        _shift_hue(out, "accent_hue_cos", "accent_hue_sin", deg, clamp(0.86 * s, 0.68, 1.0))
        idx = KEY_TO_IDX["accent_chroma"]
        out[idx] = clamp(max(float(out[idx]), 0.62), 0.0, 0.96)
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
        modifier_phrases=("dark mode", "nocturnal dark", "in dark mode", "night edition"),
        touched_keys=("polarity", "ground_depth"),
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
        modifier_phrases=("light mode", "bright daylight", "on light paper", "daytime edition"),
        touched_keys=("polarity", "ground_depth"),
        apply_fn=_op_lighter,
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
        modifier_phrases=("monochrome", "grayscale", "stripped of color"),
        touched_keys=("bg_chroma", "accent_chroma", "secondary_hue_shift"),
        apply_fn=_op_monochrome,
    ),
    NudgeOp(
        id="accent_vermilion",
        conflict_group="accent_hue",
        phrases=("vermilion red accent", "shift accent to crimson red", "make the accent scarlet", "try a bold red accent"),
        modifier_phrases=("with vermilion red accent", "with crimson highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(26.0),
    ),
    NudgeOp(
        id="accent_gold",
        conflict_group="accent_hue",
        phrases=("amber gold accent", "shift accent to ochre gold", "warm brass yellow accent", "try golden highlights"),
        modifier_phrases=("with antique gold accent", "with amber highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(78.0),
    ),
    NudgeOp(
        id="accent_green",
        conflict_group="accent_hue",
        phrases=("forest green accent", "shift accent to sage emerald", "botanical green highlights", "make accents moss green"),
        modifier_phrases=("with botanical green accent", "with emerald moss highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(148.0),
    ),
    NudgeOp(
        id="accent_teal",
        conflict_group="accent_hue",
        phrases=("cyan teal accent", "shift accent to ocean turquoise", "try an electric cyan accent", "make accents teal"),
        modifier_phrases=("with cyan teal accent", "with turquoise highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(198.0),
    ),
    NudgeOp(
        id="accent_cobalt",
        conflict_group="accent_hue",
        phrases=("cobalt blue accent", "shift accent to electric indigo blue", "make the accent royal blue", "try cobalt highlights"),
        modifier_phrases=("with electric cobalt accent", "with deep blue highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(258.0),
    ),
    NudgeOp(
        id="accent_violet",
        conflict_group="accent_hue",
        phrases=("violet purple accent", "shift accent to plum lavender", "try an ultraviolet accent", "make accents purple"),
        modifier_phrases=("with ultraviolet accent", "with plum violet highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(302.0),
    ),
    NudgeOp(
        id="accent_coral",
        conflict_group="accent_hue",
        phrases=("coral pink accent", "shift accent to fluorescent magenta rose", "try a warm flamingo coral accent", "make accents pink"),
        modifier_phrases=("with coral magenta accent", "with rose pink highlights"),
        touched_keys=("accent_hue_cos", "accent_hue_sin", "accent_chroma"),
        apply_fn=_make_accent_hue_op(352.0),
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
        modifier_phrases=("with editorial serif typography", "serif bookish"),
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
        modifier_phrases=("with technical monospace type", "monospace terminal"),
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
        phrases=("rounder corners", "more rounded pill shapes", "soften the corners", "curvier gentler shapes"),
        modifier_phrases=("with soft rounded corners", "pill-like curves"),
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
        modifier_phrases=("with tactile analog grain", "textured paper"),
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
        modifier_phrases=("compact information-dense", "tighter utilitarian"),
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
]

NUDGE_BY_ID: dict[str, NudgeOp] = {op.id: op for op in NUDGE_OPS}
