from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .genome import (
    KEY_TO_IDX,
    clamp,
    clamp_vector,
    contrast_ratio,
    gamut_map_oklch,
    relative_luminance,
    unit_to_deg,
    _oklch_to_linear_srgb,
)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def linear_to_gamma(c: float) -> float:
    v = clamp(c, 0.0, 1.0)
    return 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055


def oklch_to_hex(color: tuple[float, float, float]) -> str:
    m = gamut_map_oklch(*color)
    lr, lg, lb = _oklch_to_linear_srgb(*m)
    r = round(clamp(linear_to_gamma(lr), 0.0, 1.0) * 255)
    g = round(clamp(linear_to_gamma(lg), 0.0, 1.0) * 255)
    b = round(clamp(linear_to_gamma(lb), 0.0, 1.0) * 255)
    return f"#{r:02x}{g:02x}{b:02x}"


def format_oklch(color: tuple[float, float, float], alpha: float | None = None) -> str:
    l, c, h = gamut_map_oklch(*color)
    l_pct = f"{l * 100.0:.2f}"
    c_val = f"{c:.4f}"
    h_val = f"{h:.1f}"
    if alpha is not None and alpha < 0.999:
        return f"oklch({l_pct}% {c_val} {h_val} / {clamp(alpha, 0.0, 1.0):.3f})"
    return f"oklch({l_pct}% {c_val} {h_val})"


def solve_contrast_lightness(
    bg: tuple[float, float, float],
    fg_hue: float,
    fg_chroma: float,
    preferred_l: float,
    min_contrast: float,
    prefer_lighter: bool | None = None,
) -> tuple[float, float, float]:
    """Exact Python mirror of web/src/engine/oklch.ts:solveContrastLightness."""
    bg_lum = relative_luminance(*bg)
    go_lighter = prefer_lighter if prefer_lighter is not None else (bg_lum < 0.17912878474)

    candidate = gamut_map_oklch(clamp(preferred_l, 0.0, 1.0), fg_chroma, fg_hue)
    is_right_side = (candidate[0] >= bg[0]) if go_lighter else (candidate[0] <= bg[0])
    if is_right_side and contrast_ratio(candidate, bg) >= min_contrast:
        return candidate

    extreme_l = 1.0 if go_lighter else 0.0
    extreme_color = gamut_map_oklch(extreme_l, fg_chroma * 0.4, fg_hue)
    extreme_contrast = contrast_ratio(extreme_color, bg)

    if extreme_contrast < min_contrast:
        other_extreme_l = 0.0 if go_lighter else 1.0
        other_extreme = (other_extreme_l, 0.0, fg_hue)
        if contrast_ratio(other_extreme, bg) > extreme_contrast:
            return solve_contrast_lightness(
                bg, fg_hue, fg_chroma, other_extreme_l, min_contrast, not go_lighter
            )
        return (extreme_l, 0.0, fg_hue)

    lo = max(bg[0], preferred_l) if go_lighter else min(bg[0], preferred_l)
    hi = extreme_l
    for _ in range(18):
        mid = (lo + hi) * 0.5
        test = gamut_map_oklch(mid, fg_chroma, fg_hue)
        if contrast_ratio(test, bg) >= min_contrast:
            hi = mid
        else:
            lo = mid

    solved = gamut_map_oklch(hi, fg_chroma, fg_hue)
    if contrast_ratio(solved, bg) < min_contrast:
        return gamut_map_oklch(hi, fg_chroma * 0.25, fg_hue)
    return solved


@dataclass(frozen=True)
class ResolvedGenome:
    bg: tuple[float, float, float]
    surface1: tuple[float, float, float]
    surface2: tuple[float, float, float]
    ink: tuple[float, float, float]
    ink_muted: tuple[float, float, float]
    accent: tuple[float, float, float]
    accent_fill: tuple[float, float, float]
    accent_ink: tuple[float, float, float]
    secondary: tuple[float, float, float]
    border: tuple[float, float, float]
    is_dark: bool
    serif_active: bool
    body_serif: bool
    display_voice: str
    body_voice: str
    layout_mode: str
    card_material: str
    css_vars: dict[str, str]
    genome: dict[str, float]
    metrics: dict[str, Any]


def resolve_genome(vec: np.ndarray, prev_serif_active: bool = True) -> ResolvedGenome:
    """Exact Python mirror of web/src/engine/resolver.ts:resolveGenome."""
    v = clamp_vector(vec)
    g = {k: float(v[idx]) for k, idx in KEY_TO_IDX.items()}
    bg_hue = unit_to_deg(g["bg_hue_cos"], g["bg_hue_sin"])
    accent_hue = unit_to_deg(g["accent_hue_cos"], g["accent_hue_sin"])
    secondary_hue = (accent_hue + g["secondary_hue_shift"] * 180.0) % 360.0

    g["bg_hue_deg"] = bg_hue
    g["accent_hue_deg"] = accent_hue
    g["secondary_hue_deg"] = secondary_hue

    p = clamp(g["polarity"], 0.0, 1.0)
    dark_base_l = lerp(0.22, 0.115, g["ground_depth"])
    light_base_l = lerp(0.905, 0.985, g["ground_depth"])
    bg_l = lerp(dark_base_l, light_base_l, p)

    bg_chroma = (
        g["bg_chroma"] * 0.058
        if bg_l < 0.5
        else g["bg_chroma"] * (0.046 + 0.036 * g["bg_chroma"])
    )
    bg = gamut_map_oklch(bg_l, bg_chroma, bg_hue)

    is_dark = bg_l < 0.54

    surface1 = gamut_map_oklch(
        clamp(bg_l + 0.055, 0.14, 0.36) if is_dark else clamp(bg_l - 0.032, 0.80, 0.965),
        bg_chroma * 1.15,
        bg_hue,
    )
    surface2 = gamut_map_oklch(
        clamp(bg_l + 0.105, 0.18, 0.44) if is_dark else clamp(bg_l - 0.068, 0.74, 0.935),
        bg_chroma * 1.25,
        bg_hue,
    )

    ink_chroma = min(bg_chroma * 0.55, 0.018)
    preferred_ink_l = 0.94 if is_dark else 0.16
    ink = solve_contrast_lightness(bg, bg_hue, ink_chroma, preferred_ink_l, 7.0, is_dark)

    preferred_muted_l = 0.74 if is_dark else 0.42
    ink_muted = solve_contrast_lightness(bg, bg_hue, ink_chroma * 1.2, preferred_muted_l, 4.5, is_dark)

    pastel_blend = clamp((g["accent_lightness"] - 0.62) / 0.16, 0.0, 1.0) if not is_dark else 0.0
    target_accent_chroma = lerp(0.035, 0.245, g["accent_chroma"])
    preferred_accent_l = (
        lerp(0.62, 0.82, g["accent_lightness"])
        if is_dark
        else lerp(0.36, 0.54, clamp(g["accent_lightness"] / 0.65, 0.0, 1.0))
    )

    accent = solve_contrast_lightness(
        bg,
        accent_hue,
        lerp(target_accent_chroma, min(target_accent_chroma, 0.135), pastel_blend),
        preferred_accent_l,
        3.2,
        is_dark,
    )
    pastel_fill = gamut_map_oklch(
        lerp(0.75, 0.87, clamp((g["accent_lightness"] - 0.62) / 0.38, 0.0, 1.0)),
        clamp(lerp(0.052, 0.135, g["accent_chroma"]), 0.042, 0.14),
        accent_hue,
    )
    if pastel_blend > 0.001:
        accent_fill = gamut_map_oklch(
            lerp(accent[0], pastel_fill[0], pastel_blend),
            lerp(accent[1], pastel_fill[1], pastel_blend),
            accent_hue,
        )
        accent_fill_border = gamut_map_oklch(
            clamp(accent_fill[0] - 0.14 * pastel_blend, 0.35, 0.85),
            min(accent_fill[1] * 1.15, 0.16),
            accent_hue,
        )
    else:
        accent_fill = accent
        accent_fill_border = accent_fill

    accent_ink = solve_contrast_lightness(
        accent_fill, bg_hue, 0.008, 0.15 if accent_fill[0] > 0.62 else 0.97, 4.6
    )
    secondary = solve_contrast_lightness(
        bg, secondary_hue, target_accent_chroma * 0.78, preferred_accent_l, 3.0, is_dark
    )

    border_contrast_target = lerp(1.22, 2.8, g["border_weight"])
    border = solve_contrast_lightness(
        bg,
        bg_hue,
        bg_chroma * 1.1,
        bg_l + 0.18 if is_dark else bg_l - 0.18,
        border_contrast_target,
        is_dark,
    )

    serif_active = (g["voice_serif"] >= 0.45) if prev_serif_active else (g["voice_serif"] > 0.55)
    archivo_width = round(lerp(62, 125, g["type_width"]))
    width_extreme = abs(g["type_width"] - 0.5) > 0.24

    if width_extreme and g["type_mono"] < 0.72:
        display_voice = "grotesque"
    elif serif_active:
        display_voice = "serif"
    elif g["type_mono"] > 0.32 or g["type_organic"] > 0.55:
        display_voice = "mono"
    else:
        display_voice = "grotesque"

    if g["type_contrast"] >= 0.5:
        body_voice = "grotesque" if display_voice == "serif" else "serif"
    elif display_voice == "serif":
        body_voice = "serif" if g["voice_serif"] > 0.62 else "grotesque"
    else:
        body_voice = display_voice
    body_serif = body_voice == "serif"

    display_weight = round(lerp(260, 880, g["display_weight"]))
    body_weight = round(lerp(360, 480, g["display_weight"] * 0.55))
    fraunces_soft = round(lerp(0, 100, g["type_organic"]))
    fraunces_wonk = 1 if g["type_organic"] > 0.45 else 0
    recursive_mono = round(g["type_mono"], 3)
    recursive_casl = round(g["type_organic"], 3)
    recursive_crsv = 1 if g["type_organic"] > 0.5 else 0

    is_uppercase = g["display_style"] <= -0.35
    is_italic = g["display_style"] >= 0.35
    uppercase_strength = clamp((-g["display_style"] - 0.35) / 0.65, 0.0, 1.0) if is_uppercase else 0.0
    display_transform = "uppercase" if is_uppercase else "none"
    display_font_style = "italic" if is_italic else "normal"
    recursive_display_slant = -12 if is_italic else 0

    def _font_for_voice(voice: str) -> str:
        if voice == "serif":
            return "'Fraunces Variable', Georgia, serif"
        if voice == "grotesque":
            return "'Archivo Variable', system-ui, sans-serif"
        return "'Recursive Variable', system-ui, sans-serif"

    font_display = _font_for_voice(display_voice)
    font_body = _font_for_voice(body_voice)
    font_mono = "'Recursive Variable', ui-monospace, monospace"

    if display_voice == "serif":
        display_variations = f'"opsz" 96, "wght" {display_weight}, "SOFT" {fraunces_soft}, "WONK" {fraunces_wonk}'
    elif display_voice == "grotesque":
        display_variations = f'"wght" {display_weight}, "wdth" {archivo_width}'
    else:
        display_variations = f'"MONO" {recursive_mono}, "CASL" {recursive_casl}, "wght" {display_weight}, "slnt" {recursive_display_slant}, "CRSV" {1 if is_italic else recursive_crsv}'

    body_grotesque_width = round(lerp(94, 106, g["type_width"]))
    if body_voice == "serif":
        body_variations = f'"opsz" 16, "wght" {body_weight}, "SOFT" {round(fraunces_soft * 0.65)}, "WONK" {fraunces_wonk}'
    elif body_voice == "grotesque":
        body_variations = f'"wght" {body_weight}, "wdth" {body_grotesque_width}'
    else:
        body_variations = f'"MONO" {g["type_mono"] * 0.78:.3f}, "CASL" {g["type_organic"] * 0.75:.3f}, "wght" {body_weight}, "CRSV" {recursive_crsv}'
    mono_variations = f'"MONO" 1, "CASL" {g["type_organic"] * 0.4:.3f}, "wght" 460, "CRSV" 0'

    scale_ratio = lerp(1.14, 1.42, g["type_scale"])
    body_size_rem = lerp(0.95, 1.14, g["density"] * 0.5 + g["tracking_leading"] * 0.5)
    uppercase_scale_factor = lerp(0.94, 0.88, uppercase_strength) if is_uppercase else 1.0
    display_size_rem = clamp(body_size_rem * (scale_ratio ** 3.15) * uppercase_scale_factor, 1.95, 4.75)

    display_tracking_em = lerp(-0.045, 0.025, g["tracking_leading"]) + (lerp(0.025, 0.075, uppercase_strength) if is_uppercase else 0.0)
    body_tracking_em = lerp(-0.01, 0.028, g["tracking_leading"])
    display_line_height = lerp(0.96, 1.22, g["tracking_leading"])
    body_line_height = lerp(1.44, 1.88, g["tracking_leading"])

    radius_px = lerp(0, 24, g["radius"])
    radius_sm_px = lerp(0, 12, g["radius"])
    radius_pill_px = lerp(0, 999, min(1.0, g["radius"] * 1.45))
    border_width_px = lerp(0, 2.5, g["border_weight"])

    brutalist_mix = clamp((0.45 - g["radius"]) / 0.45, 0.0, 1.0)
    shadow_color_soft = "oklch(4% 0.01 260 / 0.55)" if is_dark else "oklch(18% 0.02 260 / 0.14)"
    shadow_color_hard = format_oklch(ink, 0.32 if is_dark else 0.78)

    elev = g["elevation"]
    shadow_card = "none"
    if elev > 0.03:
        hard_offset = lerp(2, 7, elev) * brutalist_mix
        soft_y = lerp(4, 22, elev) * (1.0 - brutalist_mix * 0.65)
        soft_blur = lerp(10, 42, elev) * (1.0 - brutalist_mix * 0.85)
        soft_spread = -lerp(1, 6, elev) * (1.0 - brutalist_mix)
        if brutalist_mix > 0.55:
            shadow_card = f"{hard_offset:.1f}px {hard_offset:.1f}px 0px 0px {shadow_color_hard}"
        else:
            shadow_card = f"0 {soft_y:.1f}px {soft_blur:.1f}px {soft_spread:.1f}px {shadow_color_soft}"

    layout_mode = (
        "broadsheet"
        if g["layout_structure"] >= 0.74
        else ("split" if g["layout_structure"] >= 0.38 else "single")
    )
    card_material = (
        "flush"
        if g["card_material"] < 0.30
        else ("placard" if g["card_material"] >= 0.72 else "tonal")
    )

    grid_strength = clamp((-g["surface_pattern"] - 0.1) / 0.9, 0.0, 1.0) if g["surface_pattern"] < -0.1 else 0.0
    wash_strength = clamp((g["surface_pattern"] - 0.1) / 0.9, 0.0, 1.0) if g["surface_pattern"] > 0.1 else 0.0
    grid_base_color = accent if g["accent_dominance"] > 0.55 else ink
    pattern_grid_color = format_oklch(grid_base_color, grid_strength * (0.14 if is_dark else 0.095))
    pattern_grid_size_px = round(lerp(22, 34, g["density"]))

    wash_highlight_l = clamp(bg_l + 0.085, 0.16, 0.42) if is_dark else clamp(bg_l + 0.035, 0.88, 0.995)
    wash_edge_l = clamp(bg_l - 0.045, 0.06, 0.24) if is_dark else clamp(bg_l - 0.048, 0.78, 0.95)
    wash_hue = accent_hue if g["accent_dominance"] > 0.5 else bg_hue
    wash_chroma = min(0.06, bg_chroma + (0.024 if g["accent_dominance"] > 0.5 else 0.012))
    pattern_wash_light = format_oklch(
        gamut_map_oklch(wash_highlight_l, wash_chroma, wash_hue),
        wash_strength * (0.46 if is_dark else 0.55),
    )
    pattern_wash_edge = format_oklch(
        gamut_map_oklch(wash_edge_l, wash_chroma * 0.85, bg_hue),
        wash_strength * (0.52 if is_dark else 0.42),
    )

    dom = clamp(g["accent_dominance"], 0.0, 1.0)
    strong_chromatic = dom >= 0.62
    whispered_accent = dom < 0.22
    rule_accent_color = (
        format_oklch(accent, lerp(0.55, 1.0, (dom - 0.62) / 0.38))
        if strong_chromatic
        else format_oklch(border)
    )
    dominant_text_accent = format_oklch(ink_muted) if whispered_accent else format_oklch(accent)
    solid_placard_band = card_material == "placard" and dom >= 0.74
    placard_header_bg = (
        format_oklch(accent_fill)
        if solid_placard_band
        else (format_oklch(accent_fill, 0.14 if is_dark else 0.12) if dom >= 0.45 else format_oklch(surface2))
    )
    placard_header_ink = format_oklch(accent_ink) if solid_placard_band else format_oklch(ink)
    placard_header_accent = format_oklch(accent_ink) if solid_placard_band else dominant_text_accent

    is_centered = g["alignment"] > 0.68 and layout_mode == "single"
    header_align = "center" if is_centered else "left"

    css_vars = {
        "--bg": format_oklch(bg),
        "--surface-1": format_oklch(surface1),
        "--surface-2": format_oklch(surface2),
        "--ink": format_oklch(ink),
        "--ink-muted": format_oklch(ink_muted),
        "--accent": format_oklch(accent),
        "--accent-fill": format_oklch(accent_fill),
        "--accent-fill-border": format_oklch(accent_fill_border),
        "--accent-ink": format_oklch(accent_ink),
        "--accent-soft": format_oklch(accent_fill, 0.17 if is_dark else (0.28 if pastel_blend > 0.3 else 0.12)),
        "--secondary": format_oklch(secondary),
        "--border": format_oklch(border),
        "--grain-opacity": f"{g['surface_grain'] * (0.12 if is_dark else 0.16):.3f}",
        "--font-display": font_display,
        "--font-body": font_body,
        "--font-mono": font_mono,
        "--fvs-display": display_variations,
        "--fvs-body": body_variations,
        "--fvs-mono": mono_variations,
        "--display-weight": str(display_weight),
        "--body-weight": str(body_weight),
        "--display-stretch": f"{archivo_width}%" if display_voice == "grotesque" else "100%",
        "--display-transform": display_transform,
        "--display-style": display_font_style,
        "--text-display": f"{display_size_rem:.3f}rem",
        "--tracking-display": f"{display_tracking_em:.4f}em",
        "--tracking-body": f"{body_tracking_em:.4f}em",
        "--leading-display": f"{display_line_height:.3f}",
        "--leading-body": f"{body_line_height:.3f}",
        "--radius": f"{radius_px:.1f}px",
        "--radius-sm": f"{radius_sm_px:.1f}px",
        "--radius-pill": f"{radius_pill_px:.1f}px",
        "--border-w": f"{border_width_px:.2f}px",
        "--shadow-card": shadow_card,
        "--ornament-opacity": f"{clamp(g['ornament_rules'], 0.0, 1.0):.3f}",
        "--header-align": header_align,
        "--density": f"{lerp(0.76, 1.42, g['density']):.3f}",
        "--pattern-grid-opacity": f"{grid_strength:.3f}",
        "--pattern-grid-color": pattern_grid_color,
        "--pattern-grid-size": f"{pattern_grid_size_px}px",
        "--pattern-wash-opacity": f"{wash_strength:.3f}",
        "--pattern-wash-light": pattern_wash_light,
        "--pattern-wash-edge": pattern_wash_edge,
        "--accent-dominance": f"{dom:.3f}",
        "--accent-rule-color": rule_accent_color,
        "--accent-dominant-text": dominant_text_accent,
        "--placard-header-bg": placard_header_bg,
        "--placard-header-ink": placard_header_ink,
        "--placard-header-accent": placard_header_accent,
    }

    metrics = {
        "bg_l": round(bg[0], 4),
        "bg_c": round(bg[1], 4),
        "bg_h": round(bg[2], 1),
        "accent_l": round(accent_fill[0], 4),
        "accent_c": round(accent_fill[1], 4),
        "accent_h": round(accent_fill[2], 1),
        "accent_text_l": round(accent[0], 4),
        "secondary_l": round(secondary[0], 4),
        "secondary_c": round(secondary[1], 4),
        "secondary_h": round(secondary[2], 1),
        "bg_hex": oklch_to_hex(bg),
        "surface1_hex": oklch_to_hex(surface1),
        "accent_hex": oklch_to_hex(accent_fill),
        "accent_ink_hex": oklch_to_hex(accent_ink),
        "ink_hex": oklch_to_hex(ink),
        "ink_contrast": round(contrast_ratio(ink, bg), 2),
        "accent_contrast": round(contrast_ratio(accent, bg), 2),
        "accent_ink_contrast": round(contrast_ratio(accent_ink, accent_fill), 2),
        "in_mid_grey_mud": 0.34 < bg[0] < 0.74,
        "display_voice": display_voice,
        "body_voice": body_voice,
        "layout_mode": layout_mode,
        "card_material": card_material,
        "archivo_width": archivo_width,
        "is_uppercase": is_uppercase,
        "is_italic": is_italic,
        "grid_strength": round(grid_strength, 3),
        "wash_strength": round(wash_strength, 3),
    }

    return ResolvedGenome(
        bg=bg,
        surface1=surface1,
        surface2=surface2,
        ink=ink,
        ink_muted=ink_muted,
        accent=accent,
        accent_fill=accent_fill,
        accent_ink=accent_ink,
        secondary=secondary,
        border=border,
        is_dark=is_dark,
        serif_active=serif_active,
        body_serif=body_serif,
        display_voice=display_voice,
        body_voice=body_voice,
        layout_mode=layout_mode,
        card_material=card_material,
        css_vars=css_vars,
        genome=g,
        metrics=metrics,
    )
