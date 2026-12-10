from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .archetypes import (
    MULTIMODAL_CONCEPTS,
    Archetype,
    build_all_archetypes,
    sample_archetype_vector,
)
from .genome import (
    GENOME_DIM,
    GENOME_KEYS,
    KEY_TO_IDX,
    audit_vector_perceptual,
    blend_vectors,
    clamp_vector,
    friendly_to_vector,
    load_golden_anchors,
)
from .nudges import NUDGE_BY_ID, NUDGE_OPS, NudgeOp


ABSOLUTE_WRAPPERS = (
    "{phrase}",
    "{phrase}",
    "{phrase}",
    "make it feel like {phrase}",
    "style this as {phrase}",
    "turn the page into {phrase}",
    "give me a {phrase} vibe",
    "evolve toward {phrase}",
    "restyle as {phrase}",
    "{phrase} aesthetic",
)

COMPOUND_CONNECTORS = (
    "{a}, {b}",
    "{a} and {b}",
    "{a} + {b}",
    "{a}, also {b}",
    "make it {a} and {b}",
)

PRESERVE_CLAUSES = (
    ("keep the layout, {nudge}", {"density", "measure", "alignment"}),
    ("keep the colors, {nudge}", {"polarity", "ground_depth", "bg_hue_cos", "bg_hue_sin", "bg_chroma", "accent_hue_cos", "accent_hue_sin", "accent_chroma", "accent_lightness"}),
    ("keep the typography, {nudge}", {"voice_serif", "type_mono", "type_organic", "display_weight", "type_scale", "tracking_leading"}),
    ("keep everything else the same, just {nudge}", set()),
    ("don't change the vibe, just {nudge}", set()),
    ("same base style, but {nudge}", set()),
)

BLEND_TEMPLATES = (
    "halfway between {a} and {b}",
    "blend {a} with {b}",
    "{a} meets {b}",
    "a mix of {a} and {b}",
    "combine {a} and {b}",
)


def _sample_random_valid_state(
    archetypes: list[Archetype],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a diverse, valid starting genome z_curr (archetype, jittered, or blend)."""
    r = float(rng.random())
    if r < 0.55:
        arch = archetypes[int(rng.integers(0, len(archetypes)))]
        return sample_archetype_vector(arch, rng, jitter_scale=1.15)
    elif r < 0.85:
        i, j = rng.choice(len(archetypes), size=2, replace=False)
        va = sample_archetype_vector(archetypes[int(i)], rng, jitter_scale=0.8)
        vb = sample_archetype_vector(archetypes[int(j)], rng, jitter_scale=0.8)
        t = float(rng.uniform(0.2, 0.8))
        blended = blend_vectors(va, vb, t)
        # Keep starting polarity decisive (not mid-grey mud)
        p_idx = KEY_TO_IDX["polarity"]
        blended[p_idx] = float(rng.uniform(0.03, 0.16)) if blended[p_idx] < 0.5 else float(rng.uniform(0.84, 0.98))
        return clamp_vector(blended)
    else:
        # Random valid exploration point across the full 26-dim space
        v = rng.uniform(0.0, 1.0, size=GENOME_DIM).astype(np.float32)
        v[KEY_TO_IDX["polarity"]] = float(rng.uniform(0.03, 0.16)) if rng.random() < 0.5 else float(rng.uniform(0.84, 0.98))
        v[KEY_TO_IDX["secondary_hue_shift"]] = float(rng.uniform(-1.0, 1.0))
        a1 = float(rng.uniform(0.0, 2.0 * np.pi))
        a2 = float(rng.uniform(0.0, 2.0 * np.pi))
        v[KEY_TO_IDX["bg_hue_cos"]], v[KEY_TO_IDX["bg_hue_sin"]] = np.cos(a1), np.sin(a1)
        v[KEY_TO_IDX["accent_hue_cos"]], v[KEY_TO_IDX["accent_hue_sin"]] = np.cos(a2), np.sin(a2)
        return clamp_vector(v)


def _make_record(
    prompt: str,
    z_curr: np.ndarray,
    z_target: np.ndarray,
    kind: str,
    touched_mask: list[int],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "prompt": prompt.strip(),
        "kind": kind,
        "z_curr": [round(float(x), 5) for x in z_curr],
        "z_target": [round(float(x), 5) for x in z_target],
        "touched_mask": touched_mask,
        "meta": meta or {},
    }


def _pick_compatible_nudges(rng: np.random.Generator, count: int) -> list[NudgeOp]:
    chosen: list[NudgeOp] = []
    used_groups: set[str] = set()
    used_keys: set[str] = set()
    order = rng.permutation(len(NUDGE_OPS))
    for idx in order:
        op = NUDGE_OPS[int(idx)]
        if op.conflict_group in used_groups:
            continue
        if used_keys.intersection(op.touched_keys):
            continue
        chosen.append(op)
        used_groups.add(op.conflict_group)
        used_keys.update(op.touched_keys)
        if len(chosen) == count:
            break
    return chosen


def generate_split(
    *,
    n_samples: int,
    seed: int,
    archetypes: list[Archetype],
    is_val: bool = False,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    arch_by_id = {a.id: a for a in archetypes}
    golden_archs = [a for a in archetypes if a.is_golden]
    multimodal_keys = list(MULTIMODAL_CONCEPTS.keys())

    # Proportions (36k default train):
    # 18% canonical archetype absolutes (with Golden Anchor upweighting)
    # 10% multi-modal broad concepts (teaches CFM sharp multi-modality!)
    # 10% general compositional absolutes (archetype + 1-2 random modifiers)
    #  8% dedicated polarity-inversion compositions (dark <-> light preserving voice/structure)
    # 11% dedicated color-quality & explicit-hue compositions (incl. pastel & multimodal concepts)
    #  6% dedicated voice & structure overrides (serif/mono/brutalist/rounded onto concepts & archetypes)
    #  6% continuous blends between two archetypes
    # 14% single-axis stateful nudges (exact untouched preservation)
    # 12% compound 2-3 axis stateful nudges (exact untouched preservation)
    #  5% explicit preservation-clause nudges ("keep X, nudge Y")
    n_abs = int(n_samples * 0.16)
    n_multi = int(n_samples * 0.08)
    n_comp = int(n_samples * 0.08)
    n_pol_inv = int(n_samples * 0.08)
    n_color_comp = int(n_samples * 0.16)
    n_voice_comp = int(n_samples * 0.06)
    n_blend = int(n_samples * 0.04)
    n_nudge1 = int(n_samples * 0.16)
    n_nudge_multi = int(n_samples * 0.13)
    n_nudge_pres = n_samples - (
        n_abs + n_multi + n_comp + n_pol_inv + n_color_comp + n_voice_comp + n_blend + n_nudge1 + n_nudge_multi
    )

    all_ones = [1] * GENOME_DIM
    records: list[dict[str, Any]] = []

    # 1. Canonical & Golden Anchor absolutes
    for i in range(n_abs):
        # Upweight Golden Anchors (~38% of canonical absolutes)
        if rng.random() < 0.38:
            arch = golden_archs[int(rng.integers(0, len(golden_archs)))]
        else:
            arch = archetypes[int(rng.integers(0, len(archetypes)))]
        # Hold out last phrase of each archetype for validation when possible
        pool = arch.phrases[-2:] if (is_val and len(arch.phrases) >= 4) else (
            arch.phrases[:-1] if (not is_val and len(arch.phrases) >= 4) else arch.phrases
        )
        phrase = pool[int(rng.integers(0, len(pool)))]
        wrapper = ABSOLUTE_WRAPPERS[int(rng.integers(0, len(ABSOLUTE_WRAPPERS)))]
        prompt = wrapper.format(phrase=phrase)
        z_curr = _sample_random_valid_state(archetypes, rng)
        # 25% exact golden/archetype center, 75% cohesive sibling sample
        jitter = 0.0 if (arch.is_golden and rng.random() < 0.3) else float(rng.uniform(0.45, 1.0))
        z_target = sample_archetype_vector(arch, rng, jitter_scale=jitter)
        records.append(_make_record(prompt, z_curr, z_target, "absolute", all_ones, {"archetype": arch.id}))

    # 2. Multi-modal broad concepts ("retro", "cozy", "minimalist", ...)
    for _ in range(n_multi):
        concept = multimodal_keys[int(rng.integers(0, len(multimodal_keys)))]
        mode_ids = MULTIMODAL_CONCEPTS[concept]
        chosen_id = mode_ids[int(rng.integers(0, len(mode_ids)))]
        arch = arch_by_id[chosen_id]
        wrapper = ABSOLUTE_WRAPPERS[int(rng.integers(0, len(ABSOLUTE_WRAPPERS)))]
        prompt = wrapper.format(phrase=concept)
        z_curr = _sample_random_valid_state(archetypes, rng)
        z_target = sample_archetype_vector(arch, rng, jitter_scale=float(rng.uniform(0.5, 1.05)))
        records.append(
            _make_record(prompt, z_curr, z_target, "multimodal", all_ones, {"concept": concept, "mode": chosen_id})
        )

    # 3. Compositional absolutes (archetype + 1 or 2 modifier nudges)
    for _ in range(n_comp):
        arch = archetypes[int(rng.integers(0, len(archetypes)))]
        phrase = arch.phrases[int(rng.integers(0, len(arch.phrases)))]
        k = 1 if rng.random() < 0.65 else 2
        ops = _pick_compatible_nudges(rng, k)
        z_target = sample_archetype_vector(arch, rng, jitter_scale=0.65)
        mod_texts = []
        for op in ops:
            mod_texts.append(op.modifier_phrases[int(rng.integers(0, len(op.modifier_phrases)))])
            z_target = op.apply_fn(z_target, rng, float(rng.uniform(0.85, 1.15)))
        if len(mod_texts) == 1:
            prompt = f"{mod_texts[0]} {phrase}" if rng.random() < 0.45 else f"{phrase}, {mod_texts[0]}"
        else:
            prompt = f"{phrase}, {mod_texts[0]} and {mod_texts[1]}"
        z_curr = _sample_random_valid_state(archetypes, rng)
        records.append(
            _make_record(
                prompt,
                z_curr,
                z_target,
                "compositional",
                all_ones,
                {"archetype": arch.id, "mods": [o.id for o in ops]},
            )
        )

    # 3b. Dedicated Polarity-Inversion Compositions (dark <-> light while preserving voice/geometry/hue)
    # Filter out phrases that contain hard temporal/polarity contradictions (e.g. never pair "sunlit" with "midnight")
    dark_words = ("midnight", "nocturnal", "night", "dark", "dusk", "dim-lit", "low-lit", "obsidian", "2am", "shadow")
    light_words = ("sunlit", "daylight", "morning", "sunny", "bright white", "ivory", "alabaster", "snow", "pastel")

    def _clean_phrase_for_inversion(arch_obj: Archetype, to_dark: bool) -> str | None:
        forbidden = light_words if to_dark else dark_words
        valid = [p for p in arch_obj.phrases if not any(w in p.lower() for w in forbidden)]
        if not valid:
            return None
        return valid[int(rng.integers(0, len(valid)))]

    dark_archs = [a for a in archetypes if float(a.genome["polarity"]) < 0.5]
    light_archs = [a for a in archetypes if float(a.genome["polarity"]) >= 0.5]
    op_dark = NUDGE_BY_ID["darker"]
    op_light = NUDGE_BY_ID["lighter"]
    voice_override_ids = ("more_serif", "more_mono", "more_sans")
    invertible_concepts = [k for k in multimodal_keys if k not in ("dark mode", "light mode", "pastel")]

    for _ in range(n_pol_inv):
        invert_to_dark = rng.random() < 0.5
        base_phrase: str | None = None
        if rng.random() < 0.42:
            # Compose polarity inversion onto a broad multimodal concept
            concept = invertible_concepts[int(rng.integers(0, len(invertible_concepts)))]
            chosen_id = MULTIMODAL_CONCEPTS[concept][int(rng.integers(0, len(MULTIMODAL_CONCEPTS[concept])))]
            arch = arch_by_id[chosen_id]
            base_phrase = concept
        else:
            pool_archs = light_archs if invert_to_dark else dark_archs
            for _attempt in range(8):
                cand = pool_archs[int(rng.integers(0, len(pool_archs)))]
                p_clean = _clean_phrase_for_inversion(cand, invert_to_dark)
                if p_clean is not None:
                    arch = cand
                    base_phrase = p_clean
                    break
            if base_phrase is None:
                concept = invertible_concepts[int(rng.integers(0, len(invertible_concepts)))]
                arch = arch_by_id[MULTIMODAL_CONCEPTS[concept][0]]
                base_phrase = concept

        z_target = sample_archetype_vector(arch, rng, jitter_scale=0.55)
        pol_op = op_dark if invert_to_dark else op_light
        z_target = pol_op.apply_fn(z_target, rng, 1.0)
        pol_mod = pol_op.modifier_phrases[int(rng.integers(0, len(pol_op.modifier_phrases)))]

        # 30% of the time also specify a voice/hue modifier to train 3-way composition (e.g. "dark mode serif minimalist")
        if rng.random() < 0.32:
            v_op = NUDGE_BY_ID[voice_override_ids[int(rng.integers(0, len(voice_override_ids)))]]
            z_target = v_op.apply_fn(z_target, rng, 1.0)
            v_mod = v_op.modifier_phrases[int(rng.integers(0, min(2, len(v_op.modifier_phrases))))]
            prompt = f"{pol_mod} {v_mod} {base_phrase}" if rng.random() < 0.7 else f"{pol_mod} {base_phrase}, {v_mod}"
        else:
            prompt = f"{pol_mod} {base_phrase}" if rng.random() < 0.78 else f"{base_phrase}, {pol_mod}"

        z_curr = _sample_random_valid_state(archetypes, rng)
        records.append(
            _make_record(prompt, z_curr, z_target, "compositional_polarity", all_ones, {"archetype": arch.id, "invert_to_dark": invert_to_dark})
        )

    # 3c. Dedicated Color-Quality & Explicit-Hue Compositions (full 9-hue wheel + pastel/neon/monochrome)
    color_quality_ids = (
        "pastel", "pastel", "neon", "neon", "monochrome", "monochrome",
        "more_vivid", "quieter_muted", "warmer", "cooler",
    )
    hue_op_ids = (
        "accent_vermilion",
        "accent_orange_peach",
        "accent_gold",
        "accent_olive",
        "accent_green",
        "accent_teal",
        "accent_cobalt",
        "accent_violet",
        "accent_coral",
    )
    for _ in range(n_color_comp):
        if rng.random() < 0.42:
            concept = multimodal_keys[int(rng.integers(0, len(multimodal_keys)))]
            chosen_id = MULTIMODAL_CONCEPTS[concept][int(rng.integers(0, len(MULTIMODAL_CONCEPTS[concept])))]
            arch = arch_by_id[chosen_id]
            base_phrase = concept
        else:
            arch = archetypes[int(rng.integers(0, len(archetypes)))]
            base_phrase = arch.phrases[int(rng.integers(0, len(arch.phrases)))]

        z_target = sample_archetype_vector(arch, rng, jitter_scale=0.50)
        r_mode = float(rng.random())
        if r_mode < 0.34:
            # Pure color quality modifier (strong weight on pastel, neon, monochrome)
            cq_op = NUDGE_BY_ID[color_quality_ids[int(rng.integers(0, len(color_quality_ids)))]]
            z_target = cq_op.apply_fn(z_target, rng, 1.05)
            mod_text = cq_op.modifier_phrases[int(rng.integers(0, len(cq_op.modifier_phrases)))]
            prompt = f"{mod_text} {base_phrase}" if rng.random() < 0.82 else f"{base_phrase}, {mod_text}"
        elif r_mode < 0.68:
            # Explicit prefix hue override (full 9-sector wheel)
            h_op = NUDGE_BY_ID[hue_op_ids[int(rng.integers(0, len(hue_op_ids)))]]
            z_target = h_op.apply_fn(z_target, rng, 1.05)
            h_mod = h_op.modifier_phrases[int(rng.integers(0, len(h_op.modifier_phrases)))]
            prompt = f"{h_mod} {base_phrase}" if rng.random() < 0.80 else f"{base_phrase}, {h_mod}"
        elif r_mode < 0.88:
            # Two-way pastel + explicit hue composition (apply hue first, then pastel preserving that hue!)
            h_op = NUDGE_BY_ID[hue_op_ids[int(rng.integers(0, len(hue_op_ids)))]]
            z_target = h_op.apply_fn(z_target, rng, 1.05)
            z_target[KEY_TO_IDX["bg_chroma"]] = max(float(z_target[KEY_TO_IDX["bg_chroma"]]), 0.48)
            z_target[KEY_TO_IDX["bg_hue_cos"]] = z_target[KEY_TO_IDX["accent_hue_cos"]]
            z_target[KEY_TO_IDX["bg_hue_sin"]] = z_target[KEY_TO_IDX["accent_hue_sin"]]
            z_target = NUDGE_BY_ID["pastel"].apply_fn(z_target, rng, 1.05)
            p_mod = NUDGE_BY_ID["pastel"].modifier_phrases[int(rng.integers(0, len(NUDGE_BY_ID["pastel"].modifier_phrases)))]
            h_mod = h_op.modifier_phrases[int(rng.integers(0, min(4, len(h_op.modifier_phrases))))]
            prompt = f"{p_mod} {h_mod} {base_phrase}" if rng.random() < 0.65 else f"{h_mod} {p_mod} {base_phrase}"
        else:
            # Two-way neon + explicit hue composition
            h_op = NUDGE_BY_ID[hue_op_ids[int(rng.integers(0, len(hue_op_ids)))]]
            z_target = h_op.apply_fn(z_target, rng, 1.05)
            z_target = NUDGE_BY_ID["neon"].apply_fn(z_target, rng, 1.05)
            n_mod = NUDGE_BY_ID["neon"].modifier_phrases[int(rng.integers(0, len(NUDGE_BY_ID["neon"].modifier_phrases)))]
            h_mod = h_op.modifier_phrases[int(rng.integers(0, min(4, len(h_op.modifier_phrases))))]
            prompt = f"{n_mod} {h_mod} {base_phrase}" if rng.random() < 0.65 else f"{h_mod} {n_mod} {base_phrase}"

        z_curr = _sample_random_valid_state(archetypes, rng)
        records.append(
            _make_record(prompt, z_curr, clamp_vector(z_target), "compositional_color", all_ones, {"archetype": arch.id})
        )

    # 3d. Dedicated Voice & Structure Overrides (serif / monospace / brutalist / soft rounded onto concepts & archetypes)
    vs_op_ids = ("more_mono", "more_serif", "more_sans", "more_brutalist", "rounder_corners", "softer_playful", "delicate_display", "heavier_display")
    for _ in range(n_voice_comp):
        if rng.random() < 0.45:
            concept = multimodal_keys[int(rng.integers(0, len(multimodal_keys)))]
            chosen_id = MULTIMODAL_CONCEPTS[concept][int(rng.integers(0, len(MULTIMODAL_CONCEPTS[concept])))]
            arch = arch_by_id[chosen_id]
            base_phrase = concept
        else:
            arch = archetypes[int(rng.integers(0, len(archetypes)))]
            base_phrase = arch.phrases[int(rng.integers(0, len(arch.phrases)))]

        z_target = sample_archetype_vector(arch, rng, jitter_scale=0.55)
        vs_op = NUDGE_BY_ID[vs_op_ids[int(rng.integers(0, len(vs_op_ids)))]]
        z_target = vs_op.apply_fn(z_target, rng, 1.0)
        vs_mod = vs_op.modifier_phrases[int(rng.integers(0, len(vs_op.modifier_phrases)))]
        prompt = f"{vs_mod} {base_phrase}" if rng.random() < 0.72 else f"{base_phrase}, {vs_mod}"
        z_curr = _sample_random_valid_state(archetypes, rng)
        records.append(
            _make_record(prompt, z_curr, clamp_vector(z_target), "compositional_voice", all_ones, {"archetype": arch.id, "op": vs_op.id})
        )

    # 4. Continuous archetype blends
    for _ in range(n_blend):
        i, j = rng.choice(len(archetypes), size=2, replace=False)
        a, b = archetypes[int(i)], archetypes[int(j)]
        pa = a.phrases[int(rng.integers(0, min(3, len(a.phrases))))]
        pb = b.phrases[int(rng.integers(0, min(3, len(b.phrases))))]
        tmpl = BLEND_TEMPLATES[int(rng.integers(0, len(BLEND_TEMPLATES)))]
        prompt = tmpl.format(a=pa, b=pb)
        va = sample_archetype_vector(a, rng, jitter_scale=0.5)
        vb = sample_archetype_vector(b, rng, jitter_scale=0.5)
        t = float(rng.uniform(0.38, 0.62))
        z_target = blend_vectors(va, vb, t)
        # Keep blended polarity decisive
        p_idx = KEY_TO_IDX["polarity"]
        if 0.22 < z_target[p_idx] < 0.78:
            z_target[p_idx] = float(rng.uniform(0.04, 0.14)) if rng.random() < 0.5 else float(rng.uniform(0.86, 0.96))
        z_curr = _sample_random_valid_state(archetypes, rng)
        records.append(
            _make_record(prompt, z_curr, clamp_vector(z_target), "blend", all_ones, {"a": a.id, "b": b.id})
        )

    # 5. Single-axis stateful nudges
    for _ in range(n_nudge1):
        op = NUDGE_OPS[int(rng.integers(0, len(NUDGE_OPS)))]
        pool = op.phrases[-1:] if (is_val and len(op.phrases) >= 3) else (
            op.phrases[:-1] if (not is_val and len(op.phrases) >= 3) else op.phrases
        )
        prompt = pool[int(rng.integers(0, len(pool)))]
        z_curr = _sample_random_valid_state(archetypes, rng)
        strength = float(rng.uniform(0.75, 1.2))
        z_target = op.apply_fn(z_curr, rng, strength)
        mask = [1 if k in op.touched_keys else 0 for k in GENOME_KEYS]
        records.append(_make_record(prompt, z_curr, z_target, "nudge_single", mask, {"ops": [op.id]}))

    # 6. Compound 2-3 axis stateful nudges
    for _ in range(n_nudge_multi):
        k = 2 if rng.random() < 0.72 else 3
        ops = _pick_compatible_nudges(rng, k)
        z_curr = _sample_random_valid_state(archetypes, rng)
        z_target = z_curr.copy()
        touched: set[str] = set()
        parts: list[str] = []
        for op in ops:
            parts.append(op.phrases[int(rng.integers(0, len(op.phrases)))])
            z_target = op.apply_fn(z_target, rng, float(rng.uniform(0.8, 1.15)))
            touched.update(op.touched_keys)
        if len(parts) == 2:
            conn = COMPOUND_CONNECTORS[int(rng.integers(0, len(COMPOUND_CONNECTORS)))]
            prompt = conn.format(a=parts[0], b=parts[1])
        else:
            prompt = f"{parts[0]}, {parts[1]}, and {parts[2]}"
        mask = [1 if key in touched else 0 for key in GENOME_KEYS]
        records.append(
            _make_record(prompt, z_curr, z_target, "nudge_compound", mask, {"ops": [o.id for o in ops]})
        )

    # 7. Explicit preservation-clause nudges ("keep the layout, make it warmer")
    for _ in range(n_nudge_pres):
        tmpl, forbidden_keys = PRESERVE_CLAUSES[int(rng.integers(0, len(PRESERVE_CLAUSES)))]
        candidates = [op for op in NUDGE_OPS if not forbidden_keys.intersection(op.touched_keys)]
        op = candidates[int(rng.integers(0, len(candidates)))]
        nudge_text = op.phrases[int(rng.integers(0, len(op.phrases)))]
        prompt = tmpl.format(nudge=nudge_text)
        z_curr = _sample_random_valid_state(archetypes, rng)
        z_target = op.apply_fn(z_curr, rng, float(rng.uniform(0.85, 1.15)))
        mask = [1 if key in op.touched_keys else 0 for key in GENOME_KEYS]
        records.append(
            _make_record(prompt, z_curr, z_target, "nudge_preserve", mask, {"ops": [op.id]})
        )

    rng.shuffle(records)
    return records


def build_eval_probes() -> dict[str, Any]:
    """Curated unseen probe suite for quantitative + qualitative grading in Part 3."""
    anchors = {a["id"]: a for a in load_golden_anchors()}

    unseen_absolute = [
        {"prompt": "rainy Lisbon tram ticket", "expected_dark": False, "notes": "warm vintage European print"},
        {"prompt": "midnight Tokyo jazz vinyl sleeve", "expected_dark": True, "notes": "nocturnal atmospheric editorial"},
        {"prompt": "1984 IBM technical binder", "expected_dark": False, "notes": "crisp utilitarian mono/sans technical"},
        {"prompt": "quiet Copenhagen bakery menu", "expected_dark": False, "notes": "spacious warm Nordic craft"},
        {"prompt": "glowing amber submarine sonar", "expected_dark": True, "notes": "dark technical amber mono HUD"},
        {"prompt": "sterile Swiss watchmaker bench", "expected_dark": False, "notes": "stark clean precision sans"},
        {"prompt": "sun-warmed terracotta courtyard", "expected_dark": False, "notes": "earthy warm clay organic"},
        {"prompt": "candy-colored 80s arcade cabinet", "expected_dark": None, "notes": "vibrant playful high chroma"},
        {"prompt": "ancient Oxford Latin lexicon", "expected_dark": False, "notes": "classic serif literary"},
        {"prompt": "underground cyberpunk hacker terminal", "expected_dark": True, "notes": "dark sharp monospace neon"},
    ]

    multimodal_probes = ["retro", "cozy", "minimalist", "futuristic", "editorial", "playful", "luxury", "brutalist"]

    nudge_probes = [
        {
            "name": "warm-nocturnal-terminal",
            "anchor_id": "nocturnal-terminal",
            "z_curr": [round(float(x), 5) for x in anchors["nocturnal-terminal"]["vector"]],
            "prompt": "warmer",
            "expect_preserve": ["polarity", "type_mono", "voice_serif", "radius", "alignment"],
            "expect_change": ["bg_hue_cos", "bg_hue_sin", "accent_hue_cos", "accent_hue_sin"],
        },
        {
            "name": "spacious-swiss-railway",
            "anchor_id": "swiss-railway",
            "z_curr": [round(float(x), 5) for x in anchors["swiss-railway"]["vector"]],
            "prompt": "more spacious",
            "expect_preserve": ["polarity", "voice_serif", "alignment", "radius"],
            "expect_increase": ["density"],
        },
        {
            "name": "dark-mode-cambium",
            "anchor_id": "cambium-botanical",
            "z_curr": [round(float(x), 5) for x in anchors["cambium-botanical"]["vector"]],
            "prompt": "switch to dark mode",
            "expect_preserve": ["voice_serif", "type_mono", "density", "measure", "alignment"],
            "expect_decrease": ["polarity"],
        },
        {
            "name": "mono-candlelit-library",
            "anchor_id": "candlelit-library",
            "z_curr": [round(float(x), 5) for x in anchors["candlelit-library"]["vector"]],
            "prompt": "keep the colors, switch to monospace",
            "expect_preserve": ["polarity", "bg_hue_cos", "bg_hue_sin", "accent_hue_cos", "accent_hue_sin"],
            "expect_increase": ["type_mono"],
            "expect_decrease": ["voice_serif"],
        },
        {
            "name": "sharper-miyazaki",
            "anchor_id": "miyazaki-morning",
            "z_curr": [round(float(x), 5) for x in anchors["miyazaki-morning"]["vector"]],
            "prompt": "sharper corners and quieter",
            "expect_preserve": ["polarity", "voice_serif", "alignment"],
            "expect_decrease": ["radius", "accent_chroma"],
        },
        {
            "name": "centered-brutalist",
            "anchor_id": "brutalist-concrete",
            "z_curr": [round(float(x), 5) for x in anchors["brutalist-concrete"]["vector"]],
            "prompt": "put headings in the middle and slow the transitions down",
            "expect_preserve": ["polarity", "border_weight", "radius", "display_weight"],
            "expect_increase": ["alignment"],
            "expect_decrease": ["motion_tempo"],
        },
    ]

    return {
        "unseen_absolute": unseen_absolute,
        "multimodal_probes": multimodal_probes,
        "nudge_probes": nudge_probes,
    }


def audit_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = Counter(r["kind"] for r in records)
    targets = np.array([r["z_target"] for r in records], dtype=np.float32)
    currs = np.array([r["z_curr"] for r in records], dtype=np.float32)
    masks = np.array([r["touched_mask"] for r in records], dtype=np.float32)

    mud_count = 0
    low_contrast_count = 0
    non_finite = 0
    for vec in targets:
        a = audit_vector_perceptual(vec)
        if not a["finite"]:
            non_finite += 1
        if a["in_mid_grey_mud"]:
            mud_count += 1
        if float(a["max_ink_contrast"]) < 7.0:
            low_contrast_count += 1

    # Verify exact preservation on untouched nudge dims
    nudge_idx = [i for i, r in enumerate(records) if r["kind"].startswith("nudge_")]
    if nudge_idx:
        n_diff = np.abs(targets[nudge_idx] - currs[nudge_idx])
        untouched = 1.0 - masks[nudge_idx]
        max_untouched_drift = float(np.max(n_diff * untouched))
        mean_touched_shift = float(np.sum(n_diff * masks[nudge_idx]) / max(1.0, float(np.sum(masks[nudge_idx]))))
    else:
        max_untouched_drift = 0.0
        mean_touched_shift = 0.0

    # Unit-circle norm check for circular hue pairs
    bg_norms = np.hypot(targets[:, KEY_TO_IDX["bg_hue_cos"]], targets[:, KEY_TO_IDX["bg_hue_sin"]])
    ac_norms = np.hypot(targets[:, KEY_TO_IDX["accent_hue_cos"]], targets[:, KEY_TO_IDX["accent_hue_sin"]])

    # Coverage stats per dimension
    dark_ratio = float(np.mean(targets[:, KEY_TO_IDX["polarity"]] < 0.5))
    serif_ratio = float(np.mean(targets[:, KEY_TO_IDX["voice_serif"]] > 0.5))
    mono_ratio = float(np.mean(targets[:, KEY_TO_IDX["type_mono"]] > 0.5))
    unique_prompts = len({r["prompt"] for r in records})

    return {
        "total_samples": len(records),
        "unique_prompts": unique_prompts,
        "kind_counts": dict(kinds),
        "dark_ratio": round(dark_ratio, 4),
        "serif_ratio": round(serif_ratio, 4),
        "mono_ratio": round(mono_ratio, 4),
        "mid_grey_mud_count": mud_count,
        "low_contrast_headroom_count": low_contrast_count,
        "non_finite_count": non_finite,
        "max_untouched_nudge_drift": round(max_untouched_drift, 6),
        "mean_touched_nudge_shift": round(mean_touched_shift, 4),
        "bg_hue_norm_range": [round(float(bg_norms.min()), 5), round(float(bg_norms.max()), 5)],
        "accent_hue_norm_range": [round(float(ac_norms.min()), 5), round(float(ac_norms.max()), 5)],
        "dim_std_min": round(float(np.min(np.std(targets, axis=0))), 4),
        "dim_std_max": round(float(np.max(np.std(targets, axis=0))), 4),
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Cambium Part-2 training and evaluation datasets.")
    parser.add_argument("--train-size", type=int, default=48000)
    parser.add_argument("--val-size", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()

    archetypes = build_all_archetypes()
    train_records = generate_split(n_samples=args.train_size, seed=args.seed, archetypes=archetypes, is_val=False)
    val_records = generate_split(n_samples=args.val_size, seed=args.seed + 999, archetypes=archetypes, is_val=True)
    probes = build_eval_probes()

    write_jsonl(args.out_dir / "train.jsonl", train_records)
    write_jsonl(args.out_dir / "val.jsonl", val_records)
    with (args.out_dir / "eval_probes.json").open("w", encoding="utf-8") as f:
        json.dump(probes, f, indent=2, ensure_ascii=False)

    report = {
        "archetype_count": len(archetypes),
        "golden_anchor_count": sum(1 for a in archetypes if a.is_golden),
        "nudge_operator_count": len(NUDGE_OPS),
        "multimodal_concept_count": len(MULTIMODAL_CONCEPTS),
        "train_audit": audit_dataset(train_records),
        "val_audit": audit_dataset(val_records),
    }
    with (args.out_dir / "dataset_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
