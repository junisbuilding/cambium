from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..archetypes import build_all_archetypes

ROOT_DIR = Path(__file__).resolve().parents[3]
HOLDOUT_PATH = ROOT_DIR / "ml" / "eval" / "holdout_suite.json"


# Curated visual-aesthetic bridge concepts pairing what SigLIP sees visually
# with exact Cambium design language (strictly disjoint from holdout_suite.json).
VISUAL_AESTHETIC_CONCEPTS: list[tuple[str, str]] = [
    # (siglip_visual_prompt, cambium_design_prompt)
    # --- Architecture & Brutalism ---
    ("brutalist raw concrete building with sharp geometric shadows", "raw brutalist concrete zine, condensed uppercase grotesque, heavy ink borders, sharp corners"),
    ("minimalist concrete staircase with stark architectural shadows", "stark minimalist brutalist architecture, condensed uppercase sans, sharp edges, monochrome"),
    ("Swiss modernist poster with bold red and black geometric grid", "Swiss modernist railway timetable, stark gallery white, vermilion red, broadsheet grid, uppercase grotesque"),
    ("Bauhaus primary color geometric abstraction with red blue yellow squares", "Bauhaus geometric primary color poster, sharp corners, framed placard, bold chromatic rules, grotesque sans"),
    ("clean white minimalist Scandinavian museum interior with soft daylight", "Scandinavian minimalist gallery, gallery white ground, generous whitespace, calm sans, subtle hairline"),
    ("architectural technical blueprint drawing with white lines on deep blue", "architectural Prussian blue drafting blueprint, drafting grid, crisp cyan technical monospace, uppercase"),
    ("engineering graph paper schematic diagram with precise lines", "clean technical grid diagram, drafting grid paper, crisp monospace, sharp corners"),
    ("modern minimalist skyscraper facade with strict steel glass grid", "crisp corporate architectural grid, cool neutral slate, Swiss broadsheet, grotesque sans"),
    # --- Gothic, Classical & Literary ---
    ("dark Gothic cathedral stone arches and dramatic stained light", "dark moody Gothic architectural manuscript, deep obsidian ground, classical ornate serif, flush editorial"),
    ("medieval illuminated manuscript calligraphy on aged parchment paper", "aged parchment medieval archival ledger, warm sepia paper, high grain, classical serif, ornate rules"),
    ("candlelit antique wooden library with leather books and warm brass lamp", "candlelit mahogany library at dusk, warm antique brass, italic editorial serif, studio vignette, flush editorial"),
    ("classic literary paperback book spread with cream paper and serif typography", "warm botanical rag paper, quiet editorial serif, single column literary monograph, flush editorial"),
    ("vintage black and white newspaper broadsheet print column", "monochrome black and white newspaper broadsheet, newsprint grain, editorial serif, multi-column grid"),
    ("high fashion luxury editorial magazine cover with clean ivory ground", "luxury fashion magazine editorial, hairline italic serif, dramatic type scale, flush editorial, centered calm"),
    ("old sepia archival museum photograph with warm paper grain", "warm sepia archival museum ledger, aged paper grain, literary serif, calm drift"),
    ("Japanese zen temple garden with quiet grey stone and moss", "quiet Japanese temple stone, restrained monochrome ash, whispered accent, narrow poetic column, flush editorial"),
    # --- Retro Tech, Terminals & Sci-Fi ---
    ("vintage 1970s Japanese stereo hi-fi amplifier with brushed metal dials and orange meter", "1970s Japanese Hi-Fi amplifier manual, brushed warm cream, signal orange, technical monospace placard"),
    ("retro green phosphor CRT computer terminal screen in a dark room", "nocturnal obsidian terminal, phosphor mint monospace, drafting grid, razor crisp mechanical feel"),
    ("dark aerospace cockpit instrument display with glowing amber telemetry gauges", "dark charcoal amber telemetry display, extended wide uppercase grotesque, drafting grid, placard"),
    ("rainy Tokyo neon alley at night with glowing magenta and cyan reflections", "rainy Tokyo Shibuya alley at 2am, midnight violet ground, neon magenta and cyan, extended display, studio wash"),
    ("synthwave retro futuristic neon grid horizon in purple and pink", "dark neon synthwave arcade, midnight purple ground, vivid magenta cyan, extended wide display, drafting grid"),
    ("clean modern developer code editor interface in daylight mode", "daylight monospace developer workstation, crisp gallery white, sharp corners, technical mono"),
    ("vintage cassette tape deck or analog synthesizer with tactile knobs", "retro analog hardware instrument manual, framed placard, technical mono, crisp mechanical tempo"),
    ("industrial yellow and black hazard signage or factory equipment manual", "industrial warning equipment manual, safety yellow accent, sharp corners, bold uppercase grotesque placard"),
    # --- Botanical, Nature & Organic Craft ---
    ("sunlit botanical leaf pressed on warm handmade rag paper", "warm botanical rag paper, living sage green ink, soft Fraunces serif, organic warmth"),
    ("soft pastel matcha green and cream ceramic tea cup in morning sunlight", "pastel mint matcha minimalist, airy light pastel ground, soft rounded edges, gentle whitespace"),
    ("soft pastel lavender and blush pink dreamy minimalist still life", "soft pastel lavender notebook, airy pastel ground, soft rounded corners, calm organic feel"),
    ("cozy sunlit Scandinavian bakery with warm bread ceramic plates and linen", "quiet Copenhagen bakery menu, warm cream linen ground, organic serif, generous spaciousness"),
    ("warm terracotta pottery studio with clay vessels and desert sunlight", "warm terracotta desert pottery studio, sunlit clay hues, tactile grain, organic soft serif"),
    ("sunny Mediterranean coast with bright azure sea and lemon citrus colors", "sunny Amalfi coast postcard, bright sunlit ground, vivid azure and citrus accent, breezy italic serif"),
    ("misty foggy coastal lighthouse over dark slate sea and pine forest", "foggy coastal maritime logbook, cool slate sea tones, editorial serif, atmospheric wash"),
    ("lush dark emerald green forest canopy or velvet botanical still life", "deep emerald velvet luxury botanical, dark forest ground, warm gold accent, italic serif, studio wash"),
    ("warm autumn forest leaves with amber cinnamon and burnt orange tones", "warm autumn amber organic editorial, sunlit terracotta and ochre, tactile grain, soft serif"),
    ("icy blue Nordic glacier snow landscape with crisp glacial light", "icy glacier blue Scandinavian minimalism, crisp gallery white, cool azure accent, airy clean sans"),
    # --- Posters, Zines, Playful & Graphic Art ---
    ("colorful risograph indie poster print with fluorescent coral and teal ink grain", "risograph indie poster, fluorescent coral magenta and teal, grainy paper, playful casual type, framed placard"),
    ("punk rock underground xerox zine collage with heavy bold black headlines", "raw brutalist web zine, condensed heavy uppercase grotesque, bold ink borders, hard offset shadow"),
    ("playful pastel watercolor storybook illustration with whimsical round shapes", "sunlit morning storybook meadow, warm cream ground, soft playful organic serif, rounded bouncy feel"),
    ("bright colorful candy pop children's toy blocks with playful shapes", "cheerful playful pop art poster, vivid bright colors, rounded pill shapes, bouncy casual type"),
    ("bold red and black constructivist propaganda graphic poster", "bold crimson and black graphic poster, ultra-condensed heavy uppercase, razor sharp corners, chromatic framing"),
    ("dark moody film noir jazz club saxophone silhouette with amber spotlight", "midnight Tokyo jazz bar, deep espresso ground, warm amber glow, italic serif, candlelit studio wash"),
    ("luxury dark obsidian watch jewelry photography with gold metallic reflections", "dark obsidian and antique gold luxury editorial, hairline serif, dramatic scale, calm studio vignette"),
    ("colorful stained glass cathedral window glowing in darkness", "deep dark jewel-toned ornate editorial, rich crimson and sapphire glow, classical serif, high ornament"),
    ("clean minimal skincare bottle on soft blush pink marble surface", "blush pink luxury skincare boutique, airy light ivory ground, soft rose accent, delicate serif, generous space"),
    ("pastel turquoise and coral retro Miami art deco hotel facade", "pastel Art Deco symmetry, soft blush and mint tones, centered geometric display, clean placard"),
    ("dark fine art studio chiaroscuro portrait with dramatic soft vignette", "moody dark studio gallery monograph, deep charcoal ground, whispered accent, flush editorial, studio wash"),
    ("warm 1970s retro print magazine spread with mustard yellow and olive tones", "mustard yellow 1970s print magazine, warm retro paper, paired serif and grotesque, tactile grain"),
    ("bright hot pink graphic pop art poster with bold sharp typography", "hot pink brutalist web zine, vivid magenta accent, condensed heavy uppercase, sharp borders, placard"),
    ("clean white typography specimen sheet with stark black grotesque letters", "stark monochrome Swiss typographic specimen, gallery white, condensed grotesque, whispered accent, hairline grid"),
    ("cozy dark coffee shop espresso bar with warm tungsten lighting", "dim-lit espresso speakeasy lounge, warm dark roast ground, amber brass accent, italic serif, studio wash"),
    ("vibrant tropical coral reef sunset with warm orange pink and turquoise", "vibrant coral sunset travel diary, warm sunlit ground, coral and turquoise accents, breezy italic serif"),
    ("muted olive green military field notebook with stencil utility markings", "muted olive utility field manual, tactile paper grain, crisp technical mono, framed placard"),
    ("deep navy blue maritime chart or night sky astronomy star map", "deep nocturnal indigo celestial chart, luminous cyan gold accents, fine drafting grid, refined serif"),
]


def load_holdout_prompts_normalized() -> set[str]:
    if not HOLDOUT_PATH.exists():
        return set()
    data = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    out: set[str] = set()
    for p in data.get("prompts", []):
        out.add(p["prompt"].strip().lower())
    for cf in data.get("counterfactuals", []):
        out.add(cf["base_prompt"].strip().lower())
        out.add(cf["modified_prompt"].strip().lower())
    return out


def build_concept_bank() -> list[dict[str, Any]]:
    """
    Build the paired (siglip_text, cambium_text) concept bank combining
    curated visual-aesthetic anchors + all 60 Cambium archetypes, while
    strictly filtering out any verbatim Holdout prompt.
    """
    holdout = load_holdout_prompts_normalized()
    entries: list[dict[str, Any]] = []
    seen_siglip: set[str] = set()

    for idx, (vis_txt, cam_txt) in enumerate(VISUAL_AESTHETIC_CONCEPTS):
        if cam_txt.strip().lower() in holdout or vis_txt.strip().lower() in holdout:
            continue
        entries.append(
            {
                "id": f"vis-{idx:03d}",
                "siglip_text": vis_txt,
                "cambium_text": cam_txt,
                "source": "curated_visual",
            }
        )
        seen_siglip.add(vis_txt.lower())

    for arch in build_all_archetypes():
        for j, phrase in enumerate(arch.phrases[:3]):
            norm = phrase.strip().lower()
            if norm in holdout or norm in seen_siglip:
                continue
            vis_desc = f"a visual design, photograph, or editorial print with {phrase} aesthetic"
            entries.append(
                {
                    "id": f"arch-{arch.id}-{j}",
                    "siglip_text": vis_desc,
                    "cambium_text": phrase,
                    "source": "archetype",
                }
            )
            seen_siglip.add(norm)

    return entries
