import { GOLDEN_ANCHORS, GoldenAnchor } from '../engine/anchors';
import {
  CambiumGenome,
  cloneGenome,
  degToUnit,
  getAccentHueDeg,
  getBgHueDeg,
} from '../engine/genome';
import { ResolvedTokens, resolveGenome } from '../engine/resolver';

interface SliderDef {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  read: (g: CambiumGenome) => number;
  write: (g: CambiumGenome, val: number) => void;
  format: (v: number) => string;
}

const SLIDER_GROUPS: Array<{ title: string; items: SliderDef[] }> = [
  {
    title: 'Surface & Color (OKLCH)',
    items: [
      { id: 'polarity', label: 'polarity', min: 0, max: 1, step: 0.01, read: (g) => g.polarity, write: (g, v) => (g.polarity = v), format: (v) => v.toFixed(2) },
      { id: 'ground_depth', label: 'ground_depth', min: 0, max: 1, step: 0.01, read: (g) => g.ground_depth, write: (g, v) => (g.ground_depth = v), format: (v) => v.toFixed(2) },
      {
        id: 'bg_hue',
        label: 'bg_hue',
        min: 0,
        max: 360,
        step: 1,
        read: (g) => getBgHueDeg(g),
        write: (g, v) => {
          const [c, s] = degToUnit(v);
          g.bg_hue_cos = c;
          g.bg_hue_sin = s;
        },
        format: (v) => `${Math.round(v)}°`,
      },
      { id: 'bg_chroma', label: 'bg_chroma', min: 0, max: 1, step: 0.01, read: (g) => g.bg_chroma, write: (g, v) => (g.bg_chroma = v), format: (v) => v.toFixed(2) },
      {
        id: 'accent_hue',
        label: 'accent_hue',
        min: 0,
        max: 360,
        step: 1,
        read: (g) => getAccentHueDeg(g),
        write: (g, v) => {
          const [c, s] = degToUnit(v);
          g.accent_hue_cos = c;
          g.accent_hue_sin = s;
        },
        format: (v) => `${Math.round(v)}°`,
      },
      { id: 'accent_chroma', label: 'accent_chroma', min: 0, max: 1, step: 0.01, read: (g) => g.accent_chroma, write: (g, v) => (g.accent_chroma = v), format: (v) => v.toFixed(2) },
      { id: 'accent_lightness', label: 'accent_lightness', min: 0, max: 1, step: 0.01, read: (g) => g.accent_lightness, write: (g, v) => (g.accent_lightness = v), format: (v) => v.toFixed(2) },
      { id: 'secondary_hue_shift', label: 'secondary_shift', min: -1, max: 1, step: 0.02, read: (g) => g.secondary_hue_shift, write: (g, v) => (g.secondary_hue_shift = v), format: (v) => `${Math.round(v * 180)}°` },
      { id: 'surface_grain', label: 'surface_grain', min: 0, max: 1, step: 0.01, read: (g) => g.surface_grain, write: (g, v) => (g.surface_grain = v), format: (v) => v.toFixed(2) },
    ],
  },
  {
    title: 'Variable Typography',
    items: [
      { id: 'voice_serif', label: 'voice_serif', min: 0, max: 1, step: 0.01, read: (g) => g.voice_serif, write: (g, v) => (g.voice_serif = v), format: (v) => v.toFixed(2) },
      { id: 'type_mono', label: 'type_mono (MONO)', min: 0, max: 1, step: 0.01, read: (g) => g.type_mono, write: (g, v) => (g.type_mono = v), format: (v) => v.toFixed(2) },
      { id: 'type_organic', label: 'type_organic (SOFT/CASL)', min: 0, max: 1, step: 0.01, read: (g) => g.type_organic, write: (g, v) => (g.type_organic = v), format: (v) => v.toFixed(2) },
      { id: 'display_weight', label: 'display_weight', min: 0, max: 1, step: 0.01, read: (g) => g.display_weight, write: (g, v) => (g.display_weight = v), format: (v) => v.toFixed(2) },
      { id: 'type_scale', label: 'type_scale', min: 0, max: 1, step: 0.01, read: (g) => g.type_scale, write: (g, v) => (g.type_scale = v), format: (v) => v.toFixed(2) },
      { id: 'tracking_leading', label: 'tracking_leading', min: 0, max: 1, step: 0.01, read: (g) => g.tracking_leading, write: (g, v) => (g.tracking_leading = v), format: (v) => v.toFixed(2) },
    ],
  },
  {
    title: 'Geometry & Tactility',
    items: [
      { id: 'radius', label: 'radius', min: 0, max: 1, step: 0.01, read: (g) => g.radius, write: (g, v) => (g.radius = v), format: (v) => v.toFixed(2) },
      { id: 'border_weight', label: 'border_weight', min: 0, max: 1, step: 0.01, read: (g) => g.border_weight, write: (g, v) => (g.border_weight = v), format: (v) => v.toFixed(2) },
      { id: 'elevation', label: 'elevation', min: 0, max: 1, step: 0.01, read: (g) => g.elevation, write: (g, v) => (g.elevation = v), format: (v) => v.toFixed(2) },
      { id: 'ornament_rules', label: 'ornament_rules', min: 0, max: 1, step: 0.01, read: (g) => g.ornament_rules, write: (g, v) => (g.ornament_rules = v), format: (v) => v.toFixed(2) },
    ],
  },
  {
    title: 'Layout & Rhythm',
    items: [
      { id: 'density', label: 'density', min: 0, max: 1, step: 0.01, read: (g) => g.density, write: (g, v) => (g.density = v), format: (v) => v.toFixed(2) },
      { id: 'measure', label: 'measure', min: 0, max: 1, step: 0.01, read: (g) => g.measure, write: (g, v) => (g.measure = v), format: (v) => v.toFixed(2) },
      { id: 'alignment', label: 'alignment', min: 0, max: 1, step: 0.01, read: (g) => g.alignment, write: (g, v) => (g.alignment = v), format: (v) => v.toFixed(2) },
    ],
  },
  {
    title: 'Motion Physics',
    items: [
      { id: 'motion_tempo', label: 'motion_tempo', min: 0, max: 1, step: 0.01, read: (g) => g.motion_tempo, write: (g, v) => (g.motion_tempo = v), format: (v) => v.toFixed(2) },
      { id: 'motion_bounce', label: 'motion_bounce', min: 0, max: 1, step: 0.01, read: (g) => g.motion_bounce, write: (g, v) => (g.motion_bounce = v), format: (v) => v.toFixed(2) },
    ],
  },
];

export interface InspectorCallbacks {
  onSelectAnchor: (anchor: GoldenAnchor) => void;
  onManualGenomeEdit: (genome: CambiumGenome) => void;
  onClose: () => void;
  getTargetGenome: () => CambiumGenome;
}

export class InspectorController {
  private root: HTMLElement;
  private tab: 'anchors' | 'genome' = 'anchors';
  private sliders = new Map<
    string,
    {
      input: HTMLInputElement;
      out: HTMLOutputElement;
      trailSpan: HTMLElement;
      trailPrev: HTMLElement;
      def: SliderDef;
    }
  >();
  private prevGenome: CambiumGenome | null = null;
  private metricInk!: HTMLElement;
  private metricMuted!: HTMLElement;
  private metricAccent!: HTMLElement;
  private metricBtn!: HTMLElement;
  private anchorButtons = new Map<string, HTMLButtonElement>();
  private cb: InspectorCallbacks;

  constructor(container: HTMLElement, callbacks: InspectorCallbacks) {
    this.root = container;
    this.cb = callbacks;
    this.render();
  }

  private setTabFn?: (tab: 'anchors' | 'genome') => void;

  public setOpen(open: boolean, tab?: 'anchors' | 'genome'): void {
    this.root.dataset.open = open ? 'true' : 'false';
    if (open && tab && this.setTabFn) {
      this.setTabFn(tab);
    }
  }

  public setActiveAnchor(anchorId: string | null): void {
    for (const [id, btn] of this.anchorButtons.entries()) {
      btn.dataset.active = id === anchorId ? 'true' : 'false';
    }
  }

  public setPreviousGenome(prev: CambiumGenome): void {
    this.prevGenome = cloneGenome(prev);
  }

  public syncGenome(g: CambiumGenome, resolved: ResolvedTokens): void {
    for (const { input, out, trailSpan, trailPrev, def } of this.sliders.values()) {
      const val = def.read(g);
      if (document.activeElement !== input) {
        input.value = String(val);
      }
      out.textContent = def.format(val);

      if (this.prevGenome) {
        const prevVal = def.read(this.prevGenome);
        const span = def.max - def.min;
        const p0 = Math.max(0, Math.min(100, ((prevVal - def.min) / span) * 100));
        const p1 = Math.max(0, Math.min(100, ((val - def.min) / span) * 100));
        const moved = Math.abs(p1 - p0) > 2.5;
        trailPrev.style.left = `${p0.toFixed(1)}%`;
        trailPrev.dataset.moved = moved ? 'true' : 'false';
        trailSpan.style.left = `${Math.min(p0, p1).toFixed(1)}%`;
        trailSpan.style.width = `${Math.abs(p1 - p0).toFixed(1)}%`;
        trailSpan.dataset.moved = moved ? 'true' : 'false';
      }
    }
    this.metricInk.textContent = `${resolved.metrics.inkContrast.toFixed(1)}:1`;
    this.metricMuted.textContent = `${resolved.metrics.mutedContrast.toFixed(1)}:1`;
    this.metricAccent.textContent = `${resolved.metrics.accentContrast.toFixed(1)}:1`;
    this.metricBtn.textContent = `${resolved.metrics.accentInkContrast.toFixed(1)}:1`;
  }

  private render(): void {
    this.root.innerHTML = '';

    const head = document.createElement('div');
    head.className = 'inspector-head';

    const tabs = document.createElement('div');
    tabs.className = 'inspector-tabs';

    const tabAnchors = document.createElement('button');
    tabAnchors.type = 'button';
    tabAnchors.className = 'tab-btn';
    tabAnchors.textContent = `Anchors (${GOLDEN_ANCHORS.length})`;
    tabAnchors.setAttribute('aria-selected', 'true');

    const tabGenome = document.createElement('button');
    tabGenome.type = 'button';
    tabGenome.className = 'tab-btn';
    tabGenome.textContent = 'Genome (26d)';
    tabGenome.setAttribute('aria-selected', 'false');

    tabs.append(tabAnchors, tabGenome);

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'icon-btn';
    closeBtn.textContent = 'Close';
    closeBtn.addEventListener('click', () => this.cb.onClose());

    head.append(tabs, closeBtn);

    const body = document.createElement('div');
    body.className = 'inspector-body';

    const anchorsPanel = document.createElement('div');
    anchorsPanel.className = 'anchor-list';

    for (const anchor of GOLDEN_ANCHORS) {
      const preview = resolveGenome(anchor.genome);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'anchor-item';
      btn.innerHTML = `
        <span class="anchor-swatch" style="--sw-bg:${preview.metrics.bgHex};--sw-accent:${preview.metrics.accentHex}"></span>
        <div>
          <div class="anchor-title">${anchor.name}</div>
          <div class="anchor-desc">${anchor.tagline}</div>
        </div>
      `;
      btn.addEventListener('click', () => this.cb.onSelectAnchor(anchor));
      this.anchorButtons.set(anchor.id, btn);
      anchorsPanel.appendChild(btn);
    }

    const genomePanel = document.createElement('div');
    genomePanel.style.display = 'none';

    const metrics = document.createElement('div');
    metrics.className = 'metrics-grid';
    metrics.innerHTML = `
      <div class="metric-box">Body Ink Contrast<strong data-m="ink">--</strong></div>
      <div class="metric-box">Muted Ink Contrast<strong data-m="muted">--</strong></div>
      <div class="metric-box">Accent / Ground<strong data-m="accent">--</strong></div>
      <div class="metric-box">Btn Ink / Accent<strong data-m="btn">--</strong></div>
    `;
    this.metricInk = metrics.querySelector('[data-m="ink"]')!;
    this.metricMuted = metrics.querySelector('[data-m="muted"]')!;
    this.metricAccent = metrics.querySelector('[data-m="accent"]')!;
    this.metricBtn = metrics.querySelector('[data-m="btn"]')!;
    genomePanel.appendChild(metrics);

    for (const group of SLIDER_GROUPS) {
      const h = document.createElement('div');
      h.className = 'slider-group-title';
      h.textContent = group.title;
      genomePanel.appendChild(h);

      for (const def of group.items) {
        const row = document.createElement('div');
        row.className = 'slider-row';

        const label = document.createElement('label');
        label.htmlFor = `g-${def.id}`;
        label.textContent = def.label;

        const out = document.createElement('output');
        out.textContent = '0.00';

        const input = document.createElement('input');
        input.id = `g-${def.id}`;
        input.type = 'range';
        input.min = String(def.min);
        input.max = String(def.max);
        input.step = String(def.step);
        input.addEventListener('input', () => {
          const next = cloneGenome(this.cb.getTargetGenome());
          def.write(next, Number(input.value));
          out.textContent = def.format(Number(input.value));
          this.cb.onManualGenomeEdit(next);
        });

        const trail = document.createElement('div');
        trail.className = 'slider-trail';
        const trailSpan = document.createElement('span');
        trailSpan.className = 'slider-trail-span';
        const trailPrev = document.createElement('span');
        trailPrev.className = 'slider-trail-prev';
        trail.append(trailSpan, trailPrev);

        row.append(label, out, input, trail);
        genomePanel.appendChild(row);
        this.sliders.set(def.id, { input, out, trailSpan, trailPrev, def });
      }
    }

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'copy-json-btn';
    copyBtn.textContent = 'Copy Genome JSON';
    copyBtn.addEventListener('click', async () => {
      const g = this.cb.getTargetGenome();
      const payload = JSON.stringify(g, null, 2);
      try {
        await navigator.clipboard.writeText(payload);
        copyBtn.textContent = 'Copied 26-dim Genome JSON';
        setTimeout(() => (copyBtn.textContent = 'Copy Genome JSON'), 1600);
      } catch {
        copyBtn.textContent = 'Clipboard unavailable';
      }
    });
    genomePanel.appendChild(copyBtn);

    const setTab = (next: 'anchors' | 'genome') => {
      this.tab = next;
      tabAnchors.setAttribute('aria-selected', String(this.tab === 'anchors'));
      tabGenome.setAttribute('aria-selected', String(this.tab === 'genome'));
      anchorsPanel.style.display = this.tab === 'anchors' ? 'flex' : 'none';
      genomePanel.style.display = this.tab === 'genome' ? 'block' : 'none';
    };
    this.setTabFn = setTab;

    tabAnchors.addEventListener('click', () => setTab('anchors'));
    tabGenome.addEventListener('click', () => setTab('genome'));

    body.append(anchorsPanel, genomePanel);
    this.root.append(head, body);
  }
}
