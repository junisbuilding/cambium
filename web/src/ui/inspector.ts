import { GOLDEN_ANCHORS, GoldenAnchor } from '../engine/anchors';
import {
  CambiumGenome,
  GENOME_DIM,
  GENOME_KEYS,
  cloneGenome,
  degToUnit,
  getAccentHueDeg,
  getBgHueDeg,
} from '../engine/genome';
import { ResolvedTokens, resolveGenome } from '../engine/resolver';
import { WordPieceToken } from '../ml/wordpiece';

export type InspectorTab = 'anchors' | 'genome' | 'model';

export interface ModelPanelTelemetry {
  prompt: string;
  tokens: WordPieceToken[];
  gate: Float32Array | null;
  latencyMs: number | null;
  backend: 'webgpu' | 'cpu' | 'preview';
  precision?: 'f16' | 'f32';
  ready: boolean;
  textEncoderLabel?: string;
  flowHeadLabel?: string;
}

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
      { id: 'surface_pattern', label: 'surface_pattern (grid ↔ wash)', min: -1, max: 1, step: 0.02, read: (g) => g.surface_pattern, write: (g, v) => (g.surface_pattern = v), format: (v) => v <= -0.1 ? `grid ${Math.abs(v).toFixed(2)}` : v >= 0.1 ? `wash +${v.toFixed(2)}` : 'flat' },
      { id: 'accent_dominance', label: 'accent_dominance', min: 0, max: 1, step: 0.01, read: (g) => g.accent_dominance, write: (g, v) => (g.accent_dominance = v), format: (v) => v.toFixed(2) },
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
      { id: 'type_width', label: 'type_width (wdth)', min: 0, max: 1, step: 0.01, read: (g) => g.type_width, write: (g, v) => (g.type_width = v), format: (v) => `${Math.round(62 + (125 - 62) * v)}%` },
      { id: 'type_contrast', label: 'type_contrast (pairing)', min: 0, max: 1, step: 0.01, read: (g) => g.type_contrast, write: (g, v) => (g.type_contrast = v), format: (v) => v >= 0.5 ? 'paired' : 'unified' },
      { id: 'display_style', label: 'display_style (CAPS ↔ italic)', min: -1, max: 1, step: 0.02, read: (g) => g.display_style, write: (g, v) => (g.display_style = v), format: (v) => v <= -0.35 ? 'UPPER' : v >= 0.35 ? 'italic' : 'normal' },
    ],
  },
  {
    title: 'Geometry & Tactility',
    items: [
      { id: 'radius', label: 'radius', min: 0, max: 1, step: 0.01, read: (g) => g.radius, write: (g, v) => (g.radius = v), format: (v) => v.toFixed(2) },
      { id: 'border_weight', label: 'border_weight', min: 0, max: 1, step: 0.01, read: (g) => g.border_weight, write: (g, v) => (g.border_weight = v), format: (v) => v.toFixed(2) },
      { id: 'elevation', label: 'elevation', min: 0, max: 1, step: 0.01, read: (g) => g.elevation, write: (g, v) => (g.elevation = v), format: (v) => v.toFixed(2) },
      { id: 'ornament_rules', label: 'ornament_rules', min: 0, max: 1, step: 0.01, read: (g) => g.ornament_rules, write: (g, v) => (g.ornament_rules = v), format: (v) => v.toFixed(2) },
      { id: 'card_material', label: 'card_material (flush ↔ placard)', min: 0, max: 1, step: 0.01, read: (g) => g.card_material, write: (g, v) => (g.card_material = v), format: (v) => v < 0.3 ? 'flush' : v >= 0.72 ? 'placard' : 'tonal' },
    ],
  },
  {
    title: 'Layout & Rhythm',
    items: [
      { id: 'density', label: 'density', min: 0, max: 1, step: 0.01, read: (g) => g.density, write: (g, v) => (g.density = v), format: (v) => v.toFixed(2) },
      { id: 'measure', label: 'measure', min: 0, max: 1, step: 0.01, read: (g) => g.measure, write: (g, v) => (g.measure = v), format: (v) => v.toFixed(2) },
      { id: 'alignment', label: 'alignment', min: 0, max: 1, step: 0.01, read: (g) => g.alignment, write: (g, v) => (g.alignment = v), format: (v) => v.toFixed(2) },
      { id: 'layout_structure', label: 'layout_structure', min: 0, max: 1, step: 0.01, read: (g) => g.layout_structure, write: (g, v) => (g.layout_structure = v), format: (v) => v >= 0.74 ? 'grid' : v >= 0.38 ? '2-col' : '1-col' },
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
  onTabChange?: (tab: InspectorTab) => void;
  onInspectGate?: () => void;
  onCopyTokens?: () => void;
}

const GATE_GROUPS: Array<{ label: string; indices: number[] }> = [
  { label: 'Color', indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30, 32] },
  { label: 'Type', indices: [11, 12, 13, 14, 15, 16, 27, 28, 29] },
  { label: 'Geom', indices: [17, 18, 19, 20, 31] },
  { label: 'Layout', indices: [21, 22, 23, 26] },
  { label: 'Motion', indices: [24, 25] },
];

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export class InspectorController {
  private root: HTMLElement;
  private tab: InspectorTab = 'anchors';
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
  private modelBody!: HTMLElement;
  private anchorButtons = new Map<string, HTMLButtonElement>();
  private cb: InspectorCallbacks;

  constructor(container: HTMLElement, callbacks: InspectorCallbacks) {
    this.root = container;
    this.cb = callbacks;
    this.render();
  }

  private setTabFn?: (tab: InspectorTab, userInitiated?: boolean) => void;

  public setOpen(open: boolean, tab?: InspectorTab): void {
    this.root.dataset.open = open ? 'true' : 'false';
    if (open && tab && this.setTabFn) {
      this.setTabFn(tab, false);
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

  public syncModelTelemetry(data: ModelPanelTelemetry): void {
    if (!this.modelBody) return;

    const runtimeStr =
      data.backend === 'webgpu'
        ? data.precision
          ? `Local GPU (WebGPU · ${data.precision})`
          : 'Local GPU (WebGPU)'
        : data.backend === 'cpu'
          ? 'Local CPU (fallback)'
          : 'Loading local weights…';
    const latencyStr =
      data.latencyMs !== null ? `${Math.round(data.latencyMs)} ms` : data.ready ? 'Ready' : '—';

    const tokenHtml =
      data.tokens.length > 0
        ? data.tokens
            .slice(0, 16)
            .map(
              (tok) =>
                `<span class="lf-tok" title="vocab id ${tok.id}"><span>${escapeHtml(tok.piece)}</span><em>${tok.id}</em></span>`
            )
            .join('') +
          (data.tokens.length > 16 ? `<span class="lf-tok-more">+${data.tokens.length - 16}</span>` : '')
        : `<span class="lf-meta">“${escapeHtml(data.prompt)}”</span>`;

    const gate = data.gate;
    const groupsHtml = GATE_GROUPS.map((grp) => {
      const bars: string[] = [];
      for (const i of grp.indices) {
        const val = gate ? (i < gate.length ? gate[i] : 0) : 1.0;
        const pct = Math.max(8, Math.round(val * 100));
        const active = val > 0.35;
        const key = GENOME_KEYS[i];
        bars.push(
          `<span class="lf-gbar-wrap" data-dim="${key}" data-val="${val.toFixed(2)}"><i class="lf-gbar" data-active="${active}" style="height:${pct}%"></i></span>`
        );
      }
      return `
        <div class="lf-gcol">
          <div class="lf-gbars">${bars.join('')}</div>
          <span class="lf-glbl">${grp.label}</span>
        </div>
      `;
    }).join('');

    const movedCount = gate ? Array.from(gate).filter((v) => v > 0.35).length : GENOME_DIM;
    const gateNote = gate
      ? `${movedCount}/${GENOME_DIM} changed · ${GENOME_DIM - movedCount} held steady`
      : 'Submit a prompt or nudge to see live gating';

    const textEncStr = data.textEncoderLabel ?? 'all-MiniLM-L6-v2 + attn readout';
    const flowHeadStr = data.flowHeadLabel ?? '1.62M · 12-step flow';

    this.modelBody.innerHTML = `
      <div class="metrics-grid">
        <div class="metric-box">Runtime<strong>${runtimeStr}</strong></div>
        <div class="metric-box">Last Inference<strong>${latencyStr}</strong></div>
        <div class="metric-box">Text Encoder<strong>${escapeHtml(textEncStr)}</strong></div>
        <div class="metric-box">Decision Head<strong>${escapeHtml(flowHeadStr)}</strong></div>
      </div>

      <p class="model-blurb">
        Every prompt runs locally in your browser with zero server calls: a lightweight sentence-embedding
        model reads the text, and a small custom flow model steers the relevant design tokens.
      </p>

      <div class="slider-group-title">Last Input Tokens</div>
      <div class="lf-tokens">${tokenHtml}</div>

      <div class="slider-group-title">Which Dimensions Moved</div>
      <div class="model-gate-note" id="insp-gate-note">${gateNote}</div>
      <div class="lf-gate-grid">${groupsHtml}</div>
    `;

    const noteEl = this.modelBody.querySelector<HTMLElement>('#insp-gate-note');
    const hoveredDims = new Set<string>();
    this.modelBody.querySelectorAll<HTMLElement>('.lf-gbar-wrap').forEach((el) => {
      el.addEventListener('pointerenter', () => {
        if (!noteEl) return;
        const dim = el.dataset.dim ?? '';
        const val = Number(el.dataset.val ?? 1);
        noteEl.textContent = gate
          ? `${dim} · gate ${val.toFixed(2)} (${val > 0.35 ? 'changed' : 'held steady'})`
          : `${dim} · preset`;
        if (dim) {
          hoveredDims.add(dim);
          if (hoveredDims.size === 3) {
            this.cb.onInspectGate?.();
          }
        }
      });
    });
    this.modelBody.querySelector('.lf-gate-grid')?.addEventListener('pointerleave', () => {
      if (noteEl) noteEl.textContent = gateNote;
    });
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
    tabAnchors.textContent = `Presets (${GOLDEN_ANCHORS.length})`;
    tabAnchors.setAttribute('aria-selected', 'true');

    const tabGenome = document.createElement('button');
    tabGenome.type = 'button';
    tabGenome.className = 'tab-btn';
    tabGenome.textContent = `Tokens (${GENOME_DIM})`;
    tabGenome.setAttribute('aria-selected', 'false');

    const tabModel = document.createElement('button');
    tabModel.type = 'button';
    tabModel.className = 'tab-btn';
    tabModel.textContent = 'Model';
    tabModel.setAttribute('aria-selected', 'false');

    tabs.append(tabAnchors, tabGenome, tabModel);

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
    copyBtn.textContent = 'Copy Token JSON';
    copyBtn.addEventListener('click', async () => {
      const g = this.cb.getTargetGenome();
      const payload = JSON.stringify(g, null, 2);
      try {
        await navigator.clipboard.writeText(payload);
        this.cb.onCopyTokens?.();
        copyBtn.textContent = `Copied ${GENOME_DIM}-token JSON`;
        setTimeout(() => (copyBtn.textContent = 'Copy Token JSON'), 1600);
      } catch {
        copyBtn.textContent = 'Clipboard unavailable';
      }
    });
    genomePanel.appendChild(copyBtn);

    const modelPanel = document.createElement('div');
    modelPanel.className = 'model-panel';
    modelPanel.style.display = 'none';
    this.modelBody = modelPanel;

    const setTab = (next: InspectorTab, userInitiated = false) => {
      this.tab = next;
      tabAnchors.setAttribute('aria-selected', String(this.tab === 'anchors'));
      tabGenome.setAttribute('aria-selected', String(this.tab === 'genome'));
      tabModel.setAttribute('aria-selected', String(this.tab === 'model'));
      anchorsPanel.style.display = this.tab === 'anchors' ? 'flex' : 'none';
      genomePanel.style.display = this.tab === 'genome' ? 'block' : 'none';
      modelPanel.style.display = this.tab === 'model' ? 'block' : 'none';
      if (userInitiated) {
        this.cb.onTabChange?.(next);
      }
    };
    this.setTabFn = setTab;

    tabAnchors.addEventListener('click', () => setTab('anchors', true));
    tabGenome.addEventListener('click', () => setTab('genome', true));
    tabModel.addEventListener('click', () => setTab('model', true));

    body.append(anchorsPanel, genomePanel, modelPanel);
    this.root.append(head, body);
  }
}
