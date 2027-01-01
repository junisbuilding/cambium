import {
  CambiumGenome,
  GENOME_DIM,
  GENOME_KEYS,
  getAccentHueDeg,
  getBgHueDeg,
  lerp,
} from '../engine/genome';
import { formatOklch } from '../engine/oklch';
import { ResolvedTokens, resolveGenome } from '../engine/resolver';
import { SalienceSnapshot } from '../engine/salience';
import { WordPieceToken } from '../ml/wordpiece';

export type EffectiveLensMode = 'balanced' | 'design' | 'ml';

export interface LensTelemetry {
  prompt: string;
  genome: CambiumGenome;
  resolved: ResolvedTokens;
  gate: Float32Array | null;
  tokens: WordPieceToken[];
  latencyMs: number | null;
  backend: 'webgpu' | 'cpu' | 'preview';
  precision?: 'f16' | 'f32';
  textEncoderLabel?: string;
  salienceDelta: number | null;
}

const SPECIMEN_GLYPHS = ['Aa', 'Ag', 'Rg', '01'];

const GATE_GROUPS: Array<{ label: string; indices: number[] }> = [
  { label: 'Color', indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30, 32] },
  { label: 'Type', indices: [11, 12, 13, 14, 15, 16, 27, 28, 29] },
  { label: 'Geom', indices: [17, 18, 19, 20, 31] },
  { label: 'Layout', indices: [21, 22, 23, 26] },
  { label: 'Motion', indices: [24, 25] },
];

export function resolveEffectiveLensMode(snap: SalienceSnapshot): EffectiveLensMode {
  if (snap.lens === 'design') return 'design';
  if (snap.lens === 'ml') return 'ml';
  if (snap.lens === 'balanced') return 'balanced';
  // Auto mode follows inferred leaning once salience clears threshold
  if (snap.ml >= 0.6 && snap.ml >= snap.design + 0.08) return 'ml';
  if (snap.design >= 0.6 && snap.design >= snap.ml + 0.08) return 'design';
  return 'balanced';
}

/** Simulate exact damped harmonic oscillator response 0 -> 1 over 0..0.95s for the live Design spring SVG. */
function buildSpringCurvePath(stiffness: number, damping: number, w = 156, h = 54): string {
  let x = 0;
  let v = 0;
  const target = 1;
  const dt = 0.008;
  const steps = 115;
  const padY = 9;
  const usableH = h - padY * 2;
  const pts: string[] = [];

  for (let i = 0; i <= steps; i++) {
    const px = (i / steps) * w;
    // Map [0, 1.25] vertically so slight spring overshoot renders cleanly without clipping
    const normY = Math.max(-0.08, Math.min(1.24, x));
    const py = h - padY - (normY / 1.24) * usableH;
    pts.push(`${i === 0 ? 'M' : 'L'}${px.toFixed(1)} ${py.toFixed(1)}`);
    const accel = -stiffness * (x - target) - damping * v;
    v += accel * dt;
    x += v * dt;
  }
  return pts.join(' ');
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Live, audience-adaptive figure inside Section 01.
 * Driven 100% by real data from the user's last prompt & current genome, morphing
 * cleanly between Balanced (plain trace), Design (OKLCH ladder + variable font Aa + spring),
 * and ML (WordPiece token IDs + 26-bar preservation gate + WGSL/ODE readout).
 */
export class LensFigureController {
  private root: HTMLElement;
  private mode: EffectiveLensMode = 'balanced';
  private glyphIdx = 0;
  private lastData: LensTelemetry | null = null;
  private onInteract?: (kind: 'design' | 'ml') => void;

  constructor(container: HTMLElement, onInteract?: (kind: 'design' | 'ml') => void) {
    this.root = container;
    this.onInteract = onInteract;
  }

  public update(mode: EffectiveLensMode, data: LensTelemetry): void {
    this.mode = mode;
    this.lastData = data;
    this.render();
  }

  public getMode(): EffectiveLensMode {
    return this.mode;
  }

  private render(): void {
    const d = this.lastData;
    if (!d) return;

    this.root.dataset.lensMode = this.mode;

    if (this.mode === 'balanced') {
      this.renderBalanced(d);
    } else if (this.mode === 'design') {
      this.renderDesign(d);
    } else {
      this.renderMl(d);
    }
  }

  private renderBalanced(d: LensTelemetry): void {
    const g = d.genome;
    const r = d.resolved;
    const voice =
      r.displayVoice === 'serif'
        ? 'Serif'
        : r.displayVoice === 'grotesque'
          ? 'Grotesque'
          : g.type_mono > 0.55
            ? 'Mono'
            : 'Sans';
    const polarity = r.isDark ? 'Dark' : 'Light';
    const measure = `${Math.round(lerp(44, 76, g.measure))}ch`;

    let activeCount = GENOME_DIM;
    if (d.gate) {
      activeCount = 0;
      for (let i = 0; i < d.gate.length; i++) if (d.gate[i] > 0.35) activeCount++;
    }
    const tokenNote = d.gate
      ? activeCount >= Math.round(GENOME_DIM * 0.82)
        ? `All ${GENOME_DIM} tokens updated`
        : `${activeCount} nudged · ${GENOME_DIM - activeCount} held`
      : `${GENOME_DIM} continuous tokens`;

    const promptPreview = d.prompt.length > 44 ? `${d.prompt.slice(0, 42)}…` : d.prompt;

    this.root.innerHTML = `
      <div class="lf-balanced">
        <div class="lf-step">
          <span class="lf-k">Input</span>
          <span class="lf-v">“${escapeHtml(promptPreview)}”</span>
        </div>
        <span class="lf-arrow" aria-hidden="true">→</span>
        <div class="lf-step">
          <span class="lf-k">Decision</span>
          <span class="lf-v">${tokenNote}</span>
        </div>
        <span class="lf-arrow" aria-hidden="true">→</span>
        <div class="lf-step">
          <span class="lf-k">Live page</span>
          <span class="lf-v lf-v-swatch">
            <i class="lf-dot" style="--sw-bg:${r.metrics.bgHex};--sw-accent:${r.metrics.accentHex}"></i>
            ${voice} · ${polarity} · ${measure}
          </span>
        </div>
      </div>
    `;
  }

  private renderDesign(d: LensTelemetry): void {
    const g = d.genome;
    const r = d.resolved;
    const p = r.palette;

    const swatches = [
      { name: 'bg', color: formatOklch(p.bg), l: Math.round(p.bg.l * 100) },
      { name: 'surf', color: formatOklch(p.surface1), l: Math.round(p.surface1.l * 100) },
      { name: 'line', color: formatOklch(p.border), l: Math.round(p.border.l * 100) },
      { name: 'muted', color: formatOklch(p.inkMuted), l: Math.round(p.inkMuted.l * 100) },
      { name: 'ink', color: formatOklch(p.ink), l: Math.round(p.ink.l * 100) },
      { name: 'accent', color: formatOklch(p.accent), l: Math.round(p.accent.l * 100) },
    ];

    const bgHue = Math.round(getBgHueDeg(g));
    const acHue = Math.round(getAccentHueDeg(g));
    const wght = Math.round(lerp(260, 880, g.display_weight));
    const axisDesc = r.serifActive
      ? `Fraunces · wght ${wght} · SOFT ${Math.round(g.type_organic * 100)}`
      : `Recursive · wght ${wght} · MONO ${g.type_mono.toFixed(2)} · CASL ${g.type_organic.toFixed(2)}`;

    const springPath = buildSpringCurvePath(r.spring.stiffness, r.spring.damping);
    const settleTargetY = 54 - 9 - (1 / 1.24) * (54 - 18);
    const glyph = SPECIMEN_GLYPHS[this.glyphIdx % SPECIMEN_GLYPHS.length];

    this.root.innerHTML = `
      <div class="lf-design">
        <div class="lf-block">
          <div class="lf-head">
            <span>Color &amp; Contrast Ladder</span>
            <span class="lf-meta">ground ${bgHue}° · accent ${acHue}° · ink ${r.metrics.inkContrast.toFixed(1)}:1</span>
          </div>
          <div class="lf-ladder">
            ${swatches
              .map(
                (s) => `
              <div class="lf-swatch-col" title="${s.name}: L=${s.l}%">
                <span class="lf-swatch-chip" style="background:${s.color}"></span>
                <span class="lf-swatch-lbl">${s.name}</span>
                <span class="lf-swatch-val">L${s.l}</span>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div class="lf-design-split">
          <div class="lf-block lf-type-block">
            <div class="lf-head">
              <span>Variable Axis</span>
              <span class="lf-meta">tap glyph</span>
            </div>
            <div class="lf-type-body">
              <button type="button" class="lf-glyph-btn" id="lf-glyph-btn" title="Cycle specimen glyph">${glyph}</button>
              <div class="lf-type-meta">
                <div>${axisDesc}</div>
                <div class="lf-meta">measure ${Math.round(lerp(44, 76, g.measure))}ch · radius ${Math.round(lerp(0, 24, g.radius))}px</div>
              </div>
            </div>
          </div>

          <div class="lf-block lf-spring-block">
            <div class="lf-head">
              <span>Motion Feel</span>
              <span class="lf-meta">stiffness ${Math.round(r.spring.stiffness)} · damping ${Math.round(r.spring.damping)}</span>
            </div>
            <svg class="lf-spring-svg" viewBox="0 0 156 54" aria-label="Current theme spring settle curve">
              <line x1="0" y1="${settleTargetY.toFixed(1)}" x2="156" y2="${settleTargetY.toFixed(1)}" class="lf-spring-ref" />
              <path d="${springPath}" class="lf-spring-path" />
            </svg>
          </div>
        </div>
      </div>
    `;

    const glyphBtn = this.root.querySelector<HTMLButtonElement>('#lf-glyph-btn');
    glyphBtn?.addEventListener('click', () => {
      this.glyphIdx = (this.glyphIdx + 1) % SPECIMEN_GLYPHS.length;
      glyphBtn.textContent = SPECIMEN_GLYPHS[this.glyphIdx];
      this.onInteract?.('design');
    });
  }

  private renderMl(d: LensTelemetry): void {
    // 1. WordPiece token pills (real IDs when tokenizer loaded, else whitespace preview)
    const tokenHtml =
      d.tokens.length > 0
        ? d.tokens
            .slice(0, 14)
            .map(
              (tok) =>
                `<span class="lf-tok" title="vocab id ${tok.id}"><span>${escapeHtml(tok.piece)}</span><em>${tok.id}</em></span>`
            )
            .join('') + (d.tokens.length > 14 ? `<span class="lf-tok-more">+${d.tokens.length - 14}</span>` : '')
        : `<span class="lf-meta">“${escapeHtml(d.prompt)}” (waiting for tokenizer)</span>`;

    // 2. 33-bar Preservation Gate heatmap (grouped by schema)
    const gate = d.gate;
    const groupsHtml = GATE_GROUPS.map((grp) => {
      const bars: string[] = [];
      for (const i of grp.indices) {
        const val = gate ? (i < gate.length ? gate[i] : 0) : 1.0;
        const pct = Math.max(8, Math.round(val * 100));
        const active = val > 0.35;
        const key = GENOME_KEYS[i];
        const title = gate
          ? `${key}: gate ${val.toFixed(2)} (${active ? 'moved' : 'locked'})`
          : `${key}: preset (all ${GENOME_DIM} set directly)`;
        bars.push(
          `<span class="lf-gbar-wrap" data-dim="${key}" data-val="${val.toFixed(2)}" title="${title}"><i class="lf-gbar" data-active="${active}" style="height:${pct}%"></i></span>`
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
    const gateStatus = gate
      ? `${movedCount}/${GENOME_DIM} changed · ${GENOME_DIM - movedCount} held steady`
      : 'Enter a prompt or nudge to inspect which tokens move';

    const backendLabel =
      d.backend === 'webgpu'
        ? d.precision
          ? `local GPU (WebGPU · ${d.precision})`
          : 'local GPU (WebGPU)'
        : d.backend === 'cpu'
          ? 'local CPU'
          : 'preview';
    const latencyLabel = d.latencyMs !== null ? `${Math.round(d.latencyMs)} ms · ${backendLabel}` : backendLabel;
    const salStr =
      d.salienceDelta !== null && Math.abs(d.salienceDelta) >= 0.05
        ? ` · prompt leans ${d.salienceDelta > 0 ? 'ML' : 'Design'}`
        : '';

    this.root.innerHTML = `
      <div class="lf-ml">
        <div class="lf-block">
          <div class="lf-head">
            <span>Input Tokens</span>
            <span class="lf-meta">${d.textEncoderLabel ?? '4L MiniLM SVD-128 + attn readout'}</span>
          </div>
          <div class="lf-tokens">${tokenHtml}</div>
        </div>

        <div class="lf-block">
          <div class="lf-head">
            <span>Which Dimensions Moved</span>
            <span class="lf-meta" id="lf-gate-hover">${gateStatus}</span>
          </div>
          <div class="lf-gate-grid">${groupsHtml}</div>
        </div>

        <div class="lf-pipeline">
          <span>Sentence embedding → 12-step flow model → ${GENOME_DIM} design tokens</span>
          <span>${latencyLabel}${salStr}</span>
        </div>
      </div>
    `;

    // Tactile hover readout over every individual gate bar
    const hoverReadout = this.root.querySelector<HTMLElement>('#lf-gate-hover');
    const barWraps = this.root.querySelectorAll<HTMLElement>('.lf-gbar-wrap');
    const hoveredDims = new Set<string>();
    barWraps.forEach((el) => {
      el.addEventListener('pointerenter', () => {
        if (!hoverReadout) return;
        const dim = el.dataset.dim ?? '';
        const val = Number(el.dataset.val ?? 1);
        hoverReadout.textContent = gate
          ? `${dim} · gate ${val.toFixed(2)} (${val > 0.35 ? 'open' : 'locked'})`
          : `${dim} · preset`;
        if (dim) {
          hoveredDims.add(dim);
          if (hoveredDims.size === 3) {
            this.onInteract?.('ml');
          }
        }
      });
      el.addEventListener('click', () => {
        this.onInteract?.('ml');
      });
    });
    this.root.querySelector('.lf-gate-grid')?.addEventListener('pointerleave', () => {
      if (hoverReadout) hoverReadout.textContent = gateStatus;
    });
  }
}

export { resolveGenome };
