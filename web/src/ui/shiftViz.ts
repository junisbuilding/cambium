import {
  EvolutionDiff,
  PerceptualAxisPoint,
  computeEvolutionDiff,
  computePerceptualAxes,
} from '../engine/diff';
import { CambiumGenome, GENOME_DIM } from '../engine/genome';

const SVG_NS = 'http://www.w3.org/2000/svg';
const SIZE = 188;
const CX = SIZE / 2;
const CY = SIZE / 2;
const R_MIN = 14;
const R_MAX = 64;
const R_LABEL = 79;

function polarXY(index: number, count: number, value: number): [number, number] {
  const angle = -Math.PI / 2 + (index * 2 * Math.PI) / count;
  const r = R_MIN + value * (R_MAX - R_MIN);
  return [CX + r * Math.cos(angle), CY + r * Math.sin(angle)];
}

function buildClosedPath(axes: PerceptualAxisPoint[]): string {
  const n = axes.length;
  const pts = axes.map((a, i) => polarXY(i, n, a.value));
  // Smooth organic closed Catmull-Rom-like quadratic curve through midpoints
  let d = '';
  for (let i = 0; i < n; i++) {
    const curr = pts[i];
    const next = pts[(i + 1) % n];
    const midX = (curr[0] + next[0]) * 0.5;
    const midY = (curr[1] + next[1]) * 0.5;
    if (i === 0) {
      const prev = pts[n - 1];
      const startX = (prev[0] + curr[0]) * 0.5;
      const startY = (prev[1] + curr[1]) * 0.5;
      d += `M ${startX.toFixed(1)} ${startY.toFixed(1)} `;
    }
    d += `Q ${curr[0].toFixed(1)} ${curr[1].toFixed(1)} ${midX.toFixed(1)} ${midY.toFixed(1)} `;
  }
  return d + 'Z';
}

export interface ShiftVizCallbacks {
  onCompareStart: () => void;
  onCompareEnd: () => void;
  onOpenInspector: () => void;
}

/**
 * Live 8-axis Cambium Shift Ring SVG + Top Perceptual Shift chips + Press-and-Hold A/B compare.
 * Animates the solid current ring at 60fps alongside the spring physics while keeping
 * the previous state's dashed contour pinned as a visual reference.
 */
export class ShiftVizController {
  private prevPath!: SVGPathElement;
  private livePath!: SVGPathElement;
  private deltaLines: SVGLineElement[] = [];
  private liveDots: SVGCircleElement[] = [];
  private axisLabels: SVGTextElement[] = [];

  private swatchPrev!: HTMLElement;
  private swatchNext!: HTMLElement;
  private gateSummary!: HTMLElement;
  private shiftList!: HTMLElement;
  private compareBtn!: HTMLButtonElement;

  private prevAxes: PerceptualAxisPoint[] = [];
  private comparing = false;
  private cb: ShiftVizCallbacks;

  constructor(
    panelContainer: HTMLElement,
    callbacks: ShiftVizCallbacks
  ) {
    this.cb = callbacks;
    this.render(panelContainer);
  }

  private render(container: HTMLElement): void {
    container.innerHTML = '';

    const grid = document.createElement('div');
    grid.className = 'shift-grid';

    // --- Left: Concentric Cambium Shift Ring SVG ---
    const svgWrap = document.createElement('div');
    svgWrap.className = 'shift-ring-wrap';

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${SIZE} ${SIZE}`);
    svg.setAttribute('class', 'shift-svg');
    svg.setAttribute('aria-label', '8-axis perceptual shift ring comparing previous and current states');

    // Guide rings (25%, 50%, 75%, 100%)
    for (const frac of [0.25, 0.5, 0.75, 1.0]) {
      const c = document.createElementNS(SVG_NS, 'circle');
      c.setAttribute('cx', String(CX));
      c.setAttribute('cy', String(CY));
      c.setAttribute('r', (R_MIN + frac * (R_MAX - R_MIN)).toFixed(1));
      c.setAttribute('class', 'shift-guide');
      svg.appendChild(c);
    }

    const labels = ['Light', 'Warmth', 'Vivid', 'Serif', 'Weight', 'Soft', 'Airy', 'Tempo'];
    for (let i = 0; i < 8; i++) {
      const angle = -Math.PI / 2 + (i * 2 * Math.PI) / 8;
      const [x2, y2] = polarXY(i, 8, 1.0);
      const spoke = document.createElementNS(SVG_NS, 'line');
      spoke.setAttribute('x1', String(CX));
      spoke.setAttribute('y1', String(CY));
      spoke.setAttribute('x2', x2.toFixed(1));
      spoke.setAttribute('y2', y2.toFixed(1));
      spoke.setAttribute('class', 'shift-spoke');
      svg.appendChild(spoke);

      const lx = CX + R_LABEL * Math.cos(angle);
      const ly = CY + R_LABEL * Math.sin(angle);
      const txt = document.createElementNS(SVG_NS, 'text');
      txt.setAttribute('x', lx.toFixed(1));
      txt.setAttribute('y', (ly + 3).toFixed(1));
      txt.setAttribute('text-anchor', 'middle');
      txt.setAttribute('class', 'shift-axis-label');
      txt.textContent = labels[i];
      svg.appendChild(txt);
      this.axisLabels.push(txt);
    }

    // Dashed previous-state ring
    this.prevPath = document.createElementNS(SVG_NS, 'path');
    this.prevPath.setAttribute('class', 'shift-prev-ring');
    svg.appendChild(this.prevPath);

    // Live animated current-state ring
    this.livePath = document.createElementNS(SVG_NS, 'path');
    this.livePath.setAttribute('class', 'shift-live-ring');
    svg.appendChild(this.livePath);

    // Per-axis delta vectors & live dots
    for (let i = 0; i < 8; i++) {
      const dl = document.createElementNS(SVG_NS, 'line');
      dl.setAttribute('class', 'shift-delta-vec');
      svg.appendChild(dl);
      this.deltaLines.push(dl);

      const dot = document.createElementNS(SVG_NS, 'circle');
      dot.setAttribute('r', '2.8');
      dot.setAttribute('class', 'shift-live-dot');
      svg.appendChild(dot);
      this.liveDots.push(dot);
    }

    svgWrap.appendChild(svg);

    const legend = document.createElement('div');
    legend.className = 'shift-legend';
    legend.innerHTML = `
      <span><i class="leg-prev"></i>Previous</span>
      <span><i class="leg-curr"></i>Current</span>
    `;
    svgWrap.appendChild(legend);

    // --- Right: Palette Transition + Top Perceptual Deltas + Hold to Compare ---
    const right = document.createElement('div');
    right.className = 'shift-details';

    const headerRow = document.createElement('div');
    headerRow.className = 'shift-header-row';

    const palettePair = document.createElement('div');
    palettePair.className = 'shift-palette-pair';
    palettePair.innerHTML = `
      <span class="shift-swatch" data-s="prev" title="Previous palette"></span>
      <span class="shift-arrow" aria-hidden="true">→</span>
      <span class="shift-swatch" data-s="next" title="Current palette"></span>
      <span class="shift-gate-pill" data-s="gate">Root state</span>
    `;
    this.swatchPrev = palettePair.querySelector('[data-s="prev"]')!;
    this.swatchNext = palettePair.querySelector('[data-s="next"]')!;
    this.gateSummary = palettePair.querySelector('[data-s="gate"]')!;

    this.compareBtn = document.createElement('button');
    this.compareBtn.type = 'button';
    this.compareBtn.className = 'compare-btn';
    this.compareBtn.title = 'Hold (or hold backslash \\) to preview the previous state';
    this.compareBtn.textContent = 'Hold to compare';

    const anchorScrollAround = (fn: () => void) => {
      const beforeTop = this.compareBtn.getBoundingClientRect().top;
      fn();
      const afterTop = this.compareBtn.getBoundingClientRect().top;
      if (Math.abs(afterTop - beforeTop) > 0.5) {
        window.scrollBy(0, afterTop - beforeTop);
      }
    };

    const startCompare = () => {
      if (this.comparing) return;
      this.comparing = true;
      this.compareBtn.dataset.active = 'true';
      this.compareBtn.textContent = 'Viewing previous';
      anchorScrollAround(() => this.cb.onCompareStart());
    };
    const endCompare = () => {
      if (!this.comparing) return;
      this.comparing = false;
      this.compareBtn.dataset.active = 'false';
      this.compareBtn.textContent = 'Hold to compare';
      anchorScrollAround(() => this.cb.onCompareEnd());
    };

    this.compareBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      try {
        this.compareBtn.setPointerCapture(e.pointerId);
      } catch {
        // ignore synthetic events
      }
      startCompare();
    });
    window.addEventListener('pointerup', endCompare);
    window.addEventListener('pointercancel', endCompare);
    this.compareBtn.addEventListener('keydown', (e) => {
      if (e.key === ' ' || e.key === 'Enter') {
        e.preventDefault();
        startCompare();
      }
    });
    this.compareBtn.addEventListener('keyup', (e) => {
      if (e.key === ' ' || e.key === 'Enter') endCompare();
    });

    // Global `\` press-and-hold shortcut (when not typing in an input)
    window.addEventListener('keydown', (e) => {
      if (e.key === '\\' && !e.repeat && document.activeElement?.tagName !== 'INPUT') {
        startCompare();
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.key === '\\') endCompare();
    });

    const actions = document.createElement('div');
    actions.className = 'shift-actions';

    const inspectLink = document.createElement('button');
    inspectLink.type = 'button';
    inspectLink.className = 'shift-inspect-link';
    inspectLink.textContent = `Inspect ${GENOME_DIM} tokens`;
    inspectLink.addEventListener('click', () => this.cb.onOpenInspector());

    actions.append(this.compareBtn, inspectLink);
    headerRow.append(palettePair, actions);

    this.shiftList = document.createElement('div');
    this.shiftList.className = 'shift-chips';

    right.append(headerRow, this.shiftList);
    grid.append(svgWrap, right);
    container.appendChild(grid);
  }

  /** Called whenever a new evolution transition starts (prev -> target). */
  public setTransition(
    prev: CambiumGenome,
    next: CambiumGenome,
    gate?: Float32Array | null
  ): EvolutionDiff {
    const diff = computeEvolutionDiff(prev, next, gate);
    this.prevAxes = diff.prevAxes;
    this.prevPath.setAttribute('d', buildClosedPath(diff.prevAxes));

    this.swatchPrev.style.setProperty('--sw-bg', diff.prevBgHex);
    this.swatchPrev.style.setProperty('--sw-accent', diff.prevAccentHex);
    this.swatchNext.style.setProperty('--sw-bg', diff.nextBgHex);
    this.swatchNext.style.setProperty('--sw-accent', diff.nextAccentHex);

    if (gate) {
      this.gateSummary.textContent = `${diff.movedCount} of ${GENOME_DIM} tokens moved`;
    } else if (diff.topShifts.length === 0) {
      this.gateSummary.textContent = 'Initial state';
    } else {
      this.gateSummary.textContent = `${diff.topShifts.length} notable shifts`;
    }

    // Render top shift rows in specimen panel
    this.shiftList.innerHTML = '';

    if (diff.topShifts.length === 0) {
      const empty = document.createElement('span');
      empty.className = 'shift-empty';
      empty.textContent = 'Enter a prompt below to see what shifts from the previous state.';
      this.shiftList.appendChild(empty);
      return diff;
    }

    for (const item of diff.topShifts) {
      const row = document.createElement('div');
      row.className = 'shift-row';
      const arrow = item.direction === 'up' ? '↑' : item.direction === 'down' ? '↓' : '→';
      const swatchHtml =
        item.swatchFrom && item.swatchTo
          ? `<span class="mini-sw" style="background:${item.swatchFrom}"></span><span class="mini-arr">→</span><span class="mini-sw" style="background:${item.swatchTo}"></span>`
          : `<span class="shift-dir">${arrow}</span>`;
      row.innerHTML = `
        ${swatchHtml}
        <span class="shift-pill-label">${item.label}</span>
        <span class="shift-pill-detail">${item.detail}</span>
      `;
      this.shiftList.appendChild(row);
    }

    this.updateLiveFrame(next);
    return diff;
  }

  /** Called at 60fps from the spring engine so the live Shift Ring breathes smoothly. */
  public updateLiveFrame(liveGenome: CambiumGenome): void {
    const liveAxes = computePerceptualAxes(liveGenome);
    this.livePath.setAttribute('d', buildClosedPath(liveAxes));

    for (let i = 0; i < 8; i++) {
      const [lx, ly] = polarXY(i, 8, liveAxes[i].value);
      const dot = this.liveDots[i];
      dot.setAttribute('cx', lx.toFixed(1));
      dot.setAttribute('cy', ly.toFixed(1));

      const prevVal = this.prevAxes[i]?.value ?? liveAxes[i].value;
      const moved = Math.abs(liveAxes[i].value - prevVal) > 0.08;
      dot.dataset.moved = moved ? 'true' : 'false';
      this.axisLabels[i].dataset.moved = moved ? 'true' : 'false';

      const [px, py] = polarXY(i, 8, prevVal);
      const line = this.deltaLines[i];
      line.setAttribute('x1', px.toFixed(1));
      line.setAttribute('y1', py.toFixed(1));
      line.setAttribute('x2', lx.toFixed(1));
      line.setAttribute('y2', ly.toFixed(1));
      line.dataset.moved = moved ? 'true' : 'false';
    }
  }
}
