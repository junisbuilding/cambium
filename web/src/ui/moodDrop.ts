import {
  ImageMoodResult,
  SAMPLE_MOOD_PLATES,
  SamplePlateId,
  renderSamplePlateDataUrl,
  senseImageFile,
  senseSamplePlate,
} from '../engine/imageMood';
import { nextPaint } from './nextPaint';
import { startSteerTiming, type SteerTiming } from './steerTiming';

export interface SensedMoodPayload extends ImageMoodResult {
  thumbDataUrl: string;
  plateId?: SamplePlateId;
}

export interface MoodDropOptions {
  labContainer: HTMLElement;
  stripContainer: HTMLElement;
  overlayEl: HTMLElement;
  dockPickBtn: HTMLButtonElement;
  fileInput: HTMLInputElement;
  onMoodSensed: (
    payload: SensedMoodPayload,
    anchorEl?: HTMLElement | null,
    timing?: SteerTiming | null
  ) => void;
  /** Runs `task` as a steer: under the loading indicator, and superseded by later choices. */
  runSteer: (task: (superseded: () => boolean) => Promise<void>) => Promise<void>;
  onError?: (message: string) => void;
}

const PLATE_MIME = 'application/x-cambium-plate';

function extractImageFile(dt: DataTransfer | null): File | null {
  if (!dt) return null;
  if (dt.files && dt.files.length > 0) {
    for (let i = 0; i < dt.files.length; i++) {
      const f = dt.files[i];
      if (f.type.startsWith('image/')) return f;
    }
  }
  if (dt.items && dt.items.length > 0) {
    for (let i = 0; i < dt.items.length; i++) {
      const item = dt.items[i];
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const f = item.getAsFile();
        if (f) return f;
      }
    }
  }
  return null;
}

function isExternalFileDrag(dt: DataTransfer | null): boolean {
  if (!dt) return false;
  const types = Array.from(dt.types || []);
  if (types.includes(PLATE_MIME)) return false;
  return types.includes('Files');
}

export class MoodDropController {
  private readonly labContainer: HTMLElement;
  private readonly stripContainer: HTMLElement;
  private readonly overlayEl: HTMLElement;
  private readonly dockPickBtn: HTMLButtonElement;
  private readonly fileInput: HTMLInputElement;
  private readonly onMoodSensed: MoodDropOptions['onMoodSensed'];
  private readonly runSteer: MoodDropOptions['runSteer'];
  private readonly onError?: (message: string) => void;

  private dropzoneEl!: HTMLElement;
  private readoutEl!: HTMLElement;
  private plateButtons = new Map<SamplePlateId, HTMLButtonElement>();
  private plateDataUrls = new Map<SamplePlateId, string>();
  private internalDragPlate: SamplePlateId | null = null;
  private windowDragDepth = 0;
  private busy = false;

  constructor(opts: MoodDropOptions) {
    this.labContainer = opts.labContainer;
    this.stripContainer = opts.stripContainer;
    this.overlayEl = opts.overlayEl;
    this.dockPickBtn = opts.dockPickBtn;
    this.fileInput = opts.fileInput;
    this.onMoodSensed = opts.onMoodSensed;
    this.runSteer = opts.runSteer;
    this.onError = opts.onError;

    this.renderLab();
    this.bindGlobalEvents();
    this.setActiveMood(null);
  }

  private renderLab(): void {
    this.labContainer.innerHTML = '';

    // 1. Tactile Dropzone
    const dz = document.createElement('div');
    dz.className = 'mood-dropzone';
    dz.setAttribute('role', 'button');
    dz.setAttribute('tabindex', '0');
    dz.setAttribute('aria-label', 'Drop an image, paste with Ctrl+V, or click to pick an image file');
    dz.innerHTML = `
      <div class="mood-dropzone-icon" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
          <rect x="2.25" y="3.25" width="15.5" height="13.5" rx="2" stroke="currentColor" stroke-width="1.35"/>
          <circle cx="7" cy="7.5" r="1.4" fill="currentColor"/>
          <path d="M3.5 14.5L7.6 10.4L10.6 13.2L13.1 10.8L16.5 14.5" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <div class="mood-dropzone-copy">
        <span class="mood-dropzone-title">Drop any image here, paste with Ctrl+V, or drag a sample plate below</span>
        <span class="mood-dropzone-sub">100% local perceptual encoder · &lt;15 ms · nothing uploaded</span>
      </div>
      <span class="mood-dropzone-cta">Pick image</span>
    `;
    this.dropzoneEl = dz;

    dz.addEventListener('click', () => this.fileInput.click());
    dz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        this.fileInput.click();
      }
    });

    dz.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = 'copy';
      }
      dz.dataset.dragover = 'true';
    });

    dz.addEventListener('dragleave', (e) => {
      if (!dz.contains(e.relatedTarget as Node | null)) {
        dz.dataset.dragover = 'false';
      }
    });

    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.dataset.dragover = 'false';
      dz.dataset.plateDrag = 'false';
      this.resetOverlay();

      const plateId =
        (e.dataTransfer?.getData(PLATE_MIME) as SamplePlateId | '') ||
        this.internalDragPlate;
      this.internalDragPlate = null;
      if (plateId) {
        this.triggerSamplePlate(plateId, dz);
        return;
      }

      const file = extractImageFile(e.dataTransfer);
      if (file) {
        void this.processImageFile(file, dz);
      }
    });

    this.labContainer.appendChild(dz);

    // 2. Four Offline Procedural Sample Plates (draggable + single-click)
    const platesGrid = document.createElement('div');
    platesGrid.className = 'mood-plates-grid';
    platesGrid.setAttribute('aria-label', 'Sample specimen plates');

    for (const plate of SAMPLE_MOOD_PLATES) {
      const dataUrl = renderSamplePlateDataUrl(plate.id, 144);
      this.plateDataUrls.set(plate.id, dataUrl);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'mood-plate';
      btn.draggable = true;
      btn.dataset.plateId = plate.id;
      btn.title = `Click or drag "${plate.name}" onto the dropzone to sense its mood`;

      const thumbWrap = document.createElement('span');
      thumbWrap.className = 'mood-plate-thumb';
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = plate.name;
      img.width = 72;
      img.height = 72;
      img.draggable = false;
      thumbWrap.appendChild(img);

      const meta = document.createElement('span');
      meta.className = 'mood-plate-meta';
      const nameEl = document.createElement('span');
      nameEl.className = 'mood-plate-name';
      nameEl.textContent = plate.name;
      const capEl = document.createElement('span');
      capEl.className = 'mood-plate-cap';
      capEl.textContent = plate.caption;
      meta.appendChild(nameEl);
      meta.appendChild(capEl);

      btn.appendChild(thumbWrap);
      btn.appendChild(meta);

      btn.addEventListener('click', () => {
        this.triggerSamplePlate(plate.id, btn);
      });

      btn.addEventListener('dragstart', (e) => {
        this.internalDragPlate = plate.id;
        btn.dataset.dragging = 'true';
        this.dropzoneEl.dataset.plateDrag = 'true';
        if (e.dataTransfer) {
          e.dataTransfer.setData(PLATE_MIME, plate.id);
          e.dataTransfer.setData('text/plain', plate.name);
          e.dataTransfer.effectAllowed = 'copy';
        }
      });

      btn.addEventListener('dragend', () => {
        this.internalDragPlate = null;
        btn.dataset.dragging = 'false';
        this.dropzoneEl.dataset.plateDrag = 'false';
        this.dropzoneEl.dataset.dragover = 'false';
      });

      this.plateButtons.set(plate.id, btn);
      platesGrid.appendChild(btn);
    }

    this.labContainer.appendChild(platesGrid);

    // 3. Live Perceptual Signal Readout
    const readout = document.createElement('div');
    readout.className = 'mood-readout';
    readout.setAttribute('aria-live', 'polite');
    this.readoutEl = readout;
    this.labContainer.appendChild(readout);
  }

  private bindGlobalEvents(): void {
    this.dockPickBtn.addEventListener('click', () => {
      this.fileInput.click();
    });

    this.fileInput.addEventListener('change', () => {
      const file = this.fileInput.files?.[0];
      this.fileInput.value = '';
      if (file) {
        void this.processImageFile(file);
      }
    });

    // Full-window drag-and-drop overlay for external OS image files
    window.addEventListener('dragenter', (e) => {
      if (!isExternalFileDrag(e.dataTransfer)) return;
      e.preventDefault();
      this.windowDragDepth += 1;
      this.overlayEl.dataset.active = 'true';
    });

    window.addEventListener('dragover', (e) => {
      if (!isExternalFileDrag(e.dataTransfer)) return;
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = 'copy';
      }
    });

    window.addEventListener('dragleave', (e) => {
      if (this.windowDragDepth <= 0) return;
      this.windowDragDepth = Math.max(0, this.windowDragDepth - 1);
      if (this.windowDragDepth === 0 || e.relatedTarget === null) {
        this.resetOverlay();
      }
    });

    window.addEventListener('drop', (e) => {
      const hasExternal = isExternalFileDrag(e.dataTransfer);
      this.resetOverlay();
      if (!hasExternal) return;
      e.preventDefault();
      const file = extractImageFile(e.dataTransfer);
      if (file) {
        void this.processImageFile(file);
      }
    });

    // Global clipboard image paste (Ctrl+V anywhere)
    window.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            void this.processImageFile(file);
            return;
          }
        }
      }
    });
  }

  private resetOverlay(): void {
    this.windowDragDepth = 0;
    this.overlayEl.dataset.active = 'false';
  }

  public triggerSamplePlate(plateId: SamplePlateId, anchorEl?: HTMLElement | null): void {
    void this.runSteer(async (superseded) => {
      const timing = startSteerTiming('plate');
      // Sensing blocks, so the loading indicator has to paint first.
      await nextPaint();
      if (superseded()) return;
      timing?.mark('bar');
      const sensed = senseSamplePlate(plateId);
      timing?.mark('sense');
      const cachedThumb = this.plateDataUrls.get(plateId) || sensed.thumbDataUrl;
      const payload: SensedMoodPayload = {
        ...sensed,
        thumbDataUrl: cachedThumb,
        plateId,
      };
      this.setActiveMood(payload);
      timing?.mark('readout');
      this.onMoodSensed(payload, anchorEl, timing);
    });
  }

  private async processImageFile(file: File, anchorEl?: HTMLElement | null): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    this.dropzoneEl.dataset.sensing = 'true';
    try {
      // Decoding a large photo is slow too, so the steer starts before it.
      await this.runSteer(async (superseded) => {
        const timing = startSteerTiming('file');
        const sensed = await senseImageFile(file);
        if (superseded()) return;
        timing?.mark('sense');
        const payload: SensedMoodPayload = { ...sensed };
        this.setActiveMood(payload);
        timing?.mark('readout');
        this.onMoodSensed(payload, anchorEl, timing);
      });
    } catch (err) {
      console.error('[Cambium] Failed to sense image mood:', err);
      this.onError?.('Could not read image file');
    } finally {
      this.busy = false;
      this.dropzoneEl.dataset.sensing = 'false';
    }
  }

  /** Update the Specimen Card Sensed-Image Strip and the Lab Perceptual Readout. */
  public setActiveMood(payload: SensedMoodPayload | null): void {
    // Sync sample plate active state
    for (const [id, btn] of this.plateButtons.entries()) {
      btn.dataset.active = payload?.plateId === id ? 'true' : 'false';
      btn.setAttribute('aria-pressed', String(payload?.plateId === id));
    }

    if (!payload) {
      this.stripContainer.dataset.active = 'false';
      this.stripContainer.innerHTML = '';
      this.renderStandbyReadout();
      return;
    }

    // 1. Specimen Card Sensed-Image Strip
    this.stripContainer.dataset.active = 'true';
    this.stripContainer.innerHTML = '';

    const img = document.createElement('img');
    img.className = 'mood-strip-thumb';
    img.src = payload.thumbDataUrl;
    img.alt = payload.label;
    img.width = 40;
    img.height = 40;

    const info = document.createElement('div');
    info.className = 'mood-strip-info';
    const title = document.createElement('div');
    title.className = 'mood-strip-title';
    title.textContent = payload.label;

    const meta = document.createElement('div');
    meta.className = 'mood-strip-meta';
    const msText =
      payload.latencyMs < 1 ? '<1 ms' : `${Math.round(payload.latencyMs)} ms`;
    meta.textContent = `${payload.summaryTags.slice(0, 3).join(' · ')} · ${msText}`;

    info.appendChild(title);
    info.appendChild(meta);

    const dots = document.createElement('div');
    dots.className = 'mood-strip-swatches';
    dots.setAttribute('aria-label', 'Extracted OKLCH palette');
    for (const [role, hex] of [
      ['Ground', payload.paletteHex.bg],
      ['Accent', payload.paletteHex.accent],
      ['Secondary', payload.paletteHex.secondary],
    ] as const) {
      const dot = document.createElement('span');
      dot.className = 'mood-swatch-dot';
      dot.style.background = hex;
      dot.title = `${role}: ${hex}`;
      dots.appendChild(dot);
    }

    this.stripContainer.appendChild(img);
    this.stripContainer.appendChild(info);
    this.stripContainer.appendChild(dots);

    // 2. Lab Perceptual Signal Readout
    this.renderLiveReadout(payload);
  }

  private renderStandbyReadout(): void {
    this.readoutEl.dataset.active = 'false';
    this.readoutEl.innerHTML = `
      <span class="mood-readout-standby">
        Click or drag a specimen plate above—or drop any photo or screenshot—to inspect its extracted OKLCH palette and perceptual geometry.
      </span>
    `;
  }

  private renderLiveReadout(payload: SensedMoodPayload): void {
    this.readoutEl.dataset.active = 'true';
    this.readoutEl.innerHTML = '';

    const top = document.createElement('div');
    top.className = 'mood-readout-head';

    const left = document.createElement('div');
    left.className = 'mood-readout-title';
    left.textContent = `${payload.label} — ${payload.signals.voiceLabel}`;

    const right = document.createElement('span');
    right.className = 'mood-readout-latency';
    right.textContent = `${payload.latencyMs.toFixed(1)} ms local`;

    top.appendChild(left);
    top.appendChild(right);
    this.readoutEl.appendChild(top);

    const body = document.createElement('div');
    body.className = 'mood-readout-grid';

    // Extracted OKLCH Swatches
    const swatches = document.createElement('div');
    swatches.className = 'mood-readout-swatches';
    for (const [role, hex] of [
      ['Ground', payload.paletteHex.bg],
      ['Accent', payload.paletteHex.accent],
      ['Secondary', payload.paletteHex.secondary],
    ] as const) {
      const col = document.createElement('div');
      col.className = 'mood-ro-swatch';
      const chip = document.createElement('span');
      chip.className = 'mood-ro-chip';
      chip.style.background = hex;
      const lbl = document.createElement('span');
      lbl.className = 'mood-ro-lbl';
      lbl.textContent = role;
      const val = document.createElement('span');
      val.className = 'mood-ro-hex';
      val.textContent = hex;
      col.appendChild(chip);
      col.appendChild(lbl);
      col.appendChild(val);
      swatches.appendChild(col);
    }

    // Perceptual Signal Bars (Edge Geometry, Grain, Whitespace, Surface Pattern)
    const bars = document.createElement('div');
    bars.className = 'mood-readout-bars';

    const addBar = (name: string, valueText: string, frac: number, bipolar = false) => {
      const row = document.createElement('div');
      row.className = 'mood-bar-row';

      const head = document.createElement('div');
      head.className = 'mood-bar-head';
      const nEl = document.createElement('span');
      nEl.textContent = name;
      const vEl = document.createElement('span');
      vEl.className = 'mood-bar-val';
      vEl.textContent = valueText;
      head.appendChild(nEl);
      head.appendChild(vEl);

      const track = document.createElement('div');
      track.className = bipolar ? 'mood-bar-track mood-bar-track--bipolar' : 'mood-bar-track';

      const fill = document.createElement('span');
      fill.className = 'mood-bar-fill';
      if (bipolar) {
        const clamped = Math.max(-1, Math.min(1, frac));
        const mag = Math.abs(clamped) * 50;
        if (clamped < 0) {
          fill.style.left = `${(50 - mag).toFixed(1)}%`;
          fill.style.width = `${mag.toFixed(1)}%`;
        } else {
          fill.style.left = '50%';
          fill.style.width = `${mag.toFixed(1)}%`;
        }
      } else {
        fill.style.left = '0%';
        fill.style.width = `${Math.round(Math.max(4, Math.min(100, frac * 100)))}%`;
      }

      track.appendChild(fill);
      row.appendChild(head);
      row.appendChild(track);
      bars.appendChild(row);
    };

    addBar('Geometry', payload.signals.geometryLabel, payload.signals.rectilinear);
    addBar('Grain', `${Math.round(payload.signals.grain * 100)}%`, payload.signals.grain);
    addBar('Whitespace', payload.signals.densityLabel, payload.signals.whitespace);
    addBar(
      'Surface',
      payload.signals.patternStrength < -0.15
        ? 'drafting grid'
        : payload.signals.patternStrength > 0.15
          ? 'studio wash'
          : 'flat',
      payload.signals.patternStrength,
      true
    );

    body.appendChild(swatches);
    body.appendChild(bars);
    this.readoutEl.appendChild(body);
  }
}
