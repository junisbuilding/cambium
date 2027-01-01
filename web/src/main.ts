import '@fontsource-variable/fraunces/full.css';
import '@fontsource-variable/fraunces/full-italic.css';
import '@fontsource-variable/archivo/wdth.css';
import '@fontsource-variable/archivo/wdth-italic.css';
import '@fontsource-variable/recursive/full.css';
import './styles.css';

import { GOLDEN_ANCHORS, GoldenAnchor } from './engine/anchors';
import {
  DialectMatch,
  PersonalDialectStore,
  decodeDialectFromHash,
  encodeDialectForHash,
  extractSparseDelta,
  parseDialectJson,
} from './engine/dialect';
import { CambiumGenome, cloneGenome } from './engine/genome';
import { interpretPromptPreview } from './engine/heuristicNudger';
import { ImageMoodResult, fuseVisionWithColorAnchor } from './engine/imageMood';
import { applyTokensToElement, resolveGenome } from './engine/resolver';
import { AudienceSalienceModel } from './engine/salience';
import { GenomeSpringEngine } from './engine/spring';
import { CambiumInferenceEngine } from './ml/inference';
import { CambiumVisionEngine } from './ml/visionEngine';
import { nextPaint } from './ui/nextPaint';
import { WordPieceToken } from './ml/wordpiece';
import { DialectPanelController, PendingDialectTeach } from './ui/dialectPanel';
import { flyPromptCue } from './ui/flightCue';
import { InspectorController } from './ui/inspector';
import {
  EffectiveLensMode,
  LensFigureController,
  LensTelemetry,
  resolveEffectiveLensMode,
} from './ui/lensFigure';
import { MoodDropController, SensedMoodPayload } from './ui/moodDrop';
import { ShiftVizController } from './ui/shiftViz';
import { StretchtextController } from './ui/stretchtext';

interface GrowthRing {
  id: number;
  label: string;
  genome: CambiumGenome;
  bgHex: string;
  accentHex: string;
  moodPayload?: SensedMoodPayload | null;
}

const QUICK_NUDGES = [
  'warmer',
  'darker',
  'more spacious',
  'sharper',
  'quieter',
  'monospace',
];

declare global {
  interface Window {
    __cambiumVerifyParity?: () => Promise<unknown>;
  }
}

interface ViewTransitionLike {
  skipTransition(): void;
  ready?: Promise<void>;
  finished: Promise<void>;
}

type DocWithViewTransition = Document & {
  startViewTransition?: (updateCallback: () => void) => ViewTransitionLike;
};

function mountApp(): void {
  const app = document.getElementById('app');
  if (!app) return;

  app.innerHTML = `
    <div class="surface-pattern-overlay" aria-hidden="true"></div>
    <div class="grain-overlay" aria-hidden="true"></div>
    <div class="mood-drop-overlay" id="mood-drop-overlay" data-active="false" aria-hidden="true">
      <div class="mood-drop-frame">
        <span class="mood-drop-kicker">Non-Verbal Steering</span>
        <p class="mood-drop-prompt">Drop an image to sense its mood across 33 tokens</p>
        <span class="mood-drop-note">100% local in-browser · &lt;15 ms</span>
      </div>
    </div>
    <div class="shell">
      <header class="topbar">
        <span class="brand-name">Cambium</span>
        <button type="button" class="icon-btn" id="inspector-toggle" aria-expanded="false">
          Inspector
        </button>
      </header>

      <main class="manifesto-wrap" id="manifesto-wrap" data-centered="false">
        <div class="manifesto-hero">
          <header class="manifesto-header" id="manifesto-header" data-align="left">
            <h1 class="manifesto-title">Interfaces that grow with intent.</h1>
            <p class="manifesto-epigraph">
              Cambium is a small exploration of pages that reinvent themselves in realtime.
              Try modifying the UI through a <button type="button" class="st-trigger" id="focus-prompt-inline" title="Jump to the style prompt">plaintext prompt</button> or <button type="button" class="st-trigger" id="cycle-preset-inline" title="Try the next preset">presets</button> in the card below. 
              Rather than generating fresh markup, prompts steer
              <button type="button" class="st-trigger" id="open-tokens-inline" title="Open the 33-token Inspector"><span class="lex-phrase" data-balanced="33 continuous design tokens" data-design="33 color, type, and layout tokens" data-ml="a 33-number design vector">33 continuous design tokens</span></button>
              through
              <button type="button" class="st-trigger" id="open-model-inline" title="Inspect the local browser model"><span class="lex-phrase" data-balanced="a tiny model running locally in your browser" data-design="an instant local styling engine" data-ml="a small custom neural model running on your GPU">a tiny model running locally in your browser</span></button>.
            </p>
            <div class="ornament-divider" aria-hidden="true"></div>
          </header>

          <section class="specimen-card specimen-card--upfront" aria-label="Interactive controls and evolution shift">
            <div class="specimen-top">
              <span class="specimen-active-name" id="active-state-label">Cambium Botanical</span>
              <label class="toggle-wrap" id="polarity-toggle-wrap">
                <span>Dark</span>
                <span class="toggle-track" id="polarity-toggle" role="switch" aria-checked="false" tabindex="0">
                  <span class="toggle-thumb"></span>
                </span>
              </label>
            </div>
            <div class="specimen-controls">
              <button type="button" class="btn-primary" id="cycle-anchor-btn">
                Next preset
              </button>
              <button type="button" class="btn-secondary" id="reset-anchor-btn">
                Reset
              </button>
              <div class="nudge-row" id="nudge-row" aria-label="Quick nudges"></div>
            </div>
            <div class="specimen-mood-strip" id="specimen-mood-strip" data-active="false" aria-label="Sensed image mood"></div>
            <div class="specimen-dialect-bar" id="specimen-dialect-bar" data-mode="hidden" aria-live="polite"></div>
            <div class="shift-panel" id="shift-panel" aria-label="Changes from previous state"></div>
          </section>
        </div>

        <section class="mood-lab-section" aria-label="Non-verbal steering">
          <div class="thesis-meta">
            <span class="thesis-num">01</span>
            <span class="thesis-rule" aria-hidden="true"></span>
            <span>Experimental</span>
          </div>
          <h2 class="thesis-heading">Non-verbal steering.</h2>
          <p class="thesis-body">
            In theory, anything mappable to the design token-space can be applied to the styling engine; including images! Try
            an uploaded or drag-and-drop'd image.
          </p>
          <div class="mood-lab-card" id="mood-lab-card"></div>
        </section>

        <section class="theses" aria-label="Directions of exploration">
          <article class="thesis">
            <div class="thesis-meta">
              <span class="thesis-num">02</span>
              <span class="thesis-rule" aria-hidden="true"></span>
              <span>Exploring now</span>
            </div>
            <h2 class="thesis-heading">Audience adaptation.</h2>
            <p class="thesis-body">
              The same continuous layer can extend past visual styling into
              <span class="lex-phrase" data-balanced="what the page chooses to surface" data-design="how craft detail is staged alongside prose" data-ml="which technical details and model internals are surfaced">what the page chooses to surface</span>.
              Readers arrive with different curiosities, so instead of hiding depth inside
              collapsed accordions, this essay combines
              <button type="button" class="st-trigger" data-st-id="stretch-design" data-track="design" aria-expanded="false">subtle inline stretchtext</button><span class="st-body" data-st-body="stretch-design" data-open="false"> (inspired by Ted Nelson’s 1967 Stretchtext: phrases expand quietly in place without clunky accordions, and automatic expansions only open below your current reading line so the text above never jumps)</span>
              with a live lens figure steered by
              <button type="button" class="st-trigger" data-st-id="salience-ml" data-track="ml" aria-expanded="false">a lightweight local salience model</button><span class="st-body" data-st-body="salience-ml" data-open="false"> (a small local model that pays attention to which notes you open, which controls you try, and whether your prompts lean toward craft or engineering—quietly adjusting upcoming sections ahead of you)</span>.
              Toggle the lens below to watch the live figure and vocabulary reshape for another reader.
            </p>
            <figure class="lens-figure" id="lens-figure" aria-label="Live audience-adaptive system diagram"></figure>
            <div class="lens-bar" id="lens-bar"></div>
          </article>

          <article class="thesis">
            <div class="thesis-meta">
              <span class="thesis-num">03</span>
              <span class="thesis-rule" aria-hidden="true"></span>
              <span>Live now</span>
            </div>
            <h2 class="thesis-heading">Self-improving models.</h2>
            <p class="thesis-body">
              Because the decision head is small enough to train in about a minute, the next step is
              letting a reader
              <button type="button" class="st-trigger" data-st-id="dialect-design" data-track="design" aria-expanded="false"><span class="lex-phrase" data-balanced="nudge the model itself" data-design="teach the system your design vocabulary" data-ml="steer a personal fast-weight layer on top of the model">nudge the model itself</span></button><span class="st-body" data-st-body="dialect-design" data-open="false"> (type <button type="button" class="inline-prompt" data-run-prompt="editorial" title="Run prompt: editorial">“editorial”</button>, dial back the corner radius or title weight in <button type="button" class="inline-prompt" data-open-inspector="genome" title="Open Tokens (33)">the Inspector</button>, and click Remember so future prompts like <button type="button" class="inline-prompt" data-run-prompt="magazine" title="Run prompt: magazine">“magazine”</button> or <button type="button" class="inline-prompt" data-run-prompt="monograph" title="Run prompt: monograph">“monograph”</button> already lean toward your personal taste)</span>
              rather than settling for fixed weights. Keeping the base model frozen and adapting
              <button type="button" class="st-trigger" data-st-id="adapter-ml" data-track="ml" aria-expanded="false">a tiny personal layer in-browser</button><span class="st-body" data-st-body="adapter-ml" data-open="false"> (keeping the base model fixed while updating a tiny 31×384 fast-weight matrix via the Gated Delta Rule M ← M(I − kkᵀ) + Δz·kᵀ right in your browser—so edits erase old conflicts cleanly, transfer to nearby prompts, stay undoable, never spill onto unrelated styles, and export as a shareable link)</span>
              turns a shared prototype into a visual dialect that evolves alongside its author.
            </p>
            <section class="dialect-panel" id="dialect-panel" aria-label="Personal dialect memory"></section>
          </article>
        </section>
      </main>

      <aside class="dock" aria-label="Style prompt">
        <div class="rings-bar" id="rings-bar" aria-label="State history"></div>
        <div class="dock-progress" id="dock-progress" data-done="false">
          <div class="dock-progress-fill" id="dock-progress-fill"></div>
        </div>
        <form class="prompt-shell" id="prompt-form">
          <input type="file" accept="image/*" id="mood-file-input" hidden />
          <input
            type="text"
            class="prompt-input"
            id="prompt-input"
            autocomplete="off"
            spellcheck="false"
            placeholder="Describe a mood or nudge… e.g. “warmer”, “midnight Tokyo jazz bar”, “more spacious”"
          />
          <button
            type="button"
            class="prompt-mood-btn"
            id="mood-pick-btn"
            title="Sense mood from an image (or drag & drop anywhere)"
            aria-label="Sense mood from an image"
          >
            <svg width="15" height="15" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <rect x="2.25" y="3.25" width="15.5" height="13.5" rx="2" stroke="currentColor" stroke-width="1.5"/>
              <circle cx="7" cy="7.5" r="1.4" fill="currentColor"/>
              <path d="M3.5 14.5L7.6 10.4L10.6 13.2L13.1 10.8L16.5 14.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </button>
          <button
            type="button"
            class="prompt-reroll"
            id="reroll-btn"
            title="Try another variation of the last prompt"
            aria-label="Try another variation"
          >↻</button>
          <button type="submit" class="prompt-action">Apply</button>
        </form>
        <div class="dock-status">
          <span id="status-detail">Cambium Botanical</span>
          <button type="button" class="dock-status-badge dock-status-btn" id="engine-badge-text" title="Inspect the local model">Loading local model…</button>
        </div>
      </aside>

      <aside class="inspector" id="inspector" data-open="false" aria-label="Design token inspector"></aside>
    </div>
  `;

  const manifestoWrap = document.getElementById('manifesto-wrap')!;
  const manifestoHeader = document.getElementById('manifesto-header')!;
  const activeStateLabel = document.getElementById('active-state-label')!;
  const statusDetail = document.getElementById('status-detail')!;
  const engineBadgeText = document.getElementById('engine-badge-text')!;
  const dockProgress = document.getElementById('dock-progress')!;
  const dockProgressFill = document.getElementById('dock-progress-fill')!;
  const ringsBar = document.getElementById('rings-bar')!;
  const shiftPanel = document.getElementById('shift-panel')!;
  const lensFigureEl = document.getElementById('lens-figure')!;
  const lensBar = document.getElementById('lens-bar')!;
  const nudgeRow = document.getElementById('nudge-row')!;
  const promptForm = document.getElementById('prompt-form') as HTMLFormElement;
  const promptInput = document.getElementById('prompt-input') as HTMLInputElement;
  const moodPickBtn = document.getElementById('mood-pick-btn') as HTMLButtonElement;
  const moodFileInput = document.getElementById('mood-file-input') as HTMLInputElement;
  const moodDropOverlay = document.getElementById('mood-drop-overlay')!;
  const specimenMoodStrip = document.getElementById('specimen-mood-strip')!;
  const specimenDialectBar = document.getElementById('specimen-dialect-bar')!;
  const moodLabCard = document.getElementById('mood-lab-card')!;
  const dialectPanelEl = document.getElementById('dialect-panel')!;
  const rerollBtn = document.getElementById('reroll-btn') as HTMLButtonElement;
  const cycleAnchorBtn = document.getElementById('cycle-anchor-btn') as HTMLButtonElement;
  const resetAnchorBtn = document.getElementById('reset-anchor-btn') as HTMLButtonElement;
  const polarityToggleWrap = document.getElementById('polarity-toggle-wrap')!;
  const polarityToggle = document.getElementById('polarity-toggle')!;
  const inspectorToggle = document.getElementById('inspector-toggle') as HTMLButtonElement;
  const openTokensInline = document.getElementById('open-tokens-inline') as HTMLButtonElement;
  const openModelInline = document.getElementById('open-model-inline') as HTMLButtonElement;
  const focusPromptInline = document.getElementById('focus-prompt-inline') as HTMLButtonElement;
  const cyclePresetInline = document.getElementById('cycle-preset-inline') as HTMLButtonElement;
  const inspectorEl = document.getElementById('inspector')!;

  const initialAnchor = GOLDEN_ANCHORS[0];
  let serifActive = true;
  let activeAnchorIdx = 0;
  let lastPrompt = initialAnchor.prompt;
  let lastBaseGenome = cloneGenome(initialAnchor.genome);
  let prevTransitionGenome = cloneGenome(initialAnchor.genome);
  let settledTargetGenome = cloneGenome(initialAnchor.genome);
  let prevStateLabel = initialAnchor.name;
  let currentStateLabel = initialAnchor.name;
  let savedStatusBeforeCompare = initialAnchor.name;
  let manualPolarityOverride: boolean | null = null;
  let lastGate: Float32Array | null = null;
  let lastTokens: WordPieceToken[] = [];
  let lastLatencyMs: number | null = null;
  let lastBackend: 'webgpu' | 'cpu' | 'preview' = 'preview';
  let lastSalienceDelta: number | null = null;
  let variationCounter = 0;
  let ringSeq = 0;
  const rings: GrowthRing[] = [];
  let activeRingId = -1;
  let inspectorOpen = false;
  let inferSeq = 0;
  let sliderSignaled = false;
  let activeViewTransition: ViewTransitionLike | null = null;
  let neuralEngine: CambiumInferenceEngine | null = null;
  let visionEngine: CambiumVisionEngine | null = null;
  let lastImageMood: (ImageMoodResult & { thumbDataUrl: string }) | null = null;
  let lastImageEmbedding: Float32Array | null = null;
  let inspector!: InspectorController;
  let shiftViz!: ShiftVizController;
  let moodDrop!: MoodDropController;
  let dialectPanel!: DialectPanelController;

  const dialectStore = new PersonalDialectStore();
  let lastDialectContext: {
    prompt: string;
    embedding: Float32Array;
    rawModelGenome: CambiumGenome;
  } | null = null;
  let lastPromptEmbedding: Float32Array | null = null;
  let activeDialectMatches: DialectMatch[] = [];
  let lastRawBaseForCompare: CambiumGenome | null = null;
  let pendingTeach: PendingDialectTeach | null = null;
  let pendingDismissed = false;
  let justSavedPrompt: string | null = null;

  // Load any shared dialect encoded in the URL hash (#dialect=...)
  if (typeof window !== 'undefined' && window.location.hash.includes('dialect=')) {
    try {
      const m = window.location.hash.match(/dialect=([A-Za-z0-9_-]+)/);
      if (m && m[1]) {
        const decoded = decodeDialectFromHash(m[1]);
        if (decoded.length > 0) {
          dialectStore.importSerialized(decoded, false);
        }
      }
    } catch {
      // ignore malformed shared hash
    }
  }

  const supportsViewTransition =
    typeof document !== 'undefined' &&
    typeof (document as DocWithViewTransition).startViewTransition === 'function';

  const runViewTransition = (mutate: () => void) => {
    const docVt = document as DocWithViewTransition;
    const prefersReduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (supportsViewTransition && !prefersReduced && docVt.startViewTransition) {
      activeViewTransition?.skipTransition();
      const vt = docVt.startViewTransition(mutate);
      activeViewTransition = vt;
      void vt.finished.finally(() => {
        if (activeViewTransition === vt) activeViewTransition = null;
      });
    } else {
      mutate();
    }
  };

  const salience = new AudienceSalienceModel();
  let currentLensMode: EffectiveLensMode = resolveEffectiveLensMode(salience.getSnapshot());

  const buildTelemetry = (): LensTelemetry => ({
    prompt: lastPrompt,
    genome: settledTargetGenome,
    resolved: resolveGenome(settledTargetGenome, serifActive),
    gate: lastGate,
    tokens: lastTokens,
    latencyMs: lastLatencyMs,
    backend: lastBackend,
    precision: neuralEngine?.precision,
    textEncoderLabel: neuralEngine?.textEncoderLabel,
    salienceDelta: lastSalienceDelta,
  });

  const lensFigure = new LensFigureController(lensFigureEl, (kind) => {
    if (kind === 'design') {
      stretchtext.applySalience(salience.observePassive('lens-glyph', 'design', 'Explored variable font specimen', 0.1, 2), false);
    } else {
      stretchtext.applySalience(salience.observePassive('lens-gate', 'ml', 'Inspected per-dimension gating', 0.12, 2), false);
    }
  });

  const suggestPhraseForImage = (label: string): string => {
    const clean = label
      .replace(/\.[a-z0-9]{2,5}$/i, '')
      .replace(/[_-]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (!clean) return 'my look';
    const lower = clean.toLowerCase();
    if (lower.startsWith('img ') || lower.startsWith('pxl ') || lower.startsWith('dsc') || /^screenshot/i.test(lower)) {
      return 'editorial';
    }
    return clean.slice(0, 32).toLowerCase();
  };

  const refreshDialectUi = () => {
    dialectPanel?.render({
      rules: dialectStore.getRules(),
      memoryStats: dialectStore.getMemoryStats(),
      pendingTeach,
      activeImageTeach: lastImageMood
        ? {
            label: lastImageMood.label,
            suggestedPhrase: suggestPhraseForImage(lastImageMood.label),
          }
        : null,
      activeMatches: activeDialectMatches,
      activePrompt: lastPrompt,
      ruleScores: dialectStore.scoreAll(lastPromptEmbedding),
      justSavedPrompt,
      lensMode: currentLensMode,
      modelReady: neuralEngine !== null,
    });
  };

  const evaluatePendingTeach = (editedGenome: CambiumGenome) => {
    // Image-sourced states are taught through the named "Save vibe" bar instead, so the
    // rule is keyed by a re-encodable text phrase that survives reloads and share links.
    if (!lastDialectContext || pendingDismissed || lastImageMood) {
      pendingTeach = null;
      refreshDialectUi();
      return;
    }
    const { summary, count } = extractSparseDelta(lastDialectContext.rawModelGenome, editedGenome);
    if (count > 0) {
      justSavedPrompt = null;
      pendingTeach = {
        prompt: lastDialectContext.prompt,
        summary,
        changedCount: count,
      };
    } else {
      pendingTeach = null;
    }
    refreshDialectUi();
  };

  // The model's own answer to a phrase from a fixed base: what an image-taught rule is
  // measured against, and where a recall starts, so repeating a phrase cannot stack offsets.
  const fromFixedBase = (
    engine: NonNullable<typeof neuralEngine>,
    embedding: Float32Array,
    reroll = false
  ) =>
    engine.evolveFromEmbedding(
      embedding,
      GOLDEN_ANCHORS[0].genome,
      reroll ? undefined : 42,
      reroll ? 0.95 : 0.0
    );

  const reapplyDialectToActive = () => {
    if (!lastDialectContext) {
      activeDialectMatches = [];
      refreshDialectUi();
      return;
    }
    const before = cloneGenome(settledTargetGenome);
    const applied = dialectStore.apply(lastDialectContext.rawModelGenome, lastDialectContext.embedding);
    activeDialectMatches = applied.matches;
    lastRawBaseForCompare = applied.matches.length > 0 ? cloneGenome(lastDialectContext.rawModelGenome) : null;
    pendingTeach = null;
    commitTransition(before, applied.genome, lastDialectContext.prompt, lastGate);
    refreshDialectUi();
  };

  const refreshLensFigure = (mode?: EffectiveLensMode) => {
    if (mode) currentLensMode = mode;
    const telemetry = buildTelemetry();
    lensFigure.update(currentLensMode, telemetry);
    inspector?.syncModelTelemetry({
      prompt: telemetry.prompt,
      tokens: telemetry.tokens,
      gate: telemetry.gate,
      latencyMs: telemetry.latencyMs,
      backend: telemetry.backend,
      precision: telemetry.precision,
      ready: neuralEngine !== null,
      textEncoderLabel: neuralEngine?.textEncoderLabel,
      flowHeadLabel: neuralEngine?.flowHeadLabel,
    });
    refreshDialectUi();
  };

  const stretchtext = new StretchtextController(manifestoWrap, lensBar, salience, {
    runWithTransition: (mutate) => runViewTransition(mutate),
    onLensVisualChange: (_snap, mode) => {
      refreshLensFigure(mode);
    },
  });

  const applyThemeDom = (g: CambiumGenome) => {
    const resolved = resolveGenome(g, serifActive);
    serifActive = resolved.serifActive;
    applyTokensToElement(resolved);

    const centered = g.alignment > 0.68 && resolved.layoutMode === 'single';
    manifestoWrap.dataset.centered = centered ? 'true' : 'false';
    manifestoWrap.dataset.layout = resolved.layoutMode;
    manifestoHeader.dataset.align = centered ? 'center' : 'left';

    polarityToggle.dataset.on = resolved.isDark ? 'true' : 'false';
    polarityToggle.setAttribute('aria-checked', String(resolved.isDark));

    inspector?.syncGenome(g, resolved);
  };

  const spring = new GenomeSpringEngine(
    initialAnchor.genome,
    (liveGenome) => {
      if (!supportsViewTransition) {
        applyThemeDom(liveGenome);
      }
      shiftViz?.updateLiveFrame(liveGenome);
    },
    (targetGenome) => resolveGenome(targetGenome, serifActive).spring
  );

  shiftViz = new ShiftVizController(shiftPanel, {
    onCompareStart: () => {
      activeViewTransition?.skipTransition();
      savedStatusBeforeCompare = statusDetail.textContent ?? currentStateLabel;
      activeStateLabel.textContent = prevStateLabel;
      statusDetail.textContent = prevStateLabel;
      applyThemeDom(prevTransitionGenome);
      shiftViz.updateLiveFrame(prevTransitionGenome);
    },
    onCompareEnd: () => {
      activeStateLabel.textContent = currentStateLabel;
      statusDetail.textContent = savedStatusBeforeCompare;
      applyThemeDom(settledTargetGenome);
      shiftViz.updateLiveFrame(settledTargetGenome);
      stretchtext.applySalience(salience.observeToolInteraction('compare'), false);
    },
    onOpenInspector: () => {
      inspectorOpen = true;
      inspector.setOpen(true, 'genome');
      inspectorToggle.setAttribute('aria-expanded', 'true');
    },
  });

  const commitTransition = (
    prev: CambiumGenome,
    next: CambiumGenome,
    nextLabel: string,
    gate?: Float32Array | null,
    anchorEl?: HTMLElement | null
  ) => {
    prevStateLabel = currentStateLabel;
    currentStateLabel = nextLabel;
    prevTransitionGenome = cloneGenome(prev);
    settledTargetGenome = cloneGenome(next);
    lastGate = gate ?? null;
    if (neuralEngine && lastPrompt) {
      lastTokens = neuralEngine.tokenize(lastPrompt);
    }

    inspector.setPreviousGenome(prevTransitionGenome);
    const diff = shiftViz.setTransition(prevTransitionGenome, settledTargetGenome, gate);

    const targetMeta = resolveGenome(settledTargetGenome, serifActive);
    document.documentElement.style.setProperty('--morph-duration', targetMeta.cssVars['--morph-duration']);
    document.documentElement.style.setProperty('--morph-easing', targetMeta.cssVars['--morph-easing']);

    runViewTransition(() => {
      const beforeTop = anchorEl ? anchorEl.getBoundingClientRect().top : null;
      applyThemeDom(settledTargetGenome);
      refreshLensFigure();
      if (anchorEl && beforeTop !== null) {
        const afterTop = anchorEl.getBoundingClientRect().top;
        if (Math.abs(afterTop - beforeTop) > 0.5) {
          window.scrollBy(0, afterTop - beforeTop);
        }
      }
    });
    spring.animateTo(settledTargetGenome);

    return diff;
  };

  // Model work still running, each entry saying whether its result can still apply. The busy
  // bar is up while any can, so a superseded or cancelled steer stops counting at once.
  const pendingWork = new Set<() => boolean>();
  const syncBusyBar = () => {
    if ([...pendingWork].some((canApply) => canApply())) promptForm.dataset.busy = 'true';
    else delete promptForm.dataset.busy;
  };
  // Every slow model-driven update runs inside `whileBusy` and awaits `nextPaint` before
  // touching a model: CPU inference blocks the main thread, so the bar has to paint first.
  const whileBusy = async <T>(task: () => Promise<T>, canApply = () => true): Promise<T> => {
    pendingWork.add(canApply);
    syncBusyBar();
    try {
      return await task();
    } finally {
      pendingWork.delete(canApply);
      syncBusyBar();
    }
  };
  /** A steer applies unless a later steer or a direct choice of look supersedes it. */
  const runSteer = (task: (superseded: () => boolean) => Promise<void>) => {
    const seq = ++inferSeq;
    const superseded = () => seq !== inferSeq;
    return whileBusy(
      async () => {
        await task(superseded);
        // Stay busy while the page restyles, until the new look starts fading in.
        await activeViewTransition?.ready?.catch(() => {});
      },
      () => !superseded()
    );
  };

  // Presets, history, the polarity toggle and token sliders win over a steer still computing.
  const cancelPendingSteer = () => {
    inferSeq++;
    syncBusyBar();
  };

  const renderRings = () => {
    ringsBar.innerHTML = '';
    const lbl = document.createElement('span');
    lbl.className = 'rings-label';
    lbl.textContent = 'History';
    ringsBar.appendChild(lbl);

    for (const ring of rings) {
      const dot = document.createElement('button');
      dot.type = 'button';
      dot.className = 'ring-dot';
      dot.style.setProperty('--ring-bg', ring.bgHex);
      dot.style.setProperty('--ring-accent', ring.accentHex);
      dot.title = ring.label;
      dot.setAttribute('aria-label', `Return to state: ${ring.label}`);
      if (ring.id === activeRingId) {
        dot.setAttribute('aria-current', 'true');
      }
      dot.addEventListener('click', () => {
        cancelPendingSteer();
        const before = cloneGenome(settledTargetGenome);
        activeRingId = ring.id;
        lastPrompt = ring.label;
        lastBaseGenome = cloneGenome(ring.genome);
        manualPolarityOverride = null;
        activeStateLabel.textContent = ring.label;
        statusDetail.textContent = ring.label;
        moodDrop.setActiveMood(ring.moodPayload ?? null);
        lastImageMood = ring.moodPayload ?? null;
        lastImageEmbedding = null;
        lastDialectContext = null;
        activeDialectMatches = [];
        lastRawBaseForCompare = null;
        pendingTeach = null;
        justSavedPrompt = null;
        commitTransition(before, ring.genome, ring.label);
        inspector.setActiveAnchor(null);
        renderRings();
        refreshDialectUi();
      });
      ringsBar.appendChild(dot);
    }
    ringsBar.scrollLeft = ringsBar.scrollWidth;
  };

  const pushRing = (
    label: string,
    genome: CambiumGenome,
    moodPayload: SensedMoodPayload | null = null
  ) => {
    const resolved = resolveGenome(genome, serifActive);
    const ring: GrowthRing = {
      id: ++ringSeq,
      label,
      genome: cloneGenome(genome),
      bgHex: resolved.metrics.bgHex,
      accentHex: resolved.metrics.accentHex,
      moodPayload,
    };
    rings.push(ring);
    if (rings.length > 24) rings.shift();
    activeRingId = ring.id;
    renderRings();
  };

  const selectAnchor = (
    anchor: GoldenAnchor,
    respectManualPolarity = false,
    anchorEl?: HTMLElement | null
  ) => {
    cancelPendingSteer();
    const before = cloneGenome(settledTargetGenome);
    activeAnchorIdx = GOLDEN_ANCHORS.findIndex((a) => a.id === anchor.id);
    const target = cloneGenome(anchor.genome);
    if (respectManualPolarity && manualPolarityOverride !== null) {
      target.polarity = manualPolarityOverride ? 0.06 : 0.94;
    } else {
      manualPolarityOverride = null;
    }
    lastPrompt = anchor.prompt;
    lastBaseGenome = cloneGenome(target);
    lastSalienceDelta = null;
    variationCounter = 0;
    lastImageMood = null;
    lastImageEmbedding = null;
    lastDialectContext = null;
    activeDialectMatches = [];
    lastRawBaseForCompare = null;
    pendingTeach = null;
    justSavedPrompt = null;
    const label =
      respectManualPolarity && manualPolarityOverride !== null
        ? `${anchor.name} (${manualPolarityOverride ? 'Dark' : 'Light'})`
        : anchor.name;
    activeStateLabel.textContent = label;
    statusDetail.textContent = label;
    moodDrop.setActiveMood(null);
    inspector.setActiveAnchor(anchor.id);
    commitTransition(before, target, label, null, anchorEl);
    pushRing(label, target);
  };

  const submitPrompt = async (
    text: string,
    isReroll = false,
    anchorEl?: HTMLElement | null
  ) => {
    const clean = text.trim();
    if (!clean) return;

    await runSteer((superseded) => applySteer(clean, superseded, isReroll, anchorEl));
  };

  const applySteer = async (
    clean: string,
    superseded: () => boolean,
    isReroll: boolean,
    anchorEl?: HTMLElement | null
  ) => {
    let base: CambiumGenome;
    if (isReroll) {
      variationCounter += 1;
      base = cloneGenome(lastBaseGenome);
      stretchtext.applySalience(salience.observeToolInteraction('reroll'), false);
    } else {
      lastPrompt = clean;
      variationCounter = 0;
      base = spring.getTarget();
      lastBaseGenome = cloneGenome(base);
    }

    const priorImageMood = lastImageMood;
    if (!isReroll) {
      lastImageMood = null;
      lastImageEmbedding = null;
    }

    const ringLabel = isReroll ? `${clean} (v${variationCounter})` : clean;
    activeStateLabel.textContent = clean;
    if (!isReroll || !lastImageMood) {
      moodDrop.setActiveMood(null);
    }
    inspector.setActiveAnchor(null);

    await nextPaint();
    if (superseded()) return;

    // Reroll directly in shared 384-dim space if the active state came from CambiumVision!
    if (isReroll && lastImageEmbedding && lastImageMood && neuralEngine) {
      const t0 = performance.now();
      const flowRes = neuralEngine.evolveFromEmbedding(lastImageEmbedding, base, undefined, 0.85);
      const fused = fuseVisionWithColorAnchor(flowRes.genome, lastImageMood, performance.now() - t0);
      const updated = { ...fused, thumbDataUrl: lastImageMood.thumbDataUrl };
      moodDrop.setActiveMood(updated);
      const diff = commitTransition(base, updated.genome, ringLabel, flowRes.gate, anchorEl);
      const topLabels = diff.topShifts.slice(0, 3).map((s) => s.label);
      statusDetail.textContent = topLabels.length > 0 ? topLabels.join(', ') : `Vision reroll v${variationCounter}`;
      pushRing(ringLabel, updated.genome, updated);
      return;
    }

    if (neuralEngine) {
      try {
        const res = await neuralEngine.evolve(clean, base, undefined, isReroll ? 0.95 : 0.55);
        if (superseded()) return;
        lastTokens = res.tokens;
        lastLatencyMs = res.latencyMs;
        lastBackend = res.backend;
        lastSalienceDelta = res.salienceDelta;
        if (!isReroll) {
          stretchtext.applySalience(salience.observePromptSalience(res.salienceDelta, clean), false);
        }
        if (res.gate[0] > 0.35) {
          manualPolarityOverride = null;
        }

        const isQuickNudge = QUICK_NUDGES.includes(clean.toLowerCase());
        let activeGateCount = 0;
        for (let i = 0; i < res.gate.length; i++) {
          if (res.gate[i] > 0.35) activeGateCount++;
        }
        const isBroadMood = !isQuickNudge && activeGateCount >= Math.round(res.gate.length * 0.45);

        // A narrow prompt naming a taught look recalls it rather than nudging the current one.
        const isRecall = !isBroadMood && dialectStore.recalls(res.embedding);
        const usesDialect = isBroadMood || isReroll || isRecall;

        let targetGenome = res.genome;
        if (usesDialect) {
          if (isRecall) manualPolarityOverride = null;
          const rawModelGenome = cloneGenome(
            isRecall ? fromFixedBase(neuralEngine, res.embedding, isReroll).genome : res.genome
          );
          lastDialectContext = {
            prompt: clean,
            embedding: res.embedding,
            rawModelGenome,
          };
          lastPromptEmbedding = res.embedding;
          pendingTeach = null;
          pendingDismissed = false;
          justSavedPrompt = null;

          const applied = dialectStore.apply(rawModelGenome, res.embedding);
          targetGenome = applied.genome;
          activeDialectMatches = applied.matches;
          lastRawBaseForCompare = applied.matches.length > 0 ? rawModelGenome : null;
        } else {
          // Stateful nudge (e.g. "sharper", "warmer") refines the current prompt -> offer Remember!
          // Nudging an image-sensed look keeps its image context so "Save vibe" captures the refinement.
          if (!isReroll && priorImageMood) lastImageMood = priorImageMood;
          lastPromptEmbedding = res.embedding;
          activeDialectMatches = [];
          lastRawBaseForCompare = null;
          pendingDismissed = false;
        }

        const diff = commitTransition(base, targetGenome, ringLabel, res.gate, anchorEl);
        const topLabels = diff.topShifts.slice(0, 3).map((s) => s.label);
        statusDetail.textContent =
          activeDialectMatches.length > 0
            ? `Dialect · ${topLabels.length > 0 ? topLabels.join(', ') : 'Applied personal taste'}`
            : topLabels.length > 0
              ? topLabels.join(', ')
              : 'Minimal change';
        const backendTag =
          res.backend === 'webgpu'
            ? neuralEngine.precision === 'f16'
              ? 'local GPU fp16'
              : 'local GPU'
            : 'local CPU';
        engineBadgeText.textContent = `${Math.round(res.latencyMs)} ms · ${backendTag}`;
        pushRing(ringLabel, targetGenome);
        if (!usesDialect) {
          evaluatePendingTeach(targetGenome);
        } else {
          refreshDialectUi();
        }
        return;
      } catch (err) {
        console.error('[Cambium] Model inference error, using fallback:', err);
      }
    }
    if (superseded()) return;

    const preview = interpretPromptPreview(clean, base, variationCounter);
    const diff = commitTransition(base, preview.genome, ringLabel, null, anchorEl);
    const topLabels = diff.topShifts.slice(0, 3).map((s) => s.label);
    statusDetail.textContent = topLabels.length > 0 ? topLabels.join(', ') : preview.summary;
    pushRing(ringLabel, preview.genome);
  };

  inspector = new InspectorController(inspectorEl, {
    onSelectAnchor: (anchor) => {
      selectAnchor(anchor);
      stretchtext.applySalience(salience.observePassive('preset-browse', 'design', 'Explored visual presets', 0.08, 3), false);
    },
    onManualGenomeEdit: (edited) => {
      cancelPendingSteer();
      activeViewTransition?.skipTransition();
      currentStateLabel = 'Custom';
      activeStateLabel.textContent = 'Custom';
      statusDetail.textContent = 'Manual token edit';
      moodDrop.setActiveMood(null);
      inspector.setActiveAnchor(null);
      settledTargetGenome = cloneGenome(edited);
      applyThemeDom(settledTargetGenome);
      shiftViz.setTransition(prevTransitionGenome, settledTargetGenome);
      refreshLensFigure();
      spring.setImmediate(settledTargetGenome);
      pendingDismissed = false;
      evaluatePendingTeach(settledTargetGenome);
      if (!sliderSignaled) {
        sliderSignaled = true;
        stretchtext.applySalience(salience.observeToolInteraction('slider'), false);
      }
    },
    onClose: () => {
      inspectorOpen = false;
      inspector.setOpen(false);
      inspectorToggle.setAttribute('aria-expanded', 'false');
    },
    getTargetGenome: () => spring.getTarget(),
    onTabChange: (tab) => {
      if (tab === 'model') {
        stretchtext.applySalience(salience.observeAction('ml', 'Inspected Model tab', 0.16), false);
      } else if (tab === 'genome') {
        stretchtext.applySalience(salience.observeAction('design', 'Inspected Tokens tab', 0.16), false);
      }
    },
    onInspectGate: () => {
      stretchtext.applySalience(salience.observePassive('inspector-gate', 'ml', 'Inspected per-dimension gating', 0.12, 2), false);
    },
    onCopyTokens: () => {
      stretchtext.applySalience(salience.observePassive('copy-tokens', 'design', 'Copied 33-token JSON', 0.12, 1), false);
    },
  });

  inspectorToggle.addEventListener('click', () => {
    inspectorOpen = !inspectorOpen;
    inspector.setOpen(inspectorOpen);
    inspectorToggle.setAttribute('aria-expanded', String(inspectorOpen));
  });

  focusPromptInline.addEventListener('click', () => {
    flyPromptCue(focusPromptInline, promptInput, () => {
      promptInput.focus({ preventScroll: true });
      promptForm.classList.remove('prompt-pulse');
      void promptForm.offsetWidth;
      promptForm.classList.add('prompt-pulse');
    });
  });

  cyclePresetInline.addEventListener('click', () => {
    const nextIdx = (activeAnchorIdx + 1) % GOLDEN_ANCHORS.length;
    selectAnchor(GOLDEN_ANCHORS[nextIdx], true, cyclePresetInline);
    stretchtext.applySalience(
      salience.observePassive('preset-browse', 'design', 'Explored visual presets', 0.08, 3),
      false,
      cyclePresetInline.getBoundingClientRect().top
    );
  });

  // Wire clickable inline example prompts and inspector links inside prose (scroll-anchored under cursor)
  manifestoWrap.querySelectorAll<HTMLButtonElement>('.inline-prompt[data-run-prompt]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const promptText = btn.dataset.runPrompt;
      if (!promptText) return;
      void submitPrompt(promptText, false, btn);
    });
  });

  manifestoWrap.querySelectorAll<HTMLButtonElement>('.inline-prompt[data-open-inspector]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = (btn.dataset.openInspector as 'anchors' | 'genome' | 'model') || 'genome';
      inspectorOpen = true;
      inspector.setOpen(true, tab);
      inspectorToggle.setAttribute('aria-expanded', 'true');
      stretchtext.applySalience(
        salience.observeAction(tab === 'model' ? 'ml' : 'design', 'Opened Inspector from prose', 0.18),
        false,
        btn.getBoundingClientRect().top
      );
    });
  });

  openTokensInline.addEventListener('click', () => {
    inspectorOpen = true;
    inspector.setOpen(true, 'genome');
    inspectorToggle.setAttribute('aria-expanded', 'true');
    const snap = salience.observeAction('design', 'Opened 33-token inspector');
    stretchtext.applySalience(snap, false, openTokensInline.getBoundingClientRect().top);
  });

  const openModelInspector = (signalLabel: string, anchorTop?: number) => {
    inspectorOpen = true;
    inspector.setOpen(true, 'model');
    inspectorToggle.setAttribute('aria-expanded', 'true');
    refreshLensFigure();
    const snap = salience.observeAction('ml', signalLabel);
    stretchtext.applySalience(snap, false, anchorTop);
  };

  openModelInline.addEventListener('click', () => {
    openModelInspector('Opened live model inspector', openModelInline.getBoundingClientRect().top);
  });

  engineBadgeText.addEventListener('click', () => {
    openModelInspector('Clicked local model timing');
  });

  promptForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = promptInput.value.trim();
    if (!val) return;
    promptInput.value = '';
    void submitPrompt(val, false);
  });

  rerollBtn.addEventListener('click', () => {
    void submitPrompt(lastPrompt, true);
  });

  cycleAnchorBtn.addEventListener('click', () => {
    const nextIdx = (activeAnchorIdx + 1) % GOLDEN_ANCHORS.length;
    selectAnchor(GOLDEN_ANCHORS[nextIdx], true, cycleAnchorBtn);
    stretchtext.applySalience(salience.observePassive('preset-browse', 'design', 'Explored visual presets', 0.08, 3), false);
  });

  resetAnchorBtn.addEventListener('click', () => {
    manualPolarityOverride = null;
    selectAnchor(GOLDEN_ANCHORS[0], false, resetAnchorBtn);
  });

  const flipPolarity = () => {
    cancelPendingSteer();
    const cur = cloneGenome(settledTargetGenome);
    const next = cloneGenome(cur);
    const goDark = cur.polarity > 0.5;
    next.polarity = goDark ? 0.06 : 0.94;
    manualPolarityOverride = goDark;
    lastBaseGenome = cloneGenome(next);
    const label = goDark ? 'Dark ground' : 'Light ground';
    lastPrompt = label;
    activeStateLabel.textContent = label;
    statusDetail.textContent = label;
    moodDrop.setActiveMood(null);
    inspector.setActiveAnchor(null);
    commitTransition(cur, next, label, null);
    pushRing(label, next);
    pendingDismissed = false;
    evaluatePendingTeach(next);
    stretchtext.applySalience(salience.observePassive('polarity-toggle', 'design', 'Tested light/dark polarity', 0.08, 1), false);
  };

  polarityToggleWrap.addEventListener('click', flipPolarity);
  polarityToggle.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      flipPolarity();
    }
  });

  for (const nudge of QUICK_NUDGES) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'nudge-chip';
    chip.textContent = nudge;
    chip.addEventListener('click', () => void submitPrompt(nudge, false, chip));
    nudgeRow.appendChild(chip);
  }

  // An encode slower than this shows the palette's look first (a healthy GPU takes ~30 ms).
  const PREVIEW_AFTER_MS = 300;
  let visionTail: Promise<unknown> = Promise.resolve();

  moodDrop = new MoodDropController({
    labContainer: moodLabCard,
    stripContainer: specimenMoodStrip,
    overlayEl: moodDropOverlay,
    dockPickBtn: moodPickBtn,
    fileInput: moodFileInput,
    runSteer,
    onMoodSensed: (payload, anchorEl, timing) => {
      void runSteer(async (superseded) => {
        const before = cloneGenome(settledTargetGenome);
        const beforeLabel = currentStateLabel;
        manualPolarityOverride = null;
        lastPrompt = payload.label;
        lastBaseGenome = cloneGenome(before);
        lastSalienceDelta = null;
        variationCounter = 0;

        let finalPayload = payload;
        let gate: Float32Array | null = null;
        lastImageEmbedding = null;

        // Option B Hybrid: int4 DeiT-Tiny -> shared 384-dim space -> CambiumFlowModel + OKLCH Color Anchor
        pendingTeach = null;
        pendingDismissed = false;
        justSavedPrompt = null;
        activeDialectMatches = [];
        lastRawBaseForCompare = null;

        await nextPaint();
        if (superseded()) return;
        timing?.mark('paint');

        if (visionEngine && neuralEngine && payload.visionRgb128) {
          const encoder = visionEngine;
          const rgb = payload.visionRgb128;
          // A stalled GPU shouldn't hold back what the palette alone already says. From here
          // the preview is the current look; only the finished result goes into history.
          const preview = setTimeout(() => {
            if (superseded()) return;
            // The last prompt's look is gone from the screen, so nothing to teach from it.
            lastDialectContext = null;
            activeStateLabel.textContent = payload.label;
            statusDetail.textContent = 'Palette preview · refining…';
            commitTransition(before, payload.genome, payload.label, null, anchorEl);
          }, PREVIEW_AFTER_MS);
          try {
            const t0 = performance.now();
            // One encode at a time, so a steer replaced while waiting never reaches the GPU.
            const turn = visionTail.then(() =>
              superseded() ? null : encoder.encodeRgbU8(rgb, timing?.mark)
            );
            visionTail = turn.catch(() => {});
            const vis = await turn;
            if (!vis || superseded()) return;
            timing?.mark(`encode ${vis.backend === 'webgpu' ? 'GPU' : 'CPU'}`);
            const flowRes = neuralEngine.evolveFromEmbedding(vis.embedding, before, undefined, 0.45);
            timing?.mark('flow');
            const totalMs = payload.latencyMs + (performance.now() - t0);
            const fused = fuseVisionWithColorAnchor(flowRes.genome, payload, totalMs);
            const rawImageGenome = cloneGenome(fused.genome);
            const applied = dialectStore.apply(rawImageGenome, vis.embedding);
            finalPayload = { ...fused, genome: applied.genome, thumbDataUrl: payload.thumbDataUrl };
            gate = flowRes.gate;
            lastSalienceDelta = flowRes.salienceDelta;
            lastImageEmbedding = vis.embedding;
            lastPromptEmbedding = vis.embedding;
            lastDialectContext = {
              prompt: finalPayload.label,
              embedding: vis.embedding,
              rawModelGenome: rawImageGenome,
            };
            activeDialectMatches = applied.matches;
            lastRawBaseForCompare = applied.matches.length > 0 ? rawImageGenome : null;
            moodDrop.setActiveMood(finalPayload);
          } catch (err) {
            console.warn('[CambiumVision] Falling back to perceptual mood heuristic:', err);
          } finally {
            clearTimeout(preview);
          }
        }
        if (superseded()) return;
        // Compare against the look from before this steer, not against its preview.
        currentStateLabel = beforeLabel;
        // Only an image that actually applies becomes the current mood.
        lastImageMood = payload;

        const msText = finalPayload.latencyMs < 1 ? '<1 ms' : `${Math.round(finalPayload.latencyMs)} ms`;
        activeStateLabel.textContent = finalPayload.label;
        statusDetail.textContent =
          activeDialectMatches.length > 0
            ? `Dialect · ${finalPayload.summaryTags.slice(0, 3).join(' · ')} · ${msText}`
            : `${finalPayload.summaryTags.slice(0, 3).join(' · ')} · ${msText}`;
        if (finalPayload.engineMode === 'neural-hybrid' && visionEngine) {
          engineBadgeText.textContent = `${Math.round(finalPayload.latencyMs)} ms · vision ${visionEngine.backend === 'webgpu' ? 'GPU' : 'CPU'}`;
        }
        inspector.setActiveAnchor(null);

        commitTransition(before, finalPayload.genome, finalPayload.label, gate, anchorEl);
        pushRing(finalPayload.label, finalPayload.genome, finalPayload);
        refreshDialectUi();
        stretchtext.applySalience(
          salience.observePassive('image-mood', 'design', 'Sensed mood from an image', 0.14, 2),
          false,
          anchorEl ? anchorEl.getBoundingClientRect().top : undefined
        );
        if (timing) {
          timing.mark('apply');
          void timing.finish(activeViewTransition);
        }
      });
    },
    onError: (msg) => {
      statusDetail.textContent = msg;
    },
  });

  dialectPanel = new DialectPanelController(dialectPanelEl, specimenDialectBar, {
    onSavePending: () => {
      if (!lastDialectContext) return;
      const { delta, summary, count } = extractSparseDelta(
        lastDialectContext.rawModelGenome,
        settledTargetGenome
      );
      if (count === 0) return;
      dialectStore.upsertRule(
        lastDialectContext.prompt,
        lastDialectContext.embedding,
        delta,
        summary
      );
      justSavedPrompt = lastDialectContext.prompt;
      pendingTeach = null;
      pendingDismissed = false;
      const applied = dialectStore.apply(
        lastDialectContext.rawModelGenome,
        lastDialectContext.embedding
      );
      activeDialectMatches = applied.matches;
      lastRawBaseForCompare = cloneGenome(lastDialectContext.rawModelGenome);
      refreshDialectUi();
      stretchtext.applySalience(
        salience.observeAction('ml', 'Taught personal dialect fast-weight rule', 0.16),
        false
      );
    },
    onDismissPending: () => {
      pendingTeach = null;
      pendingDismissed = true;
      refreshDialectUi();
    },
    onTeachFromImage: (rawPhrase: string) => {
      const engine = neuralEngine;
      const cleanPhrase = rawPhrase.trim();
      if (!engine || !cleanPhrase) return;
      // Snapshot what is on screen now; another steer may land while the bar paints.
      const look = cloneGenome(settledTargetGenome);
      const sourceLabel = lastImageMood?.label;
      void whileBusy(async () => {
        await nextPaint();
        const emb = engine.encodePrompt(cleanPhrase);
        const baseRes = fromFixedBase(engine, emb);
        const { delta, summary, count } = extractSparseDelta(baseRes.genome, look);
        if (count === 0) return;
        dialectStore.upsertRule(cleanPhrase, emb, delta, summary, {
          source: 'image',
          sourceLabel,
        });
        justSavedPrompt = cleanPhrase;
        pendingTeach = null;
        pendingDismissed = false;
        lastPromptEmbedding = emb;
        lastDialectContext = {
          prompt: cleanPhrase,
          embedding: emb,
          rawModelGenome: cloneGenome(baseRes.genome),
        };
        const applied = dialectStore.apply(baseRes.genome, emb);
        activeDialectMatches = applied.matches;
        lastRawBaseForCompare = cloneGenome(baseRes.genome);
        refreshDialectUi();
        stretchtext.applySalience(
          salience.observeAction('ml', 'Taught personal dialect from image mood', 0.18),
          false
        );
      });
    },
    onToggleRule: (id) => {
      dialectStore.toggleRule(id);
      reapplyDialectToActive();
    },
    onRemoveRule: (id) => {
      dialectStore.removeRule(id);
      reapplyDialectToActive();
    },
    onClearAll: () => {
      dialectStore.clearAll();
      justSavedPrompt = null;
      reapplyDialectToActive();
    },
    onRunPrompt: (promptText, anchorEl) => {
      void submitPrompt(promptText, false, anchorEl);
    },
    onCompareBaseStart: () => {
      if (!lastRawBaseForCompare) return;
      activeViewTransition?.skipTransition();
      applyThemeDom(lastRawBaseForCompare);
      shiftViz.updateLiveFrame(lastRawBaseForCompare);
    },
    onCompareBaseEnd: () => {
      applyThemeDom(settledTargetGenome);
      shiftViz.updateLiveFrame(settledTargetGenome);
    },
    onShareLink: async () => {
      const encoded = encodeDialectForHash(dialectStore.getRules());
      const url = `${window.location.origin}${window.location.pathname}#dialect=${encoded}`;
      window.history.replaceState(null, '', `#dialect=${encoded}`);
      try {
        await navigator.clipboard.writeText(url);
        return true;
      } catch {
        return false;
      }
    },
    onCopyJson: async () => {
      try {
        await navigator.clipboard.writeText(dialectStore.toExportJson());
        return true;
      } catch {
        return false;
      }
    },
    onExportJsonFile: () => {
      const json = dialectStore.toExportJson();
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'cambium-dialect.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    onImportJsonText: (rawJson: string) =>
      whileBusy(async () => {
        await nextPaint();
        try {
          const parsed = parseDialectJson(rawJson);
          if (parsed.length === 0) {
            return { error: 'No valid rules' };
          }
          dialectStore.importSerialized(parsed, false);
          if (neuralEngine) {
            dialectStore.hydrateEmbeddings((p) => neuralEngine!.encodePrompt(p));
          }
          justSavedPrompt = null;
          reapplyDialectToActive();
          return { imported: parsed.length, total: dialectStore.getRules().length };
        } catch {
          return { error: 'Invalid JSON' };
        }
      }),
  });

  applyThemeDom(initialAnchor.genome);
  spring.setImmediate(initialAnchor.genome);
  inspector.setPreviousGenome(initialAnchor.genome);
  inspector.setActiveAnchor(initialAnchor.id);
  shiftViz.setTransition(initialAnchor.genome, initialAnchor.genome);
  refreshLensFigure();
  refreshDialectUi();
  pushRing(initialAnchor.name, initialAnchor.genome);

  void CambiumInferenceEngine.load('/models', (frac, msg) => {
    dockProgressFill.style.width = `${Math.round(frac * 100)}%`;
    engineBadgeText.textContent = msg;
  })
    .then((engine) => {
      neuralEngine = engine;
      lastBackend = engine.backend;
      lastTokens = engine.tokenize(lastPrompt);
      dialectStore.hydrateEmbeddings((p) => engine.encodePrompt(p));
      dockProgress.dataset.done = 'true';
      engineBadgeText.textContent =
        engine.backend === 'webgpu'
          ? engine.precision === 'f16'
            ? 'Local GPU (fp16) ready'
            : 'Local GPU ready'
          : 'Local CPU ready';
      refreshLensFigure();
      refreshDialectUi();
      window.__cambiumVerifyParity = () => engine.verifyBrowserParity('/models');
      // Quietly lazy-load CambiumVision (~2.4 MiB int4 8-layer DeiT-Tiny) in background without blocking text ready
      void CambiumVisionEngine.load('/models')
        .then((ve) => {
          visionEngine = ve;
        })
        .catch(() => {
          // Perceptual OKLCH fallback stays active seamlessly if vision pack is unavailable
        });
    })
    .catch((err) => {
      console.error('[Cambium] Failed to load local model weights:', err);
      dockProgress.dataset.done = 'true';
      engineBadgeText.textContent = 'Offline fallback';
    });
}

mountApp();
