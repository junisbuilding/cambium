import { clamp } from './genome';

export type AudienceTrack = 'design' | 'ml';
export type AudienceLens = 'auto' | 'design' | 'balanced' | 'ml';

export interface SalienceState {
  design: number; // [0, 1]
  ml: number;     // [0, 1]
  lens: AudienceLens;
  signalCount: number;
  lastSignal: string;
}

export interface SalienceSnapshot extends SalienceState {
  effectiveDesign: number;
  effectiveMl: number;
  inferredLabel: string;
}

const UNLOCK_THRESHOLD = 0.6;

/**
 * Lightweight, inspectable online audience-salience model.
 * Combines three quiet local signals—Stretchtext expansions, UI micro-interactions,
 * and cosine similarity of user prompts in MiniLM space—with explicit reader override.
 */
export class AudienceSalienceModel {
  private design = 0.42;
  private ml = 0.42;
  private lens: AudienceLens = 'auto';
  private signalCount = 0;
  private lastSignal = 'Neutral start';
  private passiveCounts = new Map<string, number>();

  /** Passive exploration signal with a per-key cap so repeated clicks stay balanced. */
  public observePassive(
    key: string,
    track: AudienceTrack,
    label: string,
    strength = 0.08,
    maxCount = 2
  ): SalienceSnapshot {
    const seen = this.passiveCounts.get(key) ?? 0;
    if (seen >= maxCount) {
      return this.getSnapshot();
    }
    this.passiveCounts.set(key, seen + 1);
    return this.observeAction(track, label, strength);
  }

  public getSnapshot(): SalienceSnapshot {
    let effectiveDesign = this.design;
    let effectiveMl = this.ml;

    if (this.lens === 'design') {
      effectiveDesign = 0.92;
      effectiveMl = 0.12;
    } else if (this.lens === 'ml') {
      effectiveDesign = 0.12;
      effectiveMl = 0.92;
    } else if (this.lens === 'balanced') {
      effectiveDesign = 0.45;
      effectiveMl = 0.45;
    }

    const diff = this.ml - this.design;
    let inferredLabel = 'Balanced';
    if (this.signalCount === 0) {
      inferredLabel = 'Neutral (observing)';
    } else if (diff > 0.14) {
      inferredLabel = 'Leaning ML';
    } else if (diff < -0.14) {
      inferredLabel = 'Leaning Design';
    } else if (this.design > 0.6 && this.ml > 0.6) {
      inferredLabel = 'Deep on both';
    }

    return {
      design: Number(this.design.toFixed(3)),
      ml: Number(this.ml.toFixed(3)),
      lens: this.lens,
      signalCount: this.signalCount,
      lastSignal: this.lastSignal,
      effectiveDesign,
      effectiveMl,
      inferredLabel,
    };
  }

  public shouldAutoExpand(track: AudienceTrack): boolean {
    const snap = this.getSnapshot();
    if (this.lens === 'balanced') return false;
    return track === 'design'
      ? snap.effectiveDesign >= UNLOCK_THRESHOLD
      : snap.effectiveMl >= UNLOCK_THRESHOLD;
  }

  public setLens(lens: AudienceLens): SalienceSnapshot {
    this.lens = lens;
    return this.getSnapshot();
  }

  /** Strongest signal: reader explicitly expanded or collapsed a Stretchtext note. */
  public observeStretchToggle(track: AudienceTrack, expanded: boolean): SalienceSnapshot {
    this.signalCount += 1;
    if (expanded) {
      if (track === 'design') {
        this.design = clamp(this.design + 0.3, 0, 1);
        this.ml = clamp(this.ml - 0.06, 0.1, 1);
        this.lastSignal = 'Expanded a design note';
      } else {
        this.ml = clamp(this.ml + 0.3, 0, 1);
        this.design = clamp(this.design - 0.06, 0.1, 1);
        this.lastSignal = 'Expanded an ML note';
      }
    } else {
      if (track === 'design') {
        this.design = clamp(this.design - 0.16, 0.1, 1);
        this.lastSignal = 'Folded a design note';
      } else {
        this.ml = clamp(this.ml - 0.16, 0.1, 1);
        this.lastSignal = 'Folded an ML note';
      }
    }
    return this.getSnapshot();
  }

  /** Explicit show-don't-tell action (e.g. clicking inline "26 continuous design tokens" -> Inspector). */
  public observeAction(track: AudienceTrack, label: string, strength = 0.3): SalienceSnapshot {
    this.signalCount += 1;
    if (track === 'design') {
      this.design = clamp(this.design + strength, 0, 1);
      this.ml = clamp(this.ml - strength * 0.2, 0.1, 1);
    } else {
      this.ml = clamp(this.ml + strength, 0, 1);
      this.design = clamp(this.design - strength * 0.2, 0.1, 1);
    }
    this.lastSignal = label;
    return this.getSnapshot();
  }

  /** Subtle behavioral signal from interacting with design sliders vs. model variations. */
  public observeToolInteraction(kind: 'slider' | 'reroll' | 'compare'): SalienceSnapshot {
    this.signalCount += 1;
    if (kind === 'slider' || kind === 'compare') {
      this.design = clamp(this.design + 0.12, 0, 1);
      this.lastSignal = kind === 'slider' ? 'Adjusted token sliders' : 'Compared visual states';
    } else {
      this.ml = clamp(this.ml + 0.1, 0, 1);
      this.lastSignal = 'Sampled flow variation';
    }
    return this.getSnapshot();
  }

  /**
   * Updates salience from a user prompt's semantic alignment in MiniLM space:
   * `mlMinusDesign` = cos(prompt, mlProto) - cos(prompt, designProto).
   * Intentionally gentle on ambiguous mood prompts, decisive on explicit intent.
   */
  public observePromptSalience(mlMinusDesign: number, prompt: string): SalienceSnapshot {
    const absDelta = Math.abs(mlMinusDesign);
    if (absDelta < 0.04) {
      return this.getSnapshot();
    }
    this.signalCount += 1;
    // Scale gently so a strong explicit cue (~0.25) moves ~0.26, while a faint mood cue (~0.06) moves ~0.06
    const step = clamp(mlMinusDesign * 1.15, -0.32, 0.32);
    if (step > 0) {
      this.ml = clamp(this.ml + step, 0, 1);
      this.design = clamp(this.design - step * 0.25, 0.1, 1);
      this.lastSignal = `Prompt leaned ML (“${prompt.slice(0, 28)}”)`;
    } else {
      this.design = clamp(this.design - step, 0, 1);
      this.ml = clamp(this.ml + step * 0.25, 0.1, 1);
      this.lastSignal = `Prompt leaned design (“${prompt.slice(0, 28)}”)`;
    }
    return this.getSnapshot();
  }
}
