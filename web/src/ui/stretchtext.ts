import { AudienceLens, AudienceSalienceModel, AudienceTrack, SalienceSnapshot } from '../engine/salience';
import { EffectiveLensMode, resolveEffectiveLensMode } from './lensFigure';

interface StretchNode {
  id: string;
  track: AudienceTrack;
  trigger: HTMLButtonElement;
  body: HTMLSpanElement;
  manualOverride: boolean;
}

interface LexiconNode {
  el: HTMLElement;
  balanced: string;
  design: string;
  ml: string;
}

export interface StretchtextCallbacks {
  onLensVisualChange?: (snap: SalienceSnapshot, mode: EffectiveLensMode, explicitToggle: boolean) => void;
  runWithTransition?: (mutate: () => void) => void;
}

/**
 * Manages subtle inline Stretchtext threads, in-place Lexicon Morphing,
 * and the Audience Lens switcher.
 * Enforces the calm-reading guardrail: in `auto` mode, newly inferred expansions
 * only auto-open threads located BELOW the reader's current reading position.
 */
export class StretchtextController {
  private nodes: StretchNode[] = [];
  private lexNodes: LexiconNode[] = [];
  private lensButtons = new Map<AudienceLens, HTMLButtonElement>();
  private statusEl: HTMLElement | null = null;
  private model: AudienceSalienceModel;
  private cb: StretchtextCallbacks;
  private lastMode: EffectiveLensMode = 'balanced';

  constructor(
    root: HTMLElement,
    lensContainer: HTMLElement,
    model: AudienceSalienceModel,
    callbacks: StretchtextCallbacks = {}
  ) {
    this.model = model;
    this.cb = callbacks;
    this.bindStretchNodes(root);
    this.bindLexiconNodes(root);
    this.renderLensControl(lensContainer);
    const snap = this.model.getSnapshot();
    this.lastMode = resolveEffectiveLensMode(snap);
    this.syncLensUI(snap);
  }

  private bindStretchNodes(root: HTMLElement): void {
    const triggers = root.querySelectorAll<HTMLButtonElement>('.st-trigger[data-st-id]');
    triggers.forEach((trigger) => {
      const id = trigger.dataset.stId!;
      const track = (trigger.dataset.track as AudienceTrack) || 'design';
      const body = root.querySelector<HTMLSpanElement>(`.st-body[data-st-body="${id}"]`);
      if (!body) return;

      const node: StretchNode = { id, track, trigger, body, manualOverride: false };
      this.nodes.push(node);

      trigger.addEventListener('click', () => {
        const willOpen = body.dataset.open !== 'true';
        node.manualOverride = true;
        this.setNodeOpen(node, willOpen, true);
        const snap = this.model.observeStretchToggle(track, willOpen);
        this.applySalience(snap, false, trigger.getBoundingClientRect().top);
      });
    });
  }

  private bindLexiconNodes(root: HTMLElement): void {
    const els = root.querySelectorAll<HTMLElement>('.lex-phrase[data-balanced]');
    els.forEach((el) => {
      this.lexNodes.push({
        el,
        balanced: el.dataset.balanced ?? el.textContent ?? '',
        design: el.dataset.design ?? el.dataset.balanced ?? '',
        ml: el.dataset.ml ?? el.dataset.balanced ?? '',
      });
    });
  }

  private renderLensControl(container: HTMLElement): void {
    container.innerHTML = '';

    const row = document.createElement('div');
    row.className = 'lens-row';

    const label = document.createElement('span');
    label.className = 'lens-label';
    label.textContent = 'Read as';

    const group = document.createElement('div');
    group.className = 'lens-group';
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', 'Audience reading lens');

    const options: Array<{ id: AudienceLens; label: string }> = [
      { id: 'auto', label: 'Auto' },
      { id: 'design', label: 'Design' },
      { id: 'balanced', label: 'Balanced' },
      { id: 'ml', label: 'ML' },
    ];

    for (const opt of options) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'lens-btn';
      btn.setAttribute('role', 'radio');
      btn.textContent = opt.label;
      btn.addEventListener('click', () => {
        const mutate = () => {
          for (const n of this.nodes) n.manualOverride = false;
          const snap = this.model.setLens(opt.id);
          this.applySalience(snap, true);
        };
        if (this.cb.runWithTransition) {
          this.cb.runWithTransition(mutate);
        } else {
          mutate();
        }
      });
      this.lensButtons.set(opt.id, btn);
      group.appendChild(btn);
    }

    row.append(label, group);

    const status = document.createElement('div');
    status.className = 'lens-status';
    this.statusEl = status;

    container.append(row, status);
  }

  private setNodeOpen(node: StretchNode, open: boolean, pulse: boolean): void {
    const wasOpen = node.body.dataset.open === 'true';
    node.body.dataset.open = open ? 'true' : 'false';
    node.trigger.setAttribute('aria-expanded', String(open));

    if (pulse && open && !wasOpen) {
      node.body.classList.remove('st-pulse');
      void node.body.offsetWidth;
      node.body.classList.add('st-pulse');
    }
  }

  private updateLexicon(mode: EffectiveLensMode, explicitToggle: boolean, cutoffY: number): void {
    for (const lex of this.lexNodes) {
      const nextText = mode === 'design' ? lex.design : mode === 'ml' ? lex.ml : lex.balanced;
      if (lex.el.textContent === nextText) continue;

      if (!explicitToggle) {
        const rect = lex.el.getBoundingClientRect();
        if (rect.top < cutoffY) continue;
      }

      lex.el.textContent = nextText;
      lex.el.classList.remove('st-pulse');
      void lex.el.offsetWidth;
      lex.el.classList.add('st-pulse');
    }
  }

  public applySalience(
    snap: SalienceSnapshot,
    explicitToggle: boolean,
    anchorY?: number
  ): void {
    this.syncLensUI(snap);

    const cutoffY = anchorY !== undefined ? anchorY + 12 : window.innerHeight * 0.35;
    const mode = resolveEffectiveLensMode(snap);

    for (const node of this.nodes) {
      if (!explicitToggle && node.manualOverride) continue;

      const wantOpen = this.model.shouldAutoExpand(node.track);
      const isOpen = node.body.dataset.open === 'true';
      if (wantOpen === isOpen) continue;

      if (!explicitToggle) {
        const rect = node.trigger.getBoundingClientRect();
        if (rect.top < cutoffY) continue;
      }

      this.setNodeOpen(node, wantOpen, true);
    }

    if (explicitToggle || mode !== this.lastMode) {
      this.updateLexicon(mode, explicitToggle, cutoffY);
      this.lastMode = mode;
    }

    this.cb.onLensVisualChange?.(snap, mode, explicitToggle);
  }

  private syncLensUI(snap: SalienceSnapshot): void {
    for (const [id, btn] of this.lensButtons.entries()) {
      btn.setAttribute('aria-checked', String(snap.lens === id));
    }

    if (!this.statusEl) return;
    if (snap.lens === 'auto') {
      this.statusEl.textContent = `${snap.inferredLabel} · ${snap.lastSignal}`;
    } else if (snap.lens === 'design') {
      this.statusEl.textContent = 'Design view — live color ladder, variable font specimen, and craft notes.';
    } else if (snap.lens === 'ml') {
      this.statusEl.textContent = 'ML view — live text tokens, per-dimension gate, and inference timing.';
    } else {
      this.statusEl.textContent = 'Balanced view — click any dotted phrase to expand.';
    }
  }
}
