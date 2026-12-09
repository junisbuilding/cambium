import { AudienceLens, AudienceSalienceModel, AudienceTrack, SalienceSnapshot } from '../engine/salience';

interface StretchNode {
  id: string;
  track: AudienceTrack;
  trigger: HTMLButtonElement;
  body: HTMLSpanElement;
  manualOverride: boolean;
}

/**
 * Manages subtle inline Stretchtext threads and the Audience Lens switcher.
 * Enforces the calm-reading guardrail: in `auto` mode, newly inferred expansions
 * only auto-open threads located BELOW the reader's current reading position so
 * text above the viewport never jumps unexpectedly.
 */
export class StretchtextController {
  private nodes: StretchNode[] = [];
  private lensButtons = new Map<AudienceLens, HTMLButtonElement>();
  private statusEl: HTMLElement | null = null;
  private model: AudienceSalienceModel;

  constructor(
    root: HTMLElement,
    lensContainer: HTMLElement,
    model: AudienceSalienceModel
  ) {
    this.model = model;
    this.bindStretchNodes(root);
    this.renderLensControl(lensContainer);
    this.syncLensUI(this.model.getSnapshot());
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
        // Explicit lens toggle overrides per-node manual locks so the reader sees the whole perspective cleanly
        for (const n of this.nodes) n.manualOverride = false;
        const snap = this.model.setLens(opt.id);
        this.applySalience(snap, true);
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
      // Force reflow to restart subtle highlight fade
      void node.body.offsetWidth;
      node.body.classList.add('st-pulse');
    }
  }

  /**
   * Apply updated salience state to Stretchtext threads.
   * When `explicitToggle` is false (passive/auto adaptation), never open or close
   * threads sitting above `anchorY` (current reading position) to avoid scroll jumps.
   */
  public applySalience(
    snap: SalienceSnapshot,
    explicitToggle: boolean,
    anchorY?: number
  ): void {
    this.syncLensUI(snap);

    const cutoffY = anchorY !== undefined ? anchorY + 12 : window.innerHeight * 0.35;

    for (const node of this.nodes) {
      if (!explicitToggle && node.manualOverride) continue;

      const wantOpen = this.model.shouldAutoExpand(node.track);
      const isOpen = node.body.dataset.open === 'true';
      if (wantOpen === isOpen) continue;

      if (!explicitToggle) {
        const rect = node.trigger.getBoundingClientRect();
        // Guardrail: never reflow text above the reader's current reading position
        if (rect.top < cutoffY) continue;
      }

      this.setNodeOpen(node, wantOpen, true);
    }
  }

  private syncLensUI(snap: SalienceSnapshot): void {
    for (const [id, btn] of this.lensButtons.entries()) {
      btn.setAttribute('aria-checked', String(snap.lens === id));
    }

    if (!this.statusEl) return;
    if (snap.lens === 'auto') {
      this.statusEl.textContent = `${snap.inferredLabel} · ${snap.lastSignal}`;
    } else if (snap.lens === 'design') {
      this.statusEl.textContent = 'Showing design craft notes inline; ML notes folded.';
    } else if (snap.lens === 'ml') {
      this.statusEl.textContent = 'Showing ML & systems notes inline; design notes folded.';
    } else {
      this.statusEl.textContent = 'Core prose only; click any dotted phrase to expand.';
    }
  }
}
