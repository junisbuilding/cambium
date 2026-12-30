import { DeltaMemoryStats, DialectMatch, DialectRule } from '../engine/dialect';
import { EffectiveLensMode } from './lensFigure';

export interface PendingDialectTeach {
  prompt: string;
  summary: string[];
  changedCount: number;
}

export interface ActiveImageDialectTeach {
  label: string;
  suggestedPhrase: string;
}

export interface DialectImportResult {
  imported?: number;
  total?: number;
  error?: string;
}

export interface DialectUiState {
  rules: readonly DialectRule[];
  memoryStats: DeltaMemoryStats;
  pendingTeach: PendingDialectTeach | null;
  activeImageTeach: ActiveImageDialectTeach | null;
  activeMatches: readonly DialectMatch[];
  activePrompt: string;
  ruleScores: Map<string, { similarity: number; weight: number }>;
  justSavedPrompt: string | null;
  lensMode: EffectiveLensMode;
  modelReady: boolean;
}

export interface DialectPanelCallbacks {
  onSavePending: () => void;
  onDismissPending: () => void;
  onTeachFromImage: (phrase: string) => void;
  onToggleRule: (id: string) => void;
  onRemoveRule: (id: string) => void;
  onClearAll: () => void;
  onRunPrompt: (prompt: string, anchorEl?: HTMLElement | null) => void;
  onCompareBaseStart: () => void;
  onCompareBaseEnd: () => void;
  onShareLink: () => Promise<boolean>;
  onCopyJson: () => Promise<boolean>;
  onExportJsonFile: () => void;
  onImportJsonText: (rawJson: string) => Promise<DialectImportResult>;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function suggestNeighborPrompt(savedPrompt: string): string {
  const p = savedPrompt.toLowerCase();
  if (p.includes('editorial') || p.includes('book') || p.includes('essay')) return 'magazine';
  if (p.includes('magazine') || p.includes('journal')) return 'monograph';
  if (p.includes('brutalist') || p.includes('zine')) return 'Swiss poster';
  if (p.includes('jazz') || p.includes('speakeasy') || p.includes('bar')) return 'candlelit lounge';
  if (p.includes('pastel') || p.includes('mint') || p.includes('lavender')) return 'soft bakery menu';
  if (p.includes('terminal') || p.includes('hacker') || p.includes('cyber')) return 'retro CRT console';
  if (p.includes('blueprint') || p.includes('drafting')) return 'technical manual';
  return 'monograph';
}

function truncatePrompt(s: string, max = 34): string {
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

/**
 * Renders both:
 *  1. The quiet, zero-clutter Specimen Card bar (only visible when a tweak can be remembered
 *     or when a saved dialect rule bent the active prompt).
 *  2. The live Section 03 Personal Dialect figure (fast-weight Gated Delta-Rule memory,
 *     playable walkthrough, saved rules, live similarity readout, and share/export).
 */
export class DialectPanelController {
  private sectionEl: HTMLElement;
  private specimenBarEl: HTMLElement;
  private cb: DialectPanelCallbacks;
  private comparingBase = false;

  constructor(
    sectionContainer: HTMLElement,
    specimenBarContainer: HTMLElement,
    callbacks: DialectPanelCallbacks
  ) {
    this.sectionEl = sectionContainer;
    this.specimenBarEl = specimenBarContainer;
    this.cb = callbacks;
  }

  public render(state: DialectUiState): void {
    this.renderSpecimenBar(state);
    this.renderSectionPanel(state);
  }

  private renderSpecimenBar(state: DialectUiState): void {
    if (state.justSavedPrompt && !state.pendingTeach) {
      const neighbor = suggestNeighborPrompt(state.justSavedPrompt);
      this.specimenBarEl.dataset.mode = 'saved';
      this.specimenBarEl.innerHTML = `
        <span class="sdb-text">
          <strong>Remembered</strong> for “${escapeHtml(truncatePrompt(state.justSavedPrompt))}”
        </span>
        <div class="sdb-actions">
          <button type="button" class="sdb-btn sdb-btn--primary" data-action="test-neighbor" data-prompt="${escapeHtml(neighbor)}">
            Test “${escapeHtml(neighbor)}”
          </button>
        </div>
      `;
      const btn = this.specimenBarEl.querySelector<HTMLButtonElement>('[data-action="test-neighbor"]');
      btn?.addEventListener('click', () => this.cb.onRunPrompt(neighbor, btn));
      return;
    }

    if (state.pendingTeach) {
      const { prompt, summary } = state.pendingTeach;
      const tags = summary.slice(0, 3).join(' · ');
      this.specimenBarEl.dataset.mode = 'teach';
      this.specimenBarEl.innerHTML = `
        <span class="sdb-text">
          Tweak for <strong>“${escapeHtml(truncatePrompt(prompt))}”</strong>
          <span class="sdb-tags">${escapeHtml(tags)}</span>
        </span>
        <div class="sdb-actions">
          <button type="button" class="sdb-btn sdb-btn--primary" data-action="remember">
            Remember
          </button>
          <button type="button" class="sdb-btn sdb-btn--ghost" data-action="dismiss" title="Ignore this tweak" aria-label="Dismiss">
            ×
          </button>
        </div>
      `;
      this.specimenBarEl.querySelector('[data-action="remember"]')?.addEventListener('click', () => {
        this.cb.onSavePending();
      });
      this.specimenBarEl.querySelector('[data-action="dismiss"]')?.addEventListener('click', () => {
        this.cb.onDismissPending();
      });
      return;
    }

    if (state.activeImageTeach && state.modelReady) {
      const { label, suggestedPhrase } = state.activeImageTeach;
      const matchHtml =
        state.activeMatches.length > 0
          ? `<button type="button" class="sdb-btn" data-action="compare-base">Hold for base</button>`
          : '';
      this.specimenBarEl.dataset.mode = 'teach-image';
      this.specimenBarEl.innerHTML = `
        <form class="sdb-img-form" data-action="image-teach-form">
          <span class="sdb-text">
            Teach <strong>“${escapeHtml(truncatePrompt(label, 22))}”</strong> as
          </span>
          <input
            type="text"
            class="sdb-input"
            data-role="image-phrase"
            value="${escapeHtml(suggestedPhrase)}"
            placeholder="e.g. my editorial"
            maxlength="64"
            aria-label="Style phrase for this image mood"
          />
          <div class="sdb-actions">
            <button type="submit" class="sdb-btn sdb-btn--primary">Save vibe</button>
            ${matchHtml}
          </div>
        </form>
      `;
      const form = this.specimenBarEl.querySelector<HTMLFormElement>('[data-action="image-teach-form"]');
      const input = this.specimenBarEl.querySelector<HTMLInputElement>('[data-role="image-phrase"]');
      form?.addEventListener('submit', (e) => {
        e.preventDefault();
        const phrase = (input?.value ?? '').trim() || suggestedPhrase;
        if (phrase) this.cb.onTeachFromImage(phrase);
      });
      this.bindCompareButton(this.specimenBarEl.querySelector<HTMLButtonElement>('[data-action="compare-base"]'), 'Hold for base');
      return;
    }

    if (state.activeMatches.length > 0) {
      const top = state.activeMatches[0];
      const pct = Math.round(top.similarity * 100);
      const extra = state.activeMatches.length > 1 ? ` +${state.activeMatches.length - 1}` : '';
      this.specimenBarEl.dataset.mode = 'applied';
      this.specimenBarEl.innerHTML = `
        <span class="sdb-text">
          <strong>Dialect</strong> · leaned on “${escapeHtml(truncatePrompt(top.prompt, 26))}”
          <span class="sdb-tags">${pct}% match${extra}</span>
        </span>
        <div class="sdb-actions">
          <button type="button" class="sdb-btn" data-action="compare-base">
            Hold for base model
          </button>
        </div>
      `;
      this.bindCompareButton(
        this.specimenBarEl.querySelector<HTMLButtonElement>('[data-action="compare-base"]'),
        'Hold for base model'
      );
      return;
    }

    this.specimenBarEl.dataset.mode = 'hidden';
    this.specimenBarEl.innerHTML = '';
  }

  private bindCompareButton(cmpBtn: HTMLButtonElement | null, idleLabel: string): void {
    if (!cmpBtn) return;
    const start = () => {
      if (this.comparingBase) return;
      this.comparingBase = true;
      cmpBtn.dataset.active = 'true';
      cmpBtn.textContent = 'Showing base model';
      this.cb.onCompareBaseStart();
    };
    const end = () => {
      if (!this.comparingBase) return;
      this.comparingBase = false;
      cmpBtn.dataset.active = 'false';
      cmpBtn.textContent = idleLabel;
      this.cb.onCompareBaseEnd();
    };
    cmpBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      cmpBtn.setPointerCapture(e.pointerId);
      start();
    });
    cmpBtn.addEventListener('pointerup', end);
    cmpBtn.addEventListener('pointercancel', end);
    cmpBtn.addEventListener('lostpointercapture', end);
    cmpBtn.addEventListener('keydown', (e) => {
      if (e.key === ' ' || e.key === 'Enter') {
        e.preventDefault();
        start();
      }
    });
    cmpBtn.addEventListener('keyup', (e) => {
      if (e.key === ' ' || e.key === 'Enter') end();
    });
  }

  private bindImportControl(
    triggerBtn: HTMLButtonElement | null,
    fileInput: HTMLInputElement | null,
    idleLabel: string
  ): void {
    if (!triggerBtn || !fileInput) return;
    triggerBtn.addEventListener('click', () => {
      fileInput.value = '';
      fileInput.click();
    });
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      try {
        const text = await file.text();
        const res = await this.cb.onImportJsonText(text);
        if (res.error) {
          triggerBtn.textContent = res.error;
        } else {
          const n = res.imported ?? 0;
          triggerBtn.textContent = `Loaded ${n} rule${n === 1 ? '' : 's'}!`;
        }
      } catch {
        triggerBtn.textContent = 'Read failed';
      }
      setTimeout(() => {
        if (triggerBtn.isConnected) triggerBtn.textContent = idleLabel;
      }, 2200);
    });
  }

  private renderSectionPanel(state: DialectUiState): void {
    const isMl = state.lensMode === 'ml';
    const enabledCount = state.rules.filter((r) => r.enabled).length;
    const stats = state.memoryStats;
    const kb = (stats.memoryBytes / 1024).toFixed(1);

    if (state.rules.length === 0) {
      const pendingHtml = state.pendingTeach
        ? `
          <div class="dp-pending">
            <span>Ready to remember for <strong>“${escapeHtml(truncatePrompt(state.pendingTeach.prompt))}”</strong> (${escapeHtml(state.pendingTeach.summary.join(' · '))})</span>
            <button type="button" class="sdb-btn sdb-btn--primary" data-dp-action="remember">Remember</button>
          </div>
        `
        : '';

      this.sectionEl.innerHTML = `
        <div class="dp-head">
          <span class="dp-title">Personal Dialect</span>
          <span class="dp-meta">${isMl ? `Fast-weight Delta Rule · M ∈ ℝ^(${stats.rows}×${stats.cols}) (${kb} KB) · 0 writes` : '0 saved preferences'}</span>
        </div>
        ${pendingHtml}
        <ol class="dp-steps">
          <li>
            <span>Run a mood like</span>
            <button type="button" class="dp-chip" data-dp-prompt="editorial">“editorial”</button>
            <span>or drop an image above.</span>
          </li>
          <li>
            <span>Refine with quick nudges (<code>sharper</code>, <code>warmer</code>, <code>Dark</code>) or Inspector sliders, or name a dropped image’s vibe and click <strong>Save</strong>.</span>
          </li>
          <li>
            <span>Test zero-backprop transfer on a nearby prompt like</span>
            <button type="button" class="dp-chip" data-dp-prompt="magazine">“magazine”</button>
            <span>or</span>
            <button type="button" class="dp-chip" data-dp-prompt="monograph">“monograph”</button>
          </li>
        </ol>
        <div class="dp-foot">
          <span class="dp-foot-label">Have a saved pack?</span>
          <div class="dp-util-row">
            <input type="file" accept="application/json,.json" data-dp-import-input hidden />
            <button type="button" class="dp-util" data-dp-action="import-json">Import .json</button>
          </div>
        </div>
      `;

      this.sectionEl.querySelector('[data-dp-action="remember"]')?.addEventListener('click', () => {
        this.cb.onSavePending();
      });
      this.sectionEl.querySelectorAll<HTMLButtonElement>('[data-dp-prompt]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const p = btn.dataset.dpPrompt;
          if (p) this.cb.onRunPrompt(p, btn);
        });
      });
      this.bindImportControl(
        this.sectionEl.querySelector<HTMLButtonElement>('[data-dp-action="import-json"]'),
        this.sectionEl.querySelector<HTMLInputElement>('[data-dp-import-input]'),
        'Import .json'
      );
      return;
    }

    const rulesHtml = state.rules
      .map((rule) => {
        const score = state.ruleScores.get(rule.id);
        const dimCount =
          Object.keys(rule.delta.scalars).length +
          (rule.delta.bgHueDeltaDeg !== undefined ? 1 : 0) +
          (rule.delta.accentHueDeltaDeg !== undefined ? 1 : 0);

        let simBadge = '';
        if (score && rule.enabled) {
          const simPct = Math.round(Math.max(0, score.similarity) * 100);
          if (score.weight > 0.01) {
            simBadge = `<span class="dp-sim" data-active="true">${isMl ? `cos ${score.similarity.toFixed(2)} · g ${score.weight.toFixed(2)}` : `${simPct}% match`}</span>`;
          } else {
            simBadge = `<span class="dp-sim" data-active="false">${isMl ? `cos ${score.similarity.toFixed(2)} · idle` : `${simPct}% · idle`}</span>`;
          }
        } else if (!rule.enabled) {
          simBadge = `<span class="dp-sim" data-active="false">paused</span>`;
        }

        const tags =
          rule.summary.length > 0
            ? rule.summary.join(' · ')
            : `${dimCount} token${dimCount === 1 ? '' : 's'}`;
        const mlSuffix = isMl ? ` · Δ${dimCount}d` : '';
        const srcBadge =
          rule.source === 'image'
            ? `<span class="dp-src-badge" title="Taught from image${rule.sourceLabel ? `: ${escapeHtml(rule.sourceLabel)}` : ''}">img</span>`
            : '';

        return `
          <div class="dp-rule" data-enabled="${rule.enabled}">
            <button type="button" class="dp-toggle" data-dp-toggle="${escapeHtml(rule.id)}" aria-pressed="${rule.enabled}" title="${rule.enabled ? 'Pause this preference' : 'Enable this preference'}">
              ${rule.enabled ? '●' : '○'}
            </button>
            <div class="dp-rule-main">
              <div class="dp-rule-top">
                <span class="dp-rule-head">
                  <button type="button" class="dp-rule-prompt" data-dp-prompt="${escapeHtml(rule.prompt)}" title="Run “${escapeHtml(rule.prompt)}”">
                    “${escapeHtml(rule.prompt)}”
                  </button>
                  ${srcBadge}
                </span>
                ${simBadge}
              </div>
              <div class="dp-rule-tags">${escapeHtml(tags)}${escapeHtml(mlSuffix)}</div>
            </div>
            <button type="button" class="dp-del" data-dp-del="${escapeHtml(rule.id)}" title="Remove preference" aria-label="Remove ${escapeHtml(rule.prompt)}">
              ×
            </button>
          </div>
        `;
      })
      .join('');

    const firstPrompt = state.rules[0]?.prompt ?? 'editorial';
    const neighbor1 = suggestNeighborPrompt(firstPrompt);
    const neighbor2 = neighbor1 === 'magazine' ? 'monograph' : 'editorial';
    const controlPrompt =
      firstPrompt.toLowerCase().includes('terminal') || firstPrompt.toLowerCase().includes('cyber')
        ? 'warm botanical paper'
        : 'cyberpunk terminal';

    const pendingHtml = state.pendingTeach
      ? `
        <div class="dp-pending">
          <span>Unsaved tweak for <strong>“${escapeHtml(truncatePrompt(state.pendingTeach.prompt))}”</strong> · ${escapeHtml(state.pendingTeach.summary.join(' · '))}</span>
          <button type="button" class="sdb-btn sdb-btn--primary" data-dp-action="remember">Remember</button>
        </div>
      `
      : '';

    const metaText = isMl
      ? `${enabledCount}/${state.rules.length} writes · M(${stats.rowsActive}/${stats.rows}×${stats.cols}) · ‖M‖_F=${stats.frobeniusNorm.toFixed(2)}`
      : `${enabledCount}/${state.rules.length} active · saved locally`;

    this.sectionEl.innerHTML = `
      <div class="dp-head">
        <span class="dp-title">Personal Dialect</span>
        <span class="dp-meta">${escapeHtml(metaText)}</span>
      </div>
      ${pendingHtml}
      <div class="dp-list">${rulesHtml}</div>
      <div class="dp-foot">
        <div class="dp-test-row">
          <span class="dp-foot-label">Test transfer:</span>
          <button type="button" class="dp-chip" data-dp-prompt="${escapeHtml(neighbor1)}">“${escapeHtml(neighbor1)}”</button>
          <button type="button" class="dp-chip" data-dp-prompt="${escapeHtml(neighbor2)}">“${escapeHtml(neighbor2)}”</button>
          <button type="button" class="dp-chip dp-chip--control" data-dp-prompt="${escapeHtml(controlPrompt)}" title="Unrelated control prompt (should stay untouched)">“${escapeHtml(controlPrompt)}”</button>
        </div>
        <div class="dp-util-row">
          <input type="file" accept="application/json,.json" data-dp-import-input hidden />
          <button type="button" class="dp-util" data-dp-action="share">Share link</button>
          <button type="button" class="dp-util" data-dp-action="export-json">Export .json</button>
          <button type="button" class="dp-util" data-dp-action="import-json">Import .json</button>
          <button type="button" class="dp-util" data-dp-action="copy-json">Copy JSON</button>
          <button type="button" class="dp-util" data-dp-action="clear">Clear</button>
        </div>
      </div>
    `;

    this.sectionEl.querySelector('[data-dp-action="remember"]')?.addEventListener('click', () => {
      this.cb.onSavePending();
    });
    this.sectionEl.querySelectorAll<HTMLButtonElement>('[data-dp-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.dpToggle;
        if (id) this.cb.onToggleRule(id);
      });
    });
    this.sectionEl.querySelectorAll<HTMLButtonElement>('[data-dp-del]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.dpDel;
        if (id) this.cb.onRemoveRule(id);
      });
    });
    this.sectionEl.querySelectorAll<HTMLButtonElement>('[data-dp-prompt]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = btn.dataset.dpPrompt;
        if (p) this.cb.onRunPrompt(p, btn);
      });
    });

    const shareBtn = this.sectionEl.querySelector<HTMLButtonElement>('[data-dp-action="share"]');
    shareBtn?.addEventListener('click', async () => {
      const ok = await this.cb.onShareLink();
      shareBtn.textContent = ok ? 'Link copied!' : 'URL updated';
      setTimeout(() => (shareBtn.textContent = 'Share link'), 1800);
    });

    const exportBtn = this.sectionEl.querySelector<HTMLButtonElement>('[data-dp-action="export-json"]');
    exportBtn?.addEventListener('click', () => {
      this.cb.onExportJsonFile();
      exportBtn.textContent = 'Saved .json!';
      setTimeout(() => (exportBtn.textContent = 'Export .json'), 1800);
    });

    this.bindImportControl(
      this.sectionEl.querySelector<HTMLButtonElement>('[data-dp-action="import-json"]'),
      this.sectionEl.querySelector<HTMLInputElement>('[data-dp-import-input]'),
      'Import .json'
    );

    const jsonBtn = this.sectionEl.querySelector<HTMLButtonElement>('[data-dp-action="copy-json"]');
    jsonBtn?.addEventListener('click', async () => {
      const ok = await this.cb.onCopyJson();
      jsonBtn.textContent = ok ? 'Copied!' : 'Unavailable';
      setTimeout(() => (jsonBtn.textContent = 'Copy JSON'), 1800);
    });

    this.sectionEl.querySelector('[data-dp-action="clear"]')?.addEventListener('click', () => {
      this.cb.onClearAll();
    });
  }
}
