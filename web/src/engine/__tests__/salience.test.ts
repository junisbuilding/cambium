import { describe, expect, it } from 'vitest';
import { AudienceSalienceModel } from '../salience';

describe('AudienceSalienceModel', () => {
  it('starts neutral with no automatic stretchtext expansions', () => {
    const model = new AudienceSalienceModel();
    expect(model.shouldAutoExpand('design')).toBe(false);
    expect(model.shouldAutoExpand('ml')).toBe(false);
    expect(model.getSnapshot().inferredLabel).toBe('Neutral (observing)');
  });

  it('auto-unlocks upcoming ML notes after expanding one ML stretchtext thread', () => {
    const model = new AudienceSalienceModel();
    const snap = model.observeStretchToggle('ml', true);
    expect(snap.inferredLabel).toBe('Leaning ML');
    expect(model.shouldAutoExpand('ml')).toBe(true);
    expect(model.shouldAutoExpand('design')).toBe(false);
  });

  it('responds cleanly to explicit lens overrides without losing inferred history', () => {
    const model = new AudienceSalienceModel();
    model.observeStretchToggle('ml', true);

    model.setLens('design');
    expect(model.shouldAutoExpand('design')).toBe(true);
    expect(model.shouldAutoExpand('ml')).toBe(false);

    model.setLens('balanced');
    expect(model.shouldAutoExpand('design')).toBe(false);
    expect(model.shouldAutoExpand('ml')).toBe(false);

    model.setLens('auto');
    expect(model.shouldAutoExpand('ml')).toBe(true);
  });

  it('ignores tiny prompt noise and reacts to clear ML/design prompt cues', () => {
    const model = new AudienceSalienceModel();
    model.observePromptSalience(0.015, 'dim-lit speakeasy');
    expect(model.getSnapshot().signalCount).toBe(0);

    model.observePromptSalience(0.24, 'explain the WebGPU flow shader');
    expect(model.shouldAutoExpand('ml')).toBe(true);
    expect(model.getSnapshot().inferredLabel).toBe('Leaning ML');
  });

  it('caps passive exploration signals so repeated preset clicks stay balanced', () => {
    const model = new AudienceSalienceModel();
    for (let i = 0; i < 10; i++) {
      model.observePassive('preset-browse', 'design', 'Explored visual presets', 0.08, 3);
    }
    const snap = model.getSnapshot();
    expect(snap.signalCount).toBe(3);
    expect(snap.inferredLabel).toBe('Leaning Design');
    expect(snap.design).toBeCloseTo(0.66, 2);
  });
});
