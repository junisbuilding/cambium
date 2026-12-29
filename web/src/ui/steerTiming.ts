// Per-stage timing for image steers, on only with `?timing` in the URL.
import { nextPaint } from './nextPaint';

export interface SteerTiming {
  /** Closes the stage that began at the previous mark. */
  mark(stage: string): void;
  /** Waits for the new look to reach the screen, then prints every stage. */
  finish(transition: { ready?: Promise<void>; finished: Promise<void> } | null): Promise<void>;
}

const enabled =
  typeof location !== 'undefined' && new URLSearchParams(location.search).has('timing');

let panel: HTMLElement | null = null;
let machine = '';
let lines: string[] = [];
let previousStart = 0;

const render = () => {
  if (panel) panel.textContent = [machine, ...lines].filter(Boolean).join('\n');
};

async function describeMachine(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  // `info` is missing from the bundled WebGPU types.
  const info = (
    adapter as { info?: { vendor?: string; architecture?: string; description?: string } } | null
  )?.info;
  const gpu = info && [info.vendor, info.architecture, info.description].filter(Boolean).join(' ');
  machine = `${navigator.userAgent} | GPU: ${gpu || 'not reported'}`;
  console.info(`[Cambium] ${machine}`);
  render();
}

function show(line: string): void {
  console.info(`[Cambium] image steer (ms): ${line}`);
  if (!panel) {
    panel = document.createElement('pre');
    panel.id = 'steer-timing';
    panel.style.cssText =
      'position:fixed;top:8px;left:8px;right:8px;z-index:9999;margin:0;padding:6px 8px;' +
      'background:#000d;color:#fff;font:12px/1.5 monospace;white-space:pre-wrap';
    document.body.appendChild(panel);
    void describeMachine();
  }
  // Newest last, five kept: enough to compare a first run with warm ones.
  lines = [...lines, line].slice(-5);
  render();
}

export function startSteerTiming(source: string): SteerTiming | null {
  if (!enabled) return null;
  const start = performance.now();
  let last = start;
  // Time since the previous steer (or page load): tells a cold GPU from a warm one.
  const idle = Math.round((start - previousStart) / 1000);
  previousStart = start;
  let hidden = document.hidden;
  const stages: string[] = [];
  const mark = (stage: string) => {
    hidden ||= document.hidden;
    const now = performance.now();
    stages.push(`${stage} ${Math.round(now - last)}`);
    last = now;
  };
  return {
    mark,
    async finish(transition) {
      if (transition?.ready) {
        // `ready` rejects when a later change skips the animation; the stages still count.
        await transition.ready.catch(() => {});
        mark('restyle');
        await transition.finished;
        mark('animate');
      } else {
        await nextPaint();
        mark('restyle');
      }
      const note = hidden ? ' (tab was hidden)' : '';
      show(`${source} after ${idle}s: ${stages.join(' · ')} = ${Math.round(last - start)}${note}`);
    },
  };
}
