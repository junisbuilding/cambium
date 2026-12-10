const SVG_NS = 'http://www.w3.org/2000/svg';

/**
 * Launches a small minimalist paper dart along a curved Bézier arc from `fromEl`
 * down to the left edge of `toEl`, trailing a faint fading ink filament so the
 * reader's eye follows naturally from prose to the floating prompt input.
 */
export function flyPromptCue(
  fromEl: HTMLElement,
  toEl: HTMLElement,
  onArrive?: () => void
): void {
  const prefersReduced =
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  if (prefersReduced) {
    onArrive?.();
    return;
  }

  const fromRect = fromEl.getBoundingClientRect();
  const toRect = toEl.getBoundingClientRect();

  const x0 = fromRect.left + fromRect.width * 0.5;
  const y0 = fromRect.top + fromRect.height * 0.55;
  const x2 = toRect.left + 22;
  const y2 = toRect.top + toRect.height * 0.5;

  // Graceful outward swoop so the flight reads cleanly over the prose
  const dx = x2 - x0;
  const dy = y2 - y0;
  const sway = dx >= 0 ? -Math.min(110, Math.abs(dy) * 0.28 + 38) : Math.min(110, Math.abs(dy) * 0.28 + 38);
  const cx = (x0 + x2) * 0.5 + sway;
  const cy = y0 + dy * 0.42;

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'flight-cue-overlay');
  svg.setAttribute('viewBox', `0 0 ${window.innerWidth} ${window.innerHeight}`);
  svg.setAttribute('aria-hidden', 'true');

  // Delicate ink trail path
  const trail = document.createElementNS(SVG_NS, 'path');
  const dAttr = `M ${x0.toFixed(1)} ${y0.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  trail.setAttribute('d', dAttr);
  trail.setAttribute('class', 'flight-cue-trail');
  svg.appendChild(trail);

  // Crisp minimalist folded paper dart (pointing along +X at 0deg)
  const dart = document.createElementNS(SVG_NS, 'g');
  dart.setAttribute('class', 'flight-cue-dart');
  dart.innerHTML = `
    <path d="M 9 0 L -7 -5.2 L -3.6 0 L -7 5.2 Z" class="flight-dart-body" />
    <line x1="-3.6" y1="0" x2="7.5" y2="0" class="flight-dart-fold" />
  `;
  svg.appendChild(dart);
  document.body.appendChild(svg);

  const totalLen = trail.getTotalLength();
  trail.style.strokeDasharray = `${totalLen.toFixed(1)}`;
  trail.style.strokeDashoffset = `${totalLen.toFixed(1)}`;

  const durationMs = 560;
  const start = performance.now();
  let arrived = false;

  const easeInOutCubic = (t: number) =>
    t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

  const tick = (now: number) => {
    const raw = Math.min(1, (now - start) / durationMs);
    const t = easeInOutCubic(raw);
    const omt = 1 - t;

    // Quadratic Bézier position + exact tangent angle
    const x = omt * omt * x0 + 2 * omt * t * cx + t * t * x2;
    const y = omt * omt * y0 + 2 * omt * t * cy + t * t * y2;
    const tx = 2 * omt * (cx - x0) + 2 * t * (x2 - cx);
    const ty = 2 * omt * (cy - y0) + 2 * t * (y2 - cy);
    const angleDeg = (Math.atan2(ty, tx) * 180) / Math.PI;

    // Subtle scale-in and gentle vanish into the input caret
    const scale = raw < 0.14 ? 0.55 + (raw / 0.14) * 0.5 : raw > 0.84 ? 1.05 - ((raw - 0.84) / 0.16) * 0.65 : 1.05;
    const dartOpacity = raw > 0.86 ? (1 - raw) / 0.14 : 1;

    dart.setAttribute('transform', `translate(${x.toFixed(1)}, ${y.toFixed(1)}) rotate(${angleDeg.toFixed(1)}) scale(${scale.toFixed(2)})`);
    dart.style.opacity = dartOpacity.toFixed(3);

    // Draw trail smoothly behind the dart, then dissolve it gently
    const drawOffset = totalLen * (1 - t);
    trail.style.strokeDashoffset = drawOffset.toFixed(1);
    trail.style.opacity = (raw < 0.65 ? 0.55 : 0.55 * (1 - (raw - 0.65) / 0.35)).toFixed(3);

    if (raw >= 0.86 && !arrived) {
      arrived = true;
      onArrive?.();
    }

    if (raw < 1) {
      requestAnimationFrame(tick);
    } else {
      svg.remove();
    }
  };

  requestAnimationFrame(tick);
}
