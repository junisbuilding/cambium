const SVG_NS = 'http://www.w3.org/2000/svg';

/**
 * Launches a small minimalist paper dart along a playfully varied curved Bézier arc
 * from `fromEl` down to the left edge of `toEl`, trailing a faint fading ink filament
 * so the reader's eye follows naturally from prose to the floating prompt input.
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

  const dy = y2 - y0;
  const side = Math.random() < 0.5 ? -1 : 1;
  const amp = 52 + Math.random() * Math.min(105, Math.abs(dy) * 0.32 + 45);
  const useSCurve = Math.random() < 0.35;

  // Cubic Bézier gives both clean single-sided arcs (left or right) and occasional gentle S-swoops
  const c1x = x0 + side * amp;
  const c1y = y0 + dy * (0.24 + Math.random() * 0.16);
  const c2x = useSCurve
    ? x2 - side * (amp * (0.45 + Math.random() * 0.3))
    : (x0 + x2) * 0.5 + side * (amp * (0.55 + Math.random() * 0.35));
  const c2y = y0 + dy * (0.62 + Math.random() * 0.18);

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'flight-cue-overlay');
  svg.setAttribute('viewBox', `0 0 ${window.innerWidth} ${window.innerHeight}`);
  svg.setAttribute('aria-hidden', 'true');

  const trail = document.createElementNS(SVG_NS, 'path');
  const dAttr = `M ${x0.toFixed(1)} ${y0.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  trail.setAttribute('d', dAttr);
  trail.setAttribute('class', 'flight-cue-trail');
  svg.appendChild(trail);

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

  const durationMs = 540 + Math.random() * 90;
  const start = performance.now();
  let arrived = false;

  const easeInOutCubic = (t: number) =>
    t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

  const tick = (now: number) => {
    const raw = Math.min(1, (now - start) / durationMs);
    const t = easeInOutCubic(raw);
    const omt = 1 - t;

    // Cubic Bézier position & exact derivative tangent
    const x =
      omt * omt * omt * x0 +
      3 * omt * omt * t * c1x +
      3 * omt * t * t * c2x +
      t * t * t * x2;
    const y =
      omt * omt * omt * y0 +
      3 * omt * omt * t * c1y +
      3 * omt * t * t * c2y +
      t * t * t * y2;
    const tx =
      3 * omt * omt * (c1x - x0) +
      6 * omt * t * (c2x - c1x) +
      3 * t * t * (x2 - c2x);
    const ty =
      3 * omt * omt * (c1y - y0) +
      6 * omt * t * (c2y - c1y) +
      3 * t * t * (y2 - c2y);
    const angleDeg = (Math.atan2(ty, tx) * 180) / Math.PI;

    const scale =
      raw < 0.14
        ? 0.55 + (raw / 0.14) * 0.5
        : raw > 0.84
          ? 1.05 - ((raw - 0.84) / 0.16) * 0.65
          : 1.05;
    const dartOpacity = raw > 0.86 ? (1 - raw) / 0.14 : 1;

    dart.setAttribute(
      'transform',
      `translate(${x.toFixed(1)}, ${y.toFixed(1)}) rotate(${angleDeg.toFixed(1)}) scale(${scale.toFixed(2)})`
    );
    dart.style.opacity = dartOpacity.toFixed(3);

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
