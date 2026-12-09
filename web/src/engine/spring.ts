import {
  CambiumGenome,
  GENOME_KEYS,
  clamp,
  clampGenome,
  cloneGenome,
  degToUnit,
  getAccentHueDeg,
  getBgHueDeg,
  shortestAngleDelta,
} from './genome';
import { SpringParams } from './resolver';

interface ScalarState {
  value: number;
  velocity: number;
}

const SCALAR_KEYS = GENOME_KEYS.filter(
  (k) =>
    k !== 'bg_hue_cos' &&
    k !== 'bg_hue_sin' &&
    k !== 'accent_hue_cos' &&
    k !== 'accent_hue_sin'
);

/**
 * Interruptible damped harmonic spring interpolator over the 26-dim Cambium Genome.
 * Springs circular hues on shortest angular arcs so hues never collapse through zero chroma,
 * and preserves velocities when redirected mid-flight.
 */
export class GenomeSpringEngine {
  private scalars = new Map<keyof CambiumGenome, ScalarState>();
  private bgHue: ScalarState;
  private accentHue: ScalarState;

  private target: CambiumGenome;
  private targetBgHue: number;
  private targetAccentHue: number;

  private rafId: number | null = null;
  private lastTime = 0;
  private onFrame: (genome: CambiumGenome, settled: boolean) => void;
  private getSpringParams: (target: CambiumGenome) => SpringParams;

  constructor(
    initial: CambiumGenome,
    onFrame: (genome: CambiumGenome, settled: boolean) => void,
    getSpringParams: (target: CambiumGenome) => SpringParams
  ) {
    const clean = clampGenome(initial);
    for (const key of SCALAR_KEYS) {
      this.scalars.set(key, { value: clean[key], velocity: 0 });
    }
    this.bgHue = { value: getBgHueDeg(clean), velocity: 0 };
    this.accentHue = { value: getAccentHueDeg(clean), velocity: 0 };

    this.target = cloneGenome(clean);
    this.targetBgHue = this.bgHue.value;
    this.targetAccentHue = this.accentHue.value;

    this.onFrame = onFrame;
    this.getSpringParams = getSpringParams;
  }

  public getCurrent(): CambiumGenome {
    const g = {} as Record<keyof CambiumGenome, number>;
    for (const key of SCALAR_KEYS) {
      const s = this.scalars.get(key)!;
      g[key] = s.value;
    }
    const [bgCos, bgSin] = degToUnit(this.bgHue.value);
    const [acCos, acSin] = degToUnit(this.accentHue.value);
    g.bg_hue_cos = bgCos;
    g.bg_hue_sin = bgSin;
    g.accent_hue_cos = acCos;
    g.accent_hue_sin = acSin;
    return clampGenome(g as CambiumGenome);
  }

  public getTarget(): CambiumGenome {
    return cloneGenome(this.target);
  }

  public setImmediate(next: CambiumGenome): void {
    this.stop();
    const clean = clampGenome(next);
    for (const key of SCALAR_KEYS) {
      this.scalars.set(key, { value: clean[key], velocity: 0 });
    }
    this.bgHue = { value: getBgHueDeg(clean), velocity: 0 };
    this.accentHue = { value: getAccentHueDeg(clean), velocity: 0 };
    this.target = cloneGenome(clean);
    this.targetBgHue = this.bgHue.value;
    this.targetAccentHue = this.accentHue.value;
    this.onFrame(this.getCurrent(), true);
  }

  public animateTo(next: CambiumGenome): void {
    const clean = clampGenome(next);
    this.target = cloneGenome(clean);
    this.targetBgHue = getBgHueDeg(clean);
    this.targetAccentHue = getAccentHueDeg(clean);

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      this.setImmediate(clean);
      return;
    }

    if (this.rafId === null) {
      this.lastTime = performance.now();
      this.rafId = requestAnimationFrame(this.tick);
    }
  }

  public stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private tick = (now: number): void => {
    const rawDt = (now - this.lastTime) / 1000;
    this.lastTime = now;
    // Clamp dt and sub-step for unconditional numerical stability even at high stiffness
    const dt = clamp(rawDt, 0.001, 0.05);
    const subSteps = 2;
    const h = dt / subSteps;

    const { stiffness, damping } = this.getSpringParams(this.target);

    for (let step = 0; step < subSteps; step++) {
      for (const key of SCALAR_KEYS) {
        const s = this.scalars.get(key)!;
        const targetVal = this.target[key];
        const disp = s.value - targetVal;
        const accel = -stiffness * disp - damping * s.velocity;
        s.velocity += accel * h;
        s.value += s.velocity * h;
      }

      // Angular spring for background hue (shortest arc)
      const bgDisp = -shortestAngleDelta(this.bgHue.value, this.targetBgHue);
      const bgAccel = -stiffness * bgDisp - damping * this.bgHue.velocity;
      this.bgHue.velocity += bgAccel * h;
      this.bgHue.value = (((this.bgHue.value + this.bgHue.velocity * h) % 360) + 360) % 360;

      // Angular spring for accent hue (shortest arc)
      const acDisp = -shortestAngleDelta(this.accentHue.value, this.targetAccentHue);
      const acAccel = -stiffness * acDisp - damping * this.accentHue.velocity;
      this.accentHue.velocity += acAccel * h;
      this.accentHue.value =
        (((this.accentHue.value + this.accentHue.velocity * h) % 360) + 360) % 360;
    }

    // Check settle tolerance
    let settled = true;
    for (const key of SCALAR_KEYS) {
      const s = this.scalars.get(key)!;
      if (Math.abs(s.value - this.target[key]) > 0.0008 || Math.abs(s.velocity) > 0.002) {
        settled = false;
        break;
      }
    }
    if (settled) {
      const bgErr = Math.abs(shortestAngleDelta(this.bgHue.value, this.targetBgHue));
      const acErr = Math.abs(shortestAngleDelta(this.accentHue.value, this.targetAccentHue));
      if (
        bgErr > 0.08 ||
        Math.abs(this.bgHue.velocity) > 0.2 ||
        acErr > 0.08 ||
        Math.abs(this.accentHue.velocity) > 0.2
      ) {
        settled = false;
      }
    }

    if (settled) {
      this.setImmediate(this.target);
      return;
    }

    this.onFrame(this.getCurrent(), false);
    this.rafId = requestAnimationFrame(this.tick);
  };
}
