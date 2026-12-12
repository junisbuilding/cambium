import {
  CambiumGenome,
  clamp,
  degToRad,
  lerp,
  makeGenome,
  shortestAngleDelta,
} from './genome';
import { oklchToHex } from './oklch';
import { resolveGenome } from './resolver';

// 256-entry exact sRGB byte -> linear sRGB LUT (eliminates 15k Math.pow calls per image)
const SRGB_TO_LINEAR_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const v = i / 255;
  SRGB_TO_LINEAR_LUT[i] = v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export interface ImageBufferLike {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8ClampedArray | Uint8Array;
}

export interface ImageMoodSignals {
  polarityLabel: string;
  geometryLabel: string;
  textureLabel: string;
  densityLabel: string;
  voiceLabel: string;
  /** Quantitative [0, 1] perceptual meters for UI readout */
  rectilinear: number;
  grain: number;
  whitespace: number;
  /** Signed [-1, 1]: negative = drafting grid, 0 = flat, positive = studio wash */
  patternStrength: number;
  chromaEnergy: number;
}

export interface ImageMoodResult {
  genome: CambiumGenome;
  label: string;
  latencyMs: number;
  engineMode?: 'neural-hybrid' | 'perceptual';
  paletteHex: {
    bg: string;
    accent: string;
    secondary: string;
  };
  signals: ImageMoodSignals;
  summaryTags: string[];
  /** Optional 128x128 RGB uint8 buffer for local CambiumVision neural encoding */
  visionRgb128?: Uint8Array;
}

export type SamplePlateId =
  | 'kyoto-jazz'
  | 'bauhaus-vermilion'
  | 'pastel-matcha'
  | 'prussian-blueprint';

export interface SampleMoodPlate {
  id: SamplePlateId;
  name: string;
  caption: string;
  renderBuffer: (size?: number) => ImageBufferLike;
}

const MAX_ANALYSIS_DIM = 72;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0 || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/** Downsample any ImageBufferLike to <= MAX_ANALYSIS_DIM on its longest side via box averaging. */
function normalizeBuffer(src: ImageBufferLike): {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  origAspect: number;
} {
  const origAspect = src.width / Math.max(1, src.height);
  if (src.width <= MAX_ANALYSIS_DIM && src.height <= MAX_ANALYSIS_DIM) {
    return {
      width: src.width,
      height: src.height,
      data:
        src.data instanceof Uint8ClampedArray
          ? src.data
          : new Uint8ClampedArray(src.data),
      origAspect,
    };
  }

  const scale = MAX_ANALYSIS_DIM / Math.max(src.width, src.height);
  const dstW = Math.max(8, Math.round(src.width * scale));
  const dstH = Math.max(8, Math.round(src.height * scale));
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const sxStep = src.width / dstW;
  const syStep = src.height / dstH;

  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = Math.floor(dy * syStep);
    const sy1 = Math.min(src.height, Math.max(sy0 + 1, Math.floor((dy + 1) * syStep)));
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = Math.floor(dx * sxStep);
      const sx1 = Math.min(src.width, Math.max(sx0 + 1, Math.floor((dx + 1) * sxStep)));
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOff = sy * src.width;
        for (let sx = sx0; sx < sx1; sx++) {
          const idx = (rowOff + sx) * 4;
          r += src.data[idx];
          g += src.data[idx + 1];
          b += src.data[idx + 2];
          a += src.data[idx + 3];
          count++;
        }
      }
      const dIdx = (dy * dstW + dx) * 4;
      const inv = 1 / Math.max(1, count);
      out[dIdx] = Math.round(r * inv);
      out[dIdx + 1] = Math.round(g * inv);
      out[dIdx + 2] = Math.round(b * inv);
      out[dIdx + 3] = Math.round(a * inv);
    }
  }

  return { width: dstW, height: dstH, data: out, origAspect };
}

/**
 * Pure local perceptual image-to-33D-genome micro-encoder (<15 ms).
 * Reads OKLCH ground/accent/secondary separation, Sobel geometry & anisotropy,
 * non-edge Laplacian micro-grain, whitespace density, and periodic grid / vignette patterns.
 */
export function analyzeImageDataToGenome(
  imageData: ImageBufferLike,
  label = 'Sensed image'
): ImageMoodResult {
  const t0 = nowMs();
  const { width: w, height: h, data, origAspect } = normalizeBuffer(imageData);
  const n = w * h;

  const L = new Float32Array(n);
  const C = new Float32Array(n);
  const H = new Float32Array(n);
  const A = new Float32Array(n);
  const B = new Float32Array(n);
  const alphaMask = new Uint8Array(n);

  // 1. Convert all pixels to OKLCH and build border-weighted lightness histogram
  const L_BINS = 24;
  const lHist = new Float32Array(L_BINS);
  const borderX = Math.max(2, Math.floor(w * 0.16));
  const borderY = Math.max(2, Math.floor(h * 0.16));

  let validCount = 0;
  let chromaSum = 0;
  let highChromaPixels = 0;
  const chromaHist = new Uint32Array(32);

  for (let y = 0; y < h; y++) {
    const isBorderY = y < borderY || y >= h - borderY;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      const p = i * 4;
      const al = data[p + 3];
      const lr = SRGB_TO_LINEAR_LUT[data[p]];
      const lg = SRGB_TO_LINEAR_LUT[data[p + 1]];
      const lb = SRGB_TO_LINEAR_LUT[data[p + 2]];

      const lmsL = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
      const lmsM = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
      const lmsS = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);

      const okL = clamp(0.2104542553 * lmsL + 0.793617785 * lmsM - 0.0040720468 * lmsS, 0, 1);
      const okA = 1.9779984951 * lmsL - 2.428592205 * lmsM + 0.4505937099 * lmsS;
      const okB = 0.0259040371 * lmsL + 0.7827717662 * lmsM - 0.808675766 * lmsS;
      const okC = Math.hypot(okA, okB);
      const okH = okC < 1e-6 ? 0 : (((Math.atan2(okB, okA) * 180) / Math.PI) + 360) % 360;

      L[i] = okL;
      C[i] = okC;
      H[i] = okH;
      A[i] = okA;
      B[i] = okB;

      if (al >= 32) {
        alphaMask[i] = 1;
        validCount++;
        chromaSum += okC;
        if (okC > 0.085) highChromaPixels++;
        const cBin = Math.min(31, Math.floor((okC / 0.32) * 32));
        chromaHist[cBin]++;

        const isBorder = isBorderY || x < borderX || x >= w - borderX;
        const spatialW = isBorder ? 2.4 : 1.0;
        const calmW = 1 / (1 + okC * 3.5);
        const lBin = Math.min(L_BINS - 1, Math.floor(okL * L_BINS));
        lHist[lBin] += spatialW * calmW;
      }
    }
  }

  // Fallback for fully transparent image
  if (validCount === 0) {
    for (let i = 0; i < n; i++) {
      L[i] = 0.95;
      alphaMask[i] = 1;
    }
    validCount = n;
    lHist[L_BINS - 1] = n;
  }

  // 95th-percentile chroma for monochrome detection
  let cumC = 0;
  let chroma95 = 0;
  const target95 = validCount * 0.95;
  for (let b = 0; b < 32; b++) {
    cumC += chromaHist[b];
    if (cumC >= target95) {
      chroma95 = ((b + 0.5) / 32) * 0.32;
      break;
    }
  }
  const meanChroma = chromaSum / validCount;
  const isMonochrome = chroma95 < 0.028 && meanChroma < 0.015;

  // 2. Dominant Ground estimation via smoothed border-weighted lightness mode
  let bestLBin = 0;
  let bestLScore = -1;
  for (let b = 0; b < L_BINS; b++) {
    const prev = b > 0 ? lHist[b - 1] : lHist[b];
    const next = b < L_BINS - 1 ? lHist[b + 1] : lHist[b];
    const smoothed = 0.25 * prev + 0.5 * lHist[b] + 0.25 * next;
    if (smoothed > bestLScore) {
      bestLScore = smoothed;
      bestLBin = b;
    }
  }
  const groundModeL = (bestLBin + 0.5) / L_BINS;

  let gW = 0;
  let gL = 0;
  let gA = 0;
  let gB = 0;
  let allL = 0;
  for (let y = 0; y < h; y++) {
    const isBorderY = y < borderY || y >= h - borderY;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      if (!alphaMask[i]) continue;
      allL += L[i];
      if (Math.abs(L[i] - groundModeL) <= 0.16) {
        const isBorder = isBorderY || x < borderX || x >= w - borderX;
        const wt = (isBorder ? 2.4 : 1.0) / (1 + C[i] * 3.0);
        gW += wt;
        gL += L[i] * wt;
        gA += A[i] * wt;
        gB += B[i] * wt;
      }
    }
  }

  const meanL = allL / validCount;
  const groundL = gW > 1e-4 ? gL / gW : meanL;
  const groundA = gW > 1e-4 ? gA / gW : 0;
  const groundB = gW > 1e-4 ? gB / gW : 0;
  const groundC = Math.hypot(groundA, groundB);
  const groundH =
    groundC < 0.004
      ? 80
      : (((Math.atan2(groundB, groundA) * 180) / Math.PI) + 360) % 360;

  // Enforce clean polarity separation (no mid-grey mud)
  const effectiveGroundL =
    groundL >= 0.46 && groundL <= 0.56 ? 0.65 * groundL + 0.35 * meanL : groundL;
  const isDark = effectiveGroundL < 0.52;
  const polarity = isDark
    ? clamp(0.03 + (effectiveGroundL / 0.52) * 0.16, 0.02, 0.21)
    : clamp(0.84 + ((effectiveGroundL - 0.52) / 0.48) * 0.15, 0.83, 0.99);
  const groundDepth = isDark
    ? clamp(1 - (effectiveGroundL - 0.1) / 0.34, 0.1, 0.96)
    : clamp((effectiveGroundL - 0.66) / 0.32, 0.12, 0.96);
  const bgChroma = isMonochrome
    ? clamp(groundC * 1.8, 0.03, 0.12)
    : clamp((groundC - 0.005) / 0.072, 0.05, 0.95);

  // 3. Salient Accent & Secondary Hue Clustering (24 circular hue bins)
  const H_BINS = 24;
  const hueWeight = new Float32Array(H_BINS);
  let totalSalience = 0;
  let strongAccentPixels = 0;

  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const maxRad = Math.hypot(cx, cy) || 1;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      if (!alphaMask[i]) continue;
      const c = C[i];
      if (c < 0.018) continue;

      const dE = Math.hypot(L[i] - groundL, (A[i] - groundA) * 1.45, (B[i] - groundB) * 1.45);
      const distinct = smoothstep(0.045, 0.18, dE);
      if (distinct <= 0.001) continue;

      const distNorm = Math.hypot(x - cx, y - cy) / maxRad;
      const centerBoost = 0.7 + 0.5 * (1 - distNorm);
      const sal = Math.pow(c, 1.35) * distinct * centerBoost;

      const hBin = Math.floor((H[i] / 360) * H_BINS) % H_BINS;
      hueWeight[hBin] += sal;
      totalSalience += sal;

      if (c > 0.08 && dE > 0.12) {
        strongAccentPixels++;
      }
    }
  }

  // Smooth circularly to prevent bin-boundary splitting
  const smoothedHue = new Float32Array(H_BINS);
  let peakBin = 0;
  let peakScore = -1;
  for (let b = 0; b < H_BINS; b++) {
    const prev = hueWeight[(b + H_BINS - 1) % H_BINS];
    const next = hueWeight[(b + 1) % H_BINS];
    const v = 0.22 * prev + 0.56 * hueWeight[b] + 0.22 * next;
    smoothedHue[b] = v;
    if (v > peakScore) {
      peakScore = v;
      peakBin = b;
    }
  }

  let accentHue = (peakBin + 0.5) * (360 / H_BINS);
  let accentL_raw = isDark ? 0.72 : 0.48;
  let accentC_raw = 0.04;

  if (!isMonochrome && peakScore > 1e-4) {
    let sumW = 0;
    let sumCos = 0;
    let sumSin = 0;
    let sumL = 0;
    let sumC = 0;
    let maxClusterC = 0;

    for (let i = 0; i < n; i++) {
      if (!alphaMask[i] || C[i] < 0.02) continue;
      const delta = Math.abs(shortestAngleDelta(accentHue, H[i]));
      if (delta > 28) continue;
      const dE = Math.hypot(L[i] - groundL, (A[i] - groundA) * 1.45, (B[i] - groundB) * 1.45);
      const distinct = smoothstep(0.045, 0.16, dE);
      if (distinct <= 0.001) continue;

      const wt = Math.pow(C[i], 1.3) * distinct * (1 - delta / 34);
      sumW += wt;
      const hr = degToRad(H[i]);
      sumCos += Math.cos(hr) * wt;
      sumSin += Math.sin(hr) * wt;
      sumL += L[i] * wt;
      sumC += C[i] * wt;
      if (C[i] > maxClusterC) maxClusterC = C[i];
    }

    if (sumW > 1e-5) {
      accentHue = (((Math.atan2(sumSin, sumCos) * 180) / Math.PI) + 360) % 360;
      accentL_raw = sumL / sumW;
      // Blend cluster mean with peak so antialiased edges don't mute crisp chromatic solids
      accentC_raw = lerp(sumC / sumW, maxClusterC, 0.35);
    }
  } else {
    accentHue = groundH;
    accentL_raw = isDark ? 0.76 : 0.34;
    accentC_raw = 0.015;
  }

  // Secondary chromatic cluster (>= 45 deg away from primary accent)
  let secondaryHueShift = isDark ? 0.18 : -0.18;
  if (!isMonochrome && peakScore > 1e-4) {
    let secBin = -1;
    let secScore = 0;
    for (let b = 0; b < H_BINS; b++) {
      const binDeg = (b + 0.5) * (360 / H_BINS);
      if (Math.abs(shortestAngleDelta(accentHue, binDeg)) < 48) continue;
      if (smoothedHue[b] > secScore) {
        secScore = smoothedHue[b];
        secBin = b;
      }
    }
    if (secBin >= 0 && secScore > peakScore * 0.1) {
      const secDeg = (secBin + 0.5) * (360 / H_BINS);
      secondaryHueShift = clamp(shortestAngleDelta(accentHue, secDeg) / 180, -1, 1);
    }
  }

  // Accent chroma & lightness (unlocking airy light pastel fills when light & soft!)
  const accentChroma = isMonochrome
    ? clamp(chroma95 * 4.0, 0.05, 0.16)
    : clamp((accentC_raw - 0.014) / 0.2, 0.12, 0.96);

  let accentLightness: number;
  if (isMonochrome) {
    accentLightness = isDark ? 0.65 : 0.38;
  } else if (!isDark) {
    // Pastel unlock: light accent (L > 0.72) with gentle chroma (C < 0.145)
    const isPastelAccent = accentL_raw > 0.72 && accentC_raw < 0.145;
    if (isPastelAccent) {
      accentLightness = clamp(lerp(0.76, 0.92, (accentL_raw - 0.72) / 0.2), 0.75, 0.93);
    } else {
      accentLightness = clamp(lerp(0.32, 0.58, (accentL_raw - 0.3) / 0.42), 0.28, 0.59);
    }
  } else {
    accentLightness = clamp((accentL_raw - 0.34) / 0.54, 0.28, 0.92);
  }

  const strongAccentFrac = strongAccentPixels / validCount;
  const highChromaFrac = highChromaPixels / validCount;
  const chromaEnergy = clamp(
    0.55 * clamp(accentC_raw / 0.22, 0, 1) + 0.45 * clamp((strongAccentFrac + highChromaFrac) * 1.4, 0, 1),
    0,
    1
  );

  const accentDominance = isMonochrome
    ? clamp(0.12 + meanChroma * 4, 0.1, 0.2)
    : clamp(
        0.24 +
          0.44 * clamp((accentC_raw - 0.03) / 0.18, 0, 1) +
          0.32 * smoothstep(0.03, 0.26, strongAccentFrac),
        0.2,
        0.94
      );

  // 4. Micro-Grain (raw Laplacian) + Macro Sobel Geometry (on lightly denoised L)
  // Light 3x3 Gaussian pass separates macro structure from high-frequency film grain
  const Ls = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w;
    const yc = y * w;
    const yp = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(w - 1, x + 1);
      Ls[yc + x] =
        (L[ym + xm] +
          2 * L[ym + x] +
          L[ym + xp] +
          2 * L[yc + xm] +
          4 * L[yc + x] +
          2 * L[yc + xp] +
          L[yp + xm] +
          2 * L[yp + x] +
          L[yp + xp]) /
        16;
    }
  }

  const gxArr = new Float32Array(n);
  const gyArr = new Float32Array(n);

  let axisWeight = 0;
  let diagWeight = 0;
  let horizContour = 0; // |gy| -> horizontal lines/panoramic energy
  let vertContour = 0; // |gx| -> vertical lines/architectural energy
  let edgePixelCount = 0;
  let sharpEdgeCount = 0;
  let smoothPixels = 0;
  let interiorCount = 0;

  let lapSum = 0;
  let lapCount = 0;

  for (let y = 1; y < h - 1; y++) {
    const rPrev = (y - 1) * w;
    const rCurr = y * w;
    const rNext = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const i = rCurr + x;
      interiorCount++;

      // Macro Sobel on denoised Ls
      const tl = Ls[rPrev + x - 1];
      const tc = Ls[rPrev + x];
      const tr = Ls[rPrev + x + 1];
      const ml = Ls[rCurr + x - 1];
      const mr = Ls[rCurr + x + 1];
      const bl = Ls[rNext + x - 1];
      const bc = Ls[rNext + x];
      const br = Ls[rNext + x + 1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const mag = Math.hypot(gx, gy);

      // Raw Sobel for crisp 1px drafting grid detection
      const rgx =
        -L[rPrev + x - 1] +
        L[rPrev + x + 1] -
        2 * L[rCurr + x - 1] +
        2 * L[rCurr + x + 1] -
        L[rNext + x - 1] +
        L[rNext + x + 1];
      const rgy =
        -L[rPrev + x - 1] -
        2 * L[rPrev + x] -
        L[rPrev + x + 1] +
        L[rNext + x - 1] +
        2 * L[rNext + x] +
        L[rNext + x + 1];
      gxArr[i] = rgx;
      gyArr[i] = rgy;

      if (mag < 0.085) {
        smoothPixels++;
      }

      if (mag > 0.035) {
        edgePixelCount++;
        if (mag > 0.36) sharpEdgeCount++;

        const agx = Math.abs(gx);
        const agy = Math.abs(gy);
        horizContour += agy;
        vertContour += agx;

        const thetaDeg = (Math.atan2(agy, agx) * 180) / Math.PI; // [0, 90]
        if (thetaDeg <= 14 || thetaDeg >= 76) {
          axisWeight += mag;
        } else if (thetaDeg >= 20 && thetaDeg <= 70) {
          diagWeight += mag;
        }
      }

      // Micro-texture / film grain via 4-neighbor raw Laplacian strictly away from macro edges
      if (mag < 0.24) {
        const lap = Math.abs(
          4 * L[i] - L[rPrev + x] - L[rNext + x] - L[rCurr + x - 1] - L[rCurr + x + 1]
        );
        lapSum += lap;
        lapCount++;
      }
    }
  }

  const smoothFraction = interiorCount > 0 ? smoothPixels / interiorCount : 0.7;
  const sharpEdgeRatio = edgePixelCount > 12 ? sharpEdgeCount / edgePixelCount : 0.25;
  const edgeDensity = interiorCount > 0 ? edgePixelCount / interiorCount : 0;
  const rectilinearRaw =
    axisWeight + diagWeight > 1e-4 ? axisWeight / (axisWeight + diagWeight) : 0.5;
  const rectilinear = clamp(rectilinearRaw, 0, 1);

  // Vertical-vs-horizontal edge anisotropy + aspect ratio prior -> type_width
  const edgeAniso =
    horizContour + vertContour > 1e-4
      ? (horizContour - vertContour) / (horizContour + vertContour)
      : 0;
  const aspectAniso = clamp(Math.log2(clamp(origAspect, 0.4, 2.5)) * 0.35, -0.4, 0.4);
  const combinedAniso = clamp(edgeAniso * 0.7 + aspectAniso * 0.45, -1, 1);

  // Surface grain from non-edge raw Laplacian residual
  const meanLap = lapCount > 16 ? lapSum / lapCount : 0;
  // Clean digital flats have meanLap ~ 0..0.008; textured film grain has meanLap ~ 0.03..0.10
  const grainScore = clamp((meanLap - 0.009) / 0.055, 0, 1);

  // 5. Surface Pattern Detection (Drafting Grid vs Studio Wash Vignette vs Flat)
  // A true drafting grid has multiple (>=4) full-span orthogonal lines on BOTH axes
  // whose energy spikes sharply above the median row/column (eliminating film grain & short block edges).
  const rowEnergies: number[] = [];
  const rowCover: number[] = [];
  for (let y = 2; y < h - 2; y++) {
    const rowOff = y * w;
    let sum = 0;
    let hits = 0;
    for (let x = 2; x < w - 2; x++) {
      const agy = Math.abs(gyArr[rowOff + x]);
      const agx = Math.abs(gxArr[rowOff + x]);
      if (agy > agx * 1.15) {
        sum += agy;
        if (agy > 0.05) hits++;
      }
    }
    const span = Math.max(1, w - 4);
    rowEnergies.push(sum / span);
    rowCover.push(hits / span);
  }

  const colEnergies: number[] = [];
  const colCover: number[] = [];
  for (let x = 2; x < w - 2; x++) {
    let sum = 0;
    let hits = 0;
    for (let y = 2; y < h - 2; y++) {
      const idx = y * w + x;
      const agx = Math.abs(gxArr[idx]);
      const agy = Math.abs(gyArr[idx]);
      if (agx > agy * 1.15) {
        sum += agx;
        if (agx > 0.05) hits++;
      }
    }
    const span = Math.max(1, h - 4);
    colEnergies.push(sum / span);
    colCover.push(hits / span);
  }

  const medianOf = (arr: number[]): number => {
    if (arr.length === 0) return 0;
    const sorted = [...arr].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
  };

  const medRow = medianOf(rowEnergies);
  const medCol = medianOf(colEnergies);
  const rowThresh = Math.max(0.055, medRow * 1.85 + 0.03);
  const colThresh = Math.max(0.055, medCol * 1.85 + 0.03);

  let hGridLines = 0;
  let prevHLine = -10;
  for (let i = 0; i < rowEnergies.length; i++) {
    if (rowEnergies[i] > rowThresh && rowCover[i] >= 0.66 && i - prevHLine >= 4) {
      hGridLines++;
      prevHLine = i;
    }
  }

  let vGridLines = 0;
  let prevVLine = -10;
  for (let i = 0; i < colEnergies.length; i++) {
    if (colEnergies[i] > colThresh && colCover[i] >= 0.66 && i - prevVLine >= 4) {
      vGridLines++;
      prevVLine = i;
    }
  }

  const minGridAxis = Math.min(hGridLines, vGridLines);
  const gridScore =
    rectilinear > 0.62 && minGridAxis >= 4
      ? clamp((minGridAxis - 2.5) / 5.5, 0.45, 0.96)
      : 0;

  // Vignette / Studio Wash: center vs outer corners luminance falloff
  let centerL = 0;
  let centerN = 0;
  let cornerL = 0;
  let cornerN = 0;
  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const i = rowOff + x;
      if (!alphaMask[i]) continue;
      const rn = Math.hypot((x - cx) / (cx || 1), (y - cy) / (cy || 1));
      if (rn < 0.48) {
        centerL += L[i];
        centerN++;
      } else if (rn > 0.92) {
        cornerL += L[i];
        cornerN++;
      }
    }
  }
  const lumFalloff =
    centerN > 0 && cornerN > 0 ? centerL / centerN - cornerL / cornerN : 0;
  const washScore =
    gridScore < 0.3 && lumFalloff > 0.032 && rectilinear < 0.72
      ? clamp((lumFalloff - 0.025) / 0.14, 0.18, 0.9)
      : 0;

  let surfacePattern = 0;
  if (gridScore >= 0.35) {
    surfacePattern = -gridScore;
  } else if (washScore >= 0.2) {
    surfacePattern = washScore;
  }

  // 6. Synthesize all 33 Continuous Genome Tokens from Extracted Physical Signals
  const sharpnessMod = 0.42 + 0.58 * smoothstep(0.04, 0.42, sharpEdgeRatio);
  const geometricEnergy = clamp(
    rectilinear * sharpnessMod * 0.72 + sharpEdgeRatio * 0.38,
    0,
    1
  );
  const organicEnergy = clamp(1 - geometricEnergy, 0, 1);

  // Warmth heuristic (warm hues: red/orange/amber/gold ~ 0..95 or 330..360)
  const warmDist = Math.min(
    Math.abs(shortestAngleDelta(accentHue, 52)),
    Math.abs(shortestAngleDelta(groundH, 55))
  );
  const warmth = clamp(1 - warmDist / 110, 0, 1);

  // Technical drafting / blueprint detection
  const isDraftingTech =
    gridScore >= 0.38 || (isDark && geometricEnergy > 0.68 && grainScore < 0.22);

  // Variable Typography (6 dims)
  const voiceSerif = isDraftingTech
    ? clamp(0.1 + organicEnergy * 0.18, 0.05, 0.24)
    : clamp(
        0.12 + organicEnergy * 0.74 + warmth * 0.12 + grainScore * 0.14 - geometricEnergy * 0.18,
        0.06,
        0.94
      );
  const typeMono = isDraftingTech
    ? clamp(0.68 + gridScore * 0.25, 0.62, 0.94)
    : clamp((geometricEnergy - 0.75) * 0.55 * (1 - chromaEnergy * 0.8), 0, 0.28);
  const typeOrganic = clamp(
    organicEnergy * 0.72 + grainScore * 0.25 + (1 - sharpEdgeRatio) * 0.15 - (isDraftingTech ? 0.35 : 0),
    0.02,
    0.92
  );
  const displayWeight = clamp(
    0.34 +
      geometricEnergy * 0.3 +
      chromaEnergy * 0.22 -
      smoothstep(0.68, 0.94, smoothFraction) * 0.24 -
      (isDraftingTech ? 0.16 : 0),
    0.22,
    0.9
  );
  const typeScale = clamp(
    0.42 +
      smoothFraction * 0.24 +
      chromaEnergy * 0.18 -
      edgeDensity * 0.22,
    0.26,
    0.86
  );
  const trackingLeading = clamp(
    0.24 + smoothFraction * 0.56 - geometricEnergy * 0.14,
    0.18,
    0.88
  );

  // Geometry & Tactility (4 dims)
  const radius = clamp(
    0.04 + organicEnergy * 0.64 + smoothstep(0.7, 0.95, smoothFraction) * 0.14 - geometricEnergy * 0.22,
    0,
    0.86
  );
  const borderWeight = clamp(
    0.18 + geometricEnergy * 0.56 + (isDraftingTech ? 0.12 : 0) - smoothstep(0.74, 0.96, smoothFraction) * 0.24,
    0.1,
    0.88
  );
  const elevation = clamp(
    isDraftingTech
      ? 0.1
      : 0.12 +
          sharpEdgeRatio * 0.32 * (1 - smoothstep(0.78, 0.95, smoothFraction)) +
          (isDark ? 0.16 : 0.06),
    0.04,
    0.68
  );
  const ornamentRules = clamp(
    0.26 +
      voiceSerif * 0.28 +
      (isDraftingTech ? 0.24 : 0) +
      geometricEnergy * 0.18 -
      smoothstep(0.75, 0.96, smoothFraction) * 0.24,
    0.12,
    0.84
  );

  // Layout & Rhythm (3 dims)
  const density = clamp(
    0.24 + smoothFraction * 0.64 - edgeDensity * 0.25,
    0.2,
    0.92
  );
  const measure = clamp(
    0.42 + geometricEnergy * 0.22 + combinedAniso * 0.14 + (isDraftingTech ? 0.1 : 0),
    0.34,
    0.78
  );
  const alignment = clamp(
    geometricEnergy > 0.62
      ? lerp(0.18, 0.04, (geometricEnergy - 0.62) / 0.38)
      : 0.32 + organicEnergy * 0.28 + smoothstep(0.76, 0.96, smoothFraction) * 0.18,
    0.03,
    0.82
  );

  // Motion Physics (2 dims)
  const motionTempo = clamp(
    0.22 + geometricEnergy * 0.58 + sharpEdgeRatio * 0.14 - grainScore * 0.14,
    0.16,
    0.9
  );
  const motionBounce = clamp(
    0.1 + organicEnergy * 0.28 * (isDark ? 0.45 : 1.0) + smoothstep(0.72, 0.95, smoothFraction) * 0.14,
    0.06,
    0.55
  );

  // Expressive Architecture, Materiality & Voice (7 dims)
  const layoutStructure = clamp(
    geometricEnergy > 0.64
      ? lerp(0.56, 0.92, (geometricEnergy - 0.64) / 0.36)
      : lerp(0.08, 0.34, geometricEnergy / 0.64),
    0.06,
    0.94
  );

  // Balanced -> 0.5; strong vertical architectural energy -> condensed; wide panoramic -> extended
  const typeWidth =
    Math.abs(combinedAniso) < 0.14
      ? 0.5
      : clamp(0.5 + combinedAniso * 0.42, 0.12, 0.92);

  const typeContrast = clamp(
    voiceSerif > 0.55 ? 0.52 + grainScore * 0.24 : 0.14 + (1 - typeMono) * 0.18,
    0.08,
    0.82
  );

  // Display style: [-1, 1] -> uppercase (-1) for sharp rectilinear/graphic, italic (+1) for warm organic
  let displayStyle = 0;
  if (geometricEnergy > 0.64) {
    displayStyle = -clamp(lerp(0.45, 0.88, (geometricEnergy - 0.64) / 0.36), 0.42, 0.9);
  } else if (organicEnergy > 0.5 && (grainScore > 0.28 || warmth > 0.48)) {
    displayStyle = clamp(lerp(0.38, 0.82, organicEnergy * 0.65 + grainScore * 0.35), 0.36, 0.85);
  } else {
    displayStyle = clamp((organicEnergy - geometricEnergy) * 0.35, -0.25, 0.25);
  }

  // Card material: 0=flush, 0.5=tonal, 1=placard
  let cardMaterial: number;
  if (geometricEnergy > 0.66 && !isDraftingTech) {
    cardMaterial = clamp(lerp(0.76, 0.94, (geometricEnergy - 0.66) / 0.34), 0.74, 0.96);
  } else if (isDraftingTech) {
    cardMaterial = 0.52;
  } else if (smoothFraction > 0.72 || grainScore > 0.38) {
    cardMaterial = clamp(lerp(0.14, 0.38, 1 - smoothFraction * 0.5), 0.1, 0.44);
  } else {
    cardMaterial = 0.48;
  }

  const genome = makeGenome({
    polarity,
    ground_depth: groundDepth,
    bg_hue_deg: groundH,
    bg_chroma: bgChroma,
    accent_hue_deg: accentHue,
    accent_chroma: accentChroma,
    accent_lightness: accentLightness,
    secondary_hue_shift: secondaryHueShift,
    surface_grain: grainScore,

    voice_serif: voiceSerif,
    type_mono: typeMono,
    type_organic: typeOrganic,
    display_weight: displayWeight,
    type_scale: typeScale,
    tracking_leading: trackingLeading,

    radius,
    border_weight: borderWeight,
    elevation,
    ornament_rules: ornamentRules,

    density,
    measure,
    alignment,

    motion_tempo: motionTempo,
    motion_bounce: motionBounce,

    layout_structure: layoutStructure,
    type_width: typeWidth,
    type_contrast: typeContrast,
    display_style: displayStyle,
    surface_pattern: surfacePattern,
    card_material: cardMaterial,
    accent_dominance: accentDominance,
  });

  const resolved = resolveGenome(genome);
  const latencyMs = Math.max(0.1, Number((nowMs() - t0).toFixed(1)));

  const polarityLabel = isDark
    ? groundDepth > 0.62
      ? 'deep dark'
      : 'dark'
    : !isDark && accentLightness > 0.72
      ? 'pastel light'
      : 'light';

  const geometryLabel =
    rectilinear > 0.68
      ? 'rectilinear'
      : rectilinear < 0.44
        ? 'organic'
        : 'balanced';

  const textureLabel =
    grainScore > 0.42
      ? 'high grain'
      : gridScore >= 0.35
        ? 'drafting grid'
        : washScore >= 0.25
          ? 'soft wash'
          : 'crisp flat';

  const densityLabel =
    smoothFraction > 0.72
      ? 'airy'
      : smoothFraction < 0.42
        ? 'dense'
        : 'measured';

  const voiceLabel =
    resolved.displayVoice === 'serif'
      ? 'Fraunces serif'
      : resolved.displayVoice === 'mono'
        ? 'Recursive mono'
        : 'Archivo grotesque';

  const summaryTags = [
    polarityLabel,
    geometryLabel,
    textureLabel,
    densityLabel,
  ];

  return {
    genome,
    label,
    latencyMs,
    paletteHex: {
      bg: oklchToHex(resolved.palette.bg),
      accent: oklchToHex(resolved.palette.accentFill),
      secondary: oklchToHex(resolved.palette.secondary),
    },
    signals: {
      polarityLabel,
      geometryLabel,
      textureLabel,
      densityLabel,
      voiceLabel,
      rectilinear,
      grain: grainScore,
      whitespace: smoothFraction,
      patternStrength: surfacePattern,
      chromaEnergy,
    },
    summaryTags,
  };
}

// ---------------------------------------------------------------------------
// 4 Offline Procedural Sample Plates (pure pixel buffers -> works in Node & Browser)
// ---------------------------------------------------------------------------

function makeSeededRand(seedInit: number): () => number {
  let s = seedInit >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function setPixel(
  data: Uint8ClampedArray,
  w: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number
): void {
  const idx = (y * w + x) * 4;
  data[idx] = clamp(Math.round(r), 0, 255);
  data[idx + 1] = clamp(Math.round(g), 0, 255);
  data[idx + 2] = clamp(Math.round(b), 0, 255);
  data[idx + 3] = 255;
}

function renderKyotoJazzBuffer(size = 72): ImageBufferLike {
  const data = new Uint8ClampedArray(size * size * 4);
  const rand = makeSeededRand(202601);

  const orbs = [
    { x: 0.34, y: 0.42, r: 0.25, col: [236, 158, 56], strength: 0.88 },
    { x: 0.66, y: 0.34, r: 0.19, col: [246, 192, 92], strength: 0.78 },
    { x: 0.56, y: 0.66, r: 0.26, col: [176, 62, 54], strength: 0.52 },
    { x: 0.24, y: 0.72, r: 0.16, col: [224, 128, 42], strength: 0.58 },
  ];

  for (let y = 0; y < size; y++) {
    const ny = y / (size - 1);
    for (let x = 0; x < size; x++) {
      const nx = x / (size - 1);
      // Warm espresso-indigo nocturnal vignette
      const distC = Math.hypot((nx - 0.5) * 1.15, (ny - 0.48) * 1.15);
      const vig = clamp(1 - distC * 0.72, 0.16, 1);

      let r = lerp(11, 34, vig);
      let g = lerp(10, 26, vig);
      let b = lerp(18, 42, vig);

      // Soft circular bokeh lights
      for (const orb of orbs) {
        const d = Math.hypot(nx - orb.x, ny - orb.y) / orb.r;
        if (d < 1.35) {
          const glow = Math.exp(-d * d * 2.15) * orb.strength;
          r = lerp(r, orb.col[0], glow);
          g = lerp(g, orb.col[1], glow);
          b = lerp(b, orb.col[2], glow);
        }
      }

      // Soft curved jazz brass ribbon arc
      const arcY = 0.55 + 0.18 * Math.sin(nx * Math.PI * 1.35 - 0.3);
      const arcD = Math.abs(ny - arcY);
      if (arcD < 0.08) {
        const u = arcD / 0.038;
        const ribbon = Math.exp(-(u * u)) * 0.42;
        r = lerp(r, 244, ribbon);
        g = lerp(g, 178, ribbon);
        b = lerp(b, 86, ribbon);
      }

      // Authentic tactile film grain
      const noise = (rand() - 0.5) * 24;
      setPixel(data, size, x, y, r + noise, g + noise * 0.92, b + noise * 0.85);
    }
  }

  return { width: size, height: size, data };
}

function renderBauhausVermilionBuffer(size = 72): ImageBufferLike {
  const data = new Uint8ClampedArray(size * size * 4);

  for (let y = 0; y < size; y++) {
    const ny = y / size;
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      // Crisp gallery-white paper ground
      let r = 247;
      let g = 245;
      let b = 240;

      // Bold Bauhaus vermilion primary rectangle
      if (nx >= 0.12 && nx < 0.62 && ny >= 0.14 && ny < 0.58) {
        r = 218;
        g = 48;
        b = 32;
      }

      // Secondary cobalt geometric block
      if (nx >= 0.66 && nx < 0.88 && ny >= 0.6 && ny < 0.84) {
        r = 28;
        g = 78;
        b = 172;
      }

      // Crisp black structural Swiss rules (razor-sharp 90-deg orthogonal bars)
      const isVRule = nx >= 0.62 && nx < 0.66 && ny >= 0.08 && ny < 0.92;
      const isHRule = ny >= 0.58 && ny < 0.615 && nx >= 0.08 && nx < 0.92;
      const isSmallBar = nx >= 0.12 && nx < 0.44 && ny >= 0.72 && ny < 0.77;
      if (isVRule || isHRule || isSmallBar) {
        r = 22;
        g = 22;
        b = 24;
      }

      setPixel(data, size, x, y, r, g, b);
    }
  }

  return { width: size, height: size, data };
}

function renderPastelMatchaBuffer(size = 72): ImageBufferLike {
  const data = new Uint8ClampedArray(size * size * 4);

  for (let y = 0; y < size; y++) {
    const ny = y / (size - 1);
    for (let x = 0; x < size; x++) {
      const nx = x / (size - 1);
      // Airy morning sage-cream paper with ultra-soft atmospheric light
      const wash = clamp(1 - Math.hypot(nx - 0.45, ny - 0.32) * 0.45, 0, 1);
      let r = lerp(240, 248, wash);
      let g = lerp(244, 250, wash);
      let b = lerp(234, 242, wash);

      // Soft organic matcha-sage cloud form (L ~ 0.83, C ~ 0.075, H ~ 142)
      const dMatcha = Math.hypot((nx - 0.38) / 0.34, (ny - 0.56) / 0.24);
      if (dMatcha < 1.25) {
        const wM = smoothstep(1.25, 0.35, dMatcha) * 0.92;
        r = lerp(r, 174, wM);
        g = lerp(g, 214, wM);
        b = lerp(b, 172, wM);
      }

      // Gentle warm-peach sunrise blush orb
      const dPeach = Math.hypot((nx - 0.72) / 0.22, (ny - 0.34) / 0.2);
      if (dPeach < 1.25) {
        const wP = smoothstep(1.25, 0.3, dPeach) * 0.78;
        r = lerp(r, 242, wP);
        g = lerp(g, 204, wP);
        b = lerp(b, 184, wP);
      }

      setPixel(data, size, x, y, r, g, b);
    }
  }

  return { width: size, height: size, data };
}

function renderPrussianBlueprintBuffer(size = 72): ImageBufferLike {
  const data = new Uint8ClampedArray(size * size * 4);
  const gridStep = Math.max(6, Math.round(size / 8));

  for (let y = 0; y < size; y++) {
    const ny = y / size;
    const onHGrid = y % gridStep === 0;
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const onVGrid = x % gridStep === 0;

      // Deep Prussian drafting blue ground
      let r = 14;
      let g = 37;
      let b = 68;

      // Crisp orthogonal drafting grid
      if (onHGrid || onVGrid) {
        r = 46;
        g = 94;
        b = 142;
      }

      // Architectural wireframe elevation box & internal crosshairs
      const inOuterStroke =
        ((Math.abs(nx - 0.18) < 0.018 || Math.abs(nx - 0.82) < 0.018) && ny >= 0.2 && ny <= 0.8) ||
        ((Math.abs(ny - 0.2) < 0.018 || Math.abs(ny - 0.8) < 0.018) && nx >= 0.18 && nx <= 0.82);

      const inInnerStruct =
        (Math.abs(nx - 0.46) < 0.016 && ny >= 0.2 && ny <= 0.8) ||
        (Math.abs(ny - 0.48) < 0.016 && nx >= 0.18 && nx <= 0.82) ||
        ((Math.abs(nx - 0.64) < 0.015 || Math.abs(ny - 0.64) < 0.015) &&
          nx >= 0.46 &&
          nx <= 0.82 &&
          ny >= 0.48 &&
          ny <= 0.8);

      if (inOuterStroke) {
        r = 146;
        g = 232;
        b = 255;
      } else if (inInnerStruct) {
        r = 98;
        g = 204;
        b = 242;
      }

      setPixel(data, size, x, y, r, g, b);
    }
  }

  return { width: size, height: size, data };
}

export const SAMPLE_MOOD_PLATES: readonly SampleMoodPlate[] = [
  {
    id: 'kyoto-jazz',
    name: 'Kyoto Jazz Nocturne',
    caption: 'Dark · Amber · Grain',
    renderBuffer: renderKyotoJazzBuffer,
  },
  {
    id: 'bauhaus-vermilion',
    name: 'Bauhaus Vermilion Grid',
    caption: 'Light · Sharp · Poster',
    renderBuffer: renderBauhausVermilionBuffer,
  },
  {
    id: 'pastel-matcha',
    name: 'Pastel Matcha Morning',
    caption: 'Airy · Pastel · Soft',
    renderBuffer: renderPastelMatchaBuffer,
  },
  {
    id: 'prussian-blueprint',
    name: 'Prussian Blueprint Plate',
    caption: 'Prussian · Grid · Mono',
    renderBuffer: renderPrussianBlueprintBuffer,
  },
] as const;

export function getSamplePlate(id: SamplePlateId): SampleMoodPlate {
  const found = SAMPLE_MOOD_PLATES.find((p) => p.id === id);
  if (!found) {
    throw new Error(`Unknown sample plate: ${id}`);
  }
  return found;
}

/** Render a procedural sample plate onto a browser canvas and return its PNG data URL. */
export function renderSamplePlateDataUrl(id: SamplePlateId, size = 144): string {
  const plate = getSamplePlate(id);
  const buf = plate.renderBuffer(size);
  const canvas = document.createElement('canvas');
  canvas.width = buf.width;
  canvas.height = buf.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const imgData = new ImageData(new Uint8ClampedArray(buf.data), buf.width, buf.height);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/png');
}

function rgbaToRgb(rgba: Uint8ClampedArray | Uint8Array): Uint8Array {
  const n = rgba.length >>> 2;
  const out = new Uint8Array(n * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    out[j] = rgba[i];
    out[j + 1] = rgba[i + 1];
    out[j + 2] = rgba[i + 2];
  }
  return out;
}

/**
 * Option B Hybrid Fusion:
 * - CambiumVision (int4 DeiT-Tiny) -> CambiumFlowModel drives semantic typography,
 *   layout structure, card material, display style, ornament, density, grain & motion.
 * - Exact OKLCH pixel extractor anchors ground/accent hues, polarity, and pastel/mono fidelity.
 */
export function fuseVisionWithColorAnchor(
  semanticGenome: CambiumGenome,
  perceptual: ImageMoodResult,
  totalLatencyMs: number
): ImageMoodResult {
  const c = perceptual.genome;
  const isMono = perceptual.signals.chromaEnergy < 0.08 && c.accent_chroma < 0.16;
  const fused: CambiumGenome = {
    ...semanticGenome,
    polarity: c.polarity,
    ground_depth: lerp(semanticGenome.ground_depth, c.ground_depth, 0.65),
    bg_hue_cos: c.bg_hue_cos,
    bg_hue_sin: c.bg_hue_sin,
    bg_chroma: isMono ? Math.min(semanticGenome.bg_chroma, 0.08) : lerp(semanticGenome.bg_chroma, c.bg_chroma, 0.75),
    accent_hue_cos: c.accent_hue_cos,
    accent_hue_sin: c.accent_hue_sin,
    accent_chroma: isMono
      ? Math.min(semanticGenome.accent_chroma, 0.14)
      : lerp(semanticGenome.accent_chroma, c.accent_chroma, 0.8),
    accent_lightness: lerp(semanticGenome.accent_lightness, c.accent_lightness, 0.78),
    accent_dominance: isMono
      ? Math.min(semanticGenome.accent_dominance, 0.24)
      : semanticGenome.accent_dominance,
  };
  const resolved = resolveGenome(fused);
  const voiceLabel =
    resolved.displayVoice === 'serif'
      ? 'Fraunces serif'
      : resolved.displayVoice === 'grotesque'
        ? 'Archivo grotesque'
        : 'Recursive mono';
  return {
    ...perceptual,
    genome: fused,
    latencyMs: totalLatencyMs,
    engineMode: 'neural-hybrid',
    paletteHex: {
      bg: resolved.metrics.bgHex,
      accent: resolved.metrics.accentHex,
      secondary: oklchToHex(resolved.palette.secondary),
    },
    signals: {
      ...perceptual.signals,
      voiceLabel,
    },
    summaryTags: [
      'vision+flow',
      perceptual.signals.polarityLabel,
      `${resolved.displayVoice} · ${resolved.layoutMode}`,
      `${Math.max(1, Math.round(totalLatencyMs))} ms`,
    ],
  };
}

/** Analyze a procedural sample plate through the exact same perceptual pipeline as dropped files. */
export function senseSamplePlate(
  id: SamplePlateId
): ImageMoodResult & { thumbDataUrl: string } {
  const plate = getSamplePlate(id);
  const buf = plate.renderBuffer(MAX_ANALYSIS_DIM);
  const result = analyzeImageDataToGenome(buf, plate.name);
  const buf128 = plate.renderBuffer(128);
  const visionRgb128 = rgbaToRgb(buf128.data);
  const thumbDataUrl =
    typeof document !== 'undefined' ? renderSamplePlateDataUrl(id, 96) : '';
  return { ...result, visionRgb128, thumbDataUrl };
}

function cleanFileLabel(filename: string): string {
  const base = filename.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
  if (!base) return 'Pasted image';
  return base.length > 34 ? `${base.slice(0, 33)}…` : base;
}

async function decodeImageSource(
  file: File
): Promise<{ width: number; height: number; draw: (ctx: CanvasRenderingContext2D, sx: number, sy: number, sw: number, sh: number, dx: number, dy: number, dw: number, dh: number) => void; cleanup: () => void }> {
  if (typeof createImageBitmap === 'function') {
    const bmp = await createImageBitmap(file);
    return {
      width: bmp.width,
      height: bmp.height,
      draw: (ctx, sx, sy, sw, sh, dx, dy, dw, dh) =>
        ctx.drawImage(bmp, sx, sy, sw, sh, dx, dy, dw, dh),
      cleanup: () => bmp.close(),
    };
  }

  const url = URL.createObjectURL(file);
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not decode image file'));
    el.src = url;
  });

  return {
    width: img.naturalWidth || img.width,
    height: img.naturalHeight || img.height,
    draw: (ctx, sx, sy, sw, sh, dx, dy, dw, dh) =>
      ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh),
    cleanup: () => URL.revokeObjectURL(url),
  };
}

/**
 * Decode any user-dropped or pasted image File locally in-browser,
 * downsample onto a <=72x72 offscreen canvas, extract a 33-token Cambium genome,
 * and generate a crisp 96x96 thumbnail data URL.
 */
export async function senseImageFile(
  file: File
): Promise<ImageMoodResult & { thumbDataUrl: string }> {
  const decoded = await decodeImageSource(file);
  try {
    const srcW = Math.max(1, decoded.width);
    const srcH = Math.max(1, decoded.height);

    // 1. Downsampled <=72x72 canvas for perceptual sensing
    const scale = Math.min(1, MAX_ANALYSIS_DIM / Math.max(srcW, srcH));
    const aw = Math.max(8, Math.round(srcW * scale));
    const ah = Math.max(8, Math.round(srcH * scale));

    const analysisCanvas = document.createElement('canvas');
    analysisCanvas.width = aw;
    analysisCanvas.height = ah;
    const aCtx = analysisCanvas.getContext('2d', { willReadFrequently: true });
    if (!aCtx) throw new Error('Canvas 2D context unavailable');
    decoded.draw(aCtx, 0, 0, srcW, srcH, 0, 0, aw, ah);
    const imgData = aCtx.getImageData(0, 0, aw, ah);

    const result = analyzeImageDataToGenome(imgData, cleanFileLabel(file.name || ''));

    // 2. Crisp 96x96 thumbnail & 128x128 center-cropped RGB buffer for CambiumVision
    const side = Math.min(srcW, srcH);
    const sx = Math.floor((srcW - side) * 0.5);
    const sy = Math.floor((srcH - side) * 0.5);

    const visionSize = 128;
    const visionCanvas = document.createElement('canvas');
    visionCanvas.width = visionSize;
    visionCanvas.height = visionSize;
    const vCtx = visionCanvas.getContext('2d', { willReadFrequently: true });
    let visionRgb128: Uint8Array | undefined;
    if (vCtx) {
      decoded.draw(vCtx, sx, sy, side, side, 0, 0, visionSize, visionSize);
      visionRgb128 = rgbaToRgb(vCtx.getImageData(0, 0, visionSize, visionSize).data);
    }

    const thumbSize = 96;
    const thumbCanvas = document.createElement('canvas');
    thumbCanvas.width = thumbSize;
    thumbCanvas.height = thumbSize;
    const tCtx = thumbCanvas.getContext('2d');
    let thumbDataUrl = '';
    if (tCtx) {
      decoded.draw(tCtx, sx, sy, side, side, 0, 0, thumbSize, thumbSize);
      thumbDataUrl = thumbCanvas.toDataURL('image/png');
    }

    return { ...result, visionRgb128, thumbDataUrl };
  } finally {
    decoded.cleanup();
  }
}
