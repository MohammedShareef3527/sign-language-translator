/**
 * Personal calibration — browser port of ml/personalize.py (read that file for the method).
 *
 * Fuses the shared model's per-letter probabilities with the user's own calibration samples.
 * Pure functions, no DOM: personalize.test.ts checks them against Python's output.
 */

export const DEFAULTS = { k: 3, w: 0.7, d0: 4.0, far: 4.0 };
const MIN_TAU = 0.05;
const EPS = 1e-9;

export interface Calibration {
  X: number[][]; // feature vectors
  y: string[]; // their letters
  tau: number;
}

function dist(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Median distance from each sample to its nearest same-letter neighbour (floored). */
export function typicalSpread(X: number[][], y: string[]): number {
  const nn: number[] = [];
  for (const c of new Set(y)) {
    const Z = X.filter((_, i) => y[i] === c);
    if (Z.length < 2) continue;
    for (let i = 0; i < Z.length; i++) {
      let best = Infinity;
      for (let j = 0; j < Z.length; j++) if (i !== j) best = Math.min(best, dist(Z[i], Z[j]));
      nn.push(best);
    }
  }
  return nn.length ? Math.max(median(nn), MIN_TAU) : 0.5;
}

export function fitCalibration(X: number[][], y: string[]): Calibration {
  return { X, y, tau: typicalSpread(X, y) };
}

export function personalProbs(
  x: number[],
  pModel: number[],
  classes: string[],
  cal: Calibration | null,
  opts: Partial<typeof DEFAULTS> = {},
): number[] {
  if (!cal || cal.y.length === 0) return pModel;
  const { k, w, d0, far } = { ...DEFAULTS, ...opts };
  const dAll = cal.X.map((s) => dist(s, x) / cal.tau);
  const byClass = new Map<string, number[]>();
  cal.y.forEach((c, i) => {
    const list = byClass.get(c);
    if (list) list.push(dAll[i]);
    else byClass.set(c, [dAll[i]]);
  });
  const d = classes.map((c) => {
    const list = byClass.get(c);
    if (!list) return d0;
    const nearest = [...list].sort((a, b) => a - b).slice(0, k);
    return Math.min(nearest.reduce((s, v) => s + v, 0) / nearest.length, d0);
  });
  const nearestAll = Math.min(...dAll);
  const wEff = w * Math.min(1, Math.max(0, (2 * far - nearestAll) / far));
  const logp = classes.map((_, i) => (1 - wEff) * Math.log(Math.min(1, Math.max(EPS, pModel[i]))) - wEff * 0.5 * d[i] * d[i]);
  const mx = Math.max(...logp);
  const e = logp.map((v) => Math.exp(v - mx));
  const sum = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / sum);
}
