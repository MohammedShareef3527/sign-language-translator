/**
 * Personal calibration samples, kept in this browser only (localStorage). Never sent to the server.
 *
 * A sample stores the raw hand points (so features can be recomputed if the feature code changes)
 * and the shared model's probabilities for that frame at capture time (used for the before/after
 * comparison). `modelKey` identifies the model those probabilities came from; samples from another
 * model still work for calibration, only their stored probabilities are ignored.
 */
import type { Lang } from "./api.ts";
import { featurize, type FeatureVersion, type Hand } from "./features.ts";
import { fitCalibration, personalProbs, typicalSpread, type Calibration } from "./personalize.ts";

export interface Sample {
  hands: Hand[];
  probs: number[] | null;
  at: number;
}

export interface CalibrationData {
  version: 1;
  lang: Lang;
  modelKey: string;
  samples: Record<string, Sample[]>;
}

const key = (lang: Lang) => `signa.calibration.v1.${lang}`;
const round = (v: number) => Math.round(v * 1e4) / 1e4;

export function emptyCalibration(lang: Lang, modelKey: string): CalibrationData {
  return { version: 1, lang, modelKey, samples: {} };
}

export function loadCalibration(lang: Lang): CalibrationData | null {
  try {
    const raw = localStorage.getItem(key(lang));
    if (!raw) return null;
    const d = JSON.parse(raw);
    if (d?.version !== 1 || d.lang !== lang || typeof d.samples !== "object") return null;
    return d as CalibrationData;
  } catch {
    return null;
  }
}

/** Returns false when storage is unavailable or full. */
export function saveCalibration(d: CalibrationData): boolean {
  try {
    localStorage.setItem(key(d.lang), JSON.stringify(d));
    return true;
  } catch {
    return false;
  }
}

export function deleteCalibration(lang: Lang): void {
  try {
    localStorage.removeItem(key(lang));
  } catch {
    /* ignore */
  }
}

export function toSample(hands: Hand[], probs: number[] | null): Sample {
  return { hands: hands.map((h) => h.map((p) => [round(p[0]), round(p[1]), round(p[2])] as [number, number, number])), probs, at: Date.now() };
}

export function sampleCount(d: CalibrationData | null): number {
  return d ? Object.values(d.samples).reduce((s, v) => s + v.length, 0) : 0;
}

export function buildCalibration(d: CalibrationData | null, version: FeatureVersion): Calibration | null {
  if (!d) return null;
  const X: number[][] = [];
  const y: string[] = [];
  for (const [letter, samples] of Object.entries(d.samples)) {
    for (const s of samples) {
      X.push(featurize(version, s.hands));
      y.push(letter);
    }
  }
  return X.length ? fitCalibration(X, y) : null;
}

export type LetterQuality = "none" | "good" | "check" | "redo";

export interface LetterReport {
  n: number;
  modelCorrect: number | null; // shared model alone, on this user's samples
  personalCorrect: number | null; // with calibration, leave-one-out
  confusedWith: string | null; // most common wrong letter after calibration
  quality: LetterQuality;
}

/**
 * Quality check per letter. Each sample is classified with calibration built from all *other*
 * samples (leave-one-out), so a letter only scores well if the user's samples of it are consistent
 * and distinct from their other letters. Optimistic (same session), but it catches bad recordings.
 */
export function reportLetters(d: CalibrationData | null, version: FeatureVersion, classes: string[], modelKey: string): Record<string, LetterReport> {
  const out: Record<string, LetterReport> = {};
  const all: { letter: string; x: number[]; probs: number[] | null }[] = [];
  if (d) for (const [letter, ss] of Object.entries(d.samples)) for (const s of ss) all.push({ letter, x: featurize(version, s.hands), probs: d.modelKey === modelKey ? s.probs : null });
  // One spread for the whole set (as ml/personalize.py's evaluation does): refitting it for every
  // left-out sample would cost ~n times more for a negligible difference.
  const tau = all.length ? typicalSpread(all.map((s) => s.x), all.map((s) => s.letter)) : 1;
  for (const L of classes) {
    const mine = all.map((s, i) => ({ s, i })).filter(({ s }) => s.letter === L);
    if (!mine.length) {
      out[L] = { n: 0, modelCorrect: null, personalCorrect: null, confusedWith: null, quality: "none" };
      continue;
    }
    const haveProbs = mine.every(({ s }) => s.probs && s.probs.length === classes.length);
    let modelCorrect: number | null = null;
    let personalCorrect: number | null = null;
    const wrong = new Map<string, number>();
    if (haveProbs) {
      modelCorrect = 0;
      personalCorrect = 0;
      for (const { s, i } of mine) {
        const probs = s.probs!;
        if (classes[argmax(probs)] === L) modelCorrect++;
        const others = all.filter((_, j) => j !== i);
        const cal: Calibration | null = others.length ? { X: others.map((o) => o.x), y: others.map((o) => o.letter), tau } : null;
        const got = classes[argmax(personalProbs(s.x, probs, classes, cal))];
        if (got === L) personalCorrect++;
        else wrong.set(got, (wrong.get(got) ?? 0) + 1);
      }
    }
    const confusedWith = [...wrong.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
    const n = mine.length;
    const share = personalCorrect === null ? null : personalCorrect / n;
    const quality: LetterQuality = share === null ? "check" : share >= 0.8 ? "good" : share >= 0.5 ? "check" : "redo";
    out[L] = { n, modelCorrect, personalCorrect, confusedWith, quality };
  }
  return out;
}

export function argmax(v: number[]): number {
  let b = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
  return b;
}
