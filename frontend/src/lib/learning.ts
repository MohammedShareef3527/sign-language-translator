/**
 * Learning mode: practice progress and quizzes. Pure functions plus guarded localStorage access.
 * Progress stays in this browser.
 */
import type { Lang } from "./api.ts";

export interface LetterStats {
  attempts: number; // finished attempts (success or a wrong letter accepted)
  successes: number;
  bestMs: number | null; // fastest success, from the letter being shown to it being recognised
  lastAt: number;
}

export interface QuizResult {
  at: number;
  lang: Lang;
  total: number;
  correct: number;
  hinted: number; // correct answers given after showing the hint
  ms: number;
}

export interface Progress {
  version: 1;
  letters: Record<Lang, Record<string, LetterStats>>;
  quizzes: QuizResult[];
}

const KEY = "signa.learn.v1";
const MAX_QUIZZES = 30;

export const emptyProgress = (): Progress => ({ version: 1, letters: { asl: {}, isl: {} }, quizzes: [] });

export function loadProgress(): Progress {
  try {
    const d = JSON.parse(localStorage.getItem(KEY) ?? "null");
    if (d?.version === 1 && d.letters?.asl && d.letters?.isl && Array.isArray(d.quizzes)) return d as Progress;
  } catch {
    /* fall through */
  }
  return emptyProgress();
}

export function saveProgress(p: Progress): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* storage unavailable: progress lasts for this visit only */
  }
}

export function recordAttempt(p: Progress, lang: Lang, letter: string, success: boolean, ms: number, now = Date.now()): Progress {
  const old = p.letters[lang][letter] ?? { attempts: 0, successes: 0, bestMs: null, lastAt: 0 };
  const bestMs = success ? (old.bestMs === null ? ms : Math.min(old.bestMs, ms)) : old.bestMs;
  const s: LetterStats = { attempts: old.attempts + 1, successes: old.successes + (success ? 1 : 0), bestMs, lastAt: now };
  return { ...p, letters: { ...p.letters, [lang]: { ...p.letters[lang], [letter]: s } } };
}

export function recordQuiz(p: Progress, r: QuizResult): Progress {
  return { ...p, quizzes: [r, ...p.quizzes].slice(0, MAX_QUIZZES) };
}

export type Mastery = "new" | "learning" | "good";

/** "good" needs at least 3 successes and a 70% success rate. */
export function mastery(s: LetterStats | undefined): Mastery {
  if (!s || s.attempts === 0) return "new";
  return s.successes >= 3 && s.successes / s.attempts >= 0.7 ? "good" : "learning";
}

/** Weight for adaptive quizzes: unseen and weak letters come up more often. */
export function weakness(s: LetterStats | undefined): number {
  if (!s || s.attempts === 0) return 2;
  return 1 + 2 * (1 - s.successes / s.attempts);
}

/**
 * `n` letters to quiz. Without replacement while letters last (weighted: Efraimidis–Spirakis keys
 * u^(1/w)), then further rounds, never the same letter twice in a row.
 */
export function makeQuiz(letters: string[], n: number, weight: (l: string) => number = () => 1, rand: () => number = Math.random): string[] {
  const out: string[] = [];
  while (out.length < n && letters.length) {
    const round = letters
      .map((l) => ({ l, key: Math.pow(rand(), 1 / Math.max(weight(l), 1e-6)) }))
      .sort((a, b) => b.key - a.key)
      .map((x) => x.l);
    if (out.length && round[0] === out[out.length - 1] && round.length > 1) [round[0], round[1]] = [round[1], round[0]];
    out.push(...round.slice(0, n - out.length));
  }
  return out;
}
