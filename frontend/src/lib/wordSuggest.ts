/**
 * Word suggestions from the recognizer's full probability vectors.
 *
 * Each accepted letter keeps the smoothed probabilities it was accepted with. For the word being
 * signed, a dictionary word of the same length is suggested when the model gave every one of its
 * letters real probability at that position (>= `minLetterP`), which catches the classic
 * confusions (M/N/S/T, C/O, U/V/R, ...). Words are ranked by
 *   sum_i log p_i(letter_i)  +  priorWeight * log prior(word)
 * with a Zipf-like prior from the word's rank in the lexicon.
 *
 * Suggestions are offered to the user, never applied automatically, and only same-length
 * substitutions are considered (the recognizer's typical error is a wrong letter, not a missing one).
 * Their benefit has not been measured on real signers yet: there is no word-level test data.
 */
import type { Guess } from "./recognizer.ts";

export interface SuggestOptions {
  minLetterP: number;  // every letter of a suggestion needs at least this probability at its position
  priorWeight: number; // weight of the word-frequency prior against the letter evidence
  max: number;         // suggestions returned
}

export const DEFAULT_SUGGEST: SuggestOptions = { minLetterP: 0.02, priorWeight: 0.5, max: 3 };

export interface Suggestion {
  word: string;
  score: number;
}

/** Per-letter evidence: the ranked probabilities a letter was accepted with (null: no evidence). */
export type LetterEvidence = Guess[] | null;

const FLOOR = 1e-4;

export class WordSuggester {
  private readonly byLength = new Map<number, { word: string; logPrior: number }[]>();

  constructor(lexicon: string[]) {
    lexicon.forEach((w, rank) => {
      const list = this.byLength.get(w.length) ?? [];
      list.push({ word: w, logPrior: -Math.log(rank + 2) });
      this.byLength.set(w.length, list);
    });
  }

  has(word: string): boolean {
    return (this.byLength.get(word.length) ?? []).some((e) => e.word === word);
  }

  /**
   * Suggestions for `typed` (the current word, upper case) given each letter's evidence.
   * Returns nothing when any letter lacks evidence or when the typed word is already the best reading.
   */
  suggest(typed: string, evidence: LetterEvidence[], opts: SuggestOptions = DEFAULT_SUGGEST): Suggestion[] {
    if (typed.length < 2 || evidence.length !== typed.length || evidence.some((e) => !e || e.length === 0)) return [];
    const probs = (evidence as Guess[][]).map((g) => new Map(g.map((x) => [x.label, x.p])));
    const score = (w: string, logPrior: number) => {
      let s = 0;
      for (let i = 0; i < w.length; i++) s += Math.log(Math.max(probs[i].get(w[i]) ?? 0, FLOOR));
      return s + opts.priorWeight * logPrior;
    };
    const candidates = this.byLength.get(typed.length) ?? [];
    const typedEntry = candidates.find((e) => e.word === typed);
    // A typed word that is itself a dictionary word is only challenged by a better-scoring one.
    const bar = typedEntry ? score(typed, typedEntry.logPrior) : -Infinity;
    const out: Suggestion[] = [];
    for (const { word, logPrior } of candidates) {
      if (word === typed) continue;
      let plausible = true;
      for (let i = 0; i < word.length && plausible; i++) plausible = (probs[i].get(word[i]) ?? 0) >= opts.minLetterP;
      if (!plausible) continue;
      const s = score(word, logPrior);
      if (s > bar) out.push({ word, score: s });
    }
    return out.sort((a, b) => b.score - a.score).slice(0, opts.max);
  }
}

/** The trailing word of `text` (after the last space) and where it starts. */
export function currentWord(text: string): { word: string; start: number } {
  const start = text.lastIndexOf(" ") + 1;
  return { word: text.slice(start), start };
}
