/**
 * Turns a noisy stream of per-frame class probabilities into deliberate letter acceptances.
 *
 * - Probabilities are smoothed with an exponential moving average (removes flicker).
 * - A letter is accepted only after the smoothed top class stays >= `threshold` for `holdMs`.
 * - After an acceptance the same letter is locked until the hand is released (confidence below
 *   `releaseThreshold` or no hand for `releaseMs`) or a different letter takes over. This lets
 *   double letters ("LL") be typed deliberately without one long hold typing "LLLL".
 *
 * Pure logic, no DOM: timestamps are passed in so it is deterministic and unit-testable.
 */

export type RecognitionStatus = "nohand" | "unsure" | "holding" | "locked";

export interface RecognizerOptions {
  alpha: number;            // EMA weight of the newest frame (0..1]
  threshold: number;        // smoothed confidence needed to start/continue a hold
  holdMs: number;           // how long a letter must stay confident to be accepted
  releaseThreshold: number; // confidence below this counts as "hand released"
  releaseMs: number;        // how long the release must last to unlock the same letter
}

export const DEFAULT_OPTIONS: RecognizerOptions = {
  alpha: 0.35,
  threshold: 0.8,
  holdMs: 800,
  releaseThreshold: 0.5,
  releaseMs: 250,
};

export interface Guess {
  label: string;
  p: number;
}

export interface RecognizerState {
  status: RecognitionStatus;
  top: Guess | null;          // smoothed best guess (may be below threshold)
  alternatives: Guess[];      // next best guesses
  ranked: Guess[];            // every class, smoothed, best first (empty when no hand)
  holdProgress: number;       // 0..1 progress towards acceptance
  accepted: string | null;    // set only on the frame a letter is accepted
}

export class Recognizer {
  private opts: RecognizerOptions;
  private classes: string[] = [];
  private smoothed: number[] | null = null;
  private holdLabel: string | null = null;
  private holdStart = 0;
  private lockedLabel: string | null = null;
  private releaseStart: number | null = null;

  constructor(opts: Partial<RecognizerOptions> = {}) {
    this.opts = { ...DEFAULT_OPTIONS, ...opts };
  }

  reset(): void {
    this.smoothed = null;
    this.holdLabel = null;
    this.lockedLabel = null;
    this.releaseStart = null;
  }

  /** Feed one frame. `probs === null` means no hand was detected. */
  update(classes: string[] | null, probs: number[] | null, now: number): RecognizerState {
    if (!classes || !probs) return this.noHand(now);

    if (this.classes.join() !== classes.join()) {
      this.classes = classes;
      this.smoothed = null; // model/language changed
    }
    const a = this.opts.alpha;
    this.smoothed = this.smoothed ? this.smoothed.map((s, i) => (1 - a) * s + a * probs[i]) : probs.slice();

    const ranked = this.smoothed
      .map((p, i) => ({ label: classes[i], p }))
      .sort((x, y) => y.p - x.p);
    const top = ranked[0];
    const alternatives = ranked.slice(1, 3);

    // Release / unlock logic.
    if (this.lockedLabel) {
      const released = top.p < this.opts.releaseThreshold;
      const switched = top.label !== this.lockedLabel && top.p >= this.opts.threshold;
      if (switched) {
        this.lockedLabel = null;
        this.releaseStart = null;
      } else if (released) {
        this.releaseStart ??= now;
        if (now - this.releaseStart >= this.opts.releaseMs) {
          this.lockedLabel = null;
          this.releaseStart = null;
        }
      } else {
        this.releaseStart = null;
      }
      if (this.lockedLabel) {
        this.holdLabel = null;
        return { status: "locked", top, alternatives, ranked, holdProgress: 1, accepted: null };
      }
    }

    if (top.p < this.opts.threshold) {
      this.holdLabel = null;
      return { status: "unsure", top, alternatives, ranked, holdProgress: 0, accepted: null };
    }

    if (this.holdLabel !== top.label) {
      this.holdLabel = top.label;
      this.holdStart = now;
    }
    const progress = Math.min(1, (now - this.holdStart) / this.opts.holdMs);
    if (progress >= 1) {
      this.lockedLabel = top.label;
      this.holdLabel = null;
      return { status: "locked", top, alternatives, ranked, holdProgress: 1, accepted: top.label };
    }
    return { status: "holding", top, alternatives, ranked, holdProgress: progress, accepted: null };
  }

  private noHand(now: number): RecognizerState {
    this.smoothed = null;
    this.holdLabel = null;
    if (this.lockedLabel) {
      this.releaseStart ??= now;
      if (now - this.releaseStart >= this.opts.releaseMs) {
        this.lockedLabel = null;
        this.releaseStart = null;
      }
    }
    return { status: "nohand", top: null, alternatives: [], ranked: [], holdProgress: 0, accepted: null };
  }
}
