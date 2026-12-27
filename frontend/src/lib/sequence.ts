/**
 * Recording mode v2: build `signa.sequence/1` uploads and check their quality in the browser.
 *
 * `problems` mirror the server's rules exactly (backend/sequences.py, shared via sequenceRules.json):
 * a recording with any problem would be refused, so the page asks for a redo instead of uploading.
 * `warnings` are advice only (e.g. a J that barely moved); the user may still save.
 */
import type { Lang } from "./api.ts";
import type { Hand } from "./features.ts";
import RULES from "./sequenceRules.json" with { type: "json" };

export { RULES };

export type Handedness = "Left" | "Right";

export interface RecFrame {
  t: number; // ms (any origin; normalised on upload)
  hands: Hand[];
  handedness?: Handedness[];
}

export interface SequenceMeta {
  lang: Lang;
  label: string;
  signer: string;
  setting: string;
  consent: boolean;
  trackedHands: 1 | 2;
}

export interface SequencePayload {
  schema: string;
  lang: Lang;
  label: string;
  signer: string;
  setting: string;
  consent: boolean;
  tracked_hands: 1 | 2;
  frames: { t: number; hands: Hand[]; handedness?: Handedness[] }[];
}

export interface Quality {
  problems: string[];
  warnings: string[];
  stats: {
    frames: number;
    durationMs: number;
    visibleFraction: number;
    longestGapMs: number;
    fps: number;
    motion: number | null; // fingertip path length in palm sizes (motion letters only)
  };
}

export type Kind = "static" | "motion";

export const kindOf = (lang: Lang, label: string): Kind =>
  (RULES.motion_letters[lang] as string[]).includes(label) ? "motion" : "static";

export const windowMs = (lang: Lang, label: string) => RULES.window_ms[kindOf(lang, label)];

// Fingertip that draws the letter: pinky for J, index for Z.
const TRACE_POINT: Record<string, number> = { J: 20, Z: 8 };
const MIN_MOTION_PALMS = 1.0; // a traced letter should move the fingertip at least one palm length
const STILL_MAX_PALMS = 4.0; // a held letter whose wrist travels more than this probably moved too much

const r1 = (v: number) => Math.round(v * 10) / 10;
const r5 = (v: number) => Math.round(v * 1e5) / 1e5;

function palm(h: Hand): number {
  return Math.hypot(h[9][0] - h[0][0], h[9][1] - h[0][1]) || 1e-6;
}

/** Path length of one landmark across visible frames (first hand), in palm sizes. */
function pathLength(frames: RecFrame[], point: number): number {
  let total = 0;
  let prev: Hand | null = null;
  for (const f of frames) {
    const h = f.hands[0];
    if (!h) continue;
    if (prev) total += Math.hypot(h[point][0] - prev[point][0], h[point][1] - prev[point][1]) / ((palm(h) + palm(prev)) / 2);
    prev = h;
  }
  return total;
}

export function checkQuality(frames: RecFrame[], lang: Lang, label: string, expectedHands = 1): Quality {
  const problems: string[] = [];
  const warnings: string[] = [];
  const n = frames.length;
  const t0 = n ? frames[0].t : 0;
  const ts = frames.map((f) => f.t - t0);
  const durationMs = n ? ts[n - 1] : 0;
  const visible = frames.filter((f) => f.hands.length > 0);
  const visT = ts.filter((_, i) => frames[i].hands.length > 0);
  let longestGapMs = 0;
  for (let i = 1; i < visT.length; i++) longestGapMs = Math.max(longestGapMs, visT[i] - visT[i - 1]);
  const visibleFraction = n ? visible.length / n : 0;
  const kind = kindOf(lang, label);

  if (n < RULES.min_frames) problems.push(`Too few frames (${n}). Keep your hand in view and record a little longer.`);
  if (n > RULES.max_frames) problems.push("Too many frames. Record a shorter take.");
  if (ts.some((t, i) => i > 0 && t <= ts[i - 1])) problems.push("Frame timestamps are out of order. Please redo.");
  if (n >= 2 && durationMs < RULES.min_duration_ms) problems.push(`Too short (${(durationMs / 1000).toFixed(1)} s). Hold the sign for the whole recording.`);
  if (durationMs > RULES.max_duration_ms) problems.push("Too long. Stop sooner.");
  if (n && visibleFraction < RULES.min_visible_fraction)
    problems.push(`Your hand was visible in only ${Math.round(visibleFraction * 100)}% of frames. Keep it inside the frame.`);
  if (longestGapMs > RULES.max_gap_ms) problems.push(`Hand tracking was lost for ${(longestGapMs / 1000).toFixed(1)} s. Keep your hand in view throughout.`);
  if (frames.some((f) => f.hands.length > RULES.max_hands)) problems.push("More than two hands detected.");

  let motion: number | null = null;
  if (kind === "motion" && visible.length >= 2) {
    motion = pathLength(frames, TRACE_POINT[label] ?? 8);
    if (motion < MIN_MOTION_PALMS) warnings.push(`Little movement detected. “${label}” is traced in the air: draw the full shape during the recording.`);
  }
  if (kind === "static" && visible.length >= 2 && pathLength(frames, 0) > STILL_MAX_PALMS)
    warnings.push(`Your hand moved a lot. “${label}” is a held shape: keep it fairly still.`);
  if (expectedHands === 2 && visible.length) {
    const two = visible.filter((f) => f.hands.length >= 2).length / visible.length;
    if (two < 0.5) warnings.push(`The reference for “${label}” uses two hands, but two were seen in only ${Math.round(two * 100)}% of frames.`);
  }
  const fps = durationMs > 0 ? ((n - 1) * 1000) / durationMs : 0;
  if (n && fps < 8) warnings.push(`Low frame rate (${fps.toFixed(0)} fps): this device tracks slowly, so motion detail may be lost.`);

  return { problems, warnings, stats: { frames: n, durationMs, visibleFraction, longestGapMs, fps, motion } };
}

/** Upload body: timestamps start at 0, coordinates rounded to 5 decimals. */
export function buildPayload(meta: SequenceMeta, frames: RecFrame[]): SequencePayload {
  const t0 = frames.length ? frames[0].t : 0;
  return {
    schema: RULES.schema,
    lang: meta.lang,
    label: meta.label,
    signer: meta.signer,
    setting: meta.setting,
    consent: meta.consent,
    tracked_hands: meta.trackedHands,
    frames: frames.map((f) => ({
      t: r1(f.t - t0),
      hands: f.hands.map((h) => h.map((p) => [r5(p[0]), r5(p[1]), r5(p[2])] as [number, number, number])),
      ...(f.handedness && f.handedness.length === f.hands.length ? { handedness: f.handedness } : {}),
    })),
  };
}
