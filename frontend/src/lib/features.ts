/**
 * Browser port of ml/features.py, version 1 (single_hand_v1 / two_hand_v1).
 *
 * Personal calibration compares frames in exactly the feature space the shared models use, so this
 * must match the Python code. features.test.ts checks it against values Python computed
 * (tests/fixtures/personalize_parity.json, written by scripts/make_parity_fixtures.py).
 */

export type Point3 = [number, number, number];
export type Hand = Point3[]; // 21 MediaPipe landmarks

const WRIST = 0;
const MIDDLE_MCP = 9;
const TIPS = [4, 8, 12, 16, 20];
const TIP_PAIRS: [number, number][] = [];
for (let i = 0; i < TIPS.length; i++) for (let j = i + 1; j < TIPS.length; j++) TIP_PAIRS.push([TIPS[i], TIPS[j]]);

export const SINGLE_DIM = 21 * 3 + TIP_PAIRS.length; // 73
export const TWO_HAND_DIM = 2 * SINGLE_DIM + 2 + 4; // 152

function palmSize(h: Hand): number {
  const s = Math.hypot(h[MIDDLE_MCP][0] - h[WRIST][0], h[MIDDLE_MCP][1] - h[WRIST][1]);
  return s > 1e-6 ? s : 1e-6;
}

/** 63 wrist-relative, palm-scaled coordinates + 10 fingertip distances. */
export function singleHandFeatures(h: Hand): number[] {
  const s = palmSize(h);
  const w = h[WRIST];
  const n = h.map((p) => [(p[0] - w[0]) / s, (p[1] - w[1]) / s, (p[2] - w[2]) / s]);
  const out = n.flat();
  for (const [a, b] of TIP_PAIRS) out.push(Math.hypot(n[a][0] - n[b][0], n[a][1] - n[b][1], n[a][2] - n[b][2]));
  return out;
}

/** One- or two-handed layout, hands ordered left-to-right by wrist x (see ml/features.py). */
export function twoHandFeatures(hands: Hand[]): number[] {
  const hs = hands.slice(0, 2).sort((a, b) => a[WRIST][0] - b[WRIST][0]);
  const zeros = () => new Array<number>(SINGLE_DIM).fill(0);
  const slots = [zeros(), zeros()];
  const present = [0, 0];
  const rel = [0, 0, 0, 0];
  if (hs.length === 1) {
    const side = hs[0][WRIST][0] < 0.5 ? 0 : 1;
    slots[side] = singleHandFeatures(hs[0]);
    present[side] = 1;
  } else if (hs.length === 2) {
    hs.forEach((h, i) => {
      slots[i] = singleHandFeatures(h);
      present[i] = 1;
    });
    const meanPalm = (palmSize(hs[0]) + palmSize(hs[1])) / 2;
    for (let d = 0; d < 3; d++) rel[d] = (hs[1][WRIST][d] - hs[0][WRIST][d]) / meanPalm;
    rel[3] = palmSize(hs[1]) / palmSize(hs[0]);
  }
  return [...slots[0], ...slots[1], ...present, ...rel];
}

/** The hand an ASL (one-handed) model reads: the largest one, as backend/app.py chooses it. */
export function largestHand(hands: Hand[]): Hand {
  const area = (h: Hand) => {
    const xs = h.map((p) => p[0]);
    const ys = h.map((p) => p[1]);
    return (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
  };
  return hands.reduce((best, h) => (area(h) > area(best) ? h : best));
}

export type FeatureVersion = "single_hand_v1" | "two_hand_v1";

/** Features for a frame, in the space of the model that declares `version`. */
export function featurize(version: FeatureVersion, hands: Hand[]): number[] {
  return version === "single_hand_v1" ? singleHandFeatures(largestHand(hands)) : twoHandFeatures(hands);
}
