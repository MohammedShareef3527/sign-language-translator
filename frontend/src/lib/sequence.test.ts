import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildPayload, checkQuality, kindOf, RULES, windowMs, type RecFrame } from "./sequence.ts";
import type { Hand } from "./features.ts";

const fx = JSON.parse(readFileSync(new URL("../../../tests/fixtures/asl_now_samples.json", import.meta.url), "utf8"));
const HAND: Hand = fx.samples[0].hand;

const shift = (h: Hand, dx: number, dy: number): Hand => h.map((p) => [p[0] + dx, p[1] + dy, p[2]] as [number, number, number]);

function take(n = 40, step = 50, opts: { start?: number; visible?: (i: number) => boolean; move?: number; hands?: number } = {}): RecFrame[] {
  const { start = 1000, visible = () => true, move = 0.001, hands = 1 } = opts;
  return Array.from({ length: n }, (_, i) => ({
    t: start + i * step,
    hands: visible(i) ? Array.from({ length: hands }, () => shift(HAND, move * i, 0)) : [],
  }));
}

test("a good static take has no problems and no warnings", () => {
  const q = checkQuality(take(), "asl", "A");
  assert.deepEqual(q.problems, []);
  assert.deepEqual(q.warnings, []);
  assert.equal(q.stats.frames, 40);
  assert.equal(q.stats.durationMs, 1950);
  assert.equal(q.stats.visibleFraction, 1);
});

test("problems mirror the server's rules", () => {
  assert.match(checkQuality(take(5, 200), "asl", "A").problems.join(), /Too few frames/);
  assert.match(checkQuality(take(10, 30), "asl", "A").problems.join(), /Too short/);
  assert.match(checkQuality(take(170, 40), "asl", "A").problems.join(), /Too long/);
  assert.match(checkQuality(take(40, 50, { visible: (i) => i % 2 === 0 }), "asl", "A").problems.join(), /visible in only 50%/);
  assert.match(checkQuality(take(40, 50, { visible: (i) => i < 10 || i >= 25 }), "asl", "A").problems.join(), /lost for 0.8 s/);
  const backwards = [...take(20), ...take(20)];
  assert.match(checkQuality(backwards, "asl", "A").problems.join(), /out of order/);
  assert.deepEqual(checkQuality([], "asl", "A").problems.length > 0, true);
});

test("a short hand loss within limits is fine", () => {
  assert.deepEqual(checkQuality(take(40, 50, { visible: (i) => i < 10 || i >= 13 }), "asl", "A").problems, []);
});

test("motion letters warn when the fingertip barely moves, and not when it traces", () => {
  assert.equal(kindOf("asl", "J"), "motion");
  assert.equal(kindOf("asl", "A"), "static");
  assert.equal(kindOf("isl", "J"), "static"); // no ISL motion letters configured (see docs)
  const still = checkQuality(take(60, 50, { move: 0 }), "asl", "J");
  assert.match(still.warnings.join(), /Little movement/);
  const traced = checkQuality(take(60, 50, { move: 0.01 }), "asl", "J");
  assert.equal(traced.warnings.length, 0, traced.warnings.join());
  assert.ok((traced.stats.motion ?? 0) > 1);
});

test("held letters warn when the hand travels a lot", () => {
  assert.match(checkQuality(take(60, 50, { move: 0.03 }), "asl", "A").warnings.join(), /moved a lot/);
});

test("two-handed reference letters warn when only one hand is seen", () => {
  assert.match(checkQuality(take(), "isl", "B", 2).warnings.join(), /two hands/);
  assert.equal(checkQuality(take(40, 50, { hands: 2 }), "isl", "B", 2).warnings.length, 0);
});

test("payload starts at t=0, rounds coordinates and keeps matching handedness only", () => {
  const f = take(3, 33.333);
  f[0].handedness = ["Right"];
  f[1].handedness = ["Left", "Right"]; // mismatch with 1 hand: dropped
  const p = buildPayload({ lang: "asl", label: "J", signer: "P01", setting: "", consent: true, trackedHands: 1 }, f);
  assert.equal(p.schema, RULES.schema);
  assert.deepEqual(p.frames.map((x) => x.t), [0, 33.3, 66.7]);
  assert.deepEqual(p.frames[0].handedness, ["Right"]);
  assert.equal(p.frames[1].handedness, undefined);
  assert.ok(p.frames[0].hands[0].flat().every((v) => Math.abs(v * 1e5 - Math.round(v * 1e5)) < 1e-6));
});

test("recording windows: longer for motion letters, within the server's limits", () => {
  assert.ok(windowMs("asl", "J") > windowMs("asl", "A"));
  for (const w of Object.values(RULES.window_ms)) assert.ok(w >= RULES.min_duration_ms && w <= RULES.max_duration_ms);
});
