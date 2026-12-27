import { test } from "node:test";
import assert from "node:assert/strict";
import { reportLetters, toSample, type CalibrationData } from "./calibrationStore.ts";
import type { Hand } from "./features.ts";

// A synthetic hand: 21 points on a line, bent by `curl` so different letters have different shapes.
function hand(curl: number, jitter: number): Hand {
  return Array.from({ length: 21 }, (_, i) => [0.5 + 0.01 * i + jitter * Math.sin(i * 7.1), 0.5 + curl * 0.01 * i * i + jitter * Math.cos(i * 3.3), 0] as [number, number, number]);
}

const classes = ["A", "B", "C"];
const wrongModel = [0.1, 0.1, 0.8]; // the shared model calls everything "C"

function data(letters: Record<string, number>): CalibrationData {
  const samples: CalibrationData["samples"] = {};
  for (const [L, curl] of Object.entries(letters)) {
    samples[L] = Array.from({ length: 6 }, (_, k) => toSample([hand(curl, 0.002 * (k + 1))], wrongModel));
  }
  return { version: 1, lang: "asl", modelKey: "m", samples };
}

test("distinct, consistent letters are rated good and beat the wrong shared model", () => {
  const r = reportLetters(data({ A: 0.0, B: 0.5 }), "single_hand_v1", classes, "m");
  for (const L of ["A", "B"]) {
    assert.equal(r[L].modelCorrect, 0, `${L}: the shared model gets none right`);
    assert.equal(r[L].personalCorrect, 6, `${L}: calibration gets all right`);
    assert.equal(r[L].quality, "good");
  }
  assert.equal(r.C.quality, "none");
  assert.equal(r.C.n, 0);
});

test("two letters recorded with the same shape are flagged as confused", () => {
  const r = reportLetters(data({ A: 0.2, B: 0.2 }), "single_hand_v1", classes, "m");
  assert.notEqual(r.A.quality, "good");
  assert.equal(r.A.confusedWith, "B");
});

test("probabilities from a different model are not used for the comparison", () => {
  const r = reportLetters(data({ A: 0.0, B: 0.5 }), "single_hand_v1", classes, "another-model");
  assert.equal(r.A.modelCorrect, null);
  assert.equal(r.A.personalCorrect, null);
  assert.equal(r.A.n, 6);
});
