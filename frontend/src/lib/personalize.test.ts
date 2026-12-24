import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { featurize, type FeatureVersion, type Hand } from "./features.ts";
import { fitCalibration, personalProbs, typicalSpread } from "./personalize.ts";

// Values computed by the Python reference (scripts/make_parity_fixtures.py).
const fx = JSON.parse(readFileSync(new URL("../../../tests/fixtures/personalize_parity.json", import.meta.url), "utf8"));

const close = (a: number[], b: number[], tol: number, what: string) => {
  assert.equal(a.length, b.length, `${what}: length`);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= tol, `${what}[${i}]: ${v} vs ${b[i]}`));
};

test("features match ml/features.py v1 (one- and two-handed, hand selection)", () => {
  fx.features.forEach((c: { version: FeatureVersion; hands: Hand[]; expected: number[] }, n: number) => {
    // Python computes in float32 and the fixture is rounded to 6 dp: allow for both.
    close(featurize(c.version, c.hands), c.expected, 2e-4, `case ${n} (${c.version})`);
  });
});

test("calibration spread (tau) matches Python", () => {
  const { X, y, tau } = fx.personalize.calibration;
  assert.ok(Math.abs(typicalSpread(X, y) - tau) < 1e-9);
});

test("personalised probabilities match ml/personalize.py", () => {
  const { classes, calibration, queries } = fx.personalize;
  const cal = fitCalibration(calibration.X, calibration.y);
  queries.forEach((q: { x: number[]; p_model: number[]; expected: number[] }, n: number) => {
    const p = personalProbs(q.x, q.p_model, classes, cal);
    close(p, q.expected, 1e-6, `query ${n}`);
    assert.ok(Math.abs(p.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  });
});

test("calibration switches itself off far from every sample", () => {
  const { classes, calibration, queries } = fx.personalize;
  const far = queries[queries.length - 1];
  close(personalProbs(far.x, far.p_model, classes, fitCalibration(calibration.X, calibration.y)), far.p_model, 1e-6, "far"); // only the 1e-9 probability floor differs
});

test("no calibration leaves the model's output unchanged", () => {
  const p = [0.2, 0.5, 0.3];
  assert.deepEqual(personalProbs([1, 2], p, ["A", "B", "C"], null), p);
  assert.deepEqual(personalProbs([1, 2], p, ["A", "B", "C"], { X: [], y: [], tau: 1 }), p);
});

test("a close calibration sample overrides a confident wrong model guess", () => {
  const classes = ["C", "O", "Q"];
  const cal = fitCalibration([[0, 0], [0.1, 0], [0, 0.1], [5, 5], [5.1, 5], [5, 5.1]], ["C", "C", "C", "O", "O", "O"]);
  const p = personalProbs([0.05, 0.05], [0.1, 0.85, 0.05], classes, cal);
  assert.equal(classes[p.indexOf(Math.max(...p))], "C");
  assert.ok(p[0] > 0.8, `C should pass the 0.8 gate, got ${p[0]}`);
});
