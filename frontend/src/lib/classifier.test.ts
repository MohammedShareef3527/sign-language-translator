import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Classifier, type ClassifierDoc } from "./classifier.ts";
import type { Hand } from "./features.ts";

// predict_proba values from scikit-learn (scripts/export_browser_models.py).
const fx = JSON.parse(readFileSync(new URL("../../../tests/fixtures/classifier_parity.json", import.meta.url), "utf8"));
const load = (name: string) =>
  new Classifier(JSON.parse(readFileSync(new URL(`../../public/classifiers/${name}.json`, import.meta.url), "utf8")) as ClassifierDoc);
const models = { asl: load("asl_letters"), isl: load("isl_letters") };

test("browser classifiers match scikit-learn predict_proba", () => {
  assert.ok(fx.cases.length >= 10);
  fx.cases.forEach((c: { lang: "asl" | "isl"; hands: Hand[]; expected: number[] }, n: number) => {
    const p = models[c.lang].predict(c.hands);
    assert.equal(p.length, c.expected.length);
    // float32 weights and float32 features in Python vs float64 here: differences stay well below 1e-3.
    p.forEach((v, i) => assert.ok(Math.abs(v - c.expected[i]) < 1e-3, `case ${n} (${c.lang}) class ${i}: ${v} vs ${c.expected[i]}`));
    const top = (a: number[]) => a.indexOf(Math.max(...a));
    assert.equal(top(p), top(c.expected), `case ${n}: same top class`);
  });
});

test("classifiers describe themselves", () => {
  assert.equal(models.asl.featureVersion, "single_hand_v1");
  assert.equal(models.isl.featureVersion, "two_hand_v1");
  assert.equal(models.asl.classes.length, 26);
  const p = models.isl.predict(fx.cases.find((c: { lang: string }) => c.lang === "isl").hands);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9);
});

test("wrong-sized input is refused", () => {
  assert.throws(() => models.asl.probsFromFeatures([1, 2, 3]), /expected 73 features/);
});
