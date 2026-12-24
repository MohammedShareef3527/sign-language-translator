import { test } from "node:test";
import assert from "node:assert/strict";
import { emptyProgress, makeQuiz, mastery, recordAttempt, recordQuiz, weakness } from "./learning.ts";

// Small deterministic PRNG so quiz tests are repeatable.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

const L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

test("a quiz shorter than the alphabet has no repeats", () => {
  const q = makeQuiz(L, 10, undefined, rng(1));
  assert.equal(q.length, 10);
  assert.equal(new Set(q).size, 10);
});

test("a long quiz covers every letter and never repeats one back-to-back", () => {
  for (let seed = 0; seed < 50; seed++) {
    const q = makeQuiz(["A", "B", "C"], 20, undefined, rng(seed));
    assert.equal(q.length, 20);
    for (let i = 1; i < q.length; i++) assert.notEqual(q[i], q[i - 1]);
    assert.deepEqual([...new Set(q.slice(0, 3))].sort(), ["A", "B", "C"]);
  }
});

test("adaptive quizzes favour weak letters", () => {
  let firstIsWeak = 0;
  for (let seed = 0; seed < 400; seed++) {
    const q = makeQuiz(["A", "B"], 1, (l) => (l === "A" ? 3 : 1), rng(seed));
    if (q[0] === "A") firstIsWeak++;
  }
  assert.ok(firstIsWeak > 250, `weak letter first in ${firstIsWeak}/400`);
});

test("progress records attempts, successes and best time without mutating", () => {
  const p0 = emptyProgress();
  const p1 = recordAttempt(p0, "asl", "A", true, 4000, 1);
  const p2 = recordAttempt(p1, "asl", "A", false, 9000, 2);
  const p3 = recordAttempt(p2, "asl", "A", true, 2500, 3);
  assert.deepEqual(p0.letters.asl, {});
  assert.deepEqual(p3.letters.asl.A, { attempts: 3, successes: 2, bestMs: 2500, lastAt: 3 });
  assert.deepEqual(p3.letters.isl, {});
});

test("mastery and weakness", () => {
  assert.equal(mastery(undefined), "new");
  assert.equal(mastery({ attempts: 3, successes: 2, bestMs: 1, lastAt: 0 }), "learning");
  assert.equal(mastery({ attempts: 4, successes: 3, bestMs: 1, lastAt: 0 }), "good");
  assert.equal(weakness(undefined), 2);
  assert.equal(weakness({ attempts: 4, successes: 4, bestMs: 1, lastAt: 0 }), 1);
  assert.equal(weakness({ attempts: 2, successes: 0, bestMs: null, lastAt: 0 }), 3);
});

test("quiz history keeps the newest 30", () => {
  let p = emptyProgress();
  for (let i = 0; i < 35; i++) p = recordQuiz(p, { at: i, lang: "asl", total: 10, correct: 5, hinted: 0, ms: 1 });
  assert.equal(p.quizzes.length, 30);
  assert.equal(p.quizzes[0].at, 34);
});
