import { test } from "node:test";
import assert from "node:assert/strict";
import { Recognizer } from "./recognizer.ts";

const C = ["A", "B", "C"];
const confident = (label: string, p = 0.95) => C.map((c) => (c === label ? p : (1 - p) / 2));

/** Feed `ms` worth of frames at 30 fps; return all accepted letters. */
function feed(r: Recognizer, probs: number[] | null, start: number, ms: number) {
  const out: string[] = [];
  let t = start;
  for (; t < start + ms; t += 33) {
    const s = r.update(probs ? C : null, probs, t);
    if (s.accepted) out.push(s.accepted);
  }
  return { out, t };
}

test("accepts a letter only after it is held confidently", () => {
  const r = new Recognizer();
  let { out, t } = feed(r, confident("B"), 0, 600);
  assert.deepEqual(out, []);
  ({ out } = feed(r, confident("B"), t, 400));
  assert.deepEqual(out, ["B"]);
});

test("a long hold types the letter once", () => {
  const r = new Recognizer();
  assert.deepEqual(feed(r, confident("A"), 0, 5000).out, ["A"]);
});

test("double letters need a release in between", () => {
  const r = new Recognizer();
  let { out, t } = feed(r, confident("C"), 0, 1200);
  const second = feed(r, null, t, 400); // hand drops out of view briefly
  const third = feed(r, confident("C"), second.t, 1200);
  assert.deepEqual([...out, ...second.out, ...third.out], ["C", "C"]);
});

test("low confidence is never accepted", () => {
  const r = new Recognizer();
  const unsure = [0.6, 0.3, 0.1];
  const { out } = feed(r, unsure, 0, 5000);
  assert.deepEqual(out, []);
  assert.equal(r.update(C, unsure, 6000).status, "unsure");
});

test("a single-frame flicker does not interrupt or create letters", () => {
  const r = new Recognizer();
  const out: string[] = [];
  for (let t = 0; t < 1500; t += 33) {
    const probs = t === 330 ? confident("A") : confident("B"); // one stray frame
    const s = r.update(C, probs, t);
    if (s.accepted) out.push(s.accepted);
  }
  assert.deepEqual(out, ["B"]);
});

test("switching to a different confident letter unlocks immediately", () => {
  const r = new Recognizer();
  let { out, t } = feed(r, confident("A"), 0, 1200);
  const next = feed(r, confident("B"), t, 1500);
  assert.deepEqual([...out, ...next.out], ["A", "B"]);
});

test("reports hold progress while holding", () => {
  const r = new Recognizer();
  feed(r, confident("A"), 0, 400);
  const s = r.update(C, confident("A"), 433);
  assert.equal(s.status, "holding");
  assert.ok(s.holdProgress > 0.3 && s.holdProgress < 0.9);
});
