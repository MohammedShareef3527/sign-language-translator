import { test } from "node:test";
import assert from "node:assert/strict";
import { WordSuggester, currentWord, type LetterEvidence } from "./wordSuggest.ts";
import { LEXICON } from "./lexicon.ts";

// Evidence for one letter: mostly `top`, with some probability on `others`.
const ev = (top: string, others: Record<string, number> = {}): LetterEvidence => {
  const rest = Object.values(others).reduce((a, b) => a + b, 0);
  return [{ label: top, p: 1 - rest }, ...Object.entries(others).map(([label, p]) => ({ label, p }))].sort((a, b) => b.p - a.p);
};

const s = new WordSuggester(LEXICON);

test("lexicon is upper-case, deduplicated and has common words first", () => {
  assert.ok(LEXICON.length > 400);
  assert.equal(new Set(LEXICON).size, LEXICON.length);
  assert.ok(LEXICON.every((w) => /^[A-Z]{2,}$/.test(w)));
  assert.equal(LEXICON[0], "THE");
});

test("an M/N confusion is corrected when the model gave the right letter some probability", () => {
  // Signed "NAME", recognised "MAME" with N as the runner-up for the first letter.
  const got = s.suggest("MAME", [ev("M", { N: 0.3 }), ev("A"), ev("M", { N: 0.05 }), ev("E")]);
  assert.equal(got[0]?.word, "NAME");
});

test("C/O confusion", () => {
  const got = s.suggest("GCOD", [ev("G"), ev("C", { O: 0.25 }), ev("O"), ev("D")]);
  assert.equal(got[0]?.word, "GOOD");
});

test("no suggestion when the model never considered the needed letter", () => {
  // "HELLO" would need L where the model put no probability on it.
  assert.deepEqual(s.suggest("HEKLO", [ev("H"), ev("E"), ev("K", { X: 0.1 }), ev("L"), ev("O")]), []);
});

test("a confidently recognised dictionary word is left alone", () => {
  assert.deepEqual(s.suggest("HELP", [ev("H"), ev("E"), ev("L"), ev("P")]), []);
});

test("a dictionary word is challenged only by a better reading", () => {
  // "MEAT" with a little S on the last letter: "MEAS" is not a word, so nothing is offered.
  assert.deepEqual(s.suggest("MEAT", [ev("M"), ev("E"), ev("A"), ev("T", { S: 0.1 })]), []);
  // "CAT" where the model actually preferred R for the last letter: "CAR" scores higher and is offered.
  const got = s.suggest("CAT", [ev("C"), ev("A"), ev("T", { R: 0.55 })]);
  assert.equal(got[0]?.word, "CAR");
});

test("missing evidence (e.g. after a manual edit) gives no suggestions", () => {
  assert.deepEqual(s.suggest("MAME", [ev("M", { N: 0.3 }), null, ev("M"), ev("E")]), []);
  assert.deepEqual(s.suggest("A", [ev("A")]), []);
});

test("at most `max` suggestions, best first", () => {
  const flat = (L: string) => ev(L, { A: 0.1, E: 0.1, I: 0.1, O: 0.1 });
  const got = s.suggest("BXT", [flat("B"), flat("X"), flat("T")]);
  assert.ok(got.length <= 3);
  for (let i = 1; i < got.length; i++) assert.ok(got[i - 1].score >= got[i].score);
});

test("currentWord", () => {
  assert.deepEqual(currentWord("HI MAME"), { word: "MAME", start: 3 });
  assert.deepEqual(currentWord("HI "), { word: "", start: 3 });
  assert.deepEqual(currentWord("ABC"), { word: "ABC", start: 0 });
});
