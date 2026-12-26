/**
 * Static-host rewrite rules (vercel.json, public/_redirects). Hosts serve existing files first; the
 * rules decide what a *missing* path returns. Client-side routes must load the app, while /api and
 * missing files must get a real 404, never index.html with status 200.
 *
 * This checks the rules as written, using each host's documented matching (Vercel: the source is a
 * regular expression over the path; Netlify: first matching rule wins, `*` is a splat). It is not a
 * substitute for trying a real deployment.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const vercel = JSON.parse(readFileSync(new URL("../../vercel.json", import.meta.url), "utf8")) as {
  rewrites: { source: string; destination: string }[];
};
const redirects = readFileSync(new URL("../../public/_redirects", import.meta.url), "utf8")
  .split("\n")
  .map((l) => l.trim())
  .filter((l) => l && !l.startsWith("#"))
  .map((l) => {
    const [from, to, status] = l.split(/\s+/);
    return { from, to, status: Number(status) };
  });

const ROUTES = ["/translate", "/learn", "/calibrate", "/record", "/record/sequences", "/some/unknown/page"];
const MUST_404 = ["/api", "/api/health", "/api/sequences/summary", "/assets/index-abc123.js", "/assets/old.css",
  "/models/hand_landmarker.task", "/classifiers/asl_letters.json", "/favicon.ico"];

function vercelResult(path: string): string {
  for (const r of vercel.rewrites) if (new RegExp(`^${r.source}$`).test(path)) return `rewrite:${r.destination}`;
  return "404";
}

function netlifyResult(path: string): string {
  for (const r of redirects) {
    const re = new RegExp(`^${r.from.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`);
    if (re.test(path)) return r.status === 200 ? `rewrite:${r.to}` : String(r.status);
  }
  return "404";
}

test("vercel.json: client routes load the app; /api and missing files are 404s", () => {
  for (const p of ROUTES) assert.equal(vercelResult(p), "rewrite:/index.html", p);
  for (const p of MUST_404) assert.equal(vercelResult(p), "404", p);
  assert.equal(vercelResult("/apiary"), "rewrite:/index.html", "only the /api prefix is excluded");
});

test("_redirects: client routes load the app; /api and missing files are 404s", () => {
  for (const p of ROUTES) assert.equal(netlifyResult(p), "rewrite:/index.html", p);
  for (const p of MUST_404.filter((p) => p !== "/favicon.ico")) assert.equal(netlifyResult(p), "404", p);
  assert.equal(redirects.at(-1)?.from, "/*", "the catch-all must come last");
});

test("the 404 page referenced by _redirects exists in public/", () => {
  for (const r of redirects.filter((r) => r.status === 404)) {
    assert.ok(readFileSync(new URL(`../../public${r.to}`, import.meta.url), "utf8").includes("Not found"), r.to);
  }
});
