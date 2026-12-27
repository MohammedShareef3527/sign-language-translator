import { test } from "node:test";
import assert from "node:assert/strict";
import { NO_SERVER_MESSAGE, readJson } from "./service.ts";

const res = (status: number, body: string, type: string | null) => ({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: (n: string) => (n.toLowerCase() === "content-type" ? type : null) },
  json: async () => JSON.parse(body),
});

test("a JSON answer is returned as is", async () => {
  assert.deepEqual(await readJson(res(200, '{"counts":{"A":1}}', "application/json"), "x"), { counts: { A: 1 } });
});

test("index.html served for /api (catch-all rewrite) means there is no server, not a parse error", async () => {
  await assert.rejects(readJson(res(200, "<!doctype html>", "text/html"), "x"), { message: NO_SERVER_MESSAGE });
});

test("an HTML 404 from a static host means there is no server", async () => {
  await assert.rejects(readJson(res(404, "<!doctype html>", "text/html; charset=utf-8"), "x"), { message: NO_SERVER_MESSAGE });
});

test("the server's own error detail is shown", async () => {
  await assert.rejects(readJson(res(403, '{"detail":"Recording mode is turned off on this server."}', "application/json"), "x"),
    { message: "Recording mode is turned off on this server." });
  await assert.rejects(readJson(res(404, '{"detail":"recording not found"}', "application/json"), "x"), { message: "recording not found" });
});

test("per-status messages win, and other failures fall back", async () => {
  await assert.rejects(readJson(res(413, '{"detail":"upload too large"}', "application/json"), "x", { 413: "Too large." }), { message: "Too large." });
  await assert.rejects(readJson(res(502, "", "text/plain"), "Not reachable."), { message: "Not reachable." });
  await assert.rejects(readJson(res(422, '{"detail":[{"msg":"bad"}]}', "application/json"), "Not saved."), { message: "Not saved." });
});
