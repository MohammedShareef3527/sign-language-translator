import { test } from "node:test";
import assert from "node:assert/strict";
import { CameraSession, openCamera } from "./cameraSession.ts";

class FakeStream {
  stopped = 0;
  readonly tracks = [{ stop: () => { this.stopped++; } }, { stop: () => { this.stopped++; } }];
  getTracks() { return this.tracks; }
  get allStopped() { return this.stopped === this.tracks.length; }
}

/** A promise plus the functions that settle it, so a test controls the order of events. */
function deferred<T>() {
  let resolve!: (v: T) => void, reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

test("a normal start adopts the stream; stop releases it", async () => {
  const s = new CameraSession<FakeStream>();
  const stream = new FakeStream();
  const id = s.begin();
  const got = await openCamera(s, id, async () => "model", async () => stream);
  assert.equal(got?.model, "model");
  assert.equal(s.active, stream);
  assert.equal(stream.stopped, 0);
  s.end();
  assert.ok(stream.allStopped);
  assert.equal(s.active, null);
});

test("leaving the page while the model loads stops the camera when it arrives", async () => {
  const s = new CameraSession<FakeStream>();
  const stream = new FakeStream();
  const model = deferred<string>();
  const id = s.begin();
  const pending = openCamera(s, id, () => model.promise, async () => stream);
  s.end(); // unmount cleanup runs before the model is ready
  model.resolve("model");
  assert.equal(await pending, null);
  assert.ok(stream.allStopped, "camera tracks must be stopped");
  assert.equal(s.active, null);
});

test("a failed model load stops a camera that opened fine and reports the model error", async () => {
  const s = new CameraSession<FakeStream>();
  const stream = new FakeStream();
  const id = s.begin();
  await assert.rejects(openCamera(s, id, async () => { throw new Error("model failed"); }, async () => stream), /model failed/);
  assert.ok(stream.allStopped);
  assert.equal(s.active, null);
});

test("a denied camera is reported even if the model also failed", async () => {
  const s = new CameraSession<FakeStream>();
  const denied = Object.assign(new Error("denied"), { name: "NotAllowedError" });
  const id = s.begin();
  await assert.rejects(
    openCamera(s, id, async () => { throw new Error("model failed"); }, async () => { throw denied; }),
    (e: Error) => e.name === "NotAllowedError",
  );
});

test("errors of a stale attempt are not reported (the page is gone)", async () => {
  const s = new CameraSession<FakeStream>();
  const cam = deferred<FakeStream>();
  const id = s.begin();
  const pending = openCamera(s, id, async () => "model", () => cam.promise);
  s.end();
  cam.reject(Object.assign(new Error("denied"), { name: "NotAllowedError" }));
  assert.equal(await pending, null);
});

test("a second start makes the first one stale and keeps only the newest stream", async () => {
  const s = new CameraSession<FakeStream>();
  const first = new FakeStream(), second = new FakeStream();
  const slow = deferred<FakeStream>();
  const id1 = s.begin();
  const p1 = openCamera(s, id1, async () => "m", () => slow.promise);
  const id2 = s.begin();
  const got2 = await openCamera(s, id2, async () => "m", async () => second);
  slow.resolve(first);
  assert.equal(await p1, null);
  assert.ok(first.allStopped);
  assert.equal(got2?.stream, second);
  assert.equal(s.active, second);
  assert.equal(second.stopped, 0);
});
