// Self-host MediaPipe (no CDN at runtime): copy its WASM runtime and the hand-landmarker model into
// public/, so `npm run build` gives a static site that needs no backend for translation.
// Runs after install and before dev/build.
import { copyFileSync, cpSync, existsSync, mkdirSync } from "node:fs";

const wasm = "node_modules/@mediapipe/tasks-vision/wasm";
if (existsSync(wasm)) {
  mkdirSync("public/mediapipe/wasm", { recursive: true });
  cpSync(wasm, "public/mediapipe/wasm", { recursive: true });
}

// The same file the training pipeline used (models/mediapipe/, committed at the project root).
// The Docker build has no ../models; there the backend serves /models/hand_landmarker.task itself.
const task = "../models/mediapipe/hand_landmarker.task";
if (existsSync(task)) {
  mkdirSync("public/models", { recursive: true });
  copyFileSync(task, "public/models/hand_landmarker.task");
} else if (!existsSync("public/models/hand_landmarker.task")) {
  console.warn("copy-assets: hand_landmarker.task not found; the built site will need a server that provides /models/hand_landmarker.task");
}
