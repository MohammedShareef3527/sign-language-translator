// Self-host MediaPipe's WASM runtime (no CDN at runtime): copy it into public/ after install.
import { cpSync, existsSync, mkdirSync } from "node:fs";
const src = "node_modules/@mediapipe/tasks-vision/wasm";
const dest = "public/mediapipe/wasm";
if (existsSync(src)) {
  mkdirSync(dest, { recursive: true });
  cpSync(src, dest, { recursive: true });
  console.log(`copied MediaPipe wasm -> ${dest}`);
}
