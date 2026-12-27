import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

export type Landmark = { x: number; y: number; z: number };
export const HAND_CONNECTIONS = HandLandmarker.HAND_CONNECTIONS;

const cache = new Map<number, Promise<HandLandmarker>>();
let fileset: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;

/**
 * One shared HandLandmarker per hand count. The WASM runtime is self-hosted (copied into
 * /mediapipe/wasm at install) and the model is the same file the training pipeline used.
 *
 * Tracking 2 hands roughly doubles the per-frame cost (the palm detector keeps searching for the
 * second hand), so ASL — whose letters are one-handed — uses numHands=1 and ISL uses 2.
 * Measured on an Intel UHD laptop GPU: ~50 ms/frame for 1 hand, ~100 ms for 2.
 * (A Web Worker was tried and was slower and unreliable with MediaPipe 0.10.14 on this GPU.)
 */
export function loadHandLandmarker(numHands: 1 | 2): Promise<HandLandmarker> {
  let p = cache.get(numHands);
  if (!p) {
    p = (async () => {
      fileset ??= FilesetResolver.forVisionTasks("/mediapipe/wasm");
      const fs = await fileset;
      const options = {
        runningMode: "VIDEO" as const,
        numHands,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      };
      const modelAssetPath = "/models/hand_landmarker.task";
      try {
        return await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath, delegate: "GPU" }, ...options });
      } catch {
        return await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath, delegate: "CPU" }, ...options });
      }
    })();
    cache.set(numHands, p);
    p.catch(() => cache.delete(numHands)); // allow a retry after a failed load
  }
  return p;
}
