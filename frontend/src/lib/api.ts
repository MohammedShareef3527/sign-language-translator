import type { Landmark } from "./handTracker";

export type Lang = "asl" | "isl";

export interface Prediction {
  classes: string[];
  probs: number[];
  label: string;
  confidence: number;
  server_ms: number;
}

export class ApiError extends Error {}

const toArrays = (hands: Landmark[][]) => hands.map((h) => h.map((p) => [p.x, p.y, p.z]));

async function post<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("Recognition service is not reachable.");
  }
  if (!res.ok) {
    const detail = await res.json().then((j) => JSON.stringify(j.detail)).catch(() => res.statusText);
    throw new ApiError(`Server error ${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export function predict(lang: Lang, hands: Landmark[][], signal?: AbortSignal) {
  return post<Prediction>("/api/predict", { lang, hands: toArrays(hands.slice(0, 2)) }, signal);
}

export async function health(): Promise<boolean> {
  try {
    const r = await fetch("/api/health");
    return r.ok;
  } catch {
    return false;
  }
}

export interface RecordingPayload {
  lang: Lang;
  signer: string;
  setting: string;
  label: string;
  consent: boolean;
  frames: Landmark[][][];
}

export function saveRecording(p: RecordingPayload) {
  return post<{ saved: number; file: string }>("/api/recordings", { ...p, frames: p.frames.map(toArrays) });
}

export async function recordingSummary(lang: Lang, signer: string): Promise<Record<string, number>> {
  const r = await fetch(`/api/recordings/summary?lang=${lang}&signer=${encodeURIComponent(signer)}`);
  if (!r.ok) {
    const detail = await r.json().then((j) => j.detail).catch(() => null);
    throw new ApiError(typeof detail === "string" ? detail : "Could not load recording progress.");
  }
  return (await r.json()).counts;
}

export interface ModelInfo {
  classes: string[];
  model: string;
  feature_version: string;
}

let modelInfoCache: Promise<Record<Lang, ModelInfo>> | null = null;

/** Classes and feature version of each served model (cached; retried after a failure). */
export function modelInfo(): Promise<Record<Lang, ModelInfo>> {
  modelInfoCache ??= fetch("/api/health")
    .then((r) => {
      if (!r.ok) throw new ApiError("Recognition service is not reachable.");
      return r.json();
    })
    .then((j) => j.models as Record<Lang, ModelInfo>)
    .catch((e) => {
      modelInfoCache = null;
      throw e instanceof ApiError ? e : new ApiError("Recognition service is not reachable.");
    });
  return modelInfoCache;
}
