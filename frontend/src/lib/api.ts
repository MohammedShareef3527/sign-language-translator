import type { Landmark } from "./handTracker";
import { Classifier, type ClassifierDoc } from "./classifier";

export type Lang = "asl" | "isl";

export interface Prediction {
  classes: string[];
  probs: number[];
  label: string;
  confidence: number;
  /** Time spent classifying: in this browser, or on the server (server_ms) for the fallback. */
  ms: number;
  source: "browser" | "server";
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

// ---------- Letter classification ----------
// The models run in the browser (scripts/export_browser_models.py exports them), so the translator,
// calibration and Learning mode work without the Python backend. If the exported model cannot be
// loaded, frames go to the backend's /api/predict instead, which serves the same model.

const CLASSIFIER_URL: Record<Lang, string> = { asl: "/classifiers/asl_letters.json", isl: "/classifiers/isl_letters.json" };
const classifierCache = new Map<Lang, Promise<Classifier>>();

export function loadClassifier(lang: Lang): Promise<Classifier> {
  let p = classifierCache.get(lang);
  if (!p) {
    p = fetch(CLASSIFIER_URL[lang])
      .then((r) => {
        if (!r.ok) throw new ApiError(`Could not load the ${lang.toUpperCase()} model (${r.status}).`);
        return r.json() as Promise<ClassifierDoc>;
      })
      .then((doc) => new Classifier(doc));
    classifierCache.set(lang, p);
    p.catch(() => classifierCache.delete(lang)); // allow a retry
  }
  return p;
}

function result(classes: string[], probs: number[], ms: number, source: Prediction["source"]): Prediction {
  let i = 0;
  for (let j = 1; j < probs.length; j++) if (probs[j] > probs[i]) i = j;
  return { classes, probs, label: classes[i], confidence: probs[i], ms, source };
}

async function predictOnServer(lang: Lang, hands: Landmark[][], signal?: AbortSignal): Promise<Prediction> {
  const r = await post<{ classes: string[]; probs: number[]; server_ms: number }>(
    "/api/predict", { lang, hands: toArrays(hands.slice(0, 2)) }, signal);
  return result(r.classes, r.probs, r.server_ms, "server");
}

export async function predict(lang: Lang, hands: Landmark[][], signal?: AbortSignal): Promise<Prediction> {
  let model: Classifier;
  try {
    model = await loadClassifier(lang);
  } catch {
    try {
      return await predictOnServer(lang, hands, signal);
    } catch (e) {
      if ((e as Error).name === "AbortError") throw e;
      throw new ApiError("The letter model could not be loaded. Check your connection and reload the page.");
    }
  }
  const t = performance.now();
  const probs = model.predict(toArrays(hands.slice(0, 2)) as [number, number, number][][]);
  return result(model.classes, probs, performance.now() - t, "browser");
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

/** Classes and feature version of each model (from the exported models; falls back to the server). */
export async function modelInfo(): Promise<Record<Lang, ModelInfo>> {
  try {
    const [asl, isl] = await Promise.all([loadClassifier("asl"), loadClassifier("isl")]);
    const info = (c: Classifier): ModelInfo => ({ classes: c.classes, model: String(c.metadata.model), feature_version: c.featureVersion });
    return { asl: info(asl), isl: info(isl) };
  } catch {
    const r = await fetch("/api/health").catch(() => null);
    if (!r?.ok) throw new ApiError("The letter models could not be loaded.");
    return (await r.json()).models as Record<Lang, ModelInfo>;
  }
}

// ---------- Recording mode v2: temporal sequences ----------

export interface SequenceSaved {
  id: string;
  frame_count: number;
  duration_ms: number;
  visible_frames: number;
  longest_gap_ms: number;
  kind: "static" | "motion";
}

async function detailOf(r: Response, fallback: string): Promise<string> {
  const d = await r.json().then((j) => j.detail).catch(() => null);
  return typeof d === "string" ? d : fallback;
}

export async function saveSequence(payload: unknown): Promise<SequenceSaved> {
  let r: Response;
  try {
    r = await fetch("/api/sequences", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  } catch {
    throw new ApiError("The recording service is not reachable.");
  }
  if (!r.ok) throw new ApiError(r.status === 413 ? "This recording is too large to upload. Record a shorter take." : await detailOf(r, `Not saved (error ${r.status}).`));
  return r.json();
}

export async function sequenceSummary(lang: Lang, signer: string): Promise<{ counts: Record<string, number>; recent: Record<string, string[]> }> {
  const r = await fetch(`/api/sequences/summary?lang=${lang}&signer=${encodeURIComponent(signer)}`);
  if (!r.ok) throw new ApiError(await detailOf(r, "Could not load recording progress."));
  return r.json();
}

export async function deleteSequence(lang: Lang, signer: string, id: string): Promise<void> {
  const r = await fetch(`/api/sequences/${encodeURIComponent(id)}?lang=${lang}&signer=${encodeURIComponent(signer)}`, { method: "DELETE" });
  if (!r.ok) throw new ApiError(await detailOf(r, "Could not delete the recording."));
}
