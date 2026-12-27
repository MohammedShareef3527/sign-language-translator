import type { Landmark } from "./handTracker";
import { Classifier, type ClassifierDoc } from "./classifier";
import { readJson } from "./service";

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
    // A static host may answer with index.html: only a JSON answer is the Signa server.
    return r.ok && (r.headers.get("content-type") ?? "").includes("application/json");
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

// Recording mode needs the Python server. readJson turns "no server here" (static hosting) and
// server errors into readable messages.
const UNREACHABLE = "The recording service is not reachable.";
const TOO_LARGE = { 413: "This recording is too large to upload. Record a shorter take." };

async function call(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch {
    throw new ApiError(UNREACHABLE);
  }
}

const jsonPost = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export async function saveRecording(p: RecordingPayload) {
  const r = await call("/api/recordings", jsonPost({ ...p, frames: p.frames.map(toArrays) }));
  return readJson<{ saved: number; file: string }>(r, `Not saved (error ${r.status}).`, TOO_LARGE);
}

export async function recordingSummary(lang: Lang, signer: string): Promise<Record<string, number>> {
  const r = await call(`/api/recordings/summary?lang=${lang}&signer=${encodeURIComponent(signer)}`);
  return (await readJson<{ counts: Record<string, number> }>(r, "Could not load recording progress.")).counts;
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
    const body = r?.ok ? await r.json().catch(() => null) : null;
    if (!body?.models) throw new ApiError("The letter models could not be loaded.");
    return body.models as Record<Lang, ModelInfo>;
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

export async function saveSequence(payload: unknown): Promise<SequenceSaved> {
  const r = await call("/api/sequences", jsonPost(payload));
  return readJson<SequenceSaved>(r, `Not saved (error ${r.status}).`, TOO_LARGE);
}

export async function sequenceSummary(lang: Lang, signer: string): Promise<{ counts: Record<string, number>; recent: Record<string, string[]> }> {
  const r = await call(`/api/sequences/summary?lang=${lang}&signer=${encodeURIComponent(signer)}`);
  return readJson(r, "Could not load recording progress.");
}

export async function deleteSequence(lang: Lang, signer: string, id: string): Promise<void> {
  const r = await call(`/api/sequences/${encodeURIComponent(id)}?lang=${lang}&signer=${encodeURIComponent(signer)}`, { method: "DELETE" });
  await readJson(r, "Could not delete the recording.");
}
