/**
 * Reading answers from the Signa server (recording mode). A static deployment has no server: its
 * host answers /api/... with an HTML page (a 404 with our rewrite rules, or index.html with status
 * 200 on hosts with a catch-all rewrite). Neither must surface as a JSON parse error.
 */

export const NO_SERVER_MESSAGE =
  "Recording mode needs the Signa server, and this deployment runs without one (static hosting). " +
  "Run the app with the Python backend to record.";

export class ServiceError extends Error {}

interface ResponseLike {
  ok: boolean;
  status: number;
  headers: { get(name: string): string | null };
  json(): Promise<unknown>;
}

const isJson = (r: ResponseLike) => (r.headers.get("content-type") ?? "").includes("application/json");

/** The JSON body of a successful answer, or a ServiceError with the best message available. */
export async function readJson<T>(r: ResponseLike, fallback: string, messages: Record<number, string> = {}): Promise<T> {
  if (!isJson(r)) {
    // HTML (or nothing) where the API should be: no Signa server behind this address.
    if (r.ok || r.status === 404 || r.status === 405) throw new ServiceError(NO_SERVER_MESSAGE);
    throw new ServiceError(messages[r.status] ?? fallback);
  }
  const body = await r.json().catch(() => null) as { detail?: unknown } | null;
  if (r.ok && body !== null) return body as T;
  if (messages[r.status]) throw new ServiceError(messages[r.status]);
  throw new ServiceError(typeof body?.detail === "string" ? body.detail : fallback);
}
