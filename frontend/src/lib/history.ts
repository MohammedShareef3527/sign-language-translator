import type { Lang } from "./api";

export interface HistoryItem {
  id: string;
  text: string;
  lang: Lang;
  at: number;
}

const KEY = "signa.history.v1";
const MAX = 50;

// localStorage can be unavailable (private mode, blocked storage): every access is guarded,
// and the app keeps working with in-memory history when it fails.
export function loadHistory(): HistoryItem[] {
  try {
    const raw = localStorage.getItem(KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((x) => typeof x?.text === "string") : [];
  } catch {
    return [];
  }
}

export function saveHistory(items: HistoryItem[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(items.slice(0, MAX)));
  } catch {
    /* storage unavailable: history stays in memory for this session */
  }
}

export function newItem(text: string, lang: Lang): HistoryItem {
  return { id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`, text, lang, at: Date.now() };
}
