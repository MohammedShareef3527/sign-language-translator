/** Thin wrappers over the browser's built-in Web Speech APIs (no network service of ours). */

export const canSpeak = typeof window !== "undefined" && "speechSynthesis" in window;

export function speak(text: string, locale = "en-US"): boolean {
  if (!canSpeak || !text.trim()) return false;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.toLowerCase());
  u.lang = locale;
  const voice = window.speechSynthesis.getVoices().find((v) => v.lang === locale);
  if (voice) u.voice = voice;
  window.speechSynthesis.speak(u);
  return true;
}

// SpeechRecognition is prefixed in Chromium and absent in Firefox.
type SR = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((e: { resultIndex: number; results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
};
const SRCtor: (new () => SR) | undefined =
  typeof window !== "undefined"
    ? ((window as unknown as Record<string, unknown>).SpeechRecognition as new () => SR) ??
      ((window as unknown as Record<string, unknown>).webkitSpeechRecognition as new () => SR)
    : undefined;

export const canListen = Boolean(SRCtor);

export interface Listener {
  stop(): void;
}

export function listen(
  locale: string,
  onText: (text: string, final: boolean) => void,
  onEnd: (error?: string) => void,
): Listener | null {
  if (!SRCtor) return null;
  const rec = new SRCtor();
  rec.lang = locale;
  rec.interimResults = true;
  rec.continuous = false;
  let finalText = "";
  rec.onresult = (e) => {
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) finalText += r[0].transcript;
      else interim += r[0].transcript;
    }
    onText((finalText + interim).trim(), interim === "");
  };
  let error: string | undefined;
  rec.onerror = (e) => {
    error = e.error;
  };
  rec.onend = () => onEnd(error);
  rec.start();
  return { stop: () => rec.stop() };
}
