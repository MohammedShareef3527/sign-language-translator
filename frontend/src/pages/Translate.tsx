import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Link } from "react-router-dom";
import { Logo } from "../components/Logo";
import { CameraStage } from "../components/CameraStage";
import { LetterCard } from "../components/LetterCard";
import { Composer } from "../components/Composer";
import { VoiceReply } from "../components/VoiceReply";
import { HistoryDrawer } from "../components/HistoryDrawer";
import { useSignRecognition } from "../hooks/useSignRecognition";
import { usePersonalization } from "../hooks/usePersonalization";
import type { Lang } from "../lib/api";
import { loadHistory, newItem, saveHistory, type HistoryItem } from "../lib/history";
import { speak } from "../lib/speech";
import type { Guess } from "../lib/recognizer";
import { LEXICON } from "../lib/lexicon";
import { WordSuggester, currentWord, type LetterEvidence } from "../lib/wordSuggest";

const suggester = new WordSuggester(LEXICON);

const LOCALE: Record<Lang, string> = { asl: "en-US", isl: "en-IN" };

function readLang(): Lang {
  try {
    return localStorage.getItem("signa.lang") === "isl" ? "isl" : "asl";
  } catch {
    return "asl";
  }
}

export default function Translate() {
  const [lang, setLang] = useState<Lang>(readLang);
  // The text and, per character, the probabilities its letter was accepted with (null for spaces
  // and restored text). Word suggestions read the evidence; they never change the text by themselves.
  const [doc, setDoc] = useState<{ text: string; ev: LetterEvidence[] }>({ text: "", ev: [] });
  const text = doc.text;
  const setText = useCallback((t: string) => setDoc({ text: t, ev: t.split("").map(() => null) }), []);
  const [history, setHistory] = useState<HistoryItem[]>(loadHistory);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [pulseKey, setPulseKey] = useState(0);
  const [flash, setFlash] = useState(false);
  const [announce, setAnnounce] = useState("");
  const toastTimer = useRef<number | undefined>(undefined);
  const flashTimer = useRef<number | undefined>(undefined);
  // Pending timers must not fire after the page is left.
  useEffect(() => () => {
    window.clearTimeout(toastTimer.current);
    window.clearTimeout(flashTimer.current);
  }, []);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 1800);
  }, []);

  const onAccept = useCallback((letter: string, ranked: Guess[]) => {
    setDoc((d) => ({ text: d.text + letter, ev: [...d.ev, ranked] }));
    setPulseKey((k) => k + 1);
    setAnnounce(`Added ${letter}`);
    setFlash(true);
    // Restart the timer, so an earlier letter's timer can't end this letter's flash early.
    window.clearTimeout(flashTimer.current);
    flashTimer.current = window.setTimeout(() => setFlash(false), 450);
  }, []);

  const personal = usePersonalization(lang);
  const { videoRef, canvasRef, phase, error, serviceError, rec, stats, start } = useSignRecognition({ lang, onAccept, adjust: personal.adjust });

  useEffect(() => {
    try {
      localStorage.setItem("signa.lang", lang);
    } catch {
      /* ignore */
    }
  }, [lang]);
  useEffect(() => saveHistory(history), [history]);

  const addSpace = useCallback(() => setDoc((d) => (d.text && !d.text.endsWith(" ") ? { text: d.text + " ", ev: [...d.ev, null] } : d)), []);
  const del = useCallback(() => setDoc((d) => ({ text: d.text.slice(0, -1), ev: d.ev.slice(0, -1) })), []);
  const clear = useCallback(() => {
    if (text.trim()) setHistory((h) => [newItem(text.trim(), lang), ...h]);
    setText("");
  }, [text, lang, setText]);

  const suggestions = useMemo(() => {
    const { word, start } = currentWord(doc.text);
    return suggester.suggest(word, doc.ev.slice(start)).map((s) => s.word);
  }, [doc]);
  const applySuggestion = useCallback((word: string) => {
    setDoc((d) => {
      const { start } = currentWord(d.text);
      // The replaced letters keep their evidence, so the user can switch to another suggestion.
      return { text: d.text.slice(0, start) + word, ev: d.ev };
    });
    setAnnounce(`Replaced with ${word}`);
  }, []);
  const doSpeak = useCallback((t: string) => {
    if (!speak(t, LOCALE[lang])) showToast("Speech output isn’t available in this browser");
  }, [lang, showToast]);
  const doCopy = useCallback(async (t: string) => {
    try {
      await navigator.clipboard.writeText(t);
      showToast("Copied");
    } catch {
      showToast("Couldn’t copy — select the text manually");
    }
  }, [showToast]);

  // Keyboard shortcuts (ignored while typing in a form field or with modifier keys).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (historyOpen || e.ctrlKey || e.metaKey || e.altKey || el.closest("input, textarea, select, [contenteditable='true']")) return;
      if (e.key === " " && !el.closest("button, a")) { e.preventDefault(); addSpace(); }
      else if (e.key === "Backspace") { e.preventDefault(); del(); }
      else if (e.key.toLowerCase() === "s" && text) doSpeak(text);
      else if (e.key.toLowerCase() === "c" && text) doCopy(text);
      else if (e.key.toLowerCase() === "h") setHistoryOpen(true);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [text, historyOpen, addSpace, del, doSpeak, doCopy]);

  return (
    <div className="tr">
      <header className="tr-header">
        <Logo />
        <div className="seg" role="group" aria-label="Sign language">
          <button aria-pressed={lang === "asl"} onClick={() => setLang("asl")} title="American Sign Language">ASL</button>
          <button aria-pressed={lang === "isl"} onClick={() => setLang("isl")} title="Indian Sign Language">ISL</button>
        </div>
        <div className="tr-actions">
          {personal.letters > 0 && !personal.unsupported && (
            <button
              className="chip-toggle"
              aria-pressed={personal.enabled}
              onClick={() => personal.setEnabled(!personal.enabled)}
              title={`Personal calibration: ${personal.letters} letters. Click to turn ${personal.enabled ? "off" : "on"}.`}
            >
              Personal {personal.enabled ? "on" : "off"}
            </button>
          )}
          <Link to="/learn" className="btn btn-ghost">Learn</Link>
          <Link to="/calibrate" className="btn btn-ghost">Calibrate</Link>
          <Link to="/record" className="btn btn-ghost">Record <span className="long">test data</span></Link>
          <button className="btn btn-ghost" onClick={() => setHistoryOpen(true)}>
            History{history.length > 0 && <span style={{ color: "var(--night-muted)" }}>· {history.length}</span>}
          </button>
        </div>
      </header>

      {serviceError && phase === "running" && (
        <div className="banner" role="alert">
          <span>{serviceError} Signing resumes automatically once the model loads.</span>
        </div>
      )}

      <main className="tr-main">
        <CameraStage videoRef={videoRef} canvasRef={canvasRef} phase={phase} error={error} rec={rec} stats={stats} lang={lang} flash={flash} onStart={start} />
        <motion.aside className="side" initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.45, ease: "easeOut" }}>
          <LetterCard rec={rec} pulseKey={pulseKey} />
          <Composer
            text={text}
            suggestions={suggestions}
            onSuggestion={applySuggestion}
            langLabel={lang === "asl" ? "American Sign Language" : "Indian Sign Language"}
            onSpace={addSpace}
            onDelete={del}
            onClear={clear}
            onSpeak={() => doSpeak(text)}
            onCopy={() => doCopy(text)}
          />
          <VoiceReply locale={LOCALE[lang]} />
        </motion.aside>
      </main>

      <div className="sr-only" aria-live="polite">{announce}</div>

      <HistoryDrawer
        open={historyOpen}
        items={history}
        onClose={() => setHistoryOpen(false)}
        onSpeak={doSpeak}
        onCopy={doCopy}
        onRestore={(it) => { setText(it.text); setLang(it.lang); setHistoryOpen(false); }}
        onDelete={(id) => setHistory((h) => h.filter((x) => x.id !== id))}
      />

      <AnimatePresence>
        {toast && (
          <motion.div className="toast" role="status" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 12 }}>
            {toast}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
