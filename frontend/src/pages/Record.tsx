import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "motion/react";
import { Logo } from "../components/Logo";
import { CameraStage } from "../components/CameraStage";
import { useSignRecognition } from "../hooks/useSignRecognition";
import { recordingSummary, saveRecording, type Lang } from "../lib/api";
import type { Landmark } from "../lib/handTracker";

const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const FRAMES_PER_LETTER = 20;
const CAPTURE_EVERY_MS = 150;
const COUNTDOWN_S = 3;
const SETTINGS = ["Indoor · daylight", "Indoor · lamp", "Dim room", "Busy background", "Outdoors"];
const SIGNER_RE = /^[A-Za-z0-9_-]{1,24}$/;

type Phase = "setup" | "ready" | "countdown" | "capturing" | "saving";

export default function RecordPage() {
  const [signer, setSigner] = useState("");
  const [lang, setLang] = useState<Lang>("asl");
  const [setting, setSetting] = useState(SETTINGS[0]);
  const [consent, setConsent] = useState(false);
  const [phase, setPhase] = useState<Phase>("setup");
  const [letter, setLetter] = useState("A");
  const [captured, setCaptured] = useState(0);
  const [countdown, setCountdown] = useState(COUNTDOWN_S);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [message, setMessage] = useState<string | null>(null);
  const [handsNow, setHandsNow] = useState(0);

  const frames = useRef<Landmark[][][]>([]);
  const lastCapture = useRef(0);
  const phaseRef = useRef<Phase>("setup");
  phaseRef.current = phase;

  const onFrame = useCallback((hands: Landmark[][]) => {
    setHandsNow((n) => (n === hands.length ? n : hands.length));
    if (phaseRef.current !== "capturing" || hands.length === 0) return;
    const now = performance.now();
    if (now - lastCapture.current < CAPTURE_EVERY_MS || frames.current.length >= FRAMES_PER_LETTER) return;
    lastCapture.current = now;
    frames.current.push(hands.slice(0, 2).map((h) => h.map(({ x, y, z }) => ({ x, y, z }))));
    setCaptured(frames.current.length);
  }, []);

  const cam = useSignRecognition({ lang, classify: false, onFrame });
  const validSigner = SIGNER_RE.test(signer);
  const done = (L: string) => (counts[L] ?? 0) >= FRAMES_PER_LETTER;
  const completeCount = useMemo(() => LETTERS.filter(done).length, [counts]);

  const refreshCounts = useCallback(async () => {
    try {
      const c = await recordingSummary(lang, signer);
      setCounts(c);
      return c;
    } catch (e) {
      setMessage((e as Error).message);
      return null;
    }
  }, [lang, signer]);

  const beginSession = async () => {
    setMessage(null);
    const c = await refreshCounts();
    if (!c) return;
    const next = LETTERS.find((L) => (c[L] ?? 0) < FRAMES_PER_LETTER) ?? "A";
    setLetter(next);
    setPhase("ready");
    if (cam.phase !== "running") cam.start();
  };

  const startCapture = () => {
    frames.current = [];
    setCaptured(0);
    setCountdown(COUNTDOWN_S);
    setPhase("countdown");
  };

  // Countdown → capturing.
  useEffect(() => {
    if (phase !== "countdown") return;
    if (countdown === 0) {
      lastCapture.current = 0;
      setPhase("capturing");
      return;
    }
    const t = window.setTimeout(() => setCountdown((c) => c - 1), 1000);
    return () => window.clearTimeout(t);
  }, [phase, countdown]);

  // Enough frames → save → advance.
  useEffect(() => {
    if (phase !== "capturing" || captured < FRAMES_PER_LETTER) return;
    setPhase("saving");
    saveRecording({ lang, signer, setting, label: letter, consent, frames: frames.current })
      .then(async () => {
        const c = await refreshCounts();
        const after = LETTERS.slice(LETTERS.indexOf(letter) + 1).concat(LETTERS);
        const next = after.find((L) => ((c ?? counts)[L] ?? 0) < FRAMES_PER_LETTER);
        setMessage(`Saved ${FRAMES_PER_LETTER} frames of “${letter}”.`);
        frames.current = [];
        setCaptured(0);
        if (next) setLetter(next);
        else setMessage("All 26 letters recorded for this session. Thank you!");
        setPhase("ready");
      })
      .catch((e) => {
        setMessage(`Not saved: ${(e as Error).message}`);
        setPhase("ready");
      });
  }, [phase, captured]);

  const cancel = () => {
    frames.current = [];
    setCaptured(0);
    setPhase("ready");
  };

  const locked = phase !== "setup";

  return (
    <div className="tr">
      <header className="tr-header">
        <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
          <Logo />
          <Link to="/translate" className="btn btn-ghost">← Translator</Link>
          <Link to="/record/sequences" className="btn btn-ghost">Record movements →</Link>
        </div>
        <h1 style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: 22 }}>Recording mode</h1>
        <span style={{ fontSize: 13, color: "var(--night-muted)", maxWidth: 420 }}>
          Builds a real-world test set from new signers. Only hand-point coordinates are saved — no video or images.
        </span>
      </header>

      <main className="tr-main">
        <section className="side" style={{ flex: "1 1 300px" }} aria-label="Session">
          <form className="card rec-form" onSubmit={(e) => { e.preventDefault(); if (validSigner && consent) beginSession(); }}>
            <h2 className="card-title">Session</h2>
            <label>
              Signer code
              <input value={signer} disabled={locked} onChange={(e) => setSigner(e.target.value.trim())} placeholder="e.g. P01" maxLength={24} aria-describedby="signer-help" />
              <span id="signer-help" className="field-help">Use a code, not a name. Letters, digits, - or _.</span>
            </label>
            <label>
              Language
              <select value={lang} disabled={locked} onChange={(e) => setLang(e.target.value as Lang)}>
                <option value="asl">ASL — American Sign Language</option>
                <option value="isl">ISL — Indian Sign Language</option>
              </select>
            </label>
            <label>
              Setting
              <select value={setting} disabled={locked} onChange={(e) => setSetting(e.target.value)}>
                {SETTINGS.map((s) => <option key={s}>{s}</option>)}
              </select>
            </label>
            <label className="check">
              <input type="checkbox" checked={consent} disabled={locked} onChange={(e) => setConsent(e.target.checked)} />
              <span>I agree to save my hand-point coordinates (no video or images) to this project for testing the models.</span>
            </label>
            {phase === "setup" ? (
              <button className="btn btn-primary" type="submit" disabled={!validSigner || !consent}>Start session</button>
            ) : (
              <button className="btn btn-ghost" type="button" disabled={phase === "capturing" || phase === "saving"} onClick={() => { setPhase("setup"); setMessage(null); }}>
                Change session
              </button>
            )}
          </form>
        </section>

        <section style={{ flex: "999 1 560px", minWidth: 0, display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 16 }}>
            <div className="card" style={{ flex: "1 1 240px", display: "flex", flexDirection: "column", gap: 10 }}>
              <h2 className="card-title">{phase === "capturing" ? "Recording" : "Now sign"}</h2>
              <motion.div key={letter} className="big-letter" style={{ textAlign: "left", fontSize: 120 }} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                {letter}
              </motion.div>
              <div className="bar"><div style={{ width: `${(captured / FRAMES_PER_LETTER) * 100}%`, background: "var(--glow-cobalt)" }} /></div>
              <span style={{ fontSize: 14, color: "var(--night-muted)" }} aria-live="polite">
                {phase === "setup" && "Fill in the session details to begin."}
                {phase === "ready" && (handsNow ? `${captured ? `${captured} of ${FRAMES_PER_LETTER} frames · ` : ""}Hand detected — press Record when ready.` : "Show your hand to the camera.")}
                {phase === "countdown" && `Get ready… ${countdown}`}
                {phase === "capturing" && `${captured} of ${FRAMES_PER_LETTER} frames · move your hand slightly between captures${handsNow ? "" : " · no hand detected"}`}
                {phase === "saving" && "Saving…"}
              </span>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {(phase === "ready") && (
                  <button className="btn btn-primary" onClick={startCapture} disabled={cam.phase !== "running"}>Record “{letter}”</button>
                )}
                {(phase === "countdown" || phase === "capturing") && <button className="btn btn-ghost" onClick={cancel}>Cancel</button>}
              </div>
              {message && <p style={{ margin: 0, fontSize: 14, color: message.startsWith("Not saved") ? "var(--danger)" : "var(--ok)" }} role="status">{message}</p>}
            </div>
            <div style={{ flex: "1 1 320px", minWidth: 0 }}>
              <CameraStage
                videoRef={cam.videoRef}
                canvasRef={cam.canvasRef}
                phase={cam.phase}
                error={cam.error}
                rec={cam.rec}
                stats={cam.stats}
                lang={lang}
                flash={false}
                onStart={cam.start}
                showHint={false}
              />
            </div>
          </div>

          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
              <h2 className="card-title">Progress{signer && phase !== "setup" ? ` · ${signer} · ${lang.toUpperCase()}` : ""}</h2>
              <span style={{ fontSize: 14, color: "var(--night-muted)" }}>{completeCount} of 26 letters complete</span>
            </div>
            <div className="letter-grid">
              {LETTERS.map((L) => {
                const n = counts[L] ?? 0;
                const state = done(L) ? "done" : L === letter && phase !== "setup" ? "current" : n > 0 ? "partial" : "todo";
                return (
                  <button
                    key={L}
                    className={`letter-tile ${state}`}
                    disabled={phase !== "ready"}
                    onClick={() => setLetter(L)}
                    aria-label={`${L}: ${n} frames recorded${state === "current" ? ", selected" : ""}`}
                  >
                    {L}
                  </button>
                );
              })}
            </div>
            <p className="hint">Filled = 20+ frames saved · outlined = selected · dashed = not yet recorded. Pick any letter to (re)record it.</p>
          </div>
        </section>
      </main>
    </div>
  );
}
