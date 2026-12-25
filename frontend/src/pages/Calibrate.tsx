import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "motion/react";
import { Logo } from "../components/Logo";
import { CameraStage } from "../components/CameraStage";
import { useSignRecognition } from "../hooks/useSignRecognition";
import { modelKeyOf, toHands, usePersonalization } from "../hooks/usePersonalization";
import { predict, type Lang } from "../lib/api";
import type { Landmark } from "../lib/handTracker";
import {
  deleteCalibration,
  emptyCalibration,
  reportLetters,
  saveCalibration,
  toSample,
  type LetterReport,
} from "../lib/calibrationStore";

const SAMPLES = 8;
const CAPTURE_EVERY_MS = 150;
const COUNTDOWN_S = 2;

type Phase = "idle" | "countdown" | "capturing" | "scoring";

const QUALITY_TEXT: Record<LetterReport["quality"], string> = {
  none: "not calibrated",
  good: "good",
  check: "could be clearer",
  redo: "redo recommended",
};

function readLang(): Lang {
  try {
    return localStorage.getItem("signa.lang") === "isl" ? "isl" : "asl";
  } catch {
    return "asl";
  }
}

export default function CalibratePage() {
  const [lang, setLang] = useState<Lang>(readLang);
  const personal = usePersonalization(lang);
  const { info, version, data, setData } = personal;
  const classes = info?.classes ?? [];
  const modelKey = info ? modelKeyOf(lang, info) : "";

  const [letter, setLetter] = useState("A");
  const [phase, setPhase] = useState<Phase>("idle");
  const [countdown, setCountdown] = useState(COUNTDOWN_S);
  const [captured, setCaptured] = useState(0);
  const [handsNow, setHandsNow] = useState(0);
  const [message, setMessage] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);

  const frames = useRef<Landmark[][][]>([]);
  const lastCapture = useRef(0);
  const phaseRef = useRef<Phase>("idle");
  phaseRef.current = phase;

  const onFrame = useCallback((hands: Landmark[][]) => {
    setHandsNow((n) => (n === hands.length ? n : hands.length));
    if (phaseRef.current !== "capturing" || hands.length === 0) return;
    const now = performance.now();
    if (now - lastCapture.current < CAPTURE_EVERY_MS || frames.current.length >= SAMPLES) return;
    lastCapture.current = now;
    frames.current.push(hands.slice(0, 2).map((h) => h.map(({ x, y, z }) => ({ x, y, z }))));
    setCaptured(frames.current.length);
  }, []);

  const cam = useSignRecognition({ lang, classify: false, onFrame });

  const reports = useMemo(
    () => (version && classes.length ? reportLetters(data, version, classes, modelKey) : {}),
    [data, version, classes, modelKey],
  );
  const calibrated = classes.filter((L) => (reports[L]?.n ?? 0) > 0);
  const totals = useMemo(() => {
    let n = 0, model = 0, mine = 0;
    for (const r of Object.values(reports)) {
      if (r.modelCorrect === null || r.personalCorrect === null) continue;
      n += r.n; model += r.modelCorrect; mine += r.personalCorrect;
    }
    return n ? { n, model: model / n, mine: mine / n } : null;
  }, [reports]);

  useEffect(() => {
    try {
      localStorage.setItem("signa.lang", lang);
    } catch {
      /* ignore */
    }
    setPhase("idle");
    setMessage(null);
    setConfirmDelete(false);
  }, [lang]);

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

  // Enough frames → ask the shared model about each (for the before/after numbers) → save.
  useEffect(() => {
    if (phase !== "capturing" || captured < SAMPLES || !info) return;
    setPhase("scoring");
    const raw = frames.current;
    const shots = raw.map(toHands);
    (async () => {
      const probs: (number[] | null)[] = [];
      for (const f of raw) {
        try {
          const p = await predict(lang, f);
          probs.push(p.classes.join("") === info.classes.join("") ? p.probs : null);
        } catch {
          probs.push(null); // calibration still works; only the comparison needs the model
        }
      }
      const base = data && data.modelKey === modelKey ? data : { ...(data ?? emptyCalibration(lang, modelKey)), modelKey };
      const next = { ...base, samples: { ...base.samples, [letter]: shots.map((h, i) => toSample(h, probs[i])) } };
      if (!saveCalibration(next)) {
        setMessage("Couldn’t save: this browser’s storage is full or blocked.");
        setPhase("idle");
        return;
      }
      setData(next);
      const after = classes.slice(classes.indexOf(letter) + 1).concat(classes);
      const todo = after.find((L) => !(next.samples[L]?.length));
      setMessage(`Saved ${SAMPLES} samples of “${letter}”.`);
      if (todo) setLetter(todo);
      setPhase("idle");
    })();
  }, [phase, captured]);

  const startCapture = () => {
    frames.current = [];
    setCaptured(0);
    setCountdown(COUNTDOWN_S);
    setMessage(null);
    setPhase("countdown");
  };
  const cancel = () => {
    frames.current = [];
    setCaptured(0);
    setPhase("idle");
  };
  const removeLetter = (L: string) => {
    if (!data) return;
    const samples = { ...data.samples };
    delete samples[L];
    const next = { ...data, samples };
    saveCalibration(next);
    setData(next);
    setMessage(`Removed your samples of “${L}”.`);
  };
  const removeAll = () => {
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }
    deleteCalibration(lang);
    setData(null);
    setConfirmDelete(false);
    setMessage(`Deleted your ${lang.toUpperCase()} calibration from this browser.`);
  };

  const rep = reports[letter];
  const busy = phase !== "idle";
  const pct = (v: number) => `${Math.round(v * 100)}%`;

  return (
    <div className="tr">
      <header className="tr-header">
        <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
          <Logo />
          <Link to="/translate" className="btn btn-ghost">← Translator</Link>
        </div>
        <h1 style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: 22 }}>Personal calibration</h1>
        <div className="seg" role="group" aria-label="Sign language">
          <button aria-pressed={lang === "asl"} disabled={busy} onClick={() => setLang("asl")} title="American Sign Language">ASL</button>
          <button aria-pressed={lang === "isl"} disabled={busy} onClick={() => setLang("isl")} title="Indian Sign Language">ISL</button>
        </div>
      </header>

      {personal.unsupported && (
        <div className="banner" role="alert">
          <span>The served {lang.toUpperCase()} model uses features this page can’t compute yet ({info?.feature_version}). Calibration is unavailable.</span>
        </div>
      )}
      {!info && (
        <div className="banner" role="status">
          <span>Loading the letter model… If this does not go away, check your connection and reload the page.</span>
        </div>
      )}

      <main className="tr-main">
        <section className="side" style={{ flex: "1 1 320px" }} aria-label="Selected letter">
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <h2 className="card-title">{phase === "capturing" ? "Recording" : "Sign this letter"}</h2>
            <div style={{ display: "flex", gap: 18, alignItems: "center" }}>
              <motion.div key={letter} className="big-letter" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>{letter}</motion.div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 14, color: "var(--night-muted)" }}>
                {rep && rep.n > 0 ? (
                  <>
                    <span className={`quality q-${rep.quality}`}>{QUALITY_TEXT[rep.quality]}</span>
                    <span>{rep.n} samples saved</span>
                    {rep.modelCorrect !== null && <span>Shared model alone: {rep.modelCorrect} of {rep.n} right</span>}
                    {rep.personalCorrect !== null && <span>With your calibration: {rep.personalCorrect} of {rep.n} right</span>}
                    {rep.confusedWith && rep.quality !== "good" && (
                      <span style={{ color: "var(--warn)" }}>Looks like your “{rep.confusedWith}”. Redo one of them, holding each shape clearly.</span>
                    )}
                  </>
                ) : (
                  <span>Not calibrated yet.</span>
                )}
              </div>
            </div>
            <div className="bar"><div style={{ width: `${(captured / SAMPLES) * 100}%`, background: "var(--glow-cobalt)" }} /></div>
            <span style={{ fontSize: 14, color: "var(--night-muted)" }} aria-live="polite">
              {phase === "idle" && (cam.phase !== "running" ? "Turn on the camera to begin." : handsNow ? "Hand detected. Press Record and hold the shape." : lang === "isl" ? "Show your hand(s). Keep both hands in view for two-handed letters." : "Show your hand to the camera.")}
              {phase === "countdown" && `Get ready… ${countdown}`}
              {phase === "capturing" && `${captured} of ${SAMPLES} · move your hand slightly between captures${handsNow ? "" : " · no hand detected"}`}
              {phase === "scoring" && "Checking samples…"}
            </span>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {phase === "idle" && (
                <button className="btn btn-primary" onClick={startCapture} disabled={cam.phase !== "running" || !info || personal.unsupported}>
                  {rep && rep.n > 0 ? `Redo “${letter}”` : `Record “${letter}”`}
                </button>
              )}
              {phase === "idle" && rep && rep.n > 0 && <button className="btn btn-ghost" onClick={() => removeLetter(letter)}>Remove “{letter}”</button>}
              {(phase === "countdown" || phase === "capturing") && <button className="btn btn-ghost" onClick={cancel}>Cancel</button>}
            </div>
            {message && <p style={{ margin: 0, fontSize: 14, color: message.startsWith("Couldn") ? "var(--danger)" : "var(--ok)" }} role="status">{message}</p>}
          </div>

          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <h2 className="card-title">Before and after</h2>
            {totals ? (
              <>
                <div className="compare">
                  <div><span className="compare-num">{pct(totals.model)}</span><span>shared model alone</span></div>
                  <div><span className="compare-num ok">{pct(totals.mine)}</span><span>with your calibration</span></div>
                </div>
                <p className="hint" style={{ margin: 0 }}>
                  Share of your {totals.n} samples recognised correctly. Each sample is checked against your <em>other</em> samples, but all
                  come from this session, so expect somewhat lower numbers in different light or on another day.
                </p>
              </>
            ) : (
              <p className="hint" style={{ margin: 0 }}>Calibrate a few letters to compare recognition before and after.</p>
            )}
          </div>
        </section>

        <section style={{ flex: "999 1 560px", minWidth: 0, display: "flex", flexDirection: "column", gap: 16 }}>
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
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
              <h2 className="card-title">Your letters · {lang.toUpperCase()}</h2>
              <span style={{ fontSize: 14, color: "var(--night-muted)" }}>{calibrated.length} of {classes.length || 26} calibrated</span>
            </div>
            <div className="letter-grid">
              {(classes.length ? classes : "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("")).map((L) => {
                const q = reports[L]?.quality ?? "none";
                return (
                  <button
                    key={L}
                    className={`letter-tile cal-${q}${L === letter ? " current" : ""}`}
                    disabled={busy}
                    onClick={() => setLetter(L)}
                    aria-label={`${L}: ${QUALITY_TEXT[q]}${L === letter ? ", selected" : ""}`}
                  >
                    {L}
                  </button>
                );
              })}
            </div>
            <p className="hint">
              Green = good · amber = could be clearer · red = redo recommended · dashed = not calibrated. Pick any letter to record or redo it.
              Samples stay in this browser and are never uploaded. J and Z are motion letters: hold their final position.
            </p>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <Link to="/translate" className="btn btn-primary">Use it in the translator</Link>
              <button className="btn btn-ghost" onClick={removeAll} disabled={!data || busy} onBlur={() => setConfirmDelete(false)}>
                {confirmDelete ? "Press again to delete all" : `Delete my ${lang.toUpperCase()} calibration`}
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
