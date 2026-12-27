import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "motion/react";
import { Logo } from "../components/Logo";
import { CameraStage } from "../components/CameraStage";
import { SequenceReplay } from "../components/SequenceReplay";
import { useSignRecognition } from "../hooks/useSignRecognition";
import { toHands } from "../hooks/usePersonalization";
import { deleteSequence, saveSequence, sequenceSummary, type Lang } from "../lib/api";
import type { Landmark } from "../lib/handTracker";
import { buildPayload, checkQuality, kindOf, RULES, windowMs, type Handedness, type RecFrame } from "../lib/sequence";
import lessonPoses from "./learn/lessonPoses.json";

const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const TAKES_TARGET = 5; // suggested takes per letter per session
const COUNTDOWN_S = 3;
const SETTINGS = ["Indoor · daylight", "Indoor · lamp", "Dim room", "Busy background", "Outdoors"];
const SIGNER_RE = /^[A-Za-z0-9_-]{1,24}$/;
const POSES = lessonPoses as unknown as Record<Lang, Record<string, { hands: unknown[] }>>;

type Phase = "setup" | "ready" | "countdown" | "recording" | "review" | "saving";

function instructions(lang: Lang, label: string): string {
  const secs = (windowMs(lang, label) / 1000).toFixed(0);
  if (kindOf(lang, label) === "motion")
    return `“${label}” moves. Start in its first position, trace the letter once at a natural pace, and finish within ${secs} seconds. You can stop early.`;
  const two = POSES[lang][label]?.hands.length === 2;
  return `Form “${label}” before the countdown ends and hold it steady for ${secs} seconds${two ? ", with both hands in view" : ""}.`;
}

export default function RecordSequencesPage() {
  const [signer, setSigner] = useState("");
  const [lang, setLang] = useState<Lang>("asl");
  const [setting, setSetting] = useState(SETTINGS[0]);
  const [consent, setConsent] = useState(false);
  const [phase, setPhase] = useState<Phase>("setup");
  const [letter, setLetter] = useState("A");
  const [countdown, setCountdown] = useState(COUNTDOWN_S);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [recent, setRecent] = useState<Record<string, string[]>>({});
  const [message, setMessage] = useState<{ text: string; ok: boolean } | null>(null);
  const [take, setTake] = useState<RecFrame[]>([]);
  const [live, setLive] = useState({ elapsed: 0, frames: 0, visible: 0, hands: 0 });
  const [confirmDelete, setConfirmDelete] = useState(false);

  const buf = useRef<RecFrame[]>([]);
  const startT = useRef(0);
  const phaseRef = useRef<Phase>("setup");
  phaseRef.current = phase;
  const limitRef = useRef(windowMs("asl", "A"));

  const finish = useCallback(() => {
    if (phaseRef.current !== "recording") return;
    phaseRef.current = "review";
    setTake(buf.current);
    setPhase("review");
  }, []);

  const onFrame = useCallback((hands: Landmark[][], t: number, handedness: Handedness[]) => {
    if (phaseRef.current !== "recording") {
      setLive((l) => (l.hands === hands.length ? l : { ...l, hands: hands.length }));
      return;
    }
    if (!buf.current.length) startT.current = t;
    buf.current.push({ t, hands: toHands(hands.slice(0, 2)), handedness: handedness.slice(0, 2) });
    const elapsed = t - startT.current;
    const visible = buf.current.filter((f) => f.hands.length).length;
    setLive({ elapsed, frames: buf.current.length, visible, hands: hands.length });
    if (elapsed >= limitRef.current || buf.current.length >= RULES.max_frames) finish();
  }, [finish]);

  const cam = useSignRecognition({ lang, classify: false, onFrame });
  const trackedHands: 1 | 2 = lang === "isl" ? 2 : 1;
  const expectedHands = POSES[lang][letter]?.hands.length ?? 1;
  const quality = useMemo(() => checkQuality(take, lang, letter, expectedHands), [take, lang, letter, expectedHands]);
  const validSigner = SIGNER_RE.test(signer);
  const complete = LETTERS.filter((L) => (counts[L] ?? 0) >= TAKES_TARGET).length;

  const refresh = useCallback(async () => {
    try {
      const s = await sequenceSummary(lang, signer);
      setCounts(s.counts);
      setRecent(s.recent);
      return s;
    } catch (e) {
      setMessage({ text: (e as Error).message, ok: false });
      return null;
    }
  }, [lang, signer]);

  const beginSession = async () => {
    setMessage(null);
    const s = await refresh();
    if (!s) return;
    setLetter(LETTERS.find((L) => (s.counts[L] ?? 0) < TAKES_TARGET) ?? "A");
    setPhase("ready");
    if (cam.phase !== "running") cam.start();
  };

  const startTake = () => {
    buf.current = [];
    limitRef.current = windowMs(lang, letter);
    setTake([]);
    setLive({ elapsed: 0, frames: 0, visible: 0, hands: live.hands });
    setMessage(null);
    setConfirmDelete(false);
    setCountdown(COUNTDOWN_S);
    setPhase("countdown");
  };

  useEffect(() => {
    if (phase !== "countdown") return;
    if (countdown === 0) {
      buf.current = [];
      setPhase("recording");
      return;
    }
    const t = window.setTimeout(() => setCountdown((c) => c - 1), 1000);
    return () => window.clearTimeout(t);
  }, [phase, countdown]);

  const save = async () => {
    setPhase("saving");
    try {
      const out = await saveSequence(buildPayload({ lang, label: letter, signer, setting, consent, trackedHands }, take));
      await refresh();
      setMessage({ text: `Saved take of “${letter}”: ${out.frame_count} frames, ${(out.duration_ms / 1000).toFixed(1)} s.`, ok: true });
      setTake([]);
      setPhase("ready");
    } catch (e) {
      setMessage({ text: `Not saved: ${(e as Error).message}`, ok: false });
      setPhase("review");
    }
  };

  const discard = () => {
    setTake([]);
    setPhase("ready");
  };

  const deleteLast = async () => {
    const id = recent[letter]?.at(-1);
    if (!id) return;
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }
    setConfirmDelete(false);
    try {
      await deleteSequence(lang, signer, id);
      await refresh();
      setMessage({ text: `Deleted your last saved take of “${letter}”.`, ok: true });
    } catch (e) {
      setMessage({ text: (e as Error).message, ok: false });
    }
  };

  const nextLetter = () => {
    const after = LETTERS.slice(LETTERS.indexOf(letter) + 1).concat(LETTERS);
    setLetter(after.find((L) => (counts[L] ?? 0) < TAKES_TARGET) ?? after[0]);
    setMessage(null);
    setConfirmDelete(false);
  };

  const locked = phase !== "setup";
  const window_ = windowMs(lang, letter);
  const pct = (v: number) => `${Math.round(v * 100)}%`;
  const s = quality.stats;

  return (
    <div className="tr">
      <header className="tr-header">
        <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
          <Logo />
          <Link to="/record" className="btn btn-ghost">← Still frames</Link>
        </div>
        <h1 style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: 22 }}>Recording mode · sequences</h1>
        <span style={{ fontSize: 13, color: "var(--night-muted)", maxWidth: 420 }}>
          Records short movements as hand-point coordinates with timestamps. No video or images are saved.
        </span>
      </header>

      <main className="tr-main">
        <section className="side" style={{ flex: "1 1 320px" }} aria-label="Session and recording">
          <form className="card rec-form" onSubmit={(e) => { e.preventDefault(); if (validSigner && consent) beginSession(); }}>
            <h2 className="card-title">Session</h2>
            <label>
              Signer code
              <input value={signer} disabled={locked} onChange={(e) => setSigner(e.target.value.trim())} placeholder="e.g. P01" maxLength={24} aria-describedby="sq-signer-help" />
              <span id="sq-signer-help" className="field-help">Use a code, not a name. Anyone who knows the code can delete its recordings.</span>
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
                {SETTINGS.map((x) => <option key={x}>{x}</option>)}
              </select>
            </label>
            <label className="check">
              <input type="checkbox" checked={consent} disabled={locked} onChange={(e) => setConsent(e.target.checked)} />
              <span>
                I agree to save my hand-point coordinates and their timings (no video or images) to this project, to test and
                train sign recognition. I can delete my recordings with my signer code.
              </span>
            </label>
            {phase === "setup" ? (
              <button className="btn btn-primary" type="submit" disabled={!validSigner || !consent}>Start session</button>
            ) : (
              <button className="btn btn-ghost" type="button" disabled={phase !== "ready"} onClick={() => { setPhase("setup"); setMessage(null); }}>
                Change session
              </button>
            )}
          </form>

          {phase !== "setup" && (
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
                <h2 className="card-title">{phase === "review" || phase === "saving" ? "Review" : phase === "recording" ? "Recording" : "Next take"}</h2>
                <span className={`kind-badge ${kindOf(lang, letter)}`}>{kindOf(lang, letter) === "motion" ? "movement" : "held shape"}</span>
              </div>

              {(phase === "ready" || phase === "countdown" || phase === "recording") && (
                <>
                  <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
                    <motion.div key={letter} className="big-letter" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>{letter}</motion.div>
                    <p className="hint" style={{ margin: 0 }}>{instructions(lang, letter)}</p>
                  </div>
                  {phase === "recording" ? (
                    <>
                      <div className="rec-meter">
                        <span>Time</span>
                        <div className="bar"><div style={{ width: pct(Math.min(1, live.elapsed / window_)), background: "var(--glow-cobalt)" }} /></div>
                        <span>{(live.elapsed / 1000).toFixed(1)} / {(window_ / 1000).toFixed(0)} s</span>
                      </div>
                      <div className="rec-meter">
                        <span>Hand visible</span>
                        <div className="bar"><div style={{ width: pct(live.frames ? live.visible / live.frames : 0), background: live.frames && live.visible / live.frames < RULES.min_visible_fraction ? "var(--warn)" : "var(--ok)" }} /></div>
                        <span>{live.frames ? pct(live.visible / live.frames) : "—"}</span>
                      </div>
                      <p className="sr-only" aria-live="polite">Recording</p>
                    </>
                  ) : (
                    <span style={{ fontSize: 14, color: "var(--night-muted)" }} aria-live="polite">
                      {phase === "countdown" ? `Get ready… ${countdown}` : cam.phase !== "running" ? "Turn on the camera to begin." : live.hands ? "Hand detected. Press Record when ready." : "Show your hand to the camera."}
                    </span>
                  )}
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    {phase === "ready" && <button className="btn btn-primary" onClick={startTake} disabled={cam.phase !== "running"}>Record “{letter}”</button>}
                    {phase === "ready" && <button className="btn btn-ghost" onClick={nextLetter}>Next letter</button>}
                    {phase === "countdown" && <button className="btn btn-ghost" onClick={discard}>Cancel</button>}
                    {phase === "recording" && <button className="btn btn-primary" onClick={finish}>Stop</button>}
                  </div>
                </>
              )}

              {(phase === "review" || phase === "saving") && (
                <>
                  <SequenceReplay frames={take} label={letter} />
                  <ul className="checklist">
                    <li className={s.durationMs >= RULES.min_duration_ms && s.durationMs <= RULES.max_duration_ms ? "ok" : "bad"}>Length {(s.durationMs / 1000).toFixed(1)} s</li>
                    <li className={s.frames >= RULES.min_frames ? "ok" : "bad"}>{s.frames} frames · {s.fps.toFixed(0)} fps</li>
                    <li className={s.visibleFraction >= RULES.min_visible_fraction ? "ok" : "bad"}>Hand visible in {pct(s.visibleFraction)} of frames</li>
                    <li className={s.longestGapMs <= RULES.max_gap_ms ? "ok" : "bad"}>Longest tracking gap {(s.longestGapMs / 1000).toFixed(2)} s</li>
                    {s.motion !== null && <li className={quality.warnings.some((w) => w.startsWith("Little movement")) ? "warn" : "ok"}>Fingertip travel {s.motion.toFixed(1)} palm lengths</li>}
                  </ul>
                  {quality.problems.map((p) => <p key={p} className="result warn" style={{ color: "var(--danger)" }}>{p}</p>)}
                  {quality.warnings.map((w) => <p key={w} className="result warn">{w}</p>)}
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <button className="btn btn-primary" onClick={save} disabled={quality.problems.length > 0 || phase === "saving" || !consent}>
                      {phase === "saving" ? "Saving…" : "Save take"}
                    </button>
                    <button className="btn btn-ghost" onClick={startTake} disabled={phase === "saving"}>Redo</button>
                    <button className="btn btn-ghost" onClick={discard} disabled={phase === "saving"}>Discard</button>
                  </div>
                  {quality.problems.length > 0 && <p className="hint" style={{ margin: 0 }}>This take can’t be saved. Press Redo to record it again.</p>}
                </>
              )}
              {message && <p style={{ margin: 0, fontSize: 14, color: message.ok ? "var(--ok)" : "var(--danger)" }} role="status">{message.text}</p>}
            </div>
          )}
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
            flash={phase === "recording"}
            onStart={cam.start}
            showHint={false}
          />
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
              <h2 className="card-title">Progress{signer && locked ? ` · ${signer} · ${lang.toUpperCase()}` : ""}</h2>
              <span style={{ fontSize: 14, color: "var(--night-muted)" }}>{complete} of 26 letters have {TAKES_TARGET}+ takes</span>
            </div>
            <div className="letter-grid">
              {LETTERS.map((L) => {
                const n = counts[L] ?? 0;
                const state = n >= TAKES_TARGET ? "done" : n > 0 ? "partial" : "todo";
                return (
                  <button key={L} className={`letter-tile ${state}${L === letter && locked ? " current" : ""}${kindOf(lang, L) === "motion" ? " motion" : ""}`}
                    disabled={phase !== "ready"} onClick={() => { setLetter(L); setMessage(null); setConfirmDelete(false); }}
                    aria-label={`${L}: ${n} takes saved${kindOf(lang, L) === "motion" ? ", movement letter" : ""}${L === letter ? ", selected" : ""}`}>
                    {L}<span className="tile-count">{n || ""}</span>
                  </button>
                );
              })}
            </div>
            <p className="hint">
              Number = takes saved · filled = {TAKES_TARGET}+ · underlined = movement letter. Each take is checked before saving:
              at least {RULES.min_frames} frames, {RULES.min_duration_ms / 1000}–{RULES.max_duration_ms / 1000} s, hand visible in
              {" "}{RULES.min_visible_fraction * 100}%+ of frames, no tracking gap over {RULES.max_gap_ms / 1000} s.
            </p>
            {phase === "ready" && (recent[letter]?.length ?? 0) > 0 && (
              <button className="btn btn-ghost" onClick={deleteLast} onBlur={() => setConfirmDelete(false)}>
                {confirmDelete ? `Press again to delete the last “${letter}” take` : `Delete last saved “${letter}” take`}
              </button>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
