import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AnimatePresence, motion } from "motion/react";
import { Logo } from "../components/Logo";
import { CameraStage } from "../components/CameraStage";
import { HandPose } from "../components/HandPose";
import { useSignRecognition } from "../hooks/useSignRecognition";
import type { Lang } from "../lib/api";
import type { RecognizerState } from "../lib/recognizer";
import {
  emptyProgress,
  loadProgress,
  makeQuiz,
  mastery,
  recordAttempt,
  recordQuiz,
  saveProgress,
  weakness,
  type Progress,
} from "../lib/learning";
import lessonPoses from "./learn/lessonPoses.json";

interface Pose {
  hands: number[][][];
  source: string;
  motion?: string;
}
const POSES = lessonPoses as unknown as Record<Lang, Record<string, Pose>>;
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const QUIZ_SECONDS = 20;
const LANG_NAME: Record<Lang, string> = { asl: "American Sign Language", isl: "Indian Sign Language" };

type Tab = "lessons" | "quiz" | "progress";
type PracticeResult = null | { ok: true; ms: number } | { ok: false; seen: string };
interface QuizItem { letter: string; correct: boolean; hinted: boolean; ms: number }

function readLang(): Lang {
  try {
    return localStorage.getItem("signa.lang") === "isl" ? "isl" : "asl";
  } catch {
    return "asl";
  }
}

const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

/** Live coaching for one target letter, from the recognizer's smoothed probabilities. */
function Feedback({ rec, target }: { rec: RecognizerState; target: string }) {
  const p = rec.ranked.find((g) => g.label === target)?.p ?? 0;
  const onTarget = rec.top?.label === target;
  let text: string;
  if (rec.status === "nohand") text = "Show your hand to the camera.";
  else if (onTarget && rec.status === "holding") text = "That’s it, hold steady…";
  else if (onTarget) text = `Close: “${target}” is the best guess, but not confident yet.`;
  else text = `Seen as “${rec.top?.label}” (${Math.round((rec.top?.p ?? 0) * 100)}%).`;
  return (
    <div className="feedback" aria-live="off">
      <div className="feedback-row"><span>{text}</span><span>“{target}” {Math.round(p * 100)}%</span></div>
      <div className="bar"><div style={{ width: `${(onTarget && rec.status === "holding" ? rec.holdProgress : 0) * 100}%` }} /></div>
    </div>
  );
}

export default function LearnPage() {
  const [lang, setLang] = useState<Lang>(readLang);
  const [tab, setTab] = useState<Tab>("lessons");
  const [leftHanded, setLeftHanded] = useState(false);
  const [progress, setProgress] = useState<Progress>(loadProgress);
  const [announce, setAnnounce] = useState("");
  const [confirmReset, setConfirmReset] = useState(false);

  // Lessons
  const [letter, setLetter] = useState("A");
  const [result, setResult] = useState<PracticeResult>(null);
  const attemptStart = useRef(performance.now());

  // Quiz
  const [quizPhase, setQuizPhase] = useState<"setup" | "running" | "done">("setup");
  const [quizLen, setQuizLen] = useState(10);
  const [adaptive, setAdaptive] = useState(true);
  const [items, setItems] = useState<string[]>([]);
  const [idx, setIdx] = useState(0);
  const [hinted, setHinted] = useState(false);
  const [seen, setSeen] = useState<string | null>(null);
  const [answers, setAnswers] = useState<QuizItem[]>([]);
  const [now, setNow] = useState(performance.now());
  const itemStart = useRef(performance.now());
  const quizStart = useRef(0);

  const record = useCallback((l: string, ok: boolean, ms: number) => {
    setProgress((p) => {
      const next = recordAttempt(p, lang, l, ok, Math.round(ms));
      saveProgress(next);
      return next;
    });
  }, [lang]);

  // One camera for the whole page; acceptances go to whichever activity is showing.
  const acceptRef = useRef<(l: string) => void>(() => undefined);
  const cam = useSignRecognition({ lang, onAccept: useCallback((l: string) => acceptRef.current(l), []) });

  acceptRef.current = (l: string) => {
    if (tab === "lessons") {
      if (result?.ok) return;
      const ms = performance.now() - attemptStart.current;
      if (l === letter) {
        record(l, true, ms);
        setResult({ ok: true, ms });
        setAnnounce(`Correct: ${l}`);
      } else {
        record(letter, false, ms);
        setResult({ ok: false, seen: l });
        setAnnounce(`Seen as ${l}. Try ${letter} again.`);
        attemptStart.current = performance.now();
      }
    } else if (tab === "quiz" && quizPhase === "running") {
      if (l === items[idx]) finishItem(true);
      else setSeen(l);
    }
  };

  useEffect(() => {
    try {
      localStorage.setItem("signa.lang", lang);
    } catch {
      /* ignore */
    }
    setQuizPhase("setup");
    setResult(null);
    attemptStart.current = performance.now();
  }, [lang]);

  const pick = (L: string) => {
    setLetter(L);
    setResult(null);
    attemptStart.current = performance.now();
  };
  const nextLetter = () => pick(LETTERS[(LETTERS.indexOf(letter) + 1) % LETTERS.length]);

  // ---- Quiz ----
  const startQuiz = () => {
    const stats = progress.letters[lang];
    setItems(makeQuiz(LETTERS, quizLen, adaptive ? (l) => weakness(stats[l]) : undefined));
    setIdx(0);
    setAnswers([]);
    setHinted(false);
    setSeen(null);
    itemStart.current = performance.now();
    quizStart.current = performance.now();
    setQuizPhase("running");
  };

  const finishItem = (correct: boolean) => {
    const l = items[idx];
    const ms = performance.now() - itemStart.current;
    record(l, correct, ms);
    const done = [...answers, { letter: l, correct, hinted, ms }];
    setAnswers(done);
    setAnnounce(correct ? `Correct: ${l}` : `Missed ${l}`);
    if (idx + 1 >= items.length) {
      const total = performance.now() - quizStart.current;
      setProgress((p) => {
        const next = recordQuiz(p, {
          at: Date.now(), lang, total: done.length, correct: done.filter((a) => a.correct).length,
          hinted: done.filter((a) => a.correct && a.hinted).length, ms: Math.round(total),
        });
        saveProgress(next);
        return next;
      });
      setQuizPhase("done");
    } else {
      setIdx(idx + 1);
      setHinted(false);
      setSeen(null);
      itemStart.current = performance.now();
    }
  };

  // Timer: one tick every 250 ms while a quiz runs; time out the current letter.
  useEffect(() => {
    if (quizPhase !== "running" || tab !== "quiz") return;
    const t = window.setInterval(() => setNow(performance.now()), 250);
    return () => window.clearInterval(t);
  }, [quizPhase, tab]);
  const remaining = Math.min(QUIZ_SECONDS, Math.max(0, QUIZ_SECONDS - (now - itemStart.current) / 1000));
  useEffect(() => {
    if (quizPhase === "running" && tab === "quiz" && remaining <= 0) finishItem(false);
  }, [remaining]);

  const resetProgress = () => {
    if (!confirmReset) {
      setConfirmReset(true);
      return;
    }
    const p = emptyProgress();
    setProgress(p);
    saveProgress(p);
    setConfirmReset(false);
  };

  const pose = POSES[lang][letter];
  const stats = progress.letters[lang];
  const quizTarget = items[idx];

  const camera = (
    <CameraStage
      videoRef={cam.videoRef}
      canvasRef={cam.canvasRef}
      phase={cam.phase}
      error={cam.error}
      rec={cam.rec}
      stats={cam.stats}
      lang={lang}
      flash={result?.ok === true}
      onStart={cam.start}
      showHint={false}
    />
  );

  return (
    <div className="tr">
      <header className="tr-header">
        <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
          <Logo />
          <Link to="/translate" className="btn btn-ghost">← Translator</Link>
        </div>
        <div className="seg" role="tablist" aria-label="Learning activities">
          {(["lessons", "quiz", "progress"] as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)} disabled={quizPhase === "running" && t !== "quiz"}>
              {t === "lessons" ? "Lessons" : t === "quiz" ? "Quiz" : "Progress"}
            </button>
          ))}
        </div>
        <div className="seg" role="group" aria-label="Sign language">
          <button aria-pressed={lang === "asl"} disabled={quizPhase === "running"} onClick={() => setLang("asl")} title={LANG_NAME.asl}>ASL</button>
          <button aria-pressed={lang === "isl"} disabled={quizPhase === "running"} onClick={() => setLang("isl")} title={LANG_NAME.isl}>ISL</button>
        </div>
      </header>

      {cam.serviceError && cam.phase === "running" && (
        <div className="banner" role="alert"><span>{cam.serviceError} Practice feedback resumes once the model loads.</span></div>
      )}

      <main className="tr-main">
        {tab === "lessons" && (
          <>
            <section className="side" style={{ flex: "1 1 340px" }} aria-label="Lesson">
              <div className="card lesson">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
                  <h2 className="card-title">{LANG_NAME[lang]} · letter</h2>
                  <label className="inline-check">
                    <input type="checkbox" checked={leftHanded} onChange={(e) => setLeftHanded(e.target.checked)} /> Left-handed
                  </label>
                </div>
                <div className="lesson-body">
                  <div className="big-letter">{letter}</div>
                  {pose ? (
                    <HandPose hands={pose.hands} leftHanded={leftHanded} label={`Reference hand pose for ${lang.toUpperCase()} letter ${letter}`} />
                  ) : (
                    <p className="hint">No reference pose for this letter.</p>
                  )}
                </div>
                {pose?.motion && <p className="motion-note">{pose.motion} Shown: one moment of it. The recognizer checks that moment too; it can’t follow the motion yet.</p>}
                {pose && (
                  <p className="hint" style={{ margin: 0 }}>
                    One real frame from the training data, shown as in your camera preview{lang === "isl" && pose.hands.length === 2 ? " (two hands)" : ""}. Source: {pose.source}.
                    {" "}Not yet reviewed by a fluent signer: check the shape with a teacher or a trusted dictionary too.
                  </p>
                )}
              </div>

              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <h2 className="card-title">Practice</h2>
                {cam.phase !== "running" ? (
                  <p className="hint" style={{ margin: 0 }}>Turn on the camera to practise “{letter}”.</p>
                ) : (
                  <Feedback rec={cam.rec} target={letter} />
                )}
                <AnimatePresence mode="wait">
                  {result?.ok && (
                    <motion.p key="ok" className="result ok" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                      Recognised “{letter}” in {seconds(result.ms)}.
                    </motion.p>
                  )}
                  {result && !result.ok && (
                    <motion.p key={`no-${result.seen}`} className="result warn" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                      That was read as “{result.seen}”. Compare with the pose and try again.
                    </motion.p>
                  )}
                </AnimatePresence>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <button className="btn btn-primary" onClick={nextLetter}>Next letter</button>
                  {result && <button className="btn btn-ghost" onClick={() => pick(letter)}>Try “{letter}” again</button>}
                </div>
                <p className="hint" style={{ margin: 0 }}>
                  To repeat a letter, relax your hand between tries. Feedback comes from the recognizer, which is still unreliable for
                  signers it hasn’t seen: if a shape you know well isn’t accepted, the model may be wrong, not you. Personal calibration
                  is deliberately not used here, so it can’t learn to accept a wrong shape.
                </p>
              </div>
            </section>

            <section style={{ flex: "999 1 560px", minWidth: 0, display: "flex", flexDirection: "column", gap: 16 }}>
              {camera}
              <div className="card">
                <h2 className="card-title" style={{ marginBottom: 14 }}>Letters</h2>
                <div className="letter-grid">
                  {LETTERS.map((L) => {
                    const m = mastery(stats[L]);
                    return (
                      <button key={L} className={`letter-tile m-${m}${L === letter ? " current" : ""}`} onClick={() => pick(L)}
                        aria-label={`${L}: ${m === "new" ? "not practised" : m}${L === letter ? ", selected" : ""}`}>
                        {L}
                      </button>
                    );
                  })}
                </div>
                <p className="hint">Green = good (3+ successes, 70%+) · outlined = practising · dashed = not practised yet.</p>
              </div>
            </section>
          </>
        )}

        {tab === "quiz" && (
          <>
            <section className="side" style={{ flex: "1 1 340px" }} aria-label="Quiz">
              {quizPhase === "setup" && (
                <div className="card rec-form">
                  <h2 className="card-title">Alphabet quiz · {lang.toUpperCase()}</h2>
                  <p className="hint" style={{ margin: 0 }}>Sign each letter shown within {QUIZ_SECONDS} seconds. You can reveal the pose as a hint.</p>
                  <label>
                    Letters
                    <select value={quizLen} onChange={(e) => setQuizLen(Number(e.target.value))}>
                      {[5, 10, 20, 26].map((n) => <option key={n} value={n}>{n}</option>)}
                    </select>
                  </label>
                  <label className="check">
                    <input type="checkbox" checked={adaptive} onChange={(e) => setAdaptive(e.target.checked)} />
                    <span>Focus on letters I find hard (uses your progress)</span>
                  </label>
                  <button className="btn btn-primary" onClick={startQuiz} disabled={cam.phase !== "running"}>
                    {cam.phase === "running" ? "Start quiz" : "Turn on the camera first"}
                  </button>
                </div>
              )}
              {quizPhase === "running" && quizTarget && (
                <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <h2 className="card-title">Letter {idx + 1} of {items.length}</h2>
                    <span className="hint" style={{ margin: 0 }} aria-live="off">{Math.ceil(remaining)} s</span>
                  </div>
                  <div className="bar"><div style={{ width: `${(remaining / QUIZ_SECONDS) * 100}%`, background: remaining < 5 ? "var(--warn)" : "var(--glow-cobalt)" }} /></div>
                  <div className="lesson-body">
                    <motion.div key={idx} className="big-letter" initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}>{quizTarget}</motion.div>
                    {hinted && POSES[lang][quizTarget] && (
                      <HandPose hands={POSES[lang][quizTarget].hands} leftHanded={leftHanded} size={180} label={`Hint: pose for ${quizTarget}`} />
                    )}
                  </div>
                  <Feedback rec={cam.rec} target={quizTarget} />
                  {seen && <p className="result warn" style={{ margin: 0 }}>Read as “{seen}”. Keep trying.</p>}
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <button className="btn btn-ghost" onClick={() => setHinted(true)} disabled={hinted}>Show hint</button>
                    <button className="btn btn-ghost" onClick={() => finishItem(false)}>Skip</button>
                    <button className="btn btn-ghost" onClick={() => setQuizPhase("done")}>End quiz</button>
                  </div>
                </div>
              )}
              {quizPhase === "done" && (
                <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <h2 className="card-title">Result</h2>
                  <div className="compare">
                    <div><span className="compare-num ok">{answers.filter((a) => a.correct).length}/{answers.length}</span><span>recognised</span></div>
                    <div><span className="compare-num">{answers.filter((a) => a.correct && a.hinted).length}</span><span>with a hint</span></div>
                  </div>
                  <ul className="quiz-list">
                    {answers.map((a, i) => (
                      <li key={i} className={a.correct ? "ok" : "miss"}>
                        <strong>{a.letter}</strong> {a.correct ? `✓ ${seconds(a.ms)}${a.hinted ? " · hint" : ""}` : "✗ missed"}
                      </li>
                    ))}
                  </ul>
                  <button className="btn btn-primary" onClick={() => setQuizPhase("setup")}>New quiz</button>
                </div>
              )}
            </section>
            <section style={{ flex: "999 1 560px", minWidth: 0 }}>{camera}</section>
          </>
        )}

        {tab === "progress" && (
          <section style={{ flex: 1, display: "flex", flexDirection: "column", gap: 16 }} aria-label="Progress">
            <div className="card">
              <h2 className="card-title" style={{ marginBottom: 14 }}>{LANG_NAME[lang]}: letters</h2>
              <div className="progress-grid">
                {LETTERS.map((L) => {
                  const s = stats[L];
                  const m = mastery(s);
                  return (
                    <div key={L} className={`progress-cell m-${m}`}>
                      <strong>{L}</strong>
                      <span>{s ? `${s.successes}/${s.attempts}` : "—"}</span>
                      <span>{s?.bestMs ? `best ${seconds(s.bestMs)}` : ""}</span>
                    </div>
                  );
                })}
              </div>
              <p className="hint">Successes / attempts. An attempt ends when the target is recognised or another letter is accepted instead.</p>
            </div>
            <div className="card">
              <h2 className="card-title" style={{ marginBottom: 10 }}>Recent quizzes</h2>
              {progress.quizzes.length === 0 ? (
                <p className="hint" style={{ margin: 0 }}>No quizzes yet.</p>
              ) : (
                <ul className="quiz-list">
                  {progress.quizzes.map((q, i) => (
                    <li key={i}>
                      <strong>{q.lang.toUpperCase()}</strong> {q.correct}/{q.total}{q.hinted ? ` (${q.hinted} with hint)` : ""} · {seconds(q.ms)} ·{" "}
                      {new Date(q.at).toLocaleDateString()}
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <button className="btn btn-ghost" onClick={resetProgress} onBlur={() => setConfirmReset(false)}>
                {confirmReset ? "Press again to reset all progress" : "Reset progress"}
              </button>
              <span className="hint" style={{ margin: 0 }}>Progress is stored only in this browser.</span>
            </div>
          </section>
        )}
      </main>

      <div className="sr-only" aria-live="polite">{announce}</div>
    </div>
  );
}
