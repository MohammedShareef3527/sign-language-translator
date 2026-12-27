import type { RefObject } from "react";
import type { Lang } from "../lib/api";
import type { RecognizerState } from "../lib/recognizer";
import type { CameraPhase, Stats } from "../hooks/useSignRecognition";

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  phase: CameraPhase;
  error: string | null;
  rec: RecognizerState;
  stats: Stats;
  lang: Lang;
  flash: boolean;
  onStart: () => void;
  showHint?: boolean;
}

function hintFor(rec: RecognizerState, lang: Lang) {
  switch (rec.status) {
    case "nohand":
      return { text: lang === "isl" ? "Show your hand — keep both hands in view for two-handed letters" : "Show one hand inside the frame", right: "" };
    case "unsure":
      return { text: "Not sure yet — try adjusting your hand", right: rec.top ? `${rec.top.label}? ${Math.round(rec.top.p * 100)}%` : "" };
    case "holding":
      return { text: `Hold steady to add “${rec.top!.label}”`, right: `${Math.round(rec.holdProgress * 100)}%` };
    case "locked":
      return { text: `Added “${rec.top!.label}”`, right: "Relax your hand to repeat it" };
  }
}

export function CameraStage({ videoRef, canvasRef, phase, error, rec, stats, lang, flash, onStart, showHint = true }: Props) {
  const running = phase === "running";
  const hint = hintFor(rec, lang);
  const progress = rec.status === "holding" ? rec.holdProgress : rec.status === "locked" ? 1 : 0;

  return (
    <section className={`stage${flash ? " flash" : ""}`} aria-label="Camera">
      <video ref={videoRef} playsInline muted aria-hidden="true" style={{ visibility: running ? "visible" : "hidden" }} />
      <canvas ref={canvasRef} aria-hidden="true" />

      {running && (
        <>
          <div className="stage-chips">
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <span className="chip"><span className="dot" />Camera on · {stats.fps} fps</span>
              <span className="chip">{lang.toUpperCase()} · {stats.hands} {stats.hands === 1 ? "hand" : "hands"}</span>
            </div>
            {stats.roundTripMs > 0 && <span className="chip">Recognition {stats.roundTripMs} ms</span>}
          </div>
          {showHint && (
            <div className="stage-hint" aria-hidden="true">
              <div className="stage-hint-row"><span>{hint.text}</span><span>{hint.right}</span></div>
              <div className="bar"><div style={{ width: `${progress * 100}%`, background: rec.status === "locked" ? "var(--ok)" : "var(--glow-cobalt)" }} /></div>
            </div>
          )}
        </>
      )}

      {phase === "idle" && (
        <div className="stage-center">
          <h2>Signa needs your camera</h2>
          <p>Video is processed in this browser tab and is never uploaded. Only hand-point coordinates are used to recognise letters.</p>
          <button className="btn btn-primary" onClick={onStart}>Allow camera</button>
        </div>
      )}
      {phase === "loading" && (
        <div className="stage-center" role="status">
          <div className="spinner" />
          <p>Starting camera and loading the hand tracker…</p>
        </div>
      )}
      {phase === "denied" && (
        <div className="stage-center" role="alert">
          <h2>We can’t reach your camera</h2>
          <ol>
            <li>Click the camera icon in the address bar and choose Allow.</li>
            <li>Close other apps that are using the camera.</li>
          </ol>
          <button className="btn btn-ghost" onClick={onStart}>Try again</button>
        </div>
      )}
      {phase === "nocamera" && (
        <div className="stage-center" role="alert">
          <h2>No camera found</h2>
          <p>Connect a webcam, then try again.</p>
          <button className="btn btn-ghost" onClick={onStart}>Try again</button>
        </div>
      )}
      {phase === "error" && (
        <div className="stage-center" role="alert">
          <h2>Something went wrong</h2>
          <p>{error}</p>
          <button className="btn btn-ghost" onClick={onStart}>Try again</button>
        </div>
      )}
    </section>
  );
}
