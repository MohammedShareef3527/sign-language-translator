import { useEffect, useMemo, useState } from "react";
import { HandPose } from "./HandPose";
import type { RecFrame } from "../lib/sequence";

/**
 * Plays a recorded landmark sequence back at its real timing, in a loop. One fixed frame of
 * reference for the whole take (not re-centred per frame), so movement stays visible.
 */
export function SequenceReplay({ frames, label, size = 260 }: { frames: RecFrame[]; label: string; size?: number }) {
  const { disp, t0, dur } = useMemo(() => {
    const pts = frames.flatMap((f) => f.hands.flat());
    if (!pts.length) return { disp: [] as number[][][][], t0: 0, dur: 0 };
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2;
    const cy = (Math.max(...ys) + Math.min(...ys)) / 2;
    const s = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 || 1;
    return {
      disp: frames.map((f) => f.hands.map((h) => h.map((p) => [(p[0] - cx) / s, (p[1] - cy) / s]))),
      t0: frames[0].t,
      dur: frames[frames.length - 1].t - frames[0].t,
    };
  }, [frames]);

  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(true);
  const reduced = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

  useEffect(() => {
    if (!playing || reduced || dur <= 0) return;
    let raf = 0;
    const start = performance.now();
    const tick = () => {
      const t = t0 + ((performance.now() - start) % (dur + 600)); // short pause at the end of each loop
      let k = frames.findIndex((f) => f.t > t) - 1;
      if (k < 0) k = frames.length - 1;
      setI(k);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, reduced, dur, t0, frames]);

  if (!disp.length) return <div className="replay-empty">No hand was tracked in this recording.</div>;
  const hands = disp[i] ?? [];
  return (
    <div className="replay">
      <div style={{ position: "relative" }}>
        <HandPose hands={hands} size={size} label={`Replay of your ${label} recording`} />
        {hands.length === 0 && <span className="replay-gap">no hand</span>}
      </div>
      <div className="replay-controls">
        <button className="btn btn-ghost" onClick={() => setPlaying((p) => !p)} disabled={reduced}>{playing && !reduced ? "Pause" : "Play"}</button>
        <input
          type="range"
          min={0}
          max={frames.length - 1}
          value={i}
          onChange={(e) => {
            setPlaying(false);
            setI(Number(e.target.value));
          }}
          aria-label="Frame"
        />
        <span className="hint" style={{ margin: 0 }}>{((frames[i].t - t0) / 1000).toFixed(2)} s</span>
      </div>
    </div>
  );
}
