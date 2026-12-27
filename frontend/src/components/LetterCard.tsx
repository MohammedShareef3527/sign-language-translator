import { AnimatePresence, motion } from "motion/react";
import { DEFAULT_OPTIONS, type RecognizerState } from "../lib/recognizer";

export function LetterCard({ rec, pulseKey }: { rec: RecognizerState; pulseKey: number }) {
  const thr = DEFAULT_OPTIONS.threshold;
  const pct = rec.top ? Math.round(rec.top.p * 100) : 0;
  const confident = rec.status === "holding" || rec.status === "locked";

  let badge;
  if (rec.status === "nohand") badge = <span className="badge badge-idle">No hand</span>;
  else if (rec.status === "unsure") badge = <span className="badge badge-warn">Unsure · {pct}% · not added</span>;
  else if (rec.status === "locked") badge = <span className="badge badge-ok">Added · {pct}%</span>;
  else badge = <span className="badge badge-ok">Confident · {pct}%</span>;

  const letterClass = rec.status === "nohand" ? "big-letter dim" : rec.status === "unsure" ? "big-letter unsure" : "big-letter";

  return (
    <div className="card letter-card">
      <AnimatePresence>
        {pulseKey > 0 && (
          <motion.div
            key={pulseKey}
            className="pulse-ring"
            initial={{ opacity: 0.9, scale: 1 }}
            animate={{ opacity: 0, scale: 1.04 }}
            transition={{ duration: 0.6, ease: "easeOut" }}
          />
        )}
      </AnimatePresence>
      <div className={letterClass} aria-hidden="true">{rec.top && rec.status !== "nohand" ? rec.top.label : "–"}</div>
      <div className="letter-meta">
        {badge}
        <div className="conf" role="meter" aria-label="Confidence" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
          <div style={{ width: `${pct}%`, background: confident ? "var(--ok)" : "var(--warn)" }} />
          <span className="tick" style={{ left: `${thr * 100}%` }} title="Acceptance threshold" />
        </div>
        <div className="conf-legend">
          <span>{rec.top ? `${pct}%` : "—"} · needs {Math.round(thr * 100)}%</span>
          {rec.alternatives.length > 0 && (
            <span>Also: {rec.alternatives.map((a) => `${a.label} ${Math.round(a.p * 100)}%`).join(" · ")}</span>
          )}
        </div>
      </div>
    </div>
  );
}
