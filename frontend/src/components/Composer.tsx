import { motion } from "motion/react";
import { canSpeak } from "../lib/speech";

interface Props {
  text: string;
  /** Dictionary words the model also found plausible for the word being signed (tap to use). */
  suggestions?: string[];
  onSuggestion?: (word: string) => void;
  langLabel: string;
  onSpace: () => void;
  onDelete: () => void;
  onClear: () => void;
  onSpeak: () => void;
  onCopy: () => void;
}

export function Composer({ text, suggestions = [], onSuggestion, langLabel, onSpace, onDelete, onClear, onSpeak, onCopy }: Props) {
  const empty = text.length === 0;
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h2 className="card-title">Your text</h2>
        <span style={{ fontSize: 13, color: "var(--night-muted)" }}>{langLabel}</span>
      </div>
      <div className="composer-text" aria-live="off">
        {empty ? (
          <span className="placeholder">Letters you sign appear here.</span>
        ) : (
          text.split("").map((ch, i) => (
            <motion.span
              key={`${i}-${ch}`}
              initial={{ opacity: 0, y: -14, scale: 1.35, color: "#3DDC97" }}
              animate={{ opacity: 1, y: 0, scale: 1, color: "#F1F2F4" }}
              transition={{ type: "spring", stiffness: 420, damping: 26, color: { duration: 0.9 } }}
              style={{ display: "inline-block", whiteSpace: "pre" }}
            >
              {ch}
            </motion.span>
          ))
        )}
        <span className="caret" aria-hidden="true" />
      </div>
      <span className="sr-only">Current text: {text || "empty"}</span>
      {suggestions.length > 0 && onSuggestion && (
        <div className="suggest" role="group" aria-label="Did you mean">
          <span className="suggest-label">Did you mean</span>
          {suggestions.map((w) => (
            <button key={w} className="suggest-btn" onClick={() => onSuggestion(w)}>{w}</button>
          ))}
        </div>
      )}
      <div className="grid3">
        <button className="btn btn-ghost" onClick={onSpace} disabled={empty || text.endsWith(" ")}>Space</button>
        <button className="btn btn-ghost" onClick={onDelete} disabled={empty}>Delete</button>
        <button className="btn btn-ghost" onClick={onClear} disabled={empty}>Clear</button>
      </div>
      <div className="grid2">
        <button className="btn btn-primary" onClick={onSpeak} disabled={empty || !canSpeak} title={canSpeak ? "" : "Speech output is not supported in this browser"}>Speak</button>
        <button className="btn btn-ink" onClick={onCopy} disabled={empty}>Copy</button>
      </div>
      <p className="hint">
        Keys: <span className="kbd">Space</span> <span className="kbd">Backspace</span> <span className="kbd">S</span> speak <span className="kbd">C</span> copy · Clear saves the text to History.
      </p>
    </div>
  );
}
