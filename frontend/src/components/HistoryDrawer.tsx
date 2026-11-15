import { useEffect, useRef } from "react";
import { AnimatePresence, motion } from "motion/react";
import type { HistoryItem } from "../lib/history";

interface Props {
  open: boolean;
  items: HistoryItem[];
  onClose: () => void;
  onSpeak: (t: string) => void;
  onCopy: (t: string) => void;
  onRestore: (item: HistoryItem) => void;
  onDelete: (id: string) => void;
}

export function HistoryDrawer({ open, items, onClose, onSpeak, onCopy, onRestore, onDelete }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="drawer-backdrop" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
          <motion.aside
            className="drawer"
            role="dialog"
            aria-modal="true"
            aria-label="History"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 38 }}
          >
            <div className="drawer-head">
              <h2>History</h2>
              <button ref={closeRef} className="btn btn-ghost" onClick={onClose}>Close</button>
            </div>
            {items.length === 0 ? (
              <p className="empty">No saved phrases yet. When you clear your text, it’s kept here in this browser.</p>
            ) : (
              <ul className="drawer-list">
                {items.map((it) => (
                  <li key={it.id} className="drawer-item">
                    <div className="drawer-item-text">{it.text}</div>
                    <div className="drawer-item-meta">
                      <span>{it.lang.toUpperCase()} · {new Date(it.at).toLocaleString()}</span>
                      <div className="drawer-item-actions">
                        <button className="btn btn-ghost" onClick={() => onRestore(it)}>Use</button>
                        <button className="btn btn-ghost" onClick={() => onSpeak(it.text)}>Speak</button>
                        <button className="btn btn-ghost" onClick={() => onCopy(it.text)}>Copy</button>
                        <button className="btn btn-ghost" onClick={() => onDelete(it.id)} aria-label={`Delete “${it.text}”`}>Delete</button>
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
