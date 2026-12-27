import { useEffect, useRef, useState } from "react";
import { canListen, listen, type Listener } from "../lib/speech";

const ERRORS: Record<string, string> = {
  "not-allowed": "Microphone access was blocked. Allow it in the address bar to use voice replies.",
  "no-speech": "Didn’t catch anything — tap the mic and try again.",
  network: "Your browser’s speech service is unreachable (it needs an internet connection).",
};

/** Lets a hearing person reply by voice; their words are shown as text for the signer. */
export function VoiceReply({ locale }: { locale: string }) {
  const [listening, setListening] = useState(false);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<Listener | null>(null);

  useEffect(() => () => ref.current?.stop(), []);

  const toggle = () => {
    if (listening) {
      ref.current?.stop();
      return;
    }
    setError(null);
    setText("");
    ref.current = listen(
      locale,
      (t) => setText(t),
      (err) => {
        setListening(false);
        if (err && err !== "aborted") setError(ERRORS[err] ?? `Speech recognition error: ${err}`);
      },
    );
    setListening(Boolean(ref.current));
  };

  return (
    <div className="card">
      <h2 className="card-title">Reply by voice</h2>
      <div className="voice">
        <button
          className="mic"
          onClick={toggle}
          disabled={!canListen}
          aria-pressed={listening}
          aria-label={listening ? "Stop listening" : "Start listening"}
        >
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
            <rect x="9" y="3" width="6" height="11" rx="3" />
            <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
          </svg>
        </button>
        <div aria-live="polite" style={{ minWidth: 0 }}>
          {!canListen ? (
            <p className="muted">Voice input isn’t supported in this browser. It works in Chrome and Edge.</p>
          ) : error ? (
            <p className="muted" role="alert">{error}</p>
          ) : text ? (
            <p>“{text}”</p>
          ) : (
            <p className="muted">{listening ? "Listening…" : "Tap the mic and speak — your words appear here for the signer."}</p>
          )}
        </div>
      </div>
    </div>
  );
}
