import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, predict, type Lang } from "../lib/api";
import type { HandLandmarker } from "@mediapipe/tasks-vision";
import { CameraSession, openCamera } from "../lib/cameraSession";
import { HAND_CONNECTIONS, loadHandLandmarker, type Landmark } from "../lib/handTracker";
import { Recognizer, type Guess, type RecognizerState } from "../lib/recognizer";

export type CameraPhase = "idle" | "loading" | "running" | "denied" | "nocamera" | "error";

export interface Stats {
  fps: number;          // hand-tracking frames processed per second
  roundTripMs: number;  // landmarks -> prediction round trip
  hands: number;
}

const IDLE_STATE: RecognizerState = { status: "nohand", top: null, alternatives: [], ranked: [], holdProgress: 0, accepted: null };

const STATUS_COLOR: Record<RecognizerState["status"], string> = {
  nohand: "#8EA2FF",
  unsure: "#F0A54A",
  holding: "#8EA2FF",
  locked: "#3DDC97",
};

function drawHands(canvas: HTMLCanvasElement, video: HTMLVideoElement, hands: Landmark[][], color: string) {
  const w = video.videoWidth, h = video.videoHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  const scale = Math.max(1.5, w / 640);
  for (const hand of hands) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5 * scale;
    ctx.lineCap = "round";
    ctx.globalAlpha = 0.9;
    ctx.beginPath();
    for (const { start, end } of HAND_CONNECTIONS) {
      ctx.moveTo(hand[start].x * w, hand[start].y * h);
      ctx.lineTo(hand[end].x * w, hand[end].y * h);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    for (const p of hand) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 3.6 * scale, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();
      ctx.lineWidth = 1.5 * scale;
      ctx.strokeStyle = "#0E1013";
      ctx.stroke();
    }
  }
}

interface Options {
  lang: Lang;
  /** Run the letter classifier (translator). Recording mode only needs landmarks. */
  classify?: boolean;
  /** `ranked`: the smoothed probabilities of every class when the letter was accepted. */
  onAccept?: (letter: string, ranked: Guess[]) => void;
  /** Every processed frame, including ones with no hand. `t` is performance.now() for the frame;
   *  `handedness` is MediaPipe's Left/Right label per hand (as MediaPipe reports it, unverified). */
  onFrame?: (hands: Landmark[][], t: number, handedness: ("Left" | "Right")[]) => void;
  /** Adjust the shared model's probabilities for this frame before smoothing (personal calibration). */
  adjust?: (hands: Landmark[][], classes: string[], probs: number[]) => number[];
}

export function useSignRecognition({ lang, classify = true, onAccept, onFrame, adjust }: Options) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [phase, setPhase] = useState<CameraPhase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [serviceError, setServiceError] = useState<string | null>(null);
  const [rec, setRec] = useState<RecognizerState>(IDLE_STATE);
  const [stats, setStats] = useState<Stats>({ fps: 0, roundTripMs: 0, hands: 0 });

  // Mutable loop state lives in refs so the animation loop never re-subscribes.
  const langRef = useRef(lang);
  const recognizer = useRef(new Recognizer());
  const statusRef = useRef<RecognizerState["status"]>("nohand");
  const callbacks = useRef({ onAccept, onFrame, adjust });
  callbacks.current = { onAccept, onFrame, adjust };
  // Owns the camera stream; stale starts (page left, model failed) never leave the camera on.
  const session = useRef(new CameraSession<MediaStream>());
  const rafRef = useRef<number | null>(null);

  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const handsFor = (l: Lang): 1 | 2 => (l === "isl" ? 2 : 1);

  useEffect(() => {
    langRef.current = lang;
    recognizer.current.reset();
    setRec(IDLE_STATE);
    // Swap to the tracker configured for this language's hand count (cached after first load).
    if (session.current.active) {
      loadHandLandmarker(handsFor(lang))
        .then((lm) => {
          if (langRef.current === lang) landmarkerRef.current = lm;
        })
        .catch((e) => setError((e as Error).message));
    }
  }, [lang]);

  const stop = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    session.current.end();
  }, []);

  const start = useCallback(async () => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    const id = session.current.begin();
    setError(null);
    setPhase("loading");
    let stream: MediaStream;
    try {
      const opened = await openCamera(
        session.current,
        id,
        () => loadHandLandmarker(handsFor(langRef.current)),
        () => navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        }),
      );
      if (!opened) return; // stopped or unmounted while loading: the stream is already stopped
      landmarkerRef.current = opened.model;
      stream = opened.stream;
    } catch (e) {
      const name = (e as Error).name;
      if (name === "NotAllowedError" || name === "SecurityError") setPhase("denied");
      else if (name === "NotFoundError" || name === "OverconstrainedError") setPhase("nocamera");
      else {
        setPhase("error");
        setError((e as Error).message || "The hand tracker could not be loaded.");
      }
      return;
    }
    const video = videoRef.current;
    if (!video) {
      session.current.end();
      return;
    }
    video.srcObject = stream;
    await video.play().catch(() => undefined);
    if (!session.current.isCurrent(id)) return; // stopped while the video was starting
    setPhase("running");

    let lastVideoTime = -1;
    let inFlight = false;
    let frames = 0;
    let fpsWindowStart = performance.now();
    let lastRoundTrip = 0;
    let retryAt = 0;

    const loop = () => {
      rafRef.current = requestAnimationFrame(loop);
      if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
      lastVideoTime = video.currentTime;
      const landmarker = landmarkerRef.current;
      if (!landmarker) return;
      const now = performance.now();
      const result = landmarker.detectForVideo(video, now);
      const hands = result.landmarks as Landmark[][];
      frames++;
      if (now - fpsWindowStart >= 1000) {
        const fps = Math.round((frames * 1000) / (now - fpsWindowStart));
        setStats({ fps, roundTripMs: lastRoundTrip, hands: hands.length });
        frames = 0;
        fpsWindowStart = now;
      }
      if (canvasRef.current) drawHands(canvasRef.current, video, hands, STATUS_COLOR[statusRef.current]);
      if (callbacks.current.onFrame) {
        const handedness = (result.handedness ?? []).map((c) => (c[0]?.categoryName === "Left" ? "Left" : "Right") as "Left" | "Right");
        callbacks.current.onFrame(hands, now, handedness);
      }
      if (!classify) return;

      if (hands.length === 0) {
        const s = recognizer.current.update(null, null, now);
        statusRef.current = s.status;
        setRec(s);
        return;
      }
      if (inFlight || now < retryAt) return; // never queue requests: always classify the freshest frame
      inFlight = true;
      const sentLang = langRef.current;
      const t0 = performance.now();
      predict(sentLang, hands)
        .then((p) => {
          lastRoundTrip = Math.round(performance.now() - t0);
          setServiceError(null);
          if (sentLang !== langRef.current) return; // language switched mid-request
          const fix = callbacks.current.adjust;
          const probs = fix ? fix(hands, p.classes, p.probs) : p.probs;
          const s = recognizer.current.update(p.classes, probs, performance.now());
          statusRef.current = s.status;
          setRec(s);
          if (s.accepted) callbacks.current.onAccept?.(s.accepted, s.ranked);
        })
        .catch((e) => {
          retryAt = performance.now() + 1500; // back off instead of retrying every frame
          setServiceError(e instanceof ApiError ? e.message : "Recognition failed.");
        })
        .finally(() => {
          inFlight = false;
        });
    };
    rafRef.current = requestAnimationFrame(loop);
  }, [classify]);

  useEffect(() => stop, [stop]);

  return { videoRef, canvasRef, phase, error, serviceError, rec, stats, start, stop };
}
