import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "motion/react";
import { LogoMark } from "../components/Logo";
import heroPoses from "./landing/heroPoses.json";
import type { SkyHandle } from "./landing/paperSky";

const POSES = Object.entries(heroPoses.poses).map(([label, p]) => ({ label, points: p.points }));
const SPELL = POSES.map((p) => p.label);

function supportsWebGL() {
  try {
    const c = document.createElement("canvas");
    return Boolean(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

const reveal = {
  initial: { opacity: 0, y: 28 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, margin: "-80px" },
  transition: { duration: 0.7, ease: [0.22, 1, 0.36, 1] as const },
};

export default function Landing() {
  const heroRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [letter, setLetter] = useState(SPELL[0]);
  const [skyReady, setSkyReady] = useState(false);

  // Lazy-load the WebGL scene after first paint; the CSS-painted sky shows until then
  // (and remains as the static fallback without WebGL).
  useEffect(() => {
    if (!canvasRef.current || !heroRef.current || !supportsWebGL()) return;
    let handle: SkyHandle | null = null;
    let cancelled = false;
    let io: IntersectionObserver | null = null;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const nav = navigator as Navigator & { deviceMemory?: number };
    const lowPower = (nav.hardwareConcurrency ?? 8) <= 4 || (nav.deviceMemory ?? 8) <= 4 || window.matchMedia("(pointer: coarse)").matches;
    import("./landing/paperSky").then(({ createPaperSky }) => {
      if (cancelled || !canvasRef.current) return;
      try {
        handle = createPaperSky(canvasRef.current, { poses: POSES, reducedMotion, lowPower, onLetter: setLetter });
        setSkyReady(true);
        io = new IntersectionObserver(([e]) => handle?.setActive(e.isIntersecting), { threshold: 0.01 });
        io.observe(heroRef.current!);
      } catch {
        /* WebGL context failed: keep the CSS sky */
      }
    });
    return () => {
      cancelled = true;
      io?.disconnect();
      handle?.dispose();
    };
  }, []);

  // DOM hills parallax (cheap CSS transforms, pointer only).
  useEffect(() => {
    const hero = heroRef.current;
    if (!hero || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    const onMove = (e: PointerEvent) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        hero.style.setProperty("--px", ((e.clientX / window.innerWidth) - 0.5).toFixed(3));
      });
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", onMove);
      cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div className="landing">
      <section ref={heroRef} className={`hero${skyReady ? " sky-ready" : ""}`}>
        <canvas ref={canvasRef} className="hero-canvas" aria-hidden="true" />
        <svg className="hills" viewBox="0 0 1440 360" preserveAspectRatio="none" aria-hidden="true">
          <path className="hill hill-far" d="M0 140 C 220 80 380 130 560 100 S 900 50 1080 90 S 1340 80 1440 60 L1440 360 L0 360 Z" fill="#B9C2EC" />
          <path className="hill hill-mid" d="M0 200 C 260 160 420 200 640 175 S 1000 140 1200 180 S 1380 175 1440 168 L1440 360 L0 360 Z" fill="#DAD6E5" />
          <g className="hill hill-near">
            <path d="M0 270 C 300 240 520 262 760 250 S 1160 228 1440 250 L1440 360 L0 360 Z" fill="#F5F4EF" />
            {/* A small original figure on the ridge, signing toward the sky. */}
            <g transform="translate(1150 232)" fill="#15171C">
              <circle cx="0" cy="-30" r="5.5" />
              <path d="M-5.5 -23 L5.5 -23 L7 0 L-7 0 Z" />
              <path d="M4.5 -21 L15 -39 L18 -37.5 L8 -18.5 Z" />
              <rect x="-5.5" y="0" width="3.6" height="15" />
              <rect x="1.9" y="0" width="3.6" height="15" />
            </g>
          </g>
        </svg>

        <nav className="hero-nav">
          <Link to="/" className="logo logo-light" aria-label="Signa home"><LogoMark /> Signa</Link>
          <div className="hero-links">
            <a href="#how">How it works</a>
            <a href="#scope">What it can do</a>
            <Link to="/translate" className="btn-glass">Open translator</Link>
          </div>
        </nav>

        <div className="hero-copy">
          <motion.span className="eyebrow" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1, duration: 0.6 }}>
            ASL &amp; ISL fingerspelling · runs in your browser
          </motion.span>
          <motion.h1 initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2, duration: 0.8, ease: [0.22, 1, 0.36, 1] }}>
            Sign a letter.<br />See it as text.
          </motion.h1>
          <motion.p initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.4, duration: 0.7 }}>
            Bridging communication through intelligent sign recognition.
          </motion.p>
          <motion.div className="hero-ctas" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.55, duration: 0.7 }}>
            <Link to="/translate" className="cta-primary">
              <span>Start translating</span>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
            </Link>
            <a href="#how" className="cta-secondary">See how it works</a>
          </motion.div>
        </div>

        <div className="spell" aria-label={`The hand is fingerspelling ${SPELL.join("-")}`}>
          <div className="spell-letters">
            {SPELL.map((L, i) => (
              <span key={i} className={L === letter ? "on" : ""}>{L}</span>
            ))}
          </div>
          <span className="spell-note">Real recorded hand poses · ASL</span>
        </div>
      </section>

      <main className="paper">
        <section id="how" className="section">
          <motion.h2 {...reveal}>How it works</motion.h2>
          <div className="steps">
            {[
              ["01", "Allow your camera", "Choose ASL or ISL. Your hand is tracked as 21 points per hand, right on your device."],
              ["02", "Hold each letter", "Keep a letter steady for a moment. When Signa is confident, the letter is added to your text."],
              ["03", "Read, copy or speak", "Add spaces, fix mistakes, then copy the text or have it read aloud. A hearing partner can reply by voice."],
            ].map(([n, t, d], i) => (
              <motion.article key={n} className="step" {...reveal} transition={{ ...reveal.transition, delay: i * 0.1 }}>
                <span className="step-n">{n}</span>
                <h3>{t}</h3>
                <p>{d}</p>
              </motion.article>
            ))}
          </div>
        </section>

        <section id="scope" className="section scope">
          <motion.div className="scope-card" {...reveal}>
            <h2>What it can do today</h2>
            <ul>
              <li>Fingerspelled letters A–Z in American Sign Language (one hand)</li>
              <li>Fingerspelled letters A–Z in Indian Sign Language (one or two hands)</li>
              <li>Shows its confidence for every letter, and never adds a letter it is unsure of</li>
              <li>Speech output, and voice replies shown as text</li>
            </ul>
          </motion.div>
          <motion.div className="scope-card muted" {...reveal} transition={{ ...reveal.transition, delay: 0.1 }}>
            <h2>Not yet</h2>
            <ul>
              <li>Whole-word signs and natural, continuous signing</li>
              <li>Facial grammar and body movement</li>
              <li>J and Z are read from a single moment of their motion</li>
              <li>Accuracy for new signers is still being measured</li>
            </ul>
          </motion.div>
        </section>

        <motion.section className="cta-band" {...reveal}>
          <h2>Ready when your hands are.</h2>
          <Link to="/translate" className="cta-primary dark">
            <span>Start translating</span>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
          </Link>
        </motion.section>

        <footer className="footer">
          <span>Camera video never leaves your browser. Only hand-point coordinates are used for recognition.</span>
          <span>Data: ASL-NOW (MIT) · VIIT ISL dataset (CC BY 4.0) · MediaPipe (Apache 2.0)</span>
        </footer>
      </main>
    </div>
  );
}
