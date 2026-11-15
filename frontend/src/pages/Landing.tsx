import { Link } from "react-router-dom";
import { Logo } from "../components/Logo";

/**
 * Interim landing page (step 1). The animated "Paper Sky" hero replaces the hero section in step 3;
 * the honest scope section stays.
 */
export default function Landing() {
  return (
    <div className="landing">
      <nav className="landing-nav">
        <Logo />
        <Link to="/translate" className="btn btn-primary">Open translator</Link>
      </nav>
      <header className="landing-hero">
        <h1>Sign a letter.<br />See it as text.</h1>
        <p>Bridging communication through intelligent sign recognition.</p>
        <Link to="/translate" className="btn btn-primary landing-cta">Start translating</Link>
      </header>
      <section className="landing-scope" aria-label="What Signa can do">
        <div>
          <h2>What it can do today</h2>
          <ul>
            <li>Fingerspelled letters A–Z in American Sign Language (one hand)</li>
            <li>Fingerspelled letters A–Z in Indian Sign Language (one or two hands)</li>
            <li>Speech output, and voice replies shown as text</li>
          </ul>
        </div>
        <div className="muted-card">
          <h2>Not yet</h2>
          <ul>
            <li>Whole-word signs and natural, continuous signing</li>
            <li>Facial grammar and body movement</li>
            <li>J and Z are read from a single moment of their motion</li>
          </ul>
        </div>
      </section>
      <footer className="landing-footer">Camera video never leaves your browser. Only hand-point coordinates are used for recognition.</footer>
    </div>
  );
}
