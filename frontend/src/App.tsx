import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { MotionConfig } from "motion/react";

// Route-level code splitting: the translator never downloads landing-page visuals and vice versa.
const Landing = lazy(() => import("./pages/Landing"));
const Translate = lazy(() => import("./pages/Translate"));
const RecordPage = lazy(() => import("./pages/Record"));
const CalibratePage = lazy(() => import("./pages/Calibrate"));
const LearnPage = lazy(() => import("./pages/Learn"));
const RecordSequencesPage = lazy(() => import("./pages/RecordSequences"));

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Suspense fallback={<div className="route-loading" role="status">Loading…</div>}>
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/translate" element={<Translate />} />
            <Route path="/record" element={<RecordPage />} />
            <Route path="/record/sequences" element={<RecordSequencesPage />} />
            <Route path="/calibrate" element={<CalibratePage />} />
            <Route path="/learn" element={<LearnPage />} />
            <Route path="*" element={<Landing />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </MotionConfig>
  );
}
