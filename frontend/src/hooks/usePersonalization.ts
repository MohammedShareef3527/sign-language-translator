import { useCallback, useEffect, useMemo, useState } from "react";
import { modelInfo, type Lang, type ModelInfo } from "../lib/api";
import type { Landmark } from "../lib/handTracker";
import { featurize, type FeatureVersion, type Hand } from "../lib/features";
import { personalProbs } from "../lib/personalize";
import { buildCalibration, loadCalibration, sampleCount, type CalibrationData } from "../lib/calibrationStore";

const SUPPORTED: FeatureVersion[] = ["single_hand_v1", "two_hand_v1"];
const prefKey = (lang: Lang) => `signa.personal.${lang}`;

export const toHands = (hands: Landmark[][]): Hand[] => hands.map((h) => h.map((p) => [p.x, p.y, p.z] as [number, number, number]));

export const modelKeyOf = (lang: Lang, m: ModelInfo) => `${lang}:${m.model}:${m.feature_version}:${m.classes.join("")}`;

function readPref(lang: Lang): boolean {
  try {
    return localStorage.getItem(prefKey(lang)) !== "off";
  } catch {
    return true;
  }
}

/**
 * The user's personal calibration for one language: loads it from this browser, reports whether it is
 * usable with the served model, and provides the `adjust` step for useSignRecognition.
 */
export function usePersonalization(lang: Lang) {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [data, setData] = useState<CalibrationData | null>(() => loadCalibration(lang));
  const [enabled, setEnabledState] = useState(() => readPref(lang));

  useEffect(() => {
    setData(loadCalibration(lang));
    setEnabledState(readPref(lang));
    let live = true;
    modelInfo().then((m) => live && setInfo(m[lang])).catch(() => live && setInfo(null));
    return () => {
      live = false;
    };
  }, [lang]);

  const version = info && SUPPORTED.includes(info.feature_version as FeatureVersion) ? (info.feature_version as FeatureVersion) : null;
  const calibration = useMemo(() => (version ? buildCalibration(data, version) : null), [data, version]);
  const count = sampleCount(data);
  const letters = data ? Object.values(data.samples).filter((s) => s.length > 0).length : 0;
  const active = enabled && calibration !== null;

  const setEnabled = useCallback((on: boolean) => {
    setEnabledState(on);
    try {
      localStorage.setItem(prefKey(lang), on ? "on" : "off");
    } catch {
      /* ignore */
    }
  }, [lang]);

  const adjust = useCallback(
    (hands: Landmark[][], classes: string[], probs: number[]) => {
      if (!active || !version || !calibration) return probs;
      return personalProbs(featurize(version, toHands(hands)), probs, classes, calibration);
    },
    [active, version, calibration],
  );

  return {
    info,
    version,
    data,
    setData,
    count,
    letters,
    enabled,
    setEnabled,
    active,
    /** Set when the served model uses features the browser cannot compute yet. */
    unsupported: info !== null && version === null,
    adjust,
    reload: () => setData(loadCalibration(lang)),
  };
}
