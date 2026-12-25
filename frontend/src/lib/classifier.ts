/**
 * In-browser letter classifier: the same scikit-learn models the backend serves, exported by
 * scripts/export_browser_models.py ("signa.classifier/1": StandardScaler + dense layers, float32).
 * classifier.test.ts checks the output against predict_proba (tests/fixtures/classifier_parity.json).
 */
import { featurize, type FeatureVersion, type Hand } from "./features.ts";

export const CLASSIFIER_FORMAT = "signa.classifier/1";

interface Tensor { shape: number[]; data: string }
interface LayerDoc { W: Tensor; b: Tensor; activation: "relu" | "identity" | "softmax" }

export interface ClassifierDoc {
  format: string;
  feature_version: FeatureVersion;
  classes: string[];
  scaler: { mean: Tensor; scale: Tensor };
  layers: LayerDoc[];
  source: { file: string; sha256: string };
  metadata: Record<string, unknown>;
}

interface Layer { W: Float32Array; b: Float32Array; inDim: number; outDim: number; activation: LayerDoc["activation"] }

function decode(t: Tensor): Float32Array {
  const bin = atob(t.data);
  const view = new DataView(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) view.setUint8(i, bin.charCodeAt(i));
  const n = t.shape.reduce((a, b) => a * b, 1);
  if (n * 4 !== bin.length) throw new Error(`classifier tensor: expected ${n} values, got ${bin.length / 4}`);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

export class Classifier {
  readonly classes: string[];
  readonly featureVersion: FeatureVersion;
  readonly metadata: Record<string, unknown>;
  private readonly mean: Float32Array;
  private readonly scale: Float32Array;
  private readonly layers: Layer[];

  constructor(doc: ClassifierDoc) {
    if (doc.format !== CLASSIFIER_FORMAT) throw new Error(`unsupported classifier format ${doc.format}`);
    this.classes = doc.classes;
    this.featureVersion = doc.feature_version;
    this.metadata = doc.metadata;
    this.mean = decode(doc.scaler.mean);
    this.scale = decode(doc.scaler.scale);
    let dim = this.mean.length;
    this.layers = doc.layers.map((l) => {
      const [inDim, outDim] = l.W.shape;
      if (inDim !== dim) throw new Error(`classifier layer expects ${inDim} inputs, previous layer gives ${dim}`);
      dim = outDim;
      return { W: decode(l.W), b: decode(l.b), inDim, outDim, activation: l.activation };
    });
    if (dim !== this.classes.length) throw new Error("classifier output size does not match its classes");
  }

  /** Class probabilities for a feature vector (already in this model's feature space). */
  probsFromFeatures(x: ArrayLike<number>): number[] {
    if (x.length !== this.mean.length) throw new Error(`expected ${this.mean.length} features, got ${x.length}`);
    let h = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) h[i] = (x[i] - this.mean[i]) / this.scale[i];
    for (const { W, b, inDim, outDim, activation } of this.layers) {
      const o = new Float64Array(outDim);
      for (let j = 0; j < outDim; j++) o[j] = b[j];
      for (let i = 0; i < inDim; i++) {
        const v = h[i];
        if (v === 0) continue; // ReLU leaves many zeros
        const row = i * outDim;
        for (let j = 0; j < outDim; j++) o[j] += v * W[row + j];
      }
      if (activation === "relu") for (let j = 0; j < outDim; j++) o[j] = o[j] > 0 ? o[j] : 0;
      else if (activation === "softmax") {
        let max = -Infinity, sum = 0;
        for (let j = 0; j < outDim; j++) max = Math.max(max, o[j]);
        for (let j = 0; j < outDim; j++) sum += o[j] = Math.exp(o[j] - max);
        for (let j = 0; j < outDim; j++) o[j] /= sum;
      }
      h = o;
    }
    return Array.from(h);
  }

  /** Class probabilities for one frame (1–2 hands of 21 points). */
  predict(hands: Hand[]): number[] {
    return this.probsFromFeatures(featurize(this.featureVersion, hands));
  }
}
