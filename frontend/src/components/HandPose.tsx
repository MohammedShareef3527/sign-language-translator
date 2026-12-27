// MediaPipe's 21-point hand topology (same as HandLandmarker.HAND_CONNECTIONS, without loading MediaPipe).
const BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const TIPS = new Set([4, 8, 12, 16, 20]);

interface Props {
  hands: number[][][]; // display coordinates in [-1, 1], image orientation
  label: string;
  /** Show as in the camera preview (mirrored), which is how users see themselves. */
  mirrorView?: boolean;
  /** Additionally flip left/right, for left-handed signers. */
  leftHanded?: boolean;
  size?: number;
}

/** A recorded hand pose drawn as a skeleton: one real frame from the training data. */
export function HandPose({ hands, label, mirrorView = true, leftHanded = false, size = 240 }: Props) {
  const flip = mirrorView !== leftHanded ? -1 : 1;
  const P = (p: number[]) => [flip * p[0], p[1]];
  return (
    <svg className="hand-pose" width={size} height={size} viewBox="-1.15 -1.15 2.3 2.3" role="img" aria-label={label}>
      {hands.map((h, k) => (
        <g key={k}>
          {BONES.map(([a, b]) => {
            const [x1, y1] = P(h[a]);
            const [x2, y2] = P(h[b]);
            return <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2} y2={y2} className="bone" />;
          })}
          {h.map((p, i) => {
            const [x, y] = P(p);
            return <circle key={i} cx={x} cy={y} r={TIPS.has(i) ? 0.055 : 0.04} className={TIPS.has(i) ? "joint tip" : "joint"} />;
          })}
        </g>
      ))}
    </svg>
  );
}
