# Legacy recordings

`A.csv` — copied unchanged from the original local project (`SignLanguageTranslator/dataset/A.csv`,
md5 `6fd0730169400934e7a211a55a49aaa1`).

- 1,041 rows × 42 columns: (x, y) for each of the 21 MediaPipe hand landmarks, in raw
  normalized image coordinates (no z, no wrist-relative normalization).
- Captured with `legacy/collect_data.py`, one hand, mirrored frame.
- One signer, one session, label "A". Consecutive rows are near-identical video frames,
  so the effective number of independent samples is much smaller than 1,041.
- Sign language not recorded at capture time; one-handed capture is consistent with the
  **ASL** letter A (ISL "A" is two-handed). Treat the ASL label as an assumption.
- The hand stayed in one region of the frame (x ≈ 0.70–0.90), so raw coordinates encode
  position, not just shape. Normalize before any use.
