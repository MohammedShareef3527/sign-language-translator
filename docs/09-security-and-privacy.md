# Security and privacy

Reviewed 2026-12-26 against the code on branch `consolidation`.

## What leaves the user's device

| Data | Where it goes |
|---|---|
| Camera video | **Nowhere.** Processed in the browser tab by MediaPipe; never uploaded or stored. |
| Hand landmarks (21 points per hand) | Nowhere during translation, calibration or Learning mode (classification runs in the browser). Sent to our own server only if the exported models fail to load (`/api/predict` fallback, not stored), or in recording mode with consent. |
| Calibration samples, history, Learning progress | Browser localStorage only. |
| Speech | Speech output uses the browser's speech synthesis. Voice replies use the browser's speech recognition, which in Chrome/Edge may be processed by the browser vendor's service. |
| Recordings (recording mode) | Our server's `data/recordings/` (git-ignored), only after the consent box is ticked. Landmarks and timings only; no video, images or audio. |

There are no analytics, cookies, accounts or third-party scripts. MediaPipe's WASM and model are self-hosted.

## Recording mode

- Consent is required by the server, not just the page (400 without it).
- Signers use codes, not names (`^[A-Za-z0-9_-]{1,24}$`; this also prevents path traversal in file names).
- Limits: 1 MB per upload (checked before parsing, also without `Content-Length`), 50 takes per letter per
  signer, 25 MB per signer file, 1 GB in total.
- **No authentication.** Anyone who can reach the server and knows a signer code can see its counts and
  delete its takes. That is why the Docker image ships with `SIGNA_RECORDINGS=off` (the CI smoke test checks
  this), and recordings should only be collected in supervised, private setups (`08-deployment.md`).
- Recordings are personal data: they are git-ignored, and `.dockerignore` keeps `data/` out of images.

## Server hardening

| Area | State |
|---|---|
| Input validation | Pydantic models: languages are literals, 1–2 hands of 21 finite points under 10 in magnitude, label/setting lengths, frame counts. |
| Request size | Recording uploads ≤ 1 MB, `/api/predict` ≤ 32 KB, both enforced before parsing. |
| Rate limiting | None in the app. Use the host's or a proxy's limits for public deployments. |
| CORS | No CORS middleware: the API is same-origin only. |
| File serving | Static files from `frontend/dist` only; unknown `/api` and `/models` paths return JSON 404s. |
| Container | Non-root user `signa`; read-only application files; no build tools or datasets in the runtime image. |
| Proxy headers | Uvicorn trusts forwarded headers from any proxy (`--forwarded-allow-ips='*'`). The app does not use client IPs, so this only affects logged addresses; tighten it if logs are used for anything. |

## Secrets and dependencies

- The project needs no secrets: no API keys, tokens or credentials are read or committed. A scan of the
  tracked files (2026-12-26) found none. `.gitignore` excludes virtualenvs, datasets and recordings.
- `npm audit` (2026-12-26): 0 vulnerabilities (all and production-only dependencies).
- Python dependencies have not been scanned with a vulnerability tool yet (e.g. `pip-audit`); versions are pinned.
- Known warning: Starlette's `TestClient` warns that using `httpx` is deprecated. Tests only; no runtime impact.
