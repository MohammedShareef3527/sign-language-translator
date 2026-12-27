# Deployment

Two ways to deploy. Browsers only allow the camera on `https://` (or `localhost`), so either way the
site must be served over HTTPS.

| | Static site | Docker container |
|---|---|---|
| Translator, calibration, Learning mode | Yes | Yes |
| Recording mode | No (pages say the server is missing) | Off by default; on only for private deployments |
| `/api/predict` fallback | No | Yes |
| Hosts | Vercel, Netlify, Cloudflare Pages, any static host with rewrites | Render, Railway, Fly.io, Cloud Run, any container host |
| Verified | Rules unit-tested; **not yet deployed to a real host** | Built and smoke-tested in GitHub Actions |

## Static site

```bash
cd frontend
npm ci            # also copies MediaPipe's WASM and the hand model into public/
npm run build     # -> frontend/dist (about 29 MB: MediaPipe WASM ~19 MB, hand model 7.5 MB)
```

A browser downloads one of the two WASM builds (~9 MB) plus the hand model (7.5 MB) the first time the
camera starts; the pages themselves are small. No environment variables are needed, and none should be
added: everything in the bundle is public.

Client-side routes (`/translate`, `/learn`, ...) must load `index.html`, but `/api/*` and missing files
must not (a missing JS chunk answered with `index.html` and status 200 breaks the page in confusing ways).
The repository has rules for this:

- **Vercel:** `frontend/vercel.json`. Set the project's root directory to `frontend`; the build
  command and output directory are in the file. Rewrites only page-like paths (no file extension,
  not under `/api`). The build copies the hand model from `../models/mediapipe/`, outside `frontend/`:
  keep **"Include files outside the root directory in the Build Step"** enabled (Vercel's default).
  If the model is missing, a build on Vercel fails rather than deploying a translator that cannot start.
- **Netlify / Cloudflare Pages:** `frontend/public/_redirects` (copied into `dist/`). Base directory
  `frontend`, build `npm run build`, publish `dist`. `/api`, `/assets`, `/models`, `/mediapipe` and
  `/classifiers` get the 404 page; everything else loads the app.
- **GitHub Pages** has no rewrites: direct links to `/translate` would 404. Not recommended.

Checked so far: `frontend/src/lib/staticHosting.test.ts` runs the rules as written. On 2026-12-27 a
production build (`VERCEL=1 npm run build`) was served locally with Vercel's order (files, then
rewrites, then `404.html` with 404): all routes 200, `/api/*` and missing files 404, models and WASM
served with the right types, every file referenced by the HTML, CSS and JS present. A real deployment
still needs a manual check after the first deploy: open `/translate` directly, reload `/learn`, request
`/api/health` (expect 404) and `/assets/nope.js` (expect 404).

## Docker

```bash
docker build -t signa .
docker run -p 8000:8000 signa                  # http://localhost:8000
bash scripts/docker_smoke_test.sh signa        # the checks CI runs
```

- Multi-stage: Node 22 builds the frontend; the runtime image is `python:3.11-slim` with only
  `requirements-server.txt` (FastAPI, Uvicorn, NumPy, scikit-learn, joblib; no MediaPipe/OpenCV).
- Runs as the unprivileged user `signa`. Application files are owned by root and read-only to it.
- Listens on `$PORT` (default 8000), as Render, Railway, Fly.io and Cloud Run expect.
- `.dockerignore` keeps `.git`, datasets, recordings, reports, docs, tests and local builds out of the image.
- CI (`.github/workflows/ci.yml`, job `docker`) builds the image with layer caching and runs
  `scripts/docker_smoke_test.sh`: page routes, JS bundle, classifiers, hand model and WASM served;
  missing assets and unknown API paths are 404s; `$PORT` honoured; recording endpoints refused; non-root user.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 8000 | Listening port (Docker image) |
| `SIGNA_RECORDINGS` | `on` locally, **`off` in the image** | Recording endpoints. Keep off on any public server. |
| `SIGNA_MAX_UPLOAD_BYTES` | 1000000 | Max request body for recording uploads |
| `SIGNA_MAX_PREDICT_BYTES` | 32000 | Max request body for `/api/predict` |
| `SIGNA_RECORDINGS_MAX_MB` | 1024 | Disk cap for all recordings |
| `SIGNA_RECORDINGS_MAX_SIGNER_MB` | 25 | Disk cap per signer file |

### Collecting recordings on a server (private use only)

Recording mode has no accounts: anyone who can reach the server and knows a signer code can read its
counts and delete its takes. Only enable it for supervised collection, for example a laptop on a local
network or a private deployment behind the host's access control, with a persistent volume mounted at
`/app/data/recordings` (container disks are wiped on redeploy):

```bash
docker run -p 8000:8000 -e SIGNA_RECORDINGS=on -v signa-recordings:/app/data/recordings signa
```

The `signa` user must be able to write to that volume.

## Compatibility (checked 2026-12-26)

| Component | Version | Notes |
|---|---|---|
| Python | 3.11 | CI and Docker. MediaPipe 0.10.14 supports Python 3.8–3.12. |
| scikit-learn / joblib | 1.9.0 / 1.5.3 | Must match the versions the models were saved with. |
| Node.js | 22.18+ | `npm test` runs `.ts` files directly (type stripping). CI and Docker use Node 22. |
| MediaPipe | 0.10.14 (Python and browser) | Same version on both sides, so training and live landmarks match. |
| Browsers | Developed in Chrome/Edge; Firefox and Safari not verified | Voice replies need the Web Speech recognition API (Chrome/Edge). |
