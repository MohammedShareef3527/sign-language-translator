#!/usr/bin/env bash
# Smoke test for the Docker image: start it and check what a public deployment depends on.
# Used by CI (.github/workflows/ci.yml); runs anywhere Docker and curl are available:
#   docker build -t signa . && bash scripts/docker_smoke_test.sh signa
# Without Docker, the HTTP checks can run against a server started with SIGNA_RECORDINGS=off:
#   SMOKE_URL=http://127.0.0.1:8000 bash scripts/docker_smoke_test.sh
set -euo pipefail

IMAGE="${1:-signa}"
NAME="signa-smoke-$$"
PORT=18000
BASE="${SMOKE_URL:-http://127.0.0.1:${PORT}}"
failures=0

cleanup() { [ -n "${SMOKE_URL:-}" ] || docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

check() {  # check <description> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected '$2', got '$3'"; failures=$((failures + 1)); fi
}
status() { curl -s -o /dev/null -w "%{http_code}" "$@"; }
ctype() { curl -s -o /dev/null -w "%{content_type}" "$1" | cut -d';' -f1; }

# $PORT is honoured (hosts such as Render and Cloud Run set it), recordings stay off by default.
[ -n "${SMOKE_URL:-}" ] || docker run -d --name "$NAME" -e PORT=9000 -p "${PORT}:9000" "$IMAGE" >/dev/null
for _ in $(seq 1 60); do
  [ "$(status "$BASE/api/health")" = "200" ] && break
  sleep 1
done

health="$(curl -s "$BASE/api/health")"
echo "health: $health"
check "health answers on \$PORT" 200 "$(status "$BASE/api/health")"
check "recording mode is off by default" '"recordings":false' "$(grep -o '"recordings":[a-z]*' <<<"$health")"
check "sequence progress is refused" 403 "$(status "$BASE/api/sequences/summary?lang=asl&signer=x")"
check "still-frame progress is refused" 403 "$(status "$BASE/api/recordings/summary?lang=asl&signer=x")"
check "saving still frames is refused" 403 "$(status -X POST -H 'Content-Type: application/json' \
  -d '{"lang":"asl","signer":"x","setting":"","label":"A","consent":true,"frames":[[[[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]]]}' \
  "$BASE/api/recordings")"
check "predict works" 200 "$(status -X POST -H 'Content-Type: application/json' \
  -d '{"lang":"asl","hands":[[[0.5,0.8,0],[0.45,0.75,0],[0.42,0.7,0],[0.4,0.65,0],[0.38,0.6,0],[0.48,0.6,0],[0.48,0.5,0],[0.48,0.45,0],[0.48,0.4,0],[0.52,0.6,0],[0.52,0.5,0],[0.52,0.45,0],[0.52,0.4,0],[0.56,0.6,0],[0.56,0.5,0],[0.56,0.45,0],[0.56,0.4,0],[0.6,0.62,0],[0.6,0.55,0],[0.6,0.5,0],[0.6,0.46,0]]]}' \
  "$BASE/api/predict")"

# The built frontend is in the image and client-side routes load it.
for route in / /translate /learn /calibrate /record /record/sequences; do
  check "page route $route" "200 text/html" "$(status "$BASE$route") $(ctype "$BASE$route")"
done
asset="$(curl -s "$BASE/" | grep -o '/assets/[^"]*\.js' | head -n 1)"
check "the app's JS bundle is served" 200 "$(status "$BASE$asset")"
check "the JS bundle has a JavaScript type" yes "$(ctype "$BASE$asset" | grep -q javascript && echo yes || echo no)"
check "browser classifier is served" 200 "$(status "$BASE/classifiers/asl_letters.json")"
check "hand model is served" 200 "$(status "$BASE/models/hand_landmarker.task")"
check "MediaPipe WASM is served" 200 "$(status "$BASE/mediapipe/wasm/vision_wasm_internal.wasm")"

# Missing things are real 404s, not index.html.
check "missing asset is a 404" 404 "$(status "$BASE/assets/does-not-exist.js")"
check "unknown API path is a JSON 404" "404 application/json" "$(status "$BASE/api/nope") $(ctype "$BASE/api/nope")"

# The server does not run as root.
[ -n "${SMOKE_URL:-}" ] || check "runs as a non-root user" signa "$(docker exec "$NAME" whoami)"

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed. Container logs:"
  [ -n "${SMOKE_URL:-}" ] || docker logs "$NAME" || true
  exit 1
fi
echo "All Docker smoke checks passed."
