# Signa: one container serving the web app and the prediction API.
#   docker build -t signa .
#   docker run -p 8000:8000 signa          -> http://localhost:8000
# Hosts that set $PORT (Render, Railway, Fly.io, Cloud Run, ...) are supported.
# The camera only works on https:// or localhost, which these hosts provide.

FROM node:22-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
COPY frontend/scripts ./scripts
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    SIGNA_RECORDINGS=off PORT=8000
WORKDIR /app
COPY requirements-server.txt ./
RUN pip install -r requirements-server.txt
COPY backend/ ./backend/
COPY ml/__init__.py ml/features.py ./ml/
COPY models/ ./models/
COPY --from=frontend /app/frontend/dist ./frontend/dist
RUN useradd --create-home signa
USER signa
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
