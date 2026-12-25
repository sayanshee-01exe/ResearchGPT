# ── Stage 1: build the React frontend ──────────────────────────────────────────
FROM node:22-slim AS frontend-build

WORKDIR /app/frontend

COPY frontend/package*.json ./
RUN npm install

COPY frontend/ .
RUN npm run build

# ── Stage 2: Python backend serving the API + built frontend ──────────────────
FROM python:3.12

WORKDIR /app

# ── Layer 1: install deps (cached until requirements.txt changes) ─────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Layer 2: backend package ───────────────────────────────────────────────────
COPY backend/ backend/

# Answering instructions, read at startup by backend/memory/skills.py.
COPY skills/ skills/

# ── Layer 3: documents ─────────────────────────────────────────────────────────
COPY documents/ documents/

# ── Layer 4: application files (change most often — last for cache efficiency) ─
COPY evaluate.py .
COPY main.py .
COPY goldens.json .

# ── Layer 5: built frontend static assets ──────────────────────────────────────
COPY --from=frontend-build /app/frontend/dist frontend/dist

EXPOSE 8000

# Hosts like Railway pass the port in $PORT; default to 8000 locally. `exec`
# makes uvicorn PID 1, so it gets SIGTERM itself (dash, /bin/sh here, does
# not forward it). --timeout-graceful-shutdown bounds uvicorn's own wait for
# open requests: SHUTDOWN_GRACE_S + SHUTDOWN_CANCEL_WAIT_S + 1 with their
# defaults, so that answers are told to stop before they are cut off. Change
# those settings and this number together (see README: Shutdown).
# Probes: /api/health is liveness (the process answers; it never touches the
# database), /api/ready is readiness (503 while draining or while the
# checkpoint store cannot answer). Restart on liveness only: a database
# outage must take the instance out of rotation, not restart-loop it.
# --no-proxy-headers: the app must see the real peer address, to tell the
# trusted proxy from anyone else (backend/guardrails/auth_throttle.py).
CMD ["sh", "-c", "exec uvicorn backend.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-proxy-headers --timeout-graceful-shutdown 16"]
