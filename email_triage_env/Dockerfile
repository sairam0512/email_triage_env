FROM python:3.11-slim

WORKDIR /app

# ── System deps (curl for HEALTHCHECK fallback) ────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# ── Install Python dependencies (cached layer) ────────────────────────────
# After `openenv push`, the Dockerfile is moved to the repo root, so
# requirements.txt is found at the build-context root (same directory).
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source files — everything lands flat in /app ─────────────────────
# Root-level files
COPY models.py  ./models.py
COPY client.py  ./client.py

# server/ files — live under server/ in the repo, go flat into /app
COPY server/email_triage_env_environment.py ./email_triage_env_environment.py
COPY server/app.py                          ./app.py

# ── Runtime environment variables ─────────────────────────────────────────
# HF Spaces requires port 7860
ENV PORT=7860
ENV HOST=0.0.0.0
ENV WORKERS=1
ENV TASK_ID=easy

# LLM / inference — override with -e at `docker run` time
ENV HF_TOKEN=""
ENV API_BASE_URL="https://router.huggingface.co/v1"
ENV MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
ENV LOCAL_IMAGE_NAME=""
ENV ENV_BASE_URL="http://localhost:7860"

EXPOSE 7860

HEALTHCHECK --interval=20s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app:app --host $HOST --port $PORT --workers $WORKERS"]