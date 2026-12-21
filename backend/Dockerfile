# Build from repository root:
#   docker build -f backend/Dockerfile -t mobile-hybrid-ai-router-backend .
# Run:
#   docker run --rm -p 8000:8000 --env-file backend/.env mobile-hybrid-ai-router-backend

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ROUTER_ARTIFACTS_DIR=/app/shared/router_model \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# Copy shared contracts & artifacts + workspace packages
COPY shared/router_model /app/shared/router_model
COPY shared/schemas /app/shared/schemas
COPY router_core/pyproject.toml /app/router_core/pyproject.toml
COPY router_core/src /app/router_core/src
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/src /app/backend/src

RUN pip install --upgrade pip \
    && pip install --no-cache-dir /app/router_core \
    && pip install --no-cache-dir /app/backend

# Create non-root runtime user
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --home-dir /app --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/health', timeout=3); assert resp.status == 200"

CMD ["sh", "-c", "exec uvicorn research_backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
