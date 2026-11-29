# Image de production : API + front statique + encodeurs de requête ONNX (sans torch).
# Les modèles, l'index et les vidéos arrivent par volume (/data), envoyés par `frameseek publish`.

FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY indexer/frameseek indexer/frameseek
RUN uv sync --frozen --no-dev
COPY api api
COPY eval/results/summary.json eval/results/vps.json eval/results/
COPY --from=web /web/build web/build

ENV PATH=/app/.venv/bin:$PATH \
    FRAMESEEK_DATA=/data \
    FRAMESEEK_MODELS=/data/models \
    QDRANT_URL=http://qdrant:6333
USER nobody
EXPOSE 8000
# derrière Caddy : l'IP du client vient de X-Forwarded-For (limite de requêtes par IP)
CMD ["uvicorn", "main:app", "--app-dir", "api", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
