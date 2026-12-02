# syntax=docker/dockerfile:1.7
# One image for the API and the Celery worker; the command decides the role.

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
RUN uv venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml README.md ./
COPY packages/kz-law-retrieval packages/kz-law-retrieval
COPY src src
COPY configs configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install ".[dense,llm,serve]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 kzlaw
COPY --from=build /opt/venv /opt/venv
COPY --chown=kzlaw configs /app/configs
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    KZLAW_DATA_DIR=/data \
    KZLAW_MODELS_CACHE_DIR=/models \
    KZLAW_CORPUS_FILE=/app/configs/corpus.yaml
RUN mkdir -p /data /models && chown kzlaw /data /models
WORKDIR /app
USER kzlaw
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"
CMD ["kzlaw", "serve", "--host", "0.0.0.0", "--port", "8000"]
