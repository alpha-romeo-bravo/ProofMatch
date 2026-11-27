# One image serves the API, the partner simulator and the migration job.
# Build from the repository root: docker build -f infra/api.Dockerfile .

FROM ghcr.io/astral-sh/uv:0.11.2 AS uv

FROM python:3.13.18-slim-trixie AS build
COPY --from=uv /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first, so source edits do not reinstall them.
COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# The embedding model is part of the image, so the running containers never download anything.
# The build stops if the model file is not the one whose hash is pinned here.
ARG BGE_SMALL_ONNX_SHA256=51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431
ENV FASTEMBED_CACHE_PATH=/opt/models
RUN /app/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')" \
    && model="$(ls /opt/models/models--Qdrant--bge-small-en-v1.5-onnx-Q/snapshots/*/model_optimized.onnx)" \
    && echo "${BGE_SMALL_ONNX_SHA256}  ${model}" | sha256sum -c - \
    && chmod -R a+rX /opt/models

COPY backend/src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM python:3.13.18-slim-trixie
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HUB_OFFLINE=1
RUN useradd --system --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /opt/models /opt/models
COPY backend/alembic.ini ./alembic.ini
COPY backend/migrations ./migrations
USER app
EXPOSE 8000
CMD ["uvicorn", "proofmatch.main:app", "--host", "0.0.0.0", "--port", "8000"]
