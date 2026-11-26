# One image serves the API, the partner simulator and the migration job.
# Build from the repository root: docker build -f infra/api.Dockerfile .

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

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

COPY backend/src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM python:3.13.18-slim-trixie
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN useradd --system --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY backend/alembic.ini ./alembic.ini
COPY backend/migrations ./migrations
USER app
EXPOSE 8000
CMD ["uvicorn", "proofmatch.main:app", "--host", "0.0.0.0", "--port", "8000"]
