# Two images from one source tree and one lockfile:
#
#   api       (default)  the FastAPI service: no MLflow, LightGBM, scikit-learn or PyArrow
#   training             the same code plus the `ml` extra, for Airflow's training and daily
#                        forecast tasks (nyc_crime_predict_daily_dag, BACKEND_IMAGE)
#
#   docker build -t nyc-crime-backend:latest .
#   docker build --target training -t nyc-crime-backend-training:latest .
#
# Both stages install from the same uv.lock (--locked), so the shared packages are identical.

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /uvx /bin/
WORKDIR /app
# No download cache in the layers (it would duplicate every package).
ENV UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./

# ── training: the ml extra ──────────────────────────────────────────────────────────────
FROM base AS training
# LightGBM's compiled library links against the OpenMP runtime, which the slim image omits.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Dependencies first so this layer caches across source-only changes.
RUN uv sync --locked --no-install-project --no-dev --extra ml
COPY src ./src
COPY alembic ./alembic
COPY alembic.ini ./
RUN uv sync --locked --no-dev --extra ml
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "-m", "nyc_crime_backend.ml.predict_daily"]

# ── api: serving only (the default target) ──────────────────────────────────────────────
FROM base AS api
RUN uv sync --locked --no-install-project --no-dev
COPY src ./src
COPY alembic ./alembic
COPY alembic.ini ./
RUN uv sync --locked --no-dev \
    && useradd --system --no-create-home --uid 10001 app
ENV PATH="/app/.venv/bin:$PATH"
USER app
EXPOSE 8000
CMD ["uvicorn", "nyc_crime_backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
