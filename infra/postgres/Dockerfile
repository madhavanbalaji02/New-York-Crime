# Postgres 16 with PostGIS and pgvector, built from the multi-arch official image (the
# postgis/postgis image has no arm64 build, so it would run emulated on Apple Silicon).
FROM postgres:16-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-16-postgis-3 postgresql-16-pgvector \
    && rm -rf /var/lib/apt/lists/*

COPY init/ /docker-entrypoint-initdb.d/
