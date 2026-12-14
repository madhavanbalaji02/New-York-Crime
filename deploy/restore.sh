#!/usr/bin/env bash
# Run on the server, from the repository, after copying deploy/snapshot/ there. Creates the
# Docker volumes and unpacks the snapshot into them. Refuses to touch a volume that already
# holds data unless you pass --force (that would replace the server's data).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IN="$ROOT/deploy/snapshot"
VOLUMES=(postgres-data neo4j-data minio-data)
FORCE="${1:-}"

for v in "${VOLUMES[@]}"; do
  [ -f "$IN/$v.tar.gz" ] || { echo "Missing $IN/$v.tar.gz: run deploy/snapshot.sh first."; exit 1; }
done

cd "$ROOT/infra"
if docker compose ps -q | grep -q .; then
  echo "Stop the stack first:  cd infra && docker compose -f docker-compose.yml -f docker-compose.prod.yml down"
  exit 1
fi

for v in "${VOLUMES[@]}"; do
  name="nyc-crime_$v"
  docker volume create --label com.docker.compose.project=nyc-crime \
    --label "com.docker.compose.volume=$v" "$name" >/dev/null
  if [ "$FORCE" != "--force" ] && \
     [ -n "$(docker run --rm -v "$name:/v:ro" alpine ls -A /v)" ]; then
    echo "$name already has data; not overwriting it. Re-run with --force to replace it."
    exit 1
  fi
  echo "Unpacking $v..."
  docker run --rm -v "$name:/v" -v "$IN:/in:ro" alpine \
    sh -c "find /v -mindepth 1 -delete && tar -C /v -xzf /in/$v.tar.gz"
done
echo "Restored. Start the site:  cd infra && docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build"
