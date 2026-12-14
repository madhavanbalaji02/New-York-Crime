#!/usr/bin/env bash
# Run on the machine that already has the data (your Mac). Packs the three data volumes into
# deploy/snapshot/ so a server can start with the same records, graph, models and lakehouse,
# instead of re-downloading 10 million records and retraining (hours).
#
# The stack is stopped while copying (a live Postgres or Neo4j copy can be inconsistent) and
# started again afterwards. Takes a few minutes; the result is a few GB.
#
# deploy/snapshot/ holds your data and database password hashes: it is git-ignored. Copy it to
# the server with scp, never through the repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/deploy/snapshot"
VOLUMES=(postgres-data neo4j-data minio-data)

mkdir -p "$OUT"
cd "$ROOT/infra"
echo "Stopping the stack for a consistent copy..."
docker compose stop
trap 'echo "Starting the stack again..."; docker compose start >/dev/null' EXIT

for v in "${VOLUMES[@]}"; do
  echo "Packing $v..."
  docker run --rm -v "nyc-crime_$v:/v:ro" -v "$OUT:/out" alpine \
    tar -C /v -czf "/out/$v.tar.gz" .
done
ls -lh "$OUT"
echo "Done. Copy to the server:  scp -r deploy/snapshot ubuntu@SERVER_IP:New-York-Crime/deploy/"
