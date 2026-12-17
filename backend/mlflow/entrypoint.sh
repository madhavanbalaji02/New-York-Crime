#!/bin/sh
# PG_PASSWORD contains characters (e.g. '@') that aren't valid unescaped in
# a URL's userinfo segment — same issue as backend/core/config.py's
# database_url, fixed the same way (encode in Python, not raw shell/compose
# string substitution, which is why this isn't just a `command:` override
# in docker-compose.yml).
set -e
ENCODED_PASSWORD=$(python3 -c "from urllib.parse import quote_plus; import os; print(quote_plus(os.environ['PG_PASSWORD']))")

# The artifact bucket: created here so a fresh MinIO needs no separate setup step.
python3 - <<'PY'
import os, boto3
s3 = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])
if "mlflow" not in [b["Name"] for b in s3.list_buckets().get("Buckets", [])]:
    s3.create_bucket(Bucket="mlflow")
PY

# MLFLOW_WORKERS sets the number of server workers (each holds its own copy of MLflow, about
# 0.5 GB). Unset, MLflow keeps its own default; a small server sets 1
# (infra/proxmox/docker-compose.proxmox.yml).
set --
if [ -n "${MLFLOW_WORKERS:-}" ]; then
  set -- --workers "$MLFLOW_WORKERS"
fi

exec mlflow server "$@" \
  --host 0.0.0.0 --port 5000 \
  --backend-store-uri "postgresql://${PG_USER}:${ENCODED_PASSWORD}@${PG_HOST:-postgres}:${PG_PORT:-5432}/mlflow" \
  --artifacts-destination s3://mlflow/ \
  --serve-artifacts \
  --allowed-hosts "mlflow,mlflow:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"
