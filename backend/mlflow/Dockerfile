FROM ghcr.io/mlflow/mlflow:v3.18.1

# The base image bundles no Postgres or S3 client (MLflow 3 uses psycopg 3 for postgresql://) — needed for
# --backend-store-uri postgresql://... and s3://mlflow/ artifact storage.
RUN pip install --no-cache-dir psycopg2-binary "psycopg[binary]" boto3

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
