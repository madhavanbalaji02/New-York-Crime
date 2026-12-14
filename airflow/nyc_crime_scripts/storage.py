"""MinIO access (boto3, S3 API): buckets, JSON state and small reference files.

Bulk data is written as Iceberg tables (lakehouse.py), which store Parquet in the lakehouse
bucket. The one exception is the bronze ingest's download checkpoints (staged Socrata pages),
which live here until their source is committed to Iceberg.
"""

from __future__ import annotations

import json
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from nyc_crime_scripts.config import settings


def client():
    s = settings()
    return boto3.client(
        "s3",
        endpoint_url=s.minio_endpoint,
        aws_access_key_id=s.minio_access_key,
        aws_secret_access_key=s.minio_secret_key,
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}),
    )


def ensure_buckets(*names: str) -> None:
    s3 = client()
    existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
    for name in names:
        if name not in existing:
            s3.create_bucket(Bucket=name)


def put_json(key: str, value: Any, bucket: str | None = None) -> None:
    client().put_object(Bucket=bucket or settings().minio_bucket, Key=key,
                        Body=json.dumps(value, indent=1, default=str).encode(),
                        ContentType="application/json")


def get_json(key: str, default: Any = None, bucket: str | None = None) -> Any:
    try:
        obj = client().get_object(Bucket=bucket or settings().minio_bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return default
        raise
    return json.loads(obj["Body"].read())


def put_bytes(key: str, body: bytes, content_type: str, bucket: str | None = None) -> None:
    client().put_object(Bucket=bucket or settings().minio_bucket, Key=key, Body=body,
                        ContentType=content_type)


def get_bytes(key: str, bucket: str | None = None) -> bytes | None:
    try:
        obj = client().get_object(Bucket=bucket or settings().minio_bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return None
        raise
    return obj["Body"].read()


def list_keys(prefix: str, bucket: str | None = None) -> list[str]:
    """Every key under prefix, sorted."""
    pages = client().get_paginator("list_objects_v2").paginate(
        Bucket=bucket or settings().minio_bucket, Prefix=prefix)
    return sorted(o["Key"] for page in pages for o in page.get("Contents", []))


def delete_keys(keys: list[str], bucket: str | None = None) -> None:
    s3 = client()
    for i in range(0, len(keys), 1000):  # the S3 API's batch limit
        s3.delete_objects(Bucket=bucket or settings().minio_bucket,
                          Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]],
                                  "Quiet": True})
