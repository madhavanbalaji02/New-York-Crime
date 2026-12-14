"""Boundary GeoJSON (precincts / council districts / neighborhoods) lives in MinIO as static
reference data that changes on the order of once a decade (redistricting), not per-request.
Fetching it from MinIO on every /api/map/ call would be pure waste and adds MinIO as a
failure mode to a request that doesn't need it — instead this is loaded once into a
module-level cache from the FastAPI lifespan on startup (see main.py).

The pipeline (airflow/nyc_crime_scripts/boundaries.py) uploads simplified copies with the
properties normalised to {area_id, name, borough}, so every layer is read the same way."""

import json
import logging
import time

import boto3
from botocore.config import Config

from nyc_crime_backend.core.config import get_settings

log = logging.getLogger(__name__)

_BOUNDARY_KEYS: dict[str, str] = {
    "precinct": "boundaries/precincts.geojson",
    "council_district": "boundaries/council_districts.geojson",
    "neighborhood": "boundaries/neighborhoods.geojson",
}

# A file that failed to load is retried on a later request, at most this often. Failures
# are never cached: if the backend starts a moment before MinIO after a host restart, a
# cached empty result would leave that map blank until the next backend restart.
RETRY_AFTER_S = 30.0

_cache: dict[str, dict] = {}
_last_attempt: dict[str, float] = {}


def _client():
    settings = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=settings.minio_endpoint,
        aws_access_key_id=settings.minio_access_key,
        aws_secret_access_key=settings.minio_secret_key,
        region_name="us-east-1",
        # Keep a retry during a MinIO outage short: it runs inside a request.
        config=Config(connect_timeout=3, read_timeout=10, retries={"max_attempts": 2}),
    )


def _load_one(client, granularity: str) -> bool:
    _last_attempt[granularity] = time.monotonic()
    key = _BOUNDARY_KEYS[granularity]
    try:
        obj = client.get_object(Bucket=get_settings().minio_bucket, Key=key)
        _cache[granularity] = json.loads(obj["Body"].read())
        return True
    except Exception:
        log.exception(
            "Failed to load boundary file %s for %r; will retry on a later request",
            key,
            granularity,
        )
        return False


def load_boundaries() -> None:
    client = _client()
    for granularity in _BOUNDARY_KEYS:
        _load_one(client, granularity)


def get_boundary_features(granularity: str) -> list[dict]:
    if granularity not in _cache and granularity in _BOUNDARY_KEYS:
        last = _last_attempt.get(granularity)
        if last is None or time.monotonic() - last >= RETRY_AFTER_S:
            if _load_one(_client(), granularity):
                log.info("Loaded boundary file for %r on retry", granularity)
    return _cache.get(granularity, {}).get("features", [])
