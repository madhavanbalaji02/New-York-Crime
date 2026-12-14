"""A boundary file that fails to load (e.g. MinIO not up yet at startup) must be retried on a
later request instead of leaving that map empty until the next restart."""

import io
import json

import pytest

from nyc_crime_backend.services import boundary_service

GEOJSON = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}}]}


class FakeS3:
    def __init__(self, fail_keys: set[str]):
        self.fail_keys = fail_keys
        self.calls: list[str] = []

    def get_object(self, Bucket, Key):  # noqa: N803 (boto3's argument names)
        self.calls.append(Key)
        if Key in self.fail_keys:
            raise ConnectionRefusedError("minio not up yet")
        return {"Body": io.BytesIO(json.dumps(GEOJSON).encode())}


@pytest.fixture
def fake_s3(monkeypatch):
    monkeypatch.setattr(boundary_service, "_cache", {})
    monkeypatch.setattr(boundary_service, "_last_attempt", {})
    fake = FakeS3({"boundaries/neighborhoods.geojson"})
    monkeypatch.setattr(boundary_service, "_client", lambda: fake)
    return fake


def test_failed_file_is_retried_after_the_wait(fake_s3, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(boundary_service.time, "monotonic", lambda: clock[0])

    boundary_service.load_boundaries()
    assert boundary_service.get_boundary_features("council_district") == GEOJSON["features"]
    assert boundary_service.get_boundary_features("neighborhood") == []  # failed, too soon to retry

    fake_s3.fail_keys.clear()  # MinIO is up now
    clock[0] += boundary_service.RETRY_AFTER_S
    assert boundary_service.get_boundary_features("neighborhood") == GEOJSON["features"]


def test_retries_are_throttled(fake_s3, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(boundary_service.time, "monotonic", lambda: clock[0])

    boundary_service.load_boundaries()
    for _ in range(5):
        boundary_service.get_boundary_features("neighborhood")
    assert fake_s3.calls.count("boundaries/neighborhoods.geojson") == 1

    clock[0] += boundary_service.RETRY_AFTER_S
    boundary_service.get_boundary_features("neighborhood")
    assert fake_s3.calls.count("boundaries/neighborhoods.geojson") == 2


def test_loaded_files_are_not_refetched(fake_s3):
    boundary_service.load_boundaries()
    for _ in range(3):
        boundary_service.get_boundary_features("council_district")
    assert fake_s3.calls.count("boundaries/council_districts.geojson") == 1
