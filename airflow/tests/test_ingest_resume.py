"""The bronze ingest resumes an interrupted download from its MinIO checkpoints.

MinIO is a dict and Socrata a fake that serves numbered complaint rows; the Iceberg catalog is
a local SQLite one, so the real commit path runs.
"""

from __future__ import annotations

import pandas as pd
import pytest

from nyc_crime_scripts.bronze import ingest_socrata as ing

PAGE = 3


class FakeSocrata:
    """Serves `sizes[dataset]` rows per dataset; can fail after N pages, or change version."""

    def __init__(self, sizes: dict[str, int], version: int = 100):
        self.sizes, self.version_no = sizes, version
        self.fail_after: int | None = None
        self.republish_after_pages = False
        self.starts: list[tuple[str, int]] = []

    def version(self, dataset: str) -> int:
        return self.version_no

    def count(self, dataset: str) -> int:
        return self.sizes[dataset]

    def pages(self, dataset, columns, page_size, start=0):
        self.starts.append((dataset, start))
        served = 0
        for offset in range(start, self.sizes[dataset], page_size):
            if self.fail_after is not None and served == self.fail_after:
                raise ConnectionError("Socrata went away")
            n = min(page_size, self.sizes[dataset] - offset)
            df = pd.DataFrame({c: [None] * n for c in columns})
            df["cmplnt_num"] = [f"{dataset}-{i}" for i in range(offset, offset + n)]
            yield df
            served += 1
        if self.republish_after_pages:
            self.version_no += 1


@pytest.fixture
def env(tmp_path, monkeypatch):
    from nyc_crime_scripts import storage
    from nyc_crime_scripts.config import settings

    monkeypatch.setenv("ICEBERG_CATALOG_URI", f"sqlite:///{tmp_path}/catalog.db")
    monkeypatch.setenv("ICEBERG_WAREHOUSE", f"file://{tmp_path}/warehouse")
    monkeypatch.setenv("SOCRATA_PAGE_SIZE", str(PAGE))
    settings.cache_clear()

    blobs: dict[str, object] = {}
    monkeypatch.setattr(storage, "get_json", lambda k, default=None, bucket=None:
                        blobs.get(k, default))
    monkeypatch.setattr(storage, "put_json", lambda k, v, bucket=None: blobs.__setitem__(k, v))
    monkeypatch.setattr(storage, "put_bytes", lambda k, body, content_type, bucket=None:
                        blobs.__setitem__(k, body))
    monkeypatch.setattr(storage, "get_bytes", lambda k, bucket=None: blobs.get(k))
    monkeypatch.setattr(storage, "list_keys", lambda prefix, bucket=None:
                        sorted(k for k in blobs if k.startswith(prefix)))
    monkeypatch.setattr(storage, "delete_keys", lambda keys, bucket=None:
                        [blobs.pop(k, None) for k in keys])

    api = FakeSocrata({"qgea-i56i": 10, "5uac-w243": 4})
    monkeypatch.setattr(ing, "Socrata", lambda domain, token="": api)
    yield blobs, api
    settings.cache_clear()


def staged(blobs, source="historic"):
    return [k for k in blobs if k.startswith(f"{ing.STAGING_PREFIX}/complaints/{source}/")]


def bronze_ids() -> list[str]:
    from nyc_crime_scripts.lakehouse import catalog

    table = catalog().load_table(f"{ing.NAMESPACE}.complaints_raw")
    return sorted(table.scan(selected_fields=("cmplnt_num",)).to_pandas()["cmplnt_num"])


def test_interrupted_download_resumes_where_it_stopped(env):
    blobs, api = env
    api.fail_after = 2  # two pages of the historic file saved, then the connection drops
    with pytest.raises(ConnectionError):
        ing.ingest(only="complaints")
    assert len(staged(blobs)) == 2
    assert ing.STATE_KEY not in blobs  # nothing committed

    api.fail_after = None
    result = ing.ingest(only="complaints")

    assert ("qgea-i56i", 2 * PAGE) in api.starts  # resumed after the saved pages
    assert result["rows"] == {"complaints/historic": 10, "complaints/ytd": 4}
    ids = bronze_ids()
    assert len(ids) == len(set(ids)) == 14  # every row exactly once
    assert staged(blobs) == [] and staged(blobs, "ytd") == []  # checkpoints cleaned up
    assert blobs[ing.STATE_KEY]["complaints/historic"]["version"] == 100


def test_unchanged_source_is_skipped_and_force_redownloads(env):
    blobs, api = env
    ing.ingest(only="complaints")
    api.starts.clear()
    assert ing.ingest(only="complaints")["changed"] == []
    assert api.starts == []
    ing.ingest(force=True, only="complaints")
    assert ("qgea-i56i", 0) in api.starts
    assert len(bronze_ids()) == 14  # replaced, not appended


def test_checkpoints_of_an_older_version_are_discarded(env):
    blobs, api = env
    api.fail_after = 1
    with pytest.raises(ConnectionError):
        ing.ingest(only="complaints")
    old = staged(blobs)
    assert len(old) == 1

    api.fail_after, api.version_no = None, 101  # republished between the two attempts
    ing.ingest(only="complaints")
    assert ("qgea-i56i", 0) in api.starts[1:]  # started over: old pages were not reused
    assert len(bronze_ids()) == 14


def test_republished_during_download_is_not_committed(env):
    blobs, api = env
    api.republish_after_pages = True
    with pytest.raises(RuntimeError, match="republished"):
        ing.ingest(only="complaints")
    assert ing.STATE_KEY not in blobs


def test_out_of_sequence_checkpoint_is_dropped(env):
    blobs, api = env
    api.fail_after = 2
    with pytest.raises(ConnectionError):
        ing.ingest(only="complaints")
    first, second = sorted(staged(blobs))
    blobs.pop(first)  # a gap at offset 0: the later page cannot be trusted either

    api.fail_after = None
    ing.ingest(only="complaints")
    assert ("qgea-i56i", 0) in api.starts[1:]
    assert len(bronze_ids()) == 14
