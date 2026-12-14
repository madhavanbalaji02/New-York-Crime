"""Bronze: NYPD complaints and arrests from NYC Open Data (Socrata) into Iceberg.

Four source datasets, two per subject:

    complaints  historic  qgea-i56i   2006 .. end of last year, republished about once a year
                ytd       5uac-w243   the current year, republished each quarter
    arrests     historic  8h9b-rp9u
                ytd       uip8-fykc

NYPD republishes these files whole; it does not append daily like Chicago's feed. So the unit
of change is "a source dataset has a new version", detected from the dataset's rowsUpdatedAt
in the Socrata metadata API. A changed source is downloaded in full and replaces its own
partition of the bronze table (partitioned by `_source`) in one Iceberg transaction, so readers
see either the old or the new version, never a half-loaded one. Unchanged sources are skipped,
which makes the nightly DAG a cheap no-op most nights.

The download is resumable. Each page is first saved to MinIO as a checkpoint
(staging/bronze/<subject>/<source>/<version>/<offset>-<rows>.parquet); a rerun for the same
dataset version skips the pages already saved and continues from the next offset (pages are
ordered by Socrata's :id, so one version always pages the same way). Only when every page is
saved is the source committed to Iceberg, in that one transaction, from the checkpoints; they
are deleted after the commit. Checkpoints of an older version are discarded.

Columns are kept as published (all strings), minus the victim/suspect demographic columns and
Socrata's computed region columns, which this project does not use.

    python -m nyc_crime_scripts.bronze.ingest_socrata [--force] [--only complaints|arrests]
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from nyc_crime_scripts import storage
from nyc_crime_scripts.config import settings

log = logging.getLogger(__name__)

STATE_KEY = "state/bronze_ingest_state.json"
STAGING_PREFIX = "staging/bronze"
COMPLETE_MARKER = "_complete"
NAMESPACE = "bronze"


@dataclass(frozen=True)
class Source:
    subject: str  # complaints | arrests
    name: str  # historic | ytd
    dataset: str


COMPLAINT_COLUMNS = (
    "cmplnt_num", "cmplnt_fr_dt", "cmplnt_fr_tm", "cmplnt_to_dt", "rpt_dt", "addr_pct_cd",
    "ky_cd", "ofns_desc", "pd_cd", "pd_desc", "crm_atpt_cptd_cd", "law_cat_cd", "boro_nm",
    "loc_of_occur_desc", "prem_typ_desc", "juris_desc", "parks_nm", "hadevelopt", "latitude",
    "longitude",
)
ARREST_COLUMNS = (
    "arrest_key", "arrest_date", "pd_cd", "pd_desc", "ky_cd", "ofns_desc", "law_code",
    "law_cat_cd", "arrest_boro", "arrest_precinct", "jurisdiction_code", "age_group",
    "perp_sex", "latitude", "longitude",
)
COLUMNS = {"complaints": COMPLAINT_COLUMNS, "arrests": ARREST_COLUMNS}
SOURCES = (
    Source("complaints", "historic", "qgea-i56i"),
    Source("complaints", "ytd", "5uac-w243"),
    Source("arrests", "historic", "8h9b-rp9u"),
    Source("arrests", "ytd", "uip8-fykc"),
)
META_COLUMNS = ("_source", "_dataset", "_dataset_version", "_ingested_at")


# ── Socrata ─────────────────────────────────────────────────────────────────────────────


class Socrata:
    def __init__(self, domain: str, app_token: str = "", timeout: int = 300):
        self.base = f"https://{domain}"
        self.session = requests.Session()
        if app_token:
            self.session.headers["X-App-Token"] = app_token
        self.timeout = timeout

    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        for attempt in range(1, 6):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                return resp
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                if attempt == 5:
                    raise
                wait = 10 * attempt
                log.warning("Socrata request failed (%s); retrying in %ss", exc, wait)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def version(self, dataset: str) -> int:
        """rowsUpdatedAt (epoch seconds): changes whenever the data is republished."""
        return int(self._get(f"{self.base}/api/views/{dataset}.json").json()["rowsUpdatedAt"])

    def count(self, dataset: str) -> int:
        rows = self._get(f"{self.base}/resource/{dataset}.json",
                         {"$select": "count(*) AS n"}).json()
        return int(rows[0]["n"])

    def pages(self, dataset: str, columns: tuple[str, ...], page_size: int, start: int = 0):
        """Yield DataFrames of string columns, in a stable order (:id), from row `start` on."""
        offset = start
        while True:
            resp = self._get(
                f"{self.base}/resource/{dataset}.csv",
                {"$select": ",".join(columns), "$order": ":id", "$limit": page_size,
                 "$offset": offset},
            )
            df = pd.read_csv(io.BytesIO(resp.content), dtype=str, keep_default_na=False,
                             na_values=[""])
            if df.empty:
                return
            df = df.reindex(columns=list(columns))  # a page can omit an all-empty column
            yield df
            offset += len(df)
            if len(df) < page_size:
                return


# ── Iceberg ─────────────────────────────────────────────────────────────────────────────


def strings_table(df: pd.DataFrame) -> pa.Table:
    """A page as an all-string Arrow table (nulls kept), whatever pandas inferred."""
    df = df.astype(object).where(df.notna(), None)
    schema = pa.schema([pa.field(c, pa.string()) for c in df.columns])
    return pa.Table.from_pandas(df, schema=schema, preserve_index=False)


def arrow_schema(subject: str) -> pa.Schema:
    return pa.schema([pa.field(c, pa.string()) for c in (*COLUMNS[subject], *META_COLUMNS)])


def bronze_table(catalog, subject: str):
    from pyiceberg.exceptions import NoSuchTableError

    ident = f"{NAMESPACE}.{subject}_raw"
    catalog.create_namespace_if_not_exists(NAMESPACE)
    try:
        return catalog.load_table(ident)
    except NoSuchTableError:
        table = catalog.create_table(ident, schema=arrow_schema(subject))
        with table.update_spec() as spec:
            spec.add_identity("_source")
        return table


def to_arrow(df: pd.DataFrame, subject: str, source: Source, version: int,
             ingested_at: str) -> pa.Table:
    df = df.astype(object).where(df.notna(), None)
    df["_source"] = source.name
    df["_dataset"] = source.dataset
    df["_dataset_version"] = str(version)
    df["_ingested_at"] = ingested_at
    return pa.Table.from_pandas(df, schema=arrow_schema(subject), preserve_index=False)


# ── download checkpoints ────────────────────────────────────────────────────────────────


def _chunk_key(prefix: str, offset: int, rows: int) -> str:
    return f"{prefix}{offset:010d}-{rows:07d}.parquet"


def _staged_chunks(prefix: str) -> tuple[list[tuple[str, int]], bool]:
    """The contiguous run of saved pages from offset 0 as [(key, rows)], and whether the
    download finished. A page after a gap (it cannot happen, but a half-cleaned prefix could
    leave one) is deleted so the resume offset is always exact."""
    keys = storage.list_keys(prefix)
    complete = f"{prefix}{COMPLETE_MARKER}" in keys
    chunks, stray, expected = [], [], 0
    for key in keys:
        name = key[len(prefix):]
        if name == COMPLETE_MARKER:
            continue
        try:
            offset, rows = (int(x) for x in name.removesuffix(".parquet").split("-"))
        except ValueError:
            stray.append(key)
            continue
        if offset == expected and not stray:
            chunks.append((key, rows))
            expected += rows
        else:
            stray.append(key)
    if stray:
        log.warning("discarding %d out-of-sequence checkpoint(s) under %s", len(stray), prefix)
        storage.delete_keys(stray)
        complete = False
    return chunks, complete


def stage_source(api: Socrata, source: Source, version: int, page_size: int) -> list[str]:
    """Save every page of this source's `version` to MinIO, resuming after the last page a
    previous attempt saved. Returns the checkpoint keys in order."""
    base = f"{STAGING_PREFIX}/{source.subject}/{source.name}/"
    prefix = f"{base}{version}/"
    stale = [k for k in storage.list_keys(base) if not k.startswith(prefix)]
    if stale:
        log.info("  %s/%s: discarding %d checkpoint(s) of an older version",
                 source.subject, source.name, len(stale))
        storage.delete_keys(stale)

    chunks, complete = _staged_chunks(prefix)
    offset = sum(rows for _, rows in chunks)
    if complete:
        log.info("  %s/%s: all %d rows already staged", source.subject, source.name, offset)
        return [k for k, _ in chunks]
    if offset:
        log.info("  %s/%s: resuming at row %d (%d page(s) already staged)",
                 source.subject, source.name, offset, len(chunks))
    for df in api.pages(source.dataset, COLUMNS[source.subject], page_size, start=offset):
        buf = io.BytesIO()
        pq.write_table(strings_table(df), buf, compression="zstd")
        key = _chunk_key(prefix, offset, len(df))
        storage.put_bytes(key, buf.getvalue(), "application/vnd.apache.parquet")
        chunks.append((key, len(df)))
        offset += len(df)
        log.info("  %s/%s: %d rows staged", source.subject, source.name, offset)
    storage.put_bytes(f"{prefix}{COMPLETE_MARKER}", b"", "text/plain")
    return [k for k, _ in chunks]


def read_chunks(keys: list[str]):
    """Yield the saved pages back as DataFrames, one at a time."""
    for key in keys:
        body = storage.get_bytes(key)
        if body is None:
            raise RuntimeError(f"checkpoint {key} disappeared before the commit")
        yield pq.read_table(io.BytesIO(body)).to_pandas()


def discard_staging(source: Source) -> None:
    keys = storage.list_keys(f"{STAGING_PREFIX}/{source.subject}/{source.name}/")
    if keys:
        storage.delete_keys(keys)


def replace_source(table, source: Source, frames, version: int) -> int:
    """Swap this source's partition for the new download, atomically (one commit)."""
    from pyiceberg.expressions import EqualTo

    ingested_at = datetime.now(UTC).isoformat(timespec="seconds")
    rows = 0
    with table.transaction() as tx:
        tx.delete(EqualTo("_source", source.name))
        for df in frames:
            tx.append(to_arrow(df, source.subject, source, version, ingested_at))
            rows += len(df)
            log.info("  %s/%s: %d rows committed", source.subject, source.name, rows)
    return rows


# ── entry point ─────────────────────────────────────────────────────────────────────────


def ingest(force: bool = False, only: str | None = None) -> dict:
    """Returns {"changed": [subject/source, ...], "rows": {...}} for the DAG to branch on."""
    from nyc_crime_scripts.lakehouse import catalog as get_catalog

    s = settings()
    api = Socrata(s.socrata_domain, s.socrata_app_token)
    catalog = get_catalog()
    state = storage.get_json(STATE_KEY, default={}) or {}
    changed, rows = [], {}
    for source in SOURCES:
        if only and source.subject != only:
            continue
        key = f"{source.subject}/{source.name}"
        version = api.version(source.dataset)
        if not force and state.get(key, {}).get("version") == version:
            log.info("%s unchanged (version %s); skipping", key, version)
            continue
        expected = api.count(source.dataset)
        log.info("%s: new version %s, %d rows to download", key, version, expected)
        keys = stage_source(api, source, version, s.socrata_page_size)
        # The file can be republished mid-download (or between attempts of a resumed one):
        # pages of two versions would be a mixed copy. Its checkpoints are discarded next run.
        if api.version(source.dataset) != version:
            raise RuntimeError(f"{key}: republished during the download; rerun to fetch it")
        staged = sum(int(k.rsplit("-", 1)[1].removesuffix(".parquet")) for k in keys)
        if staged < expected * 0.99:
            discard_staging(source)
            raise RuntimeError(f"{key}: downloaded {staged} rows, Socrata reports {expected}")
        table = bronze_table(catalog, source.subject)
        n = replace_source(table, source, read_chunks(keys), version)
        state[key] = {"version": version, "rows": n, "dataset": source.dataset,
                      "loaded_at": datetime.now(UTC).isoformat(timespec="seconds")}
        storage.put_json(STATE_KEY, state)
        discard_staging(source)
        changed.append(key)
        rows[key] = n
    return {"changed": changed, "rows": rows}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--force", action="store_true", help="download even if unchanged")
    p.add_argument("--only", choices=["complaints", "arrests"])
    args = p.parse_args()
    print(ingest(force=args.force, only=args.only))


if __name__ == "__main__":
    main()
