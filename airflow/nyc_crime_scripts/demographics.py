"""Who crime affects: complaint counts by the victim's and the suspect's age group, sex and race,
per year, crime type and precinct (Postgres table complaint_demographics).

The bronze ingest leaves these columns out, and re-downloading 17 million rows for them would
take most of a day. Socrata can aggregate on the server instead: one grouped query per year and
role returns about 60,000 rows in a few seconds, so the whole history is ~40 small requests.

Years before the current one come from the historic dataset, the current year from the
year-to-date one, by the complaint's occurrence date (CMPLNT_FR_DT), like crime_incidents. The
totals can differ slightly from crime_incidents (which falls back to the report date when the
occurrence date is missing, and keeps only one copy of a complaint published in both files).

Codes are decoded conservatively: NYPD doesn't document every one, so sex codes other than M and
F, race "(null)" and impossible ages ("-2", "1023") are grouped, not guessed at:

    sex    Male | Female | Other or not recorded   (other codes include businesses and the
                                                   People of the State of New York as victim)
    age    <18 | 18-24 | 25-44 | 45-64 | 65+ | Unknown
    race   as published, title-cased, with "(null)" folded into Unknown

    python -m nyc_crime_scripts.demographics
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import date

log = logging.getLogger(__name__)

HISTORIC, YTD = "qgea-i56i", "5uac-w243"
ROLES = {"victim": "vic", "suspect": "susp"}
AGE_GROUPS = ("<18", "18-24", "25-44", "45-64", "65+")
SEXES = {"M": "Male", "F": "Female"}
OTHER_SEX = "Other or not recorded"
UNKNOWN = "Unknown"

TABLE_SQL = """
CREATE TABLE complaint_demographics_new (
    year integer NOT NULL,
    crime_type_clean text NOT NULL,
    crime_category text NOT NULL,
    precinct integer,
    borough text,
    role text NOT NULL,          -- victim | suspect
    age_group text NOT NULL,
    sex text NOT NULL,
    race text NOT NULL,
    complaints integer NOT NULL
);
"""
INDEXES = {
    "idx_cd_year_type": "(year, crime_type_clean)",
    "idx_cd_precinct_year": "(precinct, year)",
    "idx_cd_borough_year": "(borough, year)",
}


def decode_age(raw: str | None) -> str:
    return raw if raw in AGE_GROUPS else UNKNOWN


def decode_sex(raw: str | None) -> str:
    return SEXES.get((raw or "").strip().upper(), OTHER_SEX)


def decode_race(raw: str | None) -> str:
    raw = (raw or "").strip()
    if not raw or raw.upper() in ("UNKNOWN", "(NULL)", "NULL"):
        return UNKNOWN
    return raw.title()  # "ASIAN / PACIFIC ISLANDER" -> "Asian / Pacific Islander"


def aggregate_rows(raw: list[dict], year: int, role: str) -> list[tuple]:
    """Socrata grouped rows -> table rows, merging the codes the decoding folds together."""
    from nyc_crime_scripts.taxonomy import crime_type, precinct_borough

    prefix = ROLES[role]
    merged: Counter = Counter()
    for r in raw:
        try:
            ky_cd = int(r["ky_cd"]) if r.get("ky_cd") else None
        except ValueError:
            ky_cd = None
        try:
            precinct = int(float(r["addr_pct_cd"])) if r.get("addr_pct_cd") else None
        except ValueError:
            precinct = None
        name, category = crime_type(ky_cd)
        key = (year, name, category, precinct,
               precinct_borough(precinct) if precinct is not None else None, role,
               decode_age(r.get(f"{prefix}_age_group")), decode_sex(r.get(f"{prefix}_sex")),
               decode_race(r.get(f"{prefix}_race")))
        merged[key] += int(r["n"])
    return [(*k, n) for k, n in merged.items()]


def fetch_year(api, dataset: str, year: int, role: str) -> list[dict]:
    prefix = ROLES[role]
    groups = f"ky_cd, addr_pct_cd, {prefix}_age_group, {prefix}_sex, {prefix}_race"
    return api._get(f"{api.base}/resource/{dataset}.json", {
        "$select": f"{groups}, count(*) AS n",
        "$where": (f"cmplnt_fr_dt between '{year}-01-01T00:00:00' "
                   f"and '{year}-12-31T23:59:59'"),
        "$group": groups,
        "$limit": 1_000_000,
    }).json()


def current_year(api) -> int:
    """The year the year-to-date file covers (its latest occurrence date)."""
    rows = api._get(f"{api.base}/resource/{YTD}.json",
                    {"$select": "max(cmplnt_fr_dt) AS d"}).json()
    return int(rows[0]["d"][:4]) if rows and rows[0].get("d") else date.today().year


def build_rows(api, first_year: int) -> list[tuple]:
    ytd_year = current_year(api)
    rows: list[tuple] = []
    for year in range(first_year, ytd_year + 1):
        dataset = YTD if year == ytd_year else HISTORIC
        for role in ROLES:
            raw = fetch_year(api, dataset, year, role)
            rows += aggregate_rows(raw, year, role)
        log.info("demographics %d (%s): %d rows so far", year, dataset, len(rows))
    return rows


def load(conn, rows: list[tuple]) -> None:
    """Swap the table in, like load_postgres: readers never see a half-loaded table."""
    conn.execute("DROP TABLE IF EXISTS complaint_demographics_new")
    conn.execute(TABLE_SQL)
    with conn.cursor() as cur, cur.copy(
            "COPY complaint_demographics_new (year, crime_type_clean, crime_category, precinct, "
            "borough, role, age_group, sex, race, complaints) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
    for idx, cols in INDEXES.items():
        conn.execute(f"DROP INDEX IF EXISTS {idx}_new")
        conn.execute(f"CREATE INDEX {idx}_new ON complaint_demographics_new {cols}")
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS complaint_demographics")
        conn.execute("ALTER TABLE complaint_demographics_new RENAME TO complaint_demographics")
        for idx in INDEXES:
            conn.execute(f"ALTER INDEX {idx}_new RENAME TO {idx}")
    conn.execute("ANALYZE complaint_demographics")


def refresh() -> dict:
    import psycopg

    from nyc_crime_scripts.bronze.ingest_socrata import Socrata
    from nyc_crime_scripts.config import settings

    s = settings()
    api = Socrata(s.socrata_domain, s.socrata_app_token)
    rows = build_rows(api, int(s.first_date[:4]))
    with psycopg.connect(s.pg_conninfo(), autocommit=True) as conn:
        load(conn, rows)
    complaints = {role: sum(r[9] for r in rows if r[5] == role) for role in ROLES}
    log.info("complaint_demographics loaded: %d rows, complaints per role %s", len(rows),
             complaints)
    return {"rows": len(rows), **complaints}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    refresh()
