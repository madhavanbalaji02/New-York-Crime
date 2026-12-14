"""NYPD CompStat weekly reports: the newest crime numbers NYPD publishes.

Full complaint records come out once a quarter, so the rest of the site ends one to four
months before today. CompStat is NYPD's own weekly summary: one PDF per area, replaced every
week, with this week, the last 28 days and the year to date against the same periods a year
earlier, for the seven major felonies and a dozen other measures (transit, housing, shootings,
hate crimes ...). Figures are preliminary, and CompStat's categories are its own, not the
complaint data's crime types.

    https://www.nyc.gov/assets/nypd/downloads/pdf/crime_statistics/cs-en-us-{code}.pdf
    code: city | pbxn, pbbn, ... (patrol boroughs) | 001pct ... 123pct (precincts)

The list of files is read from NYPD's "Borough and Precinct Crime Stats" page each run, so a
renamed or split area is picked up (the Bronx became pbxn + pbxs in 2026, and the old pbbx file
stayed online, frozen in May). Only reports for the same week as the citywide one are kept: a
file NYPD stopped updating must not pass as current.

Output: compstat_weekly, one row per (week_end, area_type, area_id, category). Each PDF only
ever shows the current week, so history accumulates from the first run on. Every report is
checked before it is kept: the TOTAL row must equal the sum of the seven major felonies in all
three periods, or the report is rejected (a layout change must not load wrong numbers).

    python -m nyc_crime_scripts.compstat [--force]
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime

log = logging.getLogger(__name__)

BASE_URL = "https://www.nyc.gov/assets/nypd/downloads/pdf/crime_statistics/cs-en-us-{code}.pdf"
LIST_URL = "https://www.nyc.gov/site/nypd/stats/crime-statistics/borough-and-precinct-crime-stats.page"
# Used when the list page can't be read.
PATROL_BOROUGHS = ("pbxn", "pbxs", "pbbn", "pbbs", "pbmn", "pbms", "pbqn", "pbqs", "pbsi")
_CODE = re.compile(r"cs-en-us-((?:pb[a-z]{2})|(?:\d{3}pct))\.pdf")
# PDF row label -> (category, is one of the seven major felonies). Order = display order.
CATEGORIES = {
    "Murder": ("Murder", True),
    "Rape": ("Rape", True),
    "Robbery": ("Robbery", True),
    "Fel. Assault": ("Felony assault", True),
    "Burglary": ("Burglary", True),
    "Gr. Larceny": ("Grand larceny", True),
    "G.L.A.": ("Grand larceny auto", True),
    "TOTAL": ("Total major felonies", False),
    "Transit": ("Transit crimes", False),
    "Housing": ("Housing crimes", False),
    "Petit Larceny": ("Petit larceny", False),
    "Retail Theft": ("Retail theft", False),
    "Misd. Assault": ("Misdemeanor assault", False),
    "UCR Rape*": ("Rape (FBI definition)", False),
    "Other Sex Crimes": ("Other sex crimes", False),
    "Shooting Vic.": ("Shooting victims", False),
    "Shooting Inc.": ("Shooting incidents", False),
    "Hate Crimes": ("Hate crimes", False),
    "Traffic Fatalities": ("Traffic fatalities", False),
}
_NUM = r"(?:-?[\d,]+(?:\.\d+)?|\*+\.\*)"
_LABEL = "|".join(re.escape(k) for k in CATEGORIES)
# A label, then 12 numbers: week, 28 days and year to date (this year, last year, % change
# each), then the 2-, 16- and 33-year % changes.
_ROW = re.compile(rf"^({_LABEL})\s+((?:{_NUM}\s+){{11}}{_NUM})\s*$")
_WEEK = re.compile(r"(\d{1,2}/\d{1,2}/\d{4})\s+Through\s+(\d{1,2}/\d{1,2}/\d{4})")
_AREA = re.compile(r"CompStat\s+(.+?)\s*$", re.M)

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS compstat_weekly (
    week_start  date NOT NULL,
    week_end    date NOT NULL,
    year        integer NOT NULL,
    area_type   text NOT NULL CHECK (area_type IN ('city', 'patrol_borough', 'precinct')),
    area_id     text NOT NULL,
    area_name   text NOT NULL,
    category    text NOT NULL,
    sort_order  integer NOT NULL,
    is_major    boolean NOT NULL,
    week        integer, week_prev integer,
    d28         integer, d28_prev integer,
    ytd         integer, ytd_prev integer,
    chg_2yr     real, chg_16yr real, chg_33yr real,
    loaded_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (week_end, area_type, area_id, category)
)
"""
COLUMNS = ("week_start", "week_end", "year", "area_type", "area_id", "area_name", "category",
           "sort_order", "is_major", "week", "week_prev", "d28", "d28_prev", "ytd", "ytd_prev",
           "chg_2yr", "chg_16yr", "chg_33yr")


@dataclass
class Report:
    area_name: str
    week_start: date
    week_end: date
    rows: list[dict] = field(default_factory=list)


class ReportError(ValueError):
    """The PDF did not read as a CompStat report we can trust."""


def _count(token: str) -> int | None:
    return None if "*" in token else int(token.replace(",", ""))


def _pct(token: str) -> float | None:
    return None if "*" in token else float(token.replace(",", ""))


def _date(s: str) -> date:
    return datetime.strptime(s, "%m/%d/%Y").date()


def parse_report(text: str) -> Report:
    """Reads the text of one CompStat PDF page. Raises ReportError if anything is off."""
    week = _WEEK.search(text)
    area = _AREA.search(text)
    if not week or not area:
        raise ReportError("no week or area heading")
    # Only the current-period table: the historical perspective below repeats the labels.
    body = text.split("Historical Perspective")[0]
    report = Report(area.group(1).strip(), _date(week.group(1)), _date(week.group(2)))
    for line in body.splitlines():
        m = _ROW.match(line.strip())
        if not m:
            continue
        t = m.group(2).split()
        category, is_major = CATEGORIES[m.group(1)]
        report.rows.append({
            "category": category, "is_major": is_major,
            "sort_order": list(CATEGORIES).index(m.group(1)),
            "week": _count(t[0]), "week_prev": _count(t[1]),
            "d28": _count(t[3]), "d28_prev": _count(t[4]),
            "ytd": _count(t[6]), "ytd_prev": _count(t[7]),
            "chg_2yr": _pct(t[9]), "chg_16yr": _pct(t[10]), "chg_33yr": _pct(t[11]),
        })
    _check(report)
    return report


def _check(report: Report) -> None:
    found = {r["category"] for r in report.rows}
    required = {c for c, major in CATEGORIES.values() if major} | {"Total major felonies"}
    missing = required - found
    if missing:
        raise ReportError(f"{report.area_name}: rows not found: {sorted(missing)}")
    total = next(r for r in report.rows if r["category"] == "Total major felonies")
    majors = [r for r in report.rows if r["is_major"]]
    for col in ("week", "week_prev", "d28", "d28_prev", "ytd", "ytd_prev"):
        if sum(r[col] or 0 for r in majors) != total[col]:
            raise ReportError(
                f"{report.area_name}: the seven felonies don't add up to TOTAL ({col})"
            )
    if (report.week_end - report.week_start).days != 6:
        raise ReportError(f"{report.area_name}: the week is not 7 days")


def pdf_text(data: bytes) -> str:
    import io

    from pypdf import PdfReader

    return PdfReader(io.BytesIO(data)).pages[0].extract_text()


def to_rows(report: Report, area_type: str, area_id: str, area_name: str) -> list[tuple]:
    year = report.week_end.year
    return [
        (report.week_start, report.week_end, year, area_type, area_id, area_name, r["category"],
         r["sort_order"], r["is_major"], r["week"], r["week_prev"], r["d28"], r["d28_prev"],
         r["ytd"], r["ytd_prev"], r["chg_2yr"], r["chg_16yr"], r["chg_33yr"])
        for r in report.rows
    ]


def _download(session, code: str) -> bytes:
    url = BASE_URL.format(code=code)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                return r.content
            raise ReportError(f"{code}: HTTP {r.status_code}, not a PDF")
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def area_codes(html: str) -> list[str]:
    """PDF codes linked from NYPD's list page, patrol boroughs first."""
    codes = sorted(set(_CODE.findall(html)))
    return [c for c in codes if c.startswith("pb")] + [c for c in codes if c.endswith("pct")]


def _areas(conn, http) -> list[tuple[str, str, str]]:
    """(area_type, area_id, pdf code) for the city, the patrol boroughs and every precinct."""
    try:
        codes = area_codes(http.get(LIST_URL, timeout=60).text)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read the list page (%s); using the known areas", exc)
        codes = []
    if len(codes) < 50:
        precincts = [r[0] for r in conn.execute("SELECT precinct_id FROM precinct_names")]
        codes = list(PATROL_BOROUGHS) + [f"{p:03d}pct" for p in sorted(precincts)]
    areas = [("city", "city", "city")]
    for code in codes:
        if code.startswith("pb"):
            areas.append(("patrol_borough", code, code))
        else:
            areas.append(("precinct", str(int(code[:3])), code))
    return areas


def _upsert(conn, rows: list[tuple]) -> None:
    keys = ("week_end", "area_type", "area_id", "category")
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c not in keys)
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO compstat_weekly ({', '.join(COLUMNS)}) VALUES ({placeholders}) "
            f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates}, loaded_at = now()",
            rows,
        )


def refresh(force: bool = False) -> dict:
    import psycopg
    import requests

    from nyc_crime_scripts.config import settings

    http = requests.Session()
    # nyc.gov answers some non-browser agents with an HTML page instead of the PDF.
    http.headers["User-Agent"] = "Mozilla/5.0 (compatible; nyc-crime-dashboard CompStat reader)"
    with psycopg.connect(settings().pg_conninfo(), autocommit=True) as conn:
        conn.execute(TABLE_SQL)
        city = parse_report(pdf_text(_download(http, "city")))
        have = conn.execute(
            "SELECT 1 FROM compstat_weekly WHERE week_end = %s AND area_type = 'city'",
            (city.week_end,),
        ).fetchone()
        if have and not force:
            log.info("CompStat week ending %s already loaded", city.week_end)
            return {"refreshed": False, "week_end": str(city.week_end)}

        loaded, rejected = 0, []
        for area_type, area_id, code in _areas(conn, http):
            try:
                report = city if code == "city" else parse_report(pdf_text(_download(http, code)))
                if report.week_end != city.week_end:
                    raise ReportError(f"stale: week ending {report.week_end}")
            except Exception as exc:  # noqa: BLE001 - one bad report must not stop the rest
                log.warning("skipping %s: %s", code, exc)
                rejected.append(code)
                continue
            _upsert(conn, to_rows(report, area_type, area_id, report.area_name))
            loaded += 1
            time.sleep(0.3)  # be gentle with nyc.gov
        conn.execute("ANALYZE compstat_weekly")
    log.info("CompStat week ending %s: %d reports loaded, %d rejected %s",
             city.week_end, loaded, len(rejected), rejected)
    if loaded < 50:
        raise RuntimeError(f"only {loaded} CompStat reports loaded; rejected: {rejected}")
    return {"refreshed": True, "week_end": str(city.week_end), "loaded": loaded,
            "rejected": rejected}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    refresh(force=p.parse_args().force)
