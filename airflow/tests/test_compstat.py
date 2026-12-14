from datetime import date
from pathlib import Path

import pytest

from nyc_crime_scripts.compstat import ReportError, parse_report, to_rows

# Text of NYPD's CompStat report for the 75th Precinct, week of 11/30/2026 - 12/6/2026, as
# pypdf extracts it.
TEXT = (Path(__file__).parent / "fixtures" / "compstat_075pct.txt").read_text()


def by_category(report):
    return {r["category"]: r for r in report.rows}


def test_reads_the_heading_and_every_row():
    r = parse_report(TEXT)
    assert r.area_name == "75th Precinct"
    assert (r.week_start, r.week_end) == (date(2026, 11, 30), date(2026, 12, 6))
    assert len(r.rows) == 19  # the historical table below repeats labels; not read twice
    rows = by_category(r)
    assert (rows["Robbery"]["week"], rows["Robbery"]["week_prev"]) == (9, 19)
    assert (rows["Felony assault"]["ytd"], rows["Felony assault"]["ytd_prev"]) == (971, 1002)
    assert rows["Total major felonies"]["ytd"] == 2789
    assert rows["Robbery"]["chg_2yr"] == -36.6


def test_undefined_percentages_are_none():
    murder = by_category(parse_report(TEXT))["Murder"]
    assert murder["week"] == 0 and murder["chg_2yr"] == 8.3
    transit = by_category(parse_report(TEXT))["Transit crimes"]
    assert transit["chg_33yr"] is None  # printed as ***.*


def test_a_total_that_does_not_add_up_is_rejected():
    broken = TEXT.replace("TOTAL 58 71", "TOTAL 59 71", 1)
    with pytest.raises(ReportError, match="add up"):
        parse_report(broken)


def test_a_missing_felony_row_is_rejected():
    broken = "\n".join(line for line in TEXT.splitlines() if not line.startswith("Burglary"))
    with pytest.raises(ReportError, match="Burglary"):
        parse_report(broken)


def test_rows_for_the_table():
    rows = to_rows(parse_report(TEXT), "precinct", "75", "75th Precinct")
    first = rows[0]
    assert first[:9] == (date(2026, 11, 30), date(2026, 12, 6), 2026, "precinct", "75",
                         "75th Precinct", "Murder", 0, True)


def test_area_codes_come_from_the_list_page_patrol_boroughs_first():
    from nyc_crime_scripts.compstat import area_codes

    html = (
        '<a href="/assets/x/cs-en-us-075pct.pdf">75</a> <a href="cs-en-us-pbxn.pdf">Bronx N</a>'
        ' <a href="cs-en-us-075pct.pdf">again</a> <a href="cs-en-us-city.pdf">city</a>'
    )
    assert area_codes(html) == ["pbxn", "075pct"]
