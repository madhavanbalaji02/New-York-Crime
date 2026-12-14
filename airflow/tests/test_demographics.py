"""Victim/suspect profile decoding (demographics.py), offline."""

from nyc_crime_scripts import demographics as d


def test_decoding_is_conservative():
    assert d.decode_age("25-44") == "25-44"
    assert d.decode_age("1023") == d.decode_age("-2") == d.decode_age(None) == "Unknown"
    assert d.decode_sex("m") == "Male" and d.decode_sex("F") == "Female"
    assert d.decode_sex("D") == d.decode_sex("E") == d.decode_sex(None) == d.OTHER_SEX
    assert d.decode_race("ASIAN / PACIFIC ISLANDER") == "Asian / Pacific Islander"
    assert d.decode_race("(null)") == d.decode_race("UNKNOWN") == d.decode_race("") == "Unknown"


def test_aggregate_rows_maps_types_and_precincts_and_merges_folded_codes():
    raw = [
        {"ky_cd": "105", "addr_pct_cd": "75", "vic_age_group": "-2", "vic_sex": "M",
         "vic_race": "UNKNOWN", "n": "3"},
        {"ky_cd": "105", "addr_pct_cd": "75", "vic_age_group": "1023", "vic_sex": "M",
         "vic_race": "(null)", "n": "2"},  # same decoded group as the row above
        {"ky_cd": "105", "addr_pct_cd": None, "vic_age_group": "18-24", "vic_sex": "F",
         "vic_race": "BLACK", "n": "1"},
    ]
    rows = sorted(d.aggregate_rows(raw, 2024, "victim"), key=lambda r: r[-1])
    assert len(rows) == 2
    unknown = rows[-1]
    assert unknown == (2024, "Robbery", "Violent", 75, "Brooklyn", "victim", "Unknown", "Male",
                       "Unknown", 5)
    assert rows[0][3] is None and rows[0][4] is None  # no precinct, so no borough
