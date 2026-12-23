"""Nothing learned after a cutoff may reach a forecast made at that cutoff. Each test runs an
unmodified original script twice, on inputs that differ only in what was not yet known."""

import numpy as np
import pandas as pd
import pytest
from conftest import CUTOFF, ORIGIN, complaints

SCRIPTS = [("direct.py", "precinct", ORIGIN), ("recursive.py", "precinct", ORIGIN),
           ("recursive.py", "neighborhood", ORIGIN), ("city.py", ORIGIN)]
# What really happened: joined for scoring, never an input.
OUTCOMES = {"actual", "replay_final"}
EMBARGO = {"direct.py": 56, "recursive.py": 60, "city.py": 60}


def forecasts(out):
    return {k: v for k, v in out.items() if k not in OUTCOMES}


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda s: "-".join(s[:2]))
def test_later_reports_and_events_cannot_change_a_forecast(original, script):
    known = complaints()
    unknown = known["rpt"] > CUTOFF
    assert (known["day"][unknown] <= CUTOFF).any()  # some happened before the cutoff
    before, fitted_before = original(script[0], known, *script[1:], "vintage")
    # Without every complaint that had not been reported by the cutoff
    after, fitted_after = original(script[0], known[~unknown], *script[1:], "vintage")
    assert same(forecasts(before), forecasts(after))
    assert all(np.array_equal(a, b) for a, b in zip(fitted_before, fitted_after, strict=True))
    # ... and those complaints do matter for scoring, so the comparison is not vacuous.
    assert not np.array_equal(before["actual"], after["actual"])


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda s: "-".join(s[:2]))
def test_the_check_notices_a_leak(original, script):
    """The sensitivity run uses final data on purpose; the same comparison must flag it."""
    known = complaints()
    before, _ = original(script[0], known, *script[1:], "final")
    after, _ = original(script[0], known[known["rpt"] <= CUTOFF], *script[1:], "final")
    assert not same(forecasts(before), forecasts(after))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda s: "-".join(s[:2]))
def test_training_targets_stop_before_the_held_out_days(original, script):
    """The last 56 (direct) or 60 (recursive, citywide) days set the ranges, so no training
    target may fall in them."""
    known = complaints()
    first_held_out = CUTOFF - EMBARGO[script[0]] + 1
    _, fitted = original(script[0], known, *script[1:], "vintage")
    for day, changes in ((first_held_out, False), (first_held_out - 1, True)):
        extra = known[known["day"] == CUTOFF - 200].assign(day=day, rpt=day)
        _, now = original(script[0], pd.concat([known, *[extra] * 40]), *script[1:], "vintage")
        moved = any(not np.array_equal(a, b) for a, b in zip(fitted, now, strict=True))
        assert moved == changes, f"complaints on day {day - CUTOFF:+d}"


def test_outcomes_are_the_days_after_the_cutoff(original):
    known = complaints()
    out, _ = original("recursive.py", known, "precinct", ORIGIN, "vintage")
    later = known[(known["day"] > CUTOFF) & (known["day"] <= CUTOFF + 150)]
    want = [[((later["precinct"] == a) & (later["day"] == CUTOFF + h)).sum() for h in
             range(1, 151)] for a in out["keep"]]
    assert np.array_equal(out["actual"], want)
