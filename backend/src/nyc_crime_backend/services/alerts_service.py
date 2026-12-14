"""Unusual increases: precinct x crime type combinations whose latest 90 days of complaints are
far above what the same 90 days looked like in the three previous years.

    expected  = mean of the same calendar window in each of the BASELINE_YEARS years before
                (seasonally matched: a summer quarter is compared with past summers)
    p_value   = P(X >= observed) for X ~ Poisson(expected)

An alert needs all three: p_value < P_THRESHOLD, at least MIN_COUNT complaints, and at least
MIN_RATIO times the baseline. About 3,500 combinations are tested each time, so the threshold
is strict (0.001: about 3-4 false alarms expected by chance if nothing changed), and the
ratio and count floors keep "4 instead of 1" off the list.

Complaints also rise with policing (more officers, a new initiative), so the card calls these
"unusual increases in reported crime", not crime waves. Computed on request from the indexed
crime_incidents table and cached per latest data date: the data changes once a quarter.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Literal

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import crime_incidents as ci
from nyc_crime_backend.models.existing import precinct_names as pn
from nyc_crime_backend.schemas.alerts import Alert, AlertsResponse
from nyc_crime_backend.services.map_service import _as_date

WINDOW_DAYS = 90
BASELINE_YEARS = 3
P_THRESHOLD = 0.001
MIN_COUNT = 15
MIN_RATIO = 1.5
MAX_ALERTS = 25
# A precinct whose baseline windows held far fewer complaints than now was redrawn or new (the
# 116th opened in late 2024): its zero baseline is an artefact, not a rise.
MIN_BASELINE_SHARE = 0.25

# Crimes with someone harmed or something taken: reports here mostly come from victims. The
# rest (drugs, fare evasion, traffic, trespass ...) are counted when police make a stop, so a
# rise there usually means more enforcement; scope="all" includes them.
VICTIM_CATEGORIES = ("Violent", "Property", "Sex offense")
ALSO_VICTIM = ("Harassment",)
ENFORCEMENT_TYPES = (
    "Theft Of Services",
    "Possession Of Stolen Property",
    "Forgery",
    "Criminal Trespass",
    "Prostitution",
)

Scope = Literal["reported", "all"]

_cache: dict[tuple[date, str], AlertsResponse] = {}


def poisson_sf(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam), summed in log space so far-tail values stay nonzero."""
    if k <= 0:
        return 1.0
    if lam <= 0:
        return 0.0

    def log_pmf(i: int) -> float:
        return -lam + i * math.log(lam) - math.lgamma(i + 1)

    if k <= lam:  # the lower tail is the short one: 1 - P(X < k)
        return max(0.0, 1.0 - sum(math.exp(log_pmf(i)) for i in range(k)))
    # Upper tail: terms fall from i = k onward; stop once they no longer matter.
    first = log_pmf(k)
    total, i, term = 0.0, k, 1.0
    while term > 1e-17:
        term = math.exp(log_pmf(i) - first)
        total += term
        i += 1
    return math.exp(first) * total


def windows(last: date) -> tuple[tuple[date, date], list[tuple[date, date]]]:
    """(current window, the same window in each baseline year), as [start, end) dates."""
    end = last + timedelta(days=1)
    start = end - timedelta(days=WINDOW_DAYS)
    past = []
    for y in range(1, BASELINE_YEARS + 1):
        try:
            past.append((start.replace(year=start.year - y), end.replace(year=end.year - y)))
        except ValueError:  # 29 February
            s, e = start - timedelta(days=365 * y), end - timedelta(days=365 * y)
            past.append((s, e))
    return (start, end), past


def _scope_filter(scope: Scope) -> list:
    if scope == "all":
        return []
    return [
        or_(ci.c.CRIME_CATEGORY.in_(VICTIM_CATEGORIES), ci.c.CRIME_TYPE_CLEAN.in_(ALSO_VICTIM)),
        ci.c.CRIME_TYPE_CLEAN.not_in(ENFORCEMENT_TYPES),
    ]


def score(observed: int, past_counts: list[int]) -> tuple[float, float, float | None]:
    """(expected, p_value, ratio) for one combination."""
    expected = sum(past_counts) / len(past_counts) if past_counts else 0.0
    # A combination that never happened before still gets a small baseline, so a burst from
    # zero is judged against "about one" rather than dividing by zero.
    lam = max(expected, 0.5)
    ratio = observed / expected if expected > 0 else None
    return expected, poisson_sf(observed, lam), ratio


async def get_alerts(session: AsyncSession, scope: Scope = "reported") -> AlertsResponse:
    last = _as_date((await session.execute(select(func.max(ci.c.INCIDENT_DATE)))).scalar())
    if (last, scope) in _cache:
        return _cache[(last, scope)]
    (start, end), past = windows(last)

    def in_range(a: date, b: date):
        return and_(ci.c.INCIDENT_DATE >= a, ci.c.INCIDENT_DATE < b)

    # One scan over the four windows, labelled 0 (current) .. BASELINE_YEARS.
    period = case(
        (in_range(start, end), 0),
        *[(in_range(a, b), i + 1) for i, (a, b) in enumerate(past)],
    )
    rows = await session.execute(
        select(ci.c.PRECINCT, ci.c.CRIME_TYPE_CLEAN, period.label("period"), func.count())
        .where(
            ci.c.PRECINCT.is_not(None),
            ci.c.CRIME_TYPE_CLEAN.is_not(None),
            or_(in_range(start, end), *[in_range(a, b) for a, b in past]),
            *_scope_filter(scope),
        )
        .group_by(ci.c.PRECINCT, ci.c.CRIME_TYPE_CLEAN, period)
    )
    counts: dict[tuple[int, str], list[int]] = {}
    for precinct, crime_type, p, n in rows:
        counts.setdefault((precinct, crime_type), [0] * (BASELINE_YEARS + 1))[p] = n

    lookup = await session.execute(select(pn.c.precinct_id, pn.c.precinct_name, pn.c.borough))
    names, boroughs = {}, {}
    for pid, name, borough in lookup:
        names[pid], boroughs[pid] = name, borough

    totals: dict[int, list[int]] = {}
    for (precinct, _), c in counts.items():
        t = totals.setdefault(precinct, [0] * (BASELINE_YEARS + 1))
        for i, n in enumerate(c):
            t[i] += n
    stable = {p for p, t in totals.items() if min(t[1:]) >= MIN_BASELINE_SHARE * t[0]}

    alerts = []
    for (precinct, crime_type), c in counts.items():
        observed, history = c[0], c[1:]
        if observed < MIN_COUNT or precinct not in stable:
            continue
        expected, p_value, ratio = score(observed, history)
        if p_value < P_THRESHOLD and (ratio is None or ratio >= MIN_RATIO):
            alerts.append(
                Alert(
                    precinct=precinct,
                    precinct_name=names.get(precinct, f"Precinct {precinct}"),
                    borough=boroughs.get(precinct),
                    crime_type=crime_type,
                    observed=observed,
                    expected=round(expected, 1),
                    ratio=round(ratio, 2) if ratio is not None else None,
                    p_value=p_value,
                    history=history,
                )
            )
    alerts.sort(key=lambda a: (a.p_value, -(a.ratio or 99)))
    response = AlertsResponse(
        window_start=str(start),
        window_end=str(last),
        baseline_years=BASELINE_YEARS,
        scope=scope,
        tested=sum(1 for p, _ in counts if p in stable),
        skipped_precincts=sorted(set(totals) - stable),
        alerts=alerts[:MAX_ALERTS],
    )
    for key in [k for k in _cache if k[0] != last]:
        del _cache[key]
    _cache[(last, scope)] = response
    return response
