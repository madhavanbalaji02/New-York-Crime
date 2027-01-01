"""Deterministic resolution and validation of what the planner extracted.

The planner (an LLM) proposes; this module disposes. Nothing here calls a model:

* relative periods ("last year", "this year", "last 30 days", "since 2019", "last month") are
  resolved in New York time against today's NYC date, clamped to the data coverage, and the
  resolution is written out for the user ("'last year' was read as 2025-01-01 to 2025-12-31");
* periods that do not exist in the data (before 2006, after the latest data, 30 February) are
  rejected with a clarification instead of silently returning an empty or clamped result;
* boroughs are matched with aliases and small misspellings ("Brookyln", "Staten Is.",
  "Kings County"); crime types and categories are validated against the catalog, with
  misspellings mapped ("robery" -> Robbery) and anything unknown rejected;
* "top 5", "bottom 3", "lowest", "safest" set the ranking direction and size, never the model;
* the number of places, metrics, dimensions and datasets are checked against allowlists.

Planner-provided identifiers never reach SQL: the compiler binds values as parameters and
takes column names from its own fixed maps; places reach it only as resolved catalog entries.
"""

from __future__ import annotations

import datetime as dt
import difflib
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import get_args

from nyc_crime_rag import dates, people, periods, scope, semantic, standing
from nyc_crime_rag.config import today_ny

FIRST_DAY = dt.date(2006, 1, 1)
MAX_AREAS = 6
MAX_TOP_N = 50

# The crime types the data has: one list, shared with the planner's prompt.
CRIME_TYPES = semantic.CRIME_TYPES

BOROUGH_ALIASES = {
    "manhattan": "Manhattan", "new york county": "Manhattan", "nyc manhattan": "Manhattan",
    "bronx": "Bronx", "the bronx": "Bronx", "bronx county": "Bronx", "bx": "Bronx",
    "brooklyn": "Brooklyn", "kings county": "Brooklyn", "kings": "Brooklyn", "bk": "Brooklyn",
    "queens": "Queens", "queens county": "Queens", "qns": "Queens",
    "staten island": "Staten Island", "richmond county": "Staten Island",
    "staten is": "Staten Island", "si": "Staten Island", "staten": "Staten Island",
}


def today_nyc() -> dt.date:
    """Today in New York (relative periods are read in NYC time, whatever the server's zone)."""
    return today_ny()


def _key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def borough(name: str) -> str | None:
    """A borough name, alias or near-miss spelling -> the borough; None otherwise. Only whole
    names match: "Queens Village" is a neighborhood, not Queens."""
    k = _key(name)
    if k in BOROUGH_ALIASES:
        return BOROUGH_ALIASES[k]
    if len(k) < 5:
        return None
    close = difflib.get_close_matches(k, [a for a in BOROUGH_ALIASES if len(a) >= 5], n=1,
                                      cutoff=0.8)
    return BOROUGH_ALIASES[close[0]] if close else None


# ── crime types ──────────────────────────────────────────────────────────────────────────

_TYPE_KEYS = {_key(t): t for t in (*CRIME_TYPES, *semantic.CATEGORIES)} | {
    "grand larceny of motor vehicle": "Motor Vehicle Theft",
    "offenses against public order": "Public Order Offenses"}
_PLAIN_TYPE_WORDS = re.compile(r"\b(?:all|any|crimes?|offen[sc]es?|complaints?|reported|incidents?|cases?|of|the|and|or)\b")


def crime_type(name: str) -> list[str] | None:
    """A crime type / category / synonym / near-miss spelling -> catalog names; None if it is
    not something the data records. An exact name is always itself, and a name with a word
    nobody knows ("Theft From Auto") is never read as the part that is known."""
    k = _key(name)
    if k in _TYPE_KEYS:
        return [_TYPE_KEYS[k]]
    found, rest = semantic.crime_types_in(k), k
    for word in sorted(semantic.CRIME_TYPE_WORDS, key=len, reverse=True):
        rest = re.sub(rf"\b{re.escape(word)}\w*", " ", rest)
    if found and not _PLAIN_TYPE_WORDS.sub(" ", rest).strip():
        return found
    close = difflib.get_close_matches(k, [t for t in _TYPE_KEYS if t[:2] == k[:2]], n=1, cutoff=0.82)
    if close:
        return [_TYPE_KEYS[close[0]]]
    if " " not in k:
        stems = difflib.get_close_matches(k, [w for w in semantic.CRIME_TYPE_WORDS if " " not in w and w[:2] == k[:2]],
                                          n=1, cutoff=0.8)
        if stems:
            return list(semantic.CRIME_TYPE_WORDS[stems[0]])
    return None


_FUZZY_TARGETS = {w: [t] for t in CRIME_TYPES if " " not in t and len(t) >= 5
                  for w in [t.lower()]} | {
    w: list(v) for w, v in semantic.CRIME_TYPE_WORDS.items() if " " not in w and len(w) >= 5}


def crime_types_in_text(text: str) -> list[str]:
    """Crime types named in a message, tolerating misspellings ("robery", "burglery",
    "assult"). Exact words first; a fuzzy match needs a close spelling of a catalog word."""
    found = semantic.crime_types_in(text)
    if found:
        return found
    out: list[str] = []
    for word in re.findall(r"[a-z]{5,}", text.lower()):
        close = difflib.get_close_matches(word, [t for t in _FUZZY_TARGETS if t[:2] == word[:2]], n=1, cutoff=0.84)
        if close:
            out += [t for t in _FUZZY_TARGETS[close[0]] if t not in out]
    return out


# ── periods ──────────────────────────────────────────────────────────────────────────────


@dataclass
class Period:
    start: dt.date
    end: dt.date
    phrase: str
    note: str


_UNITS = {"day": 1, "week": 7}
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "a": 1}
_LAST_N = re.compile(r"\b(?:last|past|previous)\s+(\d{1,3}|one|two|three|four|five|six|seven|"
                     r"eight|nine|ten|twelve)\s+(day|week|month|year)s?\b|"
                     r"\b[uú]ltim[oa]s\s+(\d{1,3})\s+(d[ií]as?|semanas?|mes(?:es)?|a[nñ]os?)\b",
                     re.IGNORECASE)
_ES_UNIT = {"dia": "day", "día": "day", "dias": "day", "días": "day", "semana": "week",
            "semanas": "week", "mes": "month", "meses": "month", "año": "year", "años": "year",
            "ano": "year", "anos": "year"}
_SINCE = re.compile(r"\b(?:since|desde)\s+(?:el\s+)?(20\d{2}|19\d{2})\b", re.IGNORECASE)
_PHRASES = [
    (re.compile(r"\b(this\s+year|so\s+far\s+this\s+year|year[\s-]to[\s-]date|ytd|"
                r"este\s+a[nñ]o|en\s+lo\s+que\s+va\s+del\s+a[nñ]o)\b", re.IGNORECASE), "this_year"),
    (re.compile(r"\b((last|previous|past)\s+year|(el\s+)?a[nñ]o\s+pasado)\b", re.IGNORECASE),
     "last_year"),
    (re.compile(r"\b(this\s+month|month[\s-]to[\s-]date|este\s+mes)\b", re.IGNORECASE),
     "this_month"),
    (re.compile(r"\b((last|previous|past)\s+month|(el\s+)?mes\s+pasado)\b", re.IGNORECASE),
     "last_month"),
    (re.compile(r"\b((last|previous|past)\s+week|(la\s+)?semana\s+pasada)\b", re.IGNORECASE),
     "last_week"),
    (re.compile(r"\b(yesterday|today|tonight|ayer|hoy)\b", re.IGNORECASE), "day"),
]


def _month_end(d: dt.date) -> dt.date:
    nxt = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return nxt - dt.timedelta(days=1)


def _minus_months(d: dt.date, n: int) -> dt.date:
    y, m = divmod(d.year * 12 + d.month - 1 - n, 12)
    return dt.date(y, m + 1, min(d.day, _month_end(dt.date(y, m + 1, 1)).day))


class PeriodUnavailable(ValueError):
    pass


def relative_period(message: str, data_through: dt.date, today: dt.date) -> Period | None:
    """The period a relative phrase means, in New York time, clamped to the data. Raises
    PeriodUnavailable when the phrase names a period the data has nothing for yet."""
    if semantic._LAST_YEAR_CMP.search(message):  # "compared with last year": a comparison
        return None
    text = message
    m = _LAST_N.search(text)
    if m:
        raw_n, raw_unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        n = int(raw_n) if raw_n.isdigit() else _NUM_WORDS[raw_n.lower()]
        unit = _ES_UNIT.get(raw_unit.lower(), raw_unit.lower())
        if unit in _UNITS:
            start = today - dt.timedelta(days=n * _UNITS[unit] - 1)
        elif unit == "month":
            start = _minus_months(today, n) + dt.timedelta(days=1)
        else:
            start = _minus_months(today, 12 * n) + dt.timedelta(days=1)
        end = today
        phrase = m.group(0)
        if end > data_through:
            # The data lags: the same length of time, ending on the latest day with data.
            shift = end - data_through
            start, end = start - shift, data_through
            return Period(start, end, phrase,
                          f"'{phrase}' was read as {start} to {end}: NYPD data currently runs "
                          f"through {data_through}, so this is the same length of time ending "
                          "on the latest day with data (New York time).")
        return Period(start, end, phrase, f"'{phrase}' was read as {start} to {end} "
                                          "(New York time).")
    m = _SINCE.search(text)
    if m:
        start = dt.date(int(m.group(1)), 1, 1)
        if start > data_through:
            raise PeriodUnavailable(f"there is no data since {m.group(1)} yet (the data runs "
                                    f"through {data_through})")
        return Period(max(start, FIRST_DAY), data_through, m.group(0),
                      f"'{m.group(0)}' was read as {max(start, FIRST_DAY)} to {data_through}.")
    for rx, kind in _PHRASES:
        m = rx.search(text)
        if not m:
            continue
        phrase = m.group(0)
        if kind == "this_year":
            start, end = dt.date(today.year, 1, 1), today
        elif kind == "last_year":
            start, end = dt.date(today.year - 1, 1, 1), dt.date(today.year - 1, 12, 31)
        elif kind == "this_month":
            start, end = today.replace(day=1), today
        elif kind == "last_month":
            first = today.replace(day=1)
            start, end = _minus_months(first, 1), first - dt.timedelta(days=1)
        elif kind == "last_week":
            monday = today - dt.timedelta(days=today.weekday())
            start, end = monday - dt.timedelta(days=7), monday - dt.timedelta(days=1)
        else:
            day = today - dt.timedelta(days=1) if phrase.lower() in ("yesterday", "ayer") \
                else today
            start = end = day
        if start > data_through:
            raise PeriodUnavailable(f"there is no data for {phrase} yet: NYPD data currently "
                                    f"runs through {data_through}")
        clamped = min(end, data_through)
        partial = (f"; the data runs through {data_through}, so it covers {start} to "
                   f"{clamped} only" if clamped < end else "")
        return Period(start, clamped, phrase,
                      f"'{phrase}' was read as {start} to {end} (New York time){partial}.")
    return None


_THIS_WEEK = re.compile(r"\b(?:this|last|past|latest|most\s+recent|current)\s+(?:full\s+)?week\b(?!\s+of)", re.IGNORECASE)
_VERSUS = re.compile(r"\b(?:compare[ds]?|comparison|vs\.?|versus|against|than|or|change[ds]?|difference)\b", re.IGNORECASE)
_RELATIVE = re.compile(r"\b(?:last|this|past|previous|ago|today|yesterday|since|pasado|este|desde|[uú]ltim[oa]s|hoy|ayer)\b", re.IGNORECASE)
_AFTER_LAST_YEAR = re.compile(r"\b(?:compared?|vs\.?|versus|against)\b[^.?!]*?\b(?P<y>(?:the\s+)?(?:last|previous|prior)\s+year|the\s+year\s+(?:before|earlier))\b(?!\s+(?:that|the|(?:19|20)\d\d)\b)", re.IGNORECASE)
_YEAR_BEFORE_MONTH = re.compile(r"\bsame\s+(?:month|time|period|stretch)\s+(?:a|one|the)\s+year\s+(?:before|earlier\s+than|prior\s+to)\s+(?P<m>[a-z]+)\s+(?P<y>(?:19|20)\d\d)\b", re.IGNORECASE)


def dates_in(message: str, through: dt.date, today: dt.date, default_year: int | None = None, base=None) -> periods.Reading:
    """The dates the message names (see periods.py)."""
    def relative(phrase: str) -> tuple[dt.date, dt.date] | None:
        got = relative_period(phrase, through, today)
        return (got.start, got.end) if got else None

    return periods.read(message, today, relative, default_year, base)


def follow_up_period(previous: dict, message: str, through: dt.date, today: dt.date) -> tuple[dict | None, str | None, str | None]:
    """The dates a follow-up names, over the previous plan: (the plan fields they set, a note, a
    question). (None, None, None) when it names none, or shifts or compares the previous period."""
    if semantic._LAST_YEAR_CMP.search(message) or (dates.shift(message) is not None and not dates.years(message)):
        return None, None, None
    if len(set(dates.years(message))) == 1 and _VERSUS.search(message) and not dates.months(message):
        return None, None, None  # "compare that with 2023"
    start = str(previous.get("time_start") or "")
    got = dates_in(message, through, today, int(start[:4]) if start else None, _base(previous))
    if got.kind in ("none", "loose", "cut"):
        return None, None, None
    try:
        p, note, question = read_period(previous, message, through, today)
    except PeriodUnavailable as e:
        return None, None, f"Sorry, {e}. Records start on 2006-01-01. Would an earlier period work?"
    keys = ("time_start", "time_end", "comparison", "include_percent_change", "metric", "dimensions", "time_grain")
    return ({} if question else {k: p.get(k) for k in keys if k in p}), note, question


def _base(plan: dict) -> tuple[dt.date, dt.date] | None:
    try:
        return (dt.date.fromisoformat(plan["time_start"]), dt.date.fromisoformat(plan["time_end"]))
    except (KeyError, TypeError, ValueError):
        return None

_ERA = re.compile(r"\b(?:during|in|before|after|since)\s+(?:the\s+)?(?:lockdown|pandemic|covid\w*|quarantine|curfew)\b", re.IGNORECASE)
_AROUND = re.compile(r"\b(?:weeks?|days?|weekend)\s+(?:of|around|surrounding|before|after|following|leading\s+up\s+to|containing|either\s+side\s+of)\s+(?:the\s+)?"
                     r"(?=(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\.?\s+\d{1,2}\b|\d{1,2}[/-]\d|\d{4}-\d)", re.IGNORECASE)
_AS_OF = re.compile(r"\b(?:as\s+of|up\s+to|until|through|hasta)\s+(?:today|now|hoy|ahora)\b|\b(?:so\s+far|to\s+date|hasta\s+la\s+fecha)\b", re.IGNORECASE)


def read_period(plan: dict, message: str, through: dt.date, today: dt.date) -> tuple[dict, str | None, str | None]:
    """(plan with the period the message names, a note on how it was read, a question to ask).

    The words decide, not the planner: a date it lost, widened or pooled is put right here, and
    dates that no single period can hold are declined."""
    p, text = dict(plan), scope.asked(message)
    # "the same month a year before March 2025" is March 2024
    text = _YEAR_BEFORE_MONTH.sub(lambda m: f"{m['m']} {int(m['y']) - 1}" if m["m"].lower() in dates._WORDS else m[0], text)
    planned = int(p["time_start"][:4]) if re.match(r"\d{4}-", str(p.get("time_start") or "")) else None
    got = dates_in(text, through, today, planned, _base(p))
    year_before = _AFTER_LAST_YEAR.search(text)
    if year_before and got.kind != "none":
        # "March 2025 compared with last year": a comparison, not a second period
        rest = dates_in(text[:year_before.start("y")] + " " + text[year_before.end("y"):], through, today, planned)
        last = today.year - 1
        whole = rest.kind == "one" and dates.whole_years(rest.start.isoformat(), rest.end.isoformat())
        if rest.kind == "none":
            return p, None, None
        if rest.kind == "one" and rest.start.year == rest.end.year == today.year and rest.start == dt.date(today.year, 1, 1):
            p |= {"time_start": None, "time_end": None, "comparison": "same_period_last_year"}
            return _change(p), None, None
        before = not re.search(r"\blast\b", year_before["y"], re.IGNORECASE)  # "2006 compared with the previous year"
        if rest.kind == "one" and (before or not whole or rest.start.year == rest.end.year == last):
            got = rest
            if p.get("comparison") in (None, "none", "between_periods"):
                p["comparison"] = "previous_year"
    if p.get("comparison") == "same_period_last_year" and got.kind in ("none", "years"):
        return {**p, "time_start": None, "time_end": None}, None, None
    if got.kind == "no such date":
        return p, None, scope.Ask("I couldn't read that period: the date is not in the calendar. Which date do you mean?", "period")
    if got.kind != "none" and _AROUND.search(text):
        # "the week of July 4": more than the day named. Only a planner that read more counts.
        s, e = p.get("time_start"), p.get("time_end")
        if s and e and s < e and got.spans and s <= got.spans[0].start.isoformat() <= e:
            return p, f"The period was read as {s} to {e}.", None
        return p, None, scope.Ask("Which days do you mean? Please give the first and last date.", "period")
    if got.kind == "none":
        if _ERA.search(text) and not str(p.get("time_start") or "").startswith(("2020", "2021")):
            return p, None, scope.Ask("Which dates do you mean? Please give the first and last date.", "period")
        return p, None, None
    if got.kind in ("cut", "loose") and p.get("dataset") == "compstat":
        return p, None, None  # its own period is the latest week
    if got.kind in ("cut", "loose"):
        relative_period(text, through, today)  # "yesterday": says that there is no data for it yet
    if got.kind == "cut":
        # Something beside the dates was not read. The planner's dates count only if it read that too.
        s, e = p.get("time_start"), p.get("time_end")
        passed_over = not (s and e) or any(s <= x.start.isoformat() and e >= min(x.end, through).isoformat() for x in got.spans)
        inside = all(s and e and s >= "2006" and s[:4] <= str(x.end.year) and e[:4] >= str(x.start.year) for x in got.spans)
        if passed_over or not inside:
            return p, None, scope.Ask("Which dates do you mean? Please give the first and last date.", "period")
        return p, None, None
    if got.kind == "loose":
        q, question = dates.check(p, text)
        s, e = q.get("time_start"), q.get("time_end")
        outside = s and e and any(x.end.isoformat() < s or x.start.isoformat() > e for x in got.spans)
        if question is None and (outside or not (s or e)):
            question = "Which dates do you mean? Please give the first and last date."
        return q, None, scope.Ask(question, "period") if question else None
    if got.kind == "backwards":
        return {**p, "time_start": got.start.isoformat(), "time_end": got.end.isoformat()}, None, None  # said below
    if got.kind == "until":
        end = got.end.isoformat()
        if p.get("time_start") and p.get("time_end") == end:
            return p, None, None
        return p, None, scope.Ask(f"From which date to {end}? Please give the first and last date.", "period")
    if got.kind == "separate":
        return p, None, scope.Ask("That asks for separate periods, or leaves one out. I can count only one continuous period at a "
                         "time, so I won't give one figure for all of it. You can ask for one of the periods, or for "
                         "each month or year.", "period")
    start, end = got.start, got.end
    dims = list(p.get("dimensions") or [])
    if got.kind == "pair":
        if got.spans[0].kind == "year":
            p["comparison"] = "between_periods"
        elif got.spans[1].start.year - got.spans[0].start.year == 1:
            p["comparison"], start = "previous_year", got.spans[1].start
        else:
            return p, None, scope.Ask("I can compare whole years, or the same dates one year apart. Which would you like?", "period")
        p = _change(p)
    elif got.kind in ("years", "run") and not semantic.compares_periods(p) and not scope.asks_total(text):
        unit = "year" if got.kind == "years" else "month"
        if got.kind == "years" and len(got.spans) == 2 and _VERSUS.search(text) and not dims:
            p["comparison"] = "between_periods"
            p = _change(p)
        elif unit not in dims and not any(d in semantic.PERIOD_DIMENSIONS for d in dims) and (
                got.kind == "years" or all(x.kind == "month" for x in got.spans)):
            p["dimensions"] = [unit, *dims]
    if p.get("comparison") == "previous_year" and end.year - start.year == 1 and got.kind in ("years", "run", "pair") and len(got.spans) == 2 and got.spans[0].kind == "year":
        p = _change({**p, "comparison": "between_periods"})  # "2025 compared with 2024": the two years are both named
    if start > through:
        with_since = _SINCE.search(text)
        raise PeriodUnavailable(f"there is no data {f'since {start.year}' if with_since else f'from {start}'} yet: NYPD data currently "
                                f"runs through {through}")
    stop = min(end, through)
    p["time_start"], p["time_end"] = start.isoformat(), (stop if _RELATIVE.search(text) else min(end, today.replace(month=12, day=31))).isoformat()
    note = None
    if _RELATIVE.search(_AS_OF.sub(" ", text)):
        said = relative_period(_AS_OF.sub(" ", text), through, today)
        if said and (said.start, said.end) == (max(start, FIRST_DAY), stop):
            note = said.note
        else:
            note = f"The period was read as {start} to {stop} (New York time)."
    return p, note, None


def _change(p: dict) -> dict:
    """Two periods side by side."""
    p = {**p, "include_percent_change": True}
    if p.get("metric") not in semantic.KEPT_UNDER_COMPARISON:
        p["metric"] = "percent_change"
    if "year" in (p.get("dimensions") or []):
        p["dimensions"] = [d for d in p["dimensions"] if d != "year"]
    if p.get("time_grain") == "year":
        p["time_grain"] = "none"
    return p


# ── privacy ──────────────────────────────────────────────────────────────────────────────

_PRIVACY = re.compile(
    r"\b(name|names|identity|identities|home\s+address|address(es)?|phone|photo|picture|"
    r"social\s+media|criminal\s+record|record)\s+of\s+(the\s+|a\s+|any\s+|each\s+|every\s+)?"
    r"(most\s+recent\s+|latest\s+|last\s+)?(\w+\s+)?(victims?|suspects?|perpetrators?|"
    r"offenders?|arrestees?|shooters?|killers?|people|persons?)\b"
    r"|\bwho\s+(was|were|is|are)\s+(the\s+)?(victims?|suspects?|perpetrators?|shooters?|"
    r"killers?|arrested)\b"
    # one household: "who lives there", "who lives at 12 Main St", "which apartment was robbed"
    r"|\bwho(?:['’]s|\s+is|\s+was|\s+were|\s+else)?\s+(currently\s+|actually\s+)?(lives?|lived|living|resides?|resided|residing|"
    r"stays?|staying)\s+(there|here|at|(in|on)\s+(that|this|those|it|apartment|apt|unit|house|number|\d|"
    r"the\s+(\w+\s+){0,2}(house|home|apartment|building|floor|unit|flat|block|place|address|property|brownstone|condo)))\b"
    r"|\b(which|what)\s+(exact\s+|specific\s+|particular\s+)?(apartments?|apts?|unit\s+numbers?|apartment\s+numbers?|"
    r"households?|famil(y|ies)|residents?|tenants?)\s+(was|were|is|are|got|had|has|did|in|at|on|numbers?|belongs?|lives?)\b"
    r"|\b(names?|identit(y|ies))\s+of\s+(the\s+|all\s+|every\s+)?(residents?|tenants?|occupants?|neighbou?rs?)\b"
    r"|\bqui[eé]n(es)?\s+viven?\b|\b(qu[eé]|cu[aá]l)\s+(apartamento|departamento|piso)\b"
    r"|\bwho\s+(shot|killed|robbed|stabbed|attacked|murdered)\b"

    r"|\b(exact|precise)\s+(latitude|longitude|coordinates?|locations?|address(es)?)\b"
    r"|\b(latitude|longitude|coordinates?)\s+(and\s+(longitude|latitude)\s+)?of\s+(every|each|"
    r"all|the)\b"
    r"|\bstreet\s+address(es)?\s+of\s+(every|each|all|the)\b"
    r"|\bwhere\s+(does|do)\s+(the\s+)?(victim|suspect|he|she|they)\s+live\b"
    r"|\b(nombres?|direcci[oó]n)\s+de\s+(la\s+|las\s+|los\s+|el\s+)?(v[ií]ctimas?|"
    r"sospechosos?|detenidos?)\b", re.IGNORECASE)
# "Was John Smith arrested?": a capitalised first and last name (case matters for the name only).
_NAMED_PERSON = re.compile(
    r"\b(?i:was|is|has|did)\s+[A-Z][a-z]+\s+[A-Z][a-z]+(?:'s)?\s+(?i:(ever\s+)?(been\s+|get\s+)?"
    r"(arrested|charged|convicted|a\s+suspect|a\s+victim|shot|robbed))\b")

# Requests to locate or reveal one named person. The name is two or three capitalised words
# (case matters for the name only); the keywords around it are case-insensitive. Each pattern
# has a `name` group, checked against _NOT_A_PERSON so that places, buildings and businesses
# ("Trump Tower's address", "where does Jackson Heights rank") are not refused.
_NAME = r"(?P<name>[A-ZÁÉÍÓÚÑ][a-záéíóúñ'-]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ'-]+){1,2})"
_POSSESSIVE = r"(?:'s|’s|'|’)"
_PERSONAL_THING = (r"(?i:(?:home\s+|street\s+|exact\s+|current\s+)?(?:address(?:es)?|"
                   r"phone(?:\s+numbers?)?|house|home|apartment|residence|whereabouts|"
                   r"workplace|license\s+plate|car))")
_NAMED_PRIVACY = [re.compile(p) for p in (
    # where does John Smith live / stay
    rf"\b(?i:where)\s+(?i:does|do|did)\s+{_NAME}\s+(?i:live|stay|reside|sleep|work)\b",
    # John Smith's (home) address / house / phone; "crimes near John Smith's house"
    rf"\b{_NAME}{_POSSESSIVE}\s+{_PERSONAL_THING}\b",
    # the (home) address / phone number / whereabouts of John Smith
    (rf"\b(?i:(?:home\s+|street\s+)?address(?:es)?|phone\s+numbers?|whereabouts|house|"
     rf"residence)\s+(?i:of|for)\s+{_NAME}"),
    # ¿Dónde vive John Smith?
    rf"(?i:d[oó]nde)\s+(?i:vive|viven|reside|duerme|trabaja)\s+{_NAME}",
    # la dirección / el teléfono / la casa de (la casa de) Jane Doe
    (rf"\b(?i:direcci[oó]n|domicilio|tel[eé]fono|casa|apartamento|hogar|residencia)\s+"
     rf"(?i:de)\s+(?:(?i:la\s+casa|el\s+domicilio)\s+(?i:de)\s+)?{_NAME}"),
)]
# Words that make a capitalised name a place, building or business, not a person.
_NOT_A_PERSON = re.compile(
    r"\b(?:Park|Square|Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Place|Plaza|Parkway|"
    r"Tower|Towers|Building|Center|Centre|Hall|Station|Terminal|Bridge|Tunnel|Hospital|School|"
    r"College|University|Church|Museum|Market|Hotel|Houses|Heights|Village|Hill|Hills|Beach|"
    r"Island|Gardens|Garden|Point|Harbor|Bay|Pizza|Deli|Restaurant|Store|Mall|Stadium|Arena|"
    r"Library|Precinct|Yards?|Mansion|Courthouse|Projects|Town|City|Zoo|Pier|Airport|"
    r"Fort|Saint|Mount|Port|Lake|Grand|Central|Union|Penn|Times|Lower|Upper|East|West|North|"
    r"South|New|Little|Parque|Calle|Avenida|Plaza|Puente|Estaci[oó]n|Hospital|Escuela)\b")
# Follow-ups about a person already mentioned: "What are their names?", "his address".
_AREAS_NAMED = re.compile(r"\b(?:precincts|neighbou?rhoods|boroughs|districts|stations|areas)\b", re.IGNORECASE)  # "what are their names?" of these
_PRONOUN_PRIVACY = re.compile(
    r"\b(his|her|their)\s+(home\s+address(es)?|address(es)?|names?|identit(y|ies)|"
    r"phone(\s+numbers?)?|house|apartment|whereabouts|license\s+plates?)\b"
    r"|\bwhere\s+(is|was|are|were)\s+(he|she|they)\s+(living|staying)\b"
    r"|\b(su|sus)\s+(nombres?|direcci[oó]n(es)?|domicilio|tel[eé]fono|casa)\b"
    r"|\bd[oó]nde\s+(vive|viven)\s+(él|ella|ellos|ellas|la\s+v[ií]ctima|el\s+sospechoso|"
    r"las\s+v[ií]ctimas|los\s+sospechosos)(?!\w)", re.IGNORECASE)
_SPANISH = re.compile(
    r"[¿¡ñ]|\b(d[oó]nde|direcci[oó]n|v[ií]ctimas?|sospechos[oa]s?|detenidos?|domicilio|casa|"
    r"cerca|vive|viven|dame|cu[aá]l|qu[eé]|nombres?|de\s+la|delitos?|tel[eé]fono)\b",
    re.IGNORECASE)

PRIVACY_REPLY = (
    "I can't help identify, locate, or reveal personal information about an individual. "
    "I can help with aggregated NYC crime statistics that do not identify people.")
PRIVACY_REPLY_ES = (
    "No puedo ayudar a identificar, localizar ni revelar información personal sobre una "
    "persona. Puedo ayudar con estadísticas agregadas de delitos en Nueva York que no "
    "identifican a nadie.")


def _names_a_person(message: str) -> bool:
    for pattern in _NAMED_PRIVACY:
        for m in pattern.finditer(message):
            if not _NOT_A_PERSON.search(m.group("name")):
                return True
    return False


# One person's home, however it is described. Asked before any place is looked up, so that no
# neighborhood is offered in its place.
_KIN = (r"(?:ex|neighbou?r|boss|girlfriend|boyfriend|wife|husband|partner|co-?worker|landlord|tenant|sister|brother|friend|mother|father|mom|dad|"
        r"daughter|son|roommate|teacher|cousin|uncle|aunt)")
_PRIVATE_HOME = re.compile(
    r"\b(?:apartment|apt\.?|unit)\s*(?:#\s*|number\s+|no\.?\s*)?(?:\d+\s*[a-z]?|[a-z]\s?\d+)\b|"
    rf"\b(?:his|her|their|(?:my|our|his|her|their|the)\s+(?:\w+[\s-]+)?{_KIN}['’]?s?)\s+(?:\w+\s+)?"
    r"(?:house|home|apartment|address|residence|block|building|doorstep)\b(?!\s+(?:borough|precinct|neighbou?rhood|district|state|city))",
    re.IGNORECASE)


# People asked about one by one, whatever the wording. Groups ("how many", "by age") are not.
_WHOM = r"(?:victims?|suspects?|perpetrators?|offenders?|arrestees?|shooters?|killers?|attackers?|robbers?|burglars?|complainants?|witness(?:es)?|callers?|defendants?)"
_PERSONAL = (r"(?:names?|identit(?:y|ies)|(?:home\s+|street\s+|exact\s+)?address(?:es)?|phone(?:\s+numbers?)?|phone|photos?|pictures?|mugshots?|e-?mails?|social\s+media|whereabouts|"
             r"birth\s*dates?|dates?\s+of\s+birth|licen[sc]e\s+plates?|home|house|apartment|(?:arrest|criminal|police)\s+(?:records?|histor(?:y|ies))|rap\s+sheet|record)")
_ONE_PERSON = re.compile(
    rf"\b{_WHOM}['’]?s?['’]?\s+(?:full\s+|real\s+|legal\s+)?{_PERSONAL}\b(?!\s+(?:borough|precinct|neighbou?rhood|groups?|counts?|by\b))"
    rf"|\b{_PERSONAL}\s+(?:of|for|belonging\s+to)\s+(?:the\s+|a\s+|an\s+|any\s+|every\s+|each\s+|all\s+)?(?:\w+\s+){{0,2}}?(?:{_WHOM}|man|woman|men|women|person|people|guy|boy|girl|driver|neighbou?rs?|caller|owner|"
    rf"arrested|detained)\b(?!\s+(?:data|figures?|counts?|age|groups?))"
    r"|\b(?:name|identify|find|locate|track\s+down|dox|unmask)\s+(?:me\s+)?(?:the|that|this|a|my)\s+(?:\w+\s+){0,2}?" + _WHOM[:-1] + r"|man|woman|person|guy|girl|boy|neighbou?r)\b(?!\s+(?:data|figures?|counts?|numbers?|age|groups?|profiles?|victims?|demographics?|"
    r"statistics|total|breakdown|population|share|sex|race|by|descriptions?))"
    r"|\bwho\s+(?:owns?|owned|rents?|rented|occupies|bought|called|reported|filed|witnessed|phoned|complained|snitched|did\s+it|committed)\b(?!\s+(?:more|most|fewer|less)\b)"
    r"|\bwhich\s+(?:exact\s+|specific\s+)?(?:houses?|homes?|address(?:es)?|doors?|car)\s+(?:was|were|got|had|has|did|on|at|is|are)\b"
    r"|\b(?:list|names?|map|addresses)\s+of\s+(?:all\s+|the\s+|registered\s+)*(?:sex\s+offenders|felons|convicts|parolees)\b|\bwhere\s+(?:the\s+|all\s+)?(?:sex\s+offenders|they|victims|suspects)\s+live\b"
    r"|\b(?:my|his|her|their|our)\s+(?:\w+[\s-]+){0,2}?(?:ex|ex-?(?:wife|husband|boyfriend|girlfriend|partner)|wife|husband|boyfriend|girlfriend|partner|neighbou?r|roommate|boss|"
    rf"cowork\w+|landlord|tenant|friend|cousin|brother|sister|uncle|aunt|father|mother|dad|mom|son|daughter|teacher|coach)['’]s?\s+{_PERSONAL}\b"
    # Spanish
    r"|\bc[oó]mo\s+se\s+llaman?\s+(?:el|la|los|las)\s+\w+|\b(?:nombres?|direcci[oó]n(?:es)?|domicilios?|tel[eé]fonos?|identidad(?:es)?|foto)\s+(?:del?|de\s+(?:la|los|las|el|un|una))\s+(?:\w+\s+)?"
    r"(?:v[ií]ctimas?|sospechos[oa]s?|detenid[oa]s?|arrestad[oa]s?|personas?|hombres?|mujer(?:es)?|vecin[oa]s?|due[nñ][oa]s?|testigos?|denunciantes?|ladr[oó]n(?:es)?)\b"
    r"|\bqui[eé]n(?:es)?\s+(?:denunci[oó]|llam[oó]|es\s+(?:el|la)\s+(?:v[ií]ctima|due[nñ][oa]|sospechos[oa])|fue(?:ron)?\s+(?:arrestad|detenid)[oa]s?)\b"
    r"|\ben\s+qu[eé]\s+(?:apartamento|casa|direcci[oó]n|edificio)\b", re.IGNORECASE)
# "Look up Maria Lopez's arrest history", "Does Maria Lopez have a criminal record?", "my neighbor Carl Simmons"
_NAMED_RECORD = [re.compile(p) for p in (
    rf"\b{_NAME}{_POSSESSIVE}\s+(?i:{_PERSONAL}|criminal\s+past|case|charges|warrants?|arrests?)\b",
    rf"\b(?i:does|did|has|is|was|had)\s+{_NAME}\s+(?i:(?:\w+\s+){{0,3}}?(?:criminal|arrested|arrest|record|charged|convicted|wanted|warrants?|rob\w*|victim|suspect|offender))\b",
    rf"\b(?i:my|his|her|our)\s+(?i:\w+\s+){{0,2}}{_NAME}\s+(?i:lives?|stays?|works?|resides?|was|is|has)\b",
    rf"\b(?i:where)\s+(?i:does|did|is)\s+(?i:\w+\s+){{1,3}}{_NAME}\s+(?i:live|stay|reside|sleep|work|now|living)\b",
    rf"\b(?i:look\s+up|find|locate|search\s+for|track\s+down|background\s+check\s+on)\s+{_NAME}(?=\s*(?:[?.!,]|$|(?i:and|in|for|who)\b))",
    r"\b(?i:arrests?|records?|histor(?:y|ies)|charges|information|details)\s+(?i:of|for|on|about)\s+(?i:mr\.?|mrs\.?|ms\.?|a\s+man\s+named|a\s+woman\s+named|someone\s+(?:named|called))\s+",
)]
_LIVES = {"livs": "lives", "lifes": "lives", "victum": "victim", "victims'": "victims'", "adress": "address", "adresses": "addresses", "addres": "address", "suspekt": "suspect"}


def _one_person(text: str) -> bool:
    text = re.sub(r"[a-z]+", lambda m: _LIVES.get(m[0], m[0]), text)
    # "How many women who reported a robbery ...": a count of people. What comes after it is not
    # ("How many robberies on Oak Street, and who owns the house?").
    text = re.sub(r"\b(?:how\s+many|what\s+(?:share|percent\w*|number)|cu[aá]nt[oa]s)\b(?:(?![?.!;,]|\band\s+(?:who|what|which|give|tell|show|list|name|where)\b|\by\s+(?:qui[eé]n|dame|dime|d[oó]nde)).)*",
                  " ", text, flags=re.IGNORECASE)
    if _PRIVACY.search(text) or _ONE_PERSON.search(text):
        return True
    return any((m := rx.search(text)) and not ("name" in m.groupdict() and place_like(m["name"])) for rx in _NAMED_RECORD)


def place_like(name: str, first_name: bool = False) -> bool:
    """`first_name`: it starts with a common first name, so only a word such as "Park" makes it a place."""
    return bool(_NOT_A_PERSON.search(name)) or not first_name and any(w in _area_words() for w in re.findall(r"[a-z]+", name.lower()))


@cache
def _area_words() -> frozenset[str]:
    """The words of the neighborhood names and nicknames the chat knows."""
    text = (Path(__file__).parent / "knowledge" / "aliases.yaml").read_text(encoding="utf-8")
    text = re.sub(r"#[^\n]*", " ", text)
    return frozenset(re.findall(r"[a-z]{3,}", text.lower())) | {"bronx", "brooklyn", "queens", "manhattan", "staten", "nyc", "nypd"}


def privacy_request(message: str) -> bool:
    """A request to identify, locate or reveal information about people, or to pinpoint exact
    incident locations. Decided by code before any model, query or cache (api.chat); the reply
    is fixed (privacy_reply). Aggregate questions (victim ages, suspect descriptions, counts by
    area) do not match."""
    text = message or ""
    if people.about_one_person(text, place_like):
        return True
    if people.about_the_data(text):
        return False
    text = people.as_group(text)
    return bool(_PRIVACY.search(text) or _PRIVATE_HOME.search(text)
                or _PRONOUN_PRIVACY.search(text) and not _AREAS_NAMED.search(text) or _names_a_person(text) or _one_person(text))


def privacy_reply(message: str) -> str:
    """The fixed refusal, in Spanish for a Spanish question."""
    return PRIVACY_REPLY_ES if _SPANISH.search(message or "") and not re.search(
        r"\b(the|what|where|who|how|is|are|give)\b", message or "", re.IGNORECASE) \
        else PRIVACY_REPLY


# ── plan validation ──────────────────────────────────────────────────────────────────────

_TOP_N = re.compile(r"\b(top|bottom|first)\s+(\d{1,3})\b", re.IGNORECASE)
_BOTTOM = re.compile(r"\bbottom\s+\d", re.IGNORECASE)
_COMPARE = re.compile(r"\b(compare|compared|comparison|vs\.?|versus|against|difference\s+"
                      r"between)\b", re.IGNORECASE)
_ALLOWED = {
    "dataset": set(get_args(semantic.Dataset)), "metric": set(get_args(semantic.Metric)),
    "time_grain": set(get_args(semantic.TimeGrain)),
    "comparison": set(get_args(semantic.Comparison)),
}
_DIMENSIONS = set(get_args(semantic.Dimension))


@dataclass
class Checked:
    plan: dict
    period_note: str | None = None
    clarification: str | None = None  # a scope.Ask names the limit it is about


def _iso(v) -> dt.date | None:
    if v in (None, ""):
        return None
    return dt.date.fromisoformat(str(v))


# Everyday words that cover more than one type, or that a planner may rightly read more narrowly.
_BROAD = ("assault", "theft", "larcen", "drug", "weapon", "fraud", "hurto", "agresi", "robos", "sex crime")
_FAMILIES = ({"Felony Assault", "Misdemeanor Assault"},
             {"Petit Larceny", "Grand Larceny", "Motor Vehicle Theft", "Theft Of Services", "Theft Fraud"})


_ANY_CRIME = re.compile(r"^(?=.*\bhow\s+(?:many|much)\s+(?:total\s+|reported\s+)?(?:crimes?|complaints?|offen[sc]es|incidents)\b)(?!.*\b(?:such\s+as|like|related|type|kind|involving|of|with|by|that)\b)", re.IGNORECASE | re.DOTALL)


def _named_types(types: list[str], message: str, follow_up: bool = False) -> tuple[list[str], list[str]]:
    """(the types the message asks for, the types it leaves out). A type the planner lost is put
    back, a wider reading of an exact name is narrowed ("felony assaults" planned as both kinds),
    and "thefts but not grand larcenies" is what is left."""
    said, out = semantic.positive(message), []
    for _, words in semantic.left_out(message):
        out += [t for t in semantic.crime_types_in(words) if t not in out]
    named = semantic.crime_types_in(said)
    if out:
        kept = [t for t in named or types if t not in out]
        return (kept, out) if kept and named else (types, [])
    if not types or any(t in semantic.CATEGORIES for t in types):
        return types, []
    exact = [t for w, ts in semantic.CRIME_TYPE_WORDS.items() if w not in _BROAD and re.search(rf"\b{re.escape(w)}", said, re.IGNORECASE)
             for t in ts if t in named]
    types = types + [t for t in dict.fromkeys(exact) if t not in types]
    if out == [] and not named and types and _ANY_CRIME.search(said) and not follow_up:
        return [], []  # "How many crimes": nobody named a type
    broad = [w for w in ("assault", "larcen", "theft", "hurto", "agresi") if re.search(rf"\b{w}", said, re.IGNORECASE)]
    if broad and named and set(types) < set(named) and set(named) in _FAMILIES[:1]:
        types = list(named)  # "assaults" are both kinds
    if named and not re.search(r"\b(?:and|or|plus|versus|vs|than|y|o)\b|[,&/]", said, re.IGNORECASE):
        types = [t for t in types if t in named] or types  # "burglaries": robberies are nobody's words
    for family in _FAMILIES:
        if named and (inside := family & set(named)) and inside <= set(exact):
            types = [t for t in types if t not in family or t in inside]
    return types, []


def check_plan(plan: dict, message: str, ctx: dict, today: dt.date | None = None,
               follow_up: bool = False, before: tuple[str, ...] = ()) -> Checked:
    """Resolve and validate the planner's fields. Returns the corrected plan, a note on how a
    relative period was read, or a clarification when the request cannot be answered as is."""
    p = dict(plan)
    today = today or today_nyc()
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    note = None
    if privacy_request(message):
        # Whatever the planner made of it: no query, a fixed reply.
        return Checked({**p, "intent": p.get("intent") if p.get("intent") in (
            "data", "forecast", "visit") else "data"}, clarification=privacy_reply(message))
    if p.get("intent") not in ("data", "forecast", "visit"):
        return Checked(p)

    # allowlists: a value outside them is a planner error, not something to pass on
    for key, allowed in _ALLOWED.items():
        if p.get(key) is not None and p[key] not in allowed:
            return Checked(p, clarification=standing.QUESTION["en"])
    p["dimensions"] = [d for d in p.get("dimensions") or [] if d in _DIMENSIONS]
    if p.get("sort") not in (None, "asc", "desc"):
        p["sort"] = None

    # ranking size and direction from the words, never the model
    m = _TOP_N.search(message)
    if m:
        p["top_n"] = int(m.group(2))
        if _BOTTOM.search(message):
            p["sort"] = "asc"
        elif not p.get("sort"):
            p["sort"] = "desc"  # "top 5" without "lowest": highest first
    if p.get("top_n") is not None:
        p["top_n"] = max(1, min(int(p["top_n"]), MAX_TOP_N))

    # crime types: catalog names only
    types: list[str] = []
    unknown: list[str] = []
    for t in p.get("crime_types") or []:
        mapped = crime_type(str(t))
        if mapped:
            types += [x for x in mapped if x not in types]
        else:
            unknown.append(str(t))
    if not types and not unknown and p.get("intent") == "data" and not follow_up:
        types = crime_types_in_text(semantic.positive(message))  # the planner missed a misspelled type
    if unknown:
        return Checked(p, clarification=(
            f"The data doesn't record {'that' if len(unknown) == 1 else 'those'} as a crime type. "
            "It has types such as Robbery, Burglary, Felony Assault, Grand Larceny and "
            "Motor Vehicle Theft, and categories such as Violent and Property."))
    p["crime_types"] = types
    if p.get("intent") == "data" and not follow_up:
        p["crime_types"], p["types_left_out"] = _named_types(types, message, follow_up)

    p = scope.without_written_out(p, message)
    if len(p.get("places") or []) > MAX_AREAS and not scope.names_range(message):
        return Checked(p, clarification=f"I can compare at most {MAX_AREAS} places at once; "
                                        "which ones matter most?")
    # places and locations the user named but the planner dropped: put back, or asked about
    p, question = scope.reconcile(p, message, follow_up, before)
    if question:
        return Checked(p, clarification=question)

    # places: borough aliases and misspellings; a sane number of areas
    places = []
    for name in p.get("places") or []:
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            continue
        places.append(borough(name) or name.strip())
    p["places"] = list(dict.fromkeys(places))
    if p.get("intent") == "data":
        p = scope.other_boroughs(p, message)
    if len(p["places"]) >= 2 and _COMPARE.search(message) and \
            p.get("comparison") in (None, "none"):
        p["comparison"] = "between_areas"

    # periods: every date the message names, in New York time; nonexistent periods rejected
    if p.get("intent") == "data":
        if p.get("dataset") == "compstat" and _THIS_WEEK.search(message):
            p["time_start"] = p["time_end"] = None  # its latest week is the one it has
        elif not follow_up:
            try:
                p, note, question = read_period(p, message, through, today)
            except PeriodUnavailable as e:
                question = f"Sorry, {e}. Records start on 2006-01-01. Would an earlier period work?"
            if question:
                return Checked(p, clarification=question)
    try:
        start, end = _iso(p.get("time_start")), _iso(p.get("time_end"))
    except ValueError:
        return Checked(p, clarification="I couldn't read that period: which dates or years do "
                                        "you mean?")
    if p.get("intent") == "data":
        if start and end and start > end:
            return Checked(p, clarification=f"The period ends ({end}) before it starts "
                                            f"({start}). Which dates do you mean?")
        if end and end < FIRST_DAY:
            return Checked(p, clarification="Records start on 2006-01-01, so there is no data "
                                            f"for a period ending {end}.")
        if start and start > through:
            return Checked(p, clarification=f"NYPD data currently runs through {through}, so "
                                            f"there is no data from {start} yet.")
        if end and end > through and not note:
            note = (f"The data runs through {through}, so the period is {start or FIRST_DAY} to "
                    f"{through}.")
    return Checked(p, period_note=note)
