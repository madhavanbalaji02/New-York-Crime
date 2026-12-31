"""The dates a message names, read by code: years, months, "three years earlier".

The planner proposes a period; these readers check that no date in the user's own words was lost
on the way ("in March 2025" answered with all of 2025), and give follow-ups their dates.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re

YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_NAMES = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")
_SHORT = {n[:3]: i + 1 for i, n in enumerate(_NAMES)} | {"sept": 9}
_ES = {n: i + 1 for i, n in enumerate(("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
                                      "agosto", "septiembre", "octubre", "noviembre", "diciembre"))}
_WORDS = {n: i + 1 for i, n in enumerate(_NAMES)} | _SHORT | _ES
# "may" and "march" are also ordinary words: they need a date beside them.
_MONTH = re.compile(
    r"\b(?P<m>january|february|april|june|july|august|september|october|november|december|jan|feb|mar|apr|"
    r"jun|jul|aug|sept?|oct|nov|dec|" + "|".join(_ES) + r")\b\.?|"
    r"(?:(?<=\bin )|(?<=\bto )|(?<=\band )|(?<=\bfrom )|(?<=\bsince )|(?<=\bthrough )|(?<=\bbetween )|"
    r"(?<=\bduring )|(?<=\blast )|(?<=\bjust )|(?<=\bonly )|(?<=\bof )|(?<=\bfor )|(?<=-))(?P<n>may|march)\b|"
    r"\b(?P<o>may|march)\b(?=\s+(?:\d|to\b|through\b|and\s+\w+\s+\d))", re.IGNORECASE)
_DAY = re.compile(r"\b(?:" + "|".join([*_NAMES, *_SHORT]) + r")\.?\s+\d{1,2}(?:st|nd|rd|th)?\b(?!\s*\d)|"
                  r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:" + "|".join([*_NAMES, *_SHORT, *_ES]) + r")\b|"
                  r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b", re.IGNORECASE)
PARTIAL = re.compile(r"\b(?:quarter|q[1-4]|half|summer|winter|spring|fall|autumn|weeks?|weekend|holidays?|"
                     r"christmas|thanksgiving|halloween|easter|days?|tonight|morning|night)\b", re.IGNORECASE)
_SPAN = re.compile(r"^\s*(?:\d{4}\s*)?(?:to|through|thru|until|-|–|a|hasta)\s*(?:the\s+end\s+of\s+)?$", re.IGNORECASE)
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "a": 1, "an": 1}
_SHIFT = re.compile(r"\b(?P<n>\d{1,2}|" + "|".join(_NUM) + r")\s+years?\s+(?P<w>earlier|before|prior|ago|later|after)\b",
                    re.IGNORECASE)
_STEP = re.compile(r"\b(?:the\s+)?(?:(?P<back>year\s+before(?:\s+that)?|(?:previous|prior|preceding)\s+year)|"
                   r"(?P<on>year\s+after(?:\s+that)?|(?:following|next)\s+year))\b", re.IGNORECASE)


def years(text: str) -> list[int]:
    return [int(y) for y in YEAR.findall(text or "")]


def names_day(text: str) -> bool:
    return bool(_DAY.search(text or ""))


def months(text: str) -> list[tuple[int, int, int]]:
    """(month, start, end) of every month the text names."""
    out = []
    for m in _MONTH.finditer(text or ""):
        g = "m" if m["m"] else "n" if m["n"] else "o"
        word = m[g].lower()
        out.append((_WORDS.get(word) or _WORDS[word[:3]], m.start(g), m.end(g)))
    return out


def month_span(text: str, year: int) -> tuple[str, str] | None:
    """"June" -> the month; "June through August" -> the span; None when it is neither."""
    named = months(text)
    if not named or names_day(text):
        return None
    if len({n for n, _, _ in named}) == 1:
        a = b = named[0][0]
    elif len(named) == 2 and (_SPAN.match(text[named[0][2]:named[1][1]]) or
                              re.search(r"\bbetween\s*$", text[:named[0][1]], re.IGNORECASE)):
        a, b = named[0][0], named[1][0]
        if a > b:
            return None
    else:
        return None
    return dt.date(year, a, 1).isoformat(), dt.date(year, b, calendar.monthrange(year, b)[1]).isoformat()


def shift(text: str) -> int | None:
    """"three years earlier" -> -3, "the following year" -> 1."""
    m = _SHIFT.search(text or "")
    if m:
        n = int(m["n"]) if m["n"].isdigit() else _NUM[m["n"].lower()]
        return n if m["w"].lower() in ("later", "after") else -n
    m = _STEP.search(text or "")
    return (-1 if m["back"] else 1) if m else None


def whole_years(start: str | None, end: str | None) -> bool:
    return bool(start and end) and start[5:] == "01-01" and end[5:] == "12-31"


def check(plan: dict, message: str, relative: bool = False) -> tuple[dict, str | None]:
    """(plan whose period agrees with the dates in the message, or a question to ask)."""
    p, named = dict(plan), sorted(set(years(message)))
    if relative:
        return p, None
    start, end = p.get("time_start"), p.get("time_end")
    if start and end and start > end:
        return p, None  # said to be backwards by the caller
    if named:
        if not start and not end:
            start, end = f"{named[0]}-01-01", f"{named[-1]}-12-31"
        lo, hi = int((start or "2006")[:4]), int((end or f"{max(named)}")[:4])
        compared = p.get("comparison") == "previous_year" or bool(p.get("include_percent_change"))
        inside = [y for y in named if lo - compared <= y <= hi]
        if len(inside) != len(named) or (len(named) == 1 and lo == hi != named[0] and not compared):
            return p, (f"Which dates do you mean? I read {', '.join(map(str, named))} in your question, but "
                       "could not work out the exact period.")
        p["time_start"], p["time_end"] = start, end
    if months(message) and len(named) <= 1 and p.get("comparison") in (None, "none", "between_areas"):
        year = named[0] if named else int(start[:4]) if start else None
        if year and (not start or whole_years(start, end)):
            span = month_span(message, year)
            if span is None:
                return p, "Which months do you mean? Please give the first and last date."
            p["time_start"], p["time_end"] = span
        elif start and end and not names_day(message):
            said = {n for n, _, _ in months(message)}
            if int(start[5:7]) not in said and int(end[5:7]) not in said:
                return p, "Which months do you mean? Please give the first and last date."
    return p, None
