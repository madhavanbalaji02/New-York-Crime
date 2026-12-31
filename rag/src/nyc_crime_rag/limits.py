"""Limits in the user's words that the plan must hold, or that no query here can apply.

The compiler guarantees that every constraint in the plan reaches the SQL. This module guards the
step before it: a limit the planner dropped is put back when the plan has a field for it, and a
limit no field can express ("on weekends", "at gunpoint", "each day") is declined by name.
"""

from __future__ import annotations

import re

from nyc_crime_rag import semantic

_CLOCK = r"\d{1,2}(?::\d{2})?\s*(?:[ap]\.?\s?m\b\.?|o['’]?clock)"
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?"
_NO_FIELD = [(re.compile(rx, re.IGNORECASE), what, offer) for rx, what, offer in (
    ((rf"\b(?:at\s+night|night[\s-]?time|overnight|late\s+night|after\s+(?:dark|midnight)|before\s+dawn|at\s+(?:noon|midnight)|"
     rf"in\s+the\s+(?:mornings?|afternoons?|evenings?)|during\s+(?:the\s+)?(?:night|day|day\s?time|rush\s+hour|school\s+hours|"
     rf"business\s+hours)|(?:morning|evening)\s+rush|rush\s+hour|daytime|{_CLOCK}|de\s+noche|por\s+la\s+noche)\b"),
     "I can't limit a figure to a time of day", "I can show it for each hour of the day."),
    ((rf"\b(?:week[\s-]?ends?|weekdays?(?!\s*\?)|(?:on|every|each)\s+{_WEEKDAY}|{_WEEKDAY}\s+(?:nights?|mornings?|only)|"
     r"holidays?|christmas|thanksgiving|halloween|new\s+year['’]?s|fin(?:es)?\s+de\s+semana)\b"),
     "I can't limit a figure to certain days", "I can show it for each day of the week."),
    ((r"\b(?:(?:each|every|per|single|individual)\s+(?:single\s+)?(?:day|date|week)(?!\s+of\s+the)|daily|weekly|day\s+by\s+day|"
     r"week\s+by\s+week|by\s+(?:day|date|week)(?!\s+of|day)|cada\s+(?:d[ií]a|semana)|per\s+quarter|by\s+quarter|quarterly)\b"),
     "I can't break a figure down by single day, week or quarter", "I can show it by month, day of the week or hour."),
    ((r"\b(?:gun\s?point|knife\s?point|armed|unarmed|(?:with|using|by|involving)\s+(?:a\s+|an\s+)?(?:guns?|firearms?|kni(?:fe|ves)|"
     r"weapons?|handguns?)|stabb(?:ed|ings?)|a\s+mano\s+armada)\b"),
     "the complaint records here do not say whether a weapon was used", "I can give the figure for all of them."),
    (r"\b(?:fatal(?:ly|ities)?|non[\s-]?fatal|deadly|injur(?:y|ies|ed)|hospitali[sz]ed|died|deaths?)\b",
     "the records here do not say whether anyone was hurt or killed", "I can count murders or shooting incidents."),
    (r"\b(?:solved|unsolved|cleared|clearance|convict(?:ed|ions?)|charged|dismissed|prosecuted|sentenced)\b",
     "the data does not say how a case ended", "I can give arrests per 100 complaints."),
    ((r"\b(?:domestic|hate\s+crimes?|bias\s+crimes?|gang[\s-]?related|gangs?|homeless|tourists?|immigrants?|off[\s-]?duty|"
     r"mentally\s+ill|repeat\s+offenders?)\b"), "the complaint records here do not say that", "I can give the figure without it."),
    ((r"\b(?:black|white|hispanic|latin[oa]s?|asian)\s+(?:victims?|suspects?|people|persons?|men|women|m[ae]n|residents?|"
     r"arrest(?:s|ees)?)\b"), "I can't limit a figure to one race", "I can show victim or suspect profiles by race."),
    ((r"\bby\s+(?:streets?|blocks?|address(?:es)?|premises|location\s+types?|weapons?|zip|zip\s+codes?|motives?)\b|"
     r"\b(?:which|what)\s+(?:streets?|blocks?|address(?:es)?|premises|corners?|intersections?)\b|"
     r"\bwhere\s+(?:do|did|does)\s+(?:most\s+)?[\w\s]{3,30}\s+(?:happen|occur|take\s+place)\b"),
     "I can't break figures down by street, address or type of place", "I can show neighborhoods, precincts or boroughs."),
    ((r"\b(?:list|show(?:\s+me)?|give\s+me)\s+(?:me\s+)?(?:every|each|all(?:\s+of)?(?:\s+the)?|the\s+(?:latest|last|most\s+recent))\s+"
     r"(?:\d+\s+)?(?:individual\s+|single\s+)?(?:incidents?|reports?|cases?|records?)\b"),
     "I don't list individual records", "I can give counts by area or time."),
    ((r"\b(?:what|how)\b[^.?!]{0,40}\b(?:average|mean|median)\b|\bon\s+average\b|"
      r"\baverage\s+(?:number|count|daily|weekly|monthly|yearly|annual)\b|"
     r"\b(?:average|mean|median)\s+(?:\w+\s+){1,4}(?:per|an?|each|every|by)\b"),
     "I can't work out averages", "I can give the totals."),
    (r"\b(?:correlat\w+|cause[ds]?|because|predict(?:s|ed)?\s+by|linked\s+to|due\s+to)\b",
     "the data can't show causes or links between things", "I can give the counts side by side."),
)]
# Breakdown words, and the plan field value each one means.
_BY = [*semantic._GRAIN, *semantic._AREA_DIM,
       (re.compile(r"\b(?:each|every)\s+borough\b(?!\s+(?:but|except|besides))", re.IGNORECASE), "borough"),
       (re.compile(r"\b(?:each|every)\s+precinct\b", re.IGNORECASE), "precinct"),
       (re.compile(r"\b(?:each|every)\s+neighbou?rhood\b", re.IGNORECASE), "neighborhood"),
       (re.compile(r"\b(?:each|every)\s+council\s+district\b", re.IGNORECASE), "council_district"),
       (re.compile(r"\b(?:which|what)\s+month\b", re.IGNORECASE), "month"),
       (re.compile(r"\b(?:which|what)\s+day\s+of\s+the\s+week\b", re.IGNORECASE), "day_of_week")]
_TOP_WORD = re.compile(r"\b(?:which|what|the|top)\s+(two|three|four|five|six|seven|eight|nine|ten|\d{1,2})\s+"
                       r"(?:\w+\s+){0,2}?(?:neighbou?rhoods?|precincts?|boroughs?|districts?|stations?|crimes?|types?|areas)\b", re.IGNORECASE)
_NUM = {w: i for i, w in enumerate(("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 2)}
_SINGLE = re.compile(r"\b(?:which|what)\s+(?:\w+\s+){0,2}?(?:neighbou?rhood|precinct|borough|district|station|month|year|hour)\s+"
                     r"(?:\w+\s+){0,2}?(?:had|has|saw|was|is|recorded|reported)\s+the\s+(?:most|highest|fewest|lowest|least)\b", re.IGNORECASE)


_HOLIDAY = (("christmas eve", "12-24"), ("christmas", "12-25"), ("halloween", "10-31"),
            ("new year's eve", "12-31"), ("new year", "01-01"))


def _one_day(found: str, text: str, day: str) -> bool:
    if re.search(r"day$|days$|week", found, re.IGNORECASE) and not re.search("holiday", found, re.IGNORECASE):
        return False
    low = text.lower().replace("’", "'")
    name = next(((n, d) for n, d in _HOLIDAY if n in low), None)
    return bool(name) and day[5:] == name[1]


_MEAN = r"(?:averages?|mean|typical)"
_AVERAGE = [(re.compile(rf"\b{_MEAN}\b[^.?!]{{0,60}}\b(?:per|an?|each|every)\s+{u}\b|\b(?:per|an?|each|every)\s+{u}\b"
                        rf"[^.?!]{{0,20}}\b{_MEAN}\b|\b(?:{adj})\s+{_MEAN}\b|\b{_MEAN}\s+(?:{adj}|{u})\b", re.IGNORECASE), u)
            for u, adj in (("month", "monthly"), ("year", "yearly|annual"))]
_PER_OTHER = re.compile(r"\b(?:per|an?|each|every|by)\s+(?:day|week|hour|quarter|precinct|borough|neighbou?rhood|district|"
                        r"station|capita|person|resident|100)|\b(?:dai|week|hour|quarter)ly\b", re.IGNORECASE)


def average_per(text: str) -> str | None:
    """"month" or "year" when the message asks for an average over months or over years only."""
    found = [u for rx, u in _AVERAGE if rx.search(text)]
    return found[0] if len(found) == 1 and not _PER_OTHER.search(text) else None


def unsupported(plan: dict, message: str) -> tuple[str, str] | None:
    """(what can't be applied, what can be offered) for a limit no plan field can hold."""
    text = message
    dims = set(plan.get("dimensions") or [])
    for t in ("average rate", "dangerous weapons", "weapons charges", "weapon possession"):
        text = re.sub(t, " ", text, flags=re.IGNORECASE)
    shown = {"I can't limit a figure to certain days": "day_of_week", "I can't limit a figure to a time of day": "hour"}
    for rx, what, offer in _NO_FIELD:
        m = rx.search(text)
        if not m:
            continue
        if plan.get("average_per") and what == "I can't work out averages":
            continue  # over whole months or years, by code
        if plan.get("dataset") == "compstat" and re.search("week|day", m[0], re.IGNORECASE):
            continue  # its own period is the week
        if plan.get("time_start") and plan.get("time_start") == plan.get("time_end") and \
                _one_day(m[0], text, plan["time_start"]):
            continue  # "on Christmas Day 2024" is one date, and the plan holds it
        if m[0].lower().startswith("where") and dims & set(semantic.AREA_DIMENSIONS):
            continue  # "where do most robberies happen": answered by area
        if shown.get(what) in (plan.get("dimensions") or []) and not re.search(
                r"\bon(?:ly)?\b|" + _CLOCK, m[0], re.IGNORECASE) and re.search(
                r"\b(?:compare|vs\.?|versus|than|or)\b", text, re.IGNORECASE):
            continue  # "are weekends worse than weekdays?" shown for each day of the week
        return what, offer
    return None


def restore(plan: dict, message: str) -> dict:
    """The plan with filters and breakdowns the message names and the planner left out."""
    p = dict(plan)
    laws = {v for stem, v in semantic._LAW.items() if re.search(rf"\b{stem}(?!\w*\s+assault)", message, re.IGNORECASE)}
    dims = list(p.get("dimensions") or [])
    share = p.get("metric") == "share"
    if len(laws) == 1 and not p.get("law_category") and "law_category" not in dims and not any(
            t in semantic.CATEGORIES for t in p.get("crime_types") or []):
        p["law_category"] = laws.pop()
    if re.search(r"\battempted\b", message, re.IGNORECASE) and p.get("completed") is None and not re.search(
            r"\bcompleted\b", message, re.IGNORECASE):
        p["completed"] = False
    sexes = {"Female" if semantic._WOMEN.search(m[0]) else "Male" for m in semantic._SEX.finditer(message)}
    if len(sexes) == 1 and not p.get("sex") and "sex" not in dims:
        p["sex"] = sexes.pop()
    elif len(sexes) == 2 and not p.get("sex") and "sex" not in dims and not share:
        dims.append("sex")
    if not p.get("crime_types"):
        for word, cat in (("violent", "Violent"), ("property", "Property")):
            if re.search(rf"\b{word}\s+(?:crimes?|offenses|complaints)\b", message, re.IGNORECASE):
                p["crime_types"] = [*(p.get("crime_types") or []), cat]
    if p.get("dataset") != "compstat" and not semantic.compares_periods(p):
        dims += [d for rx, d in _BY if rx.search(message) and d not in dims]
    p["dimensions"] = list(dict.fromkeys(dims))
    unit = average_per(message)
    if unit and set(dims) <= {unit} and p.get("metric") in (None, "count", "trend") and not semantic.compares_periods(p) \
            and p.get("dataset") in (None, "complaints", "arrests", "shootings"):
        p |= {"average_per": unit, "dimensions": [unit], "sort": None, "top_n": None}
    m = _TOP_WORD.search(message)
    if m and p["dimensions"] and not p.get("top_n"):
        n = m[1].lower()
        p["top_n"] = _NUM.get(n) or int(n)
    return p
