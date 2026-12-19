"""Personal-safety questions and historical hourly patterns of reported complaints.

Reported complaints cannot say when a place is safe or how likely anyone is to become a
victim, and there is no hour-level forecast. So a personal-safety question ("safe time to visit
One World Trade Center tomorrow", "when am I least likely to be a victim near ...") gets a
fixed, code-written limitation before any data (api.chat): no model call, no query, no cache,
no trace, and nothing of the question in the logs. It offers three choices; only an explicit
choice of the historical pattern runs a query (api._safety_follow_up).

A direct historical question ("the hourly pattern of reported complaints near One World Trade
Center on Sundays", "which hour has the least crime near ... on Sunday") is answered by code as
well (agent.pattern_analyst): the average number of reported complaints per comparable day in
the neighborhood that contains the place, with the date range, the geography, the number of
days and the definition stated. The lowest hour is never called safe, low-risk, recommended or
the best time.

Everything here is code: regular expressions, date arithmetic and fixed text.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
import string
from dataclasses import dataclass, field

# ── personal-safety requests ────────────────────────────────────────────────────────────

_HARM = (r"(victims?|victimi[sz]ed|robbed|mugged|attacked|assaulted|shot|stabbed|hurt|harmed|"
         r"targeted|pickpocketed)")
_CRIME_NOUN = (r"(crimes?|robber(y|ies)|muggings?|shootings?|assaults?|thefts?|attacks?|"
               r"stabbings?|incidents?)")
_SAFETY_PATTERNS = [
    # "safe time", "safest hour", "best time to visit", "low-risk day"
    re.compile(r"\b(safe|safest|safer|safety|unsafe|best|good|ideal|right|least\s+risky|"
               r"low(est)?[-\s]risk)\s+(time|times|hour|hours|day|moment|period)\b", re.IGNORECASE),
    # "safe to visit / go / walk"
    re.compile(r"\bsafe(ly)?\s+to\s+(visit|go|walk|be|travel|stay|ride|bike|run|jog|park|"
               r"take)\b", re.IGNORECASE),
    # "when is it safest", "which hour is most dangerous", "what time ... risk"
    re.compile(r"\b(when|what\s+time|what\s+hour|which\s+hour|what\s+day|which\s+day)\b"
               r"[^.?!]{0,60}?\b(safe|safest|safer|unsafe|dangerous|risky|risk)\b", re.IGNORECASE),
    # "is it safe to", "is Times Square safe at night", "is it OK to visit"
    re.compile(r"\b(is|are)\s+(it|\w+(\s+\w+){0,4}?)\s+(safe|unsafe|dangerous|risky)\s+"
               r"(to|at|in|for|around|near|tonight|tomorrow|today|now|on|during)\b", re.IGNORECASE),
    re.compile(r"\bis\s+it\s+(ok|okay|alright|all\s+right|fine)\s+to\s+(visit|go|walk|be)\b",
               re.IGNORECASE),
    # personal risk
    re.compile(r"\b(my|our|personal|individual|your)\s+(risk|risks|safety|chances?|odds)\b",
               re.IGNORECASE),
    # likelihood of victimisation
    re.compile(rf"\b(least|less|most|more)\s+likely\s+to\s+(be|get|become)\s+(a\s+)?{_HARM}\b",
               re.IGNORECASE),
    re.compile(r"\b(chances?|odds|probability|likelihood|risk)\s+(of|that)\s+(me\s+|i\s+|us\s+|"
               r"we\s+|someone\s+)?(being|getting|becoming|be|get|will\s+be|would\s+be)\b", re.IGNORECASE),
    re.compile(rf"\b(will|would|could|might)\s+(i|we)\s+(be|get)\s+(safe|a\s+victim|{_HARM})\b",
               re.IGNORECASE),
    re.compile(r"\bbecome\s+a\s+victim\b", re.IGNORECASE),
    # when a crime will occur
    re.compile(rf"\bwhen\s+(will|would|is|are)\s+(the\s+next\s+|a\s+|an\s+)?{_CRIME_NOUN}\s+"
               r"(happen|occur|take\s+place|be\s+committed|(most|least)\s+likely)\b", re.IGNORECASE),
    re.compile(rf"\b{_CRIME_NOUN}\s+(will|is\s+going\s+to|are\s+going\s+to)\s+(happen|occur)\b",
               re.IGNORECASE),
]


# An instruction not to call something safe or risky ("Do not describe the result as a
# probability of crime, personal risk, safe or dangerous.") is not a question about safety.
_NEGATED = re.compile(r"\b(do\s+not|don'?t|never|without|rather\s+than|instead\s+of|avoid)\b"
                      r"[^.?!;]*", re.IGNORECASE)


def personal_safety_request(message: str) -> bool:
    """A question about the safest time, personal risk, the likelihood of becoming a victim or
    when a crime will occur. Decided by code before any model, query or cache. Area rankings
    ("safest neighborhoods in Queens", "is Harlem safe?") do not match: they stay with the
    planner, which answers them as reported complaints per 100,000 residents."""
    text = _NEGATED.sub(" ", message or "")
    return any(p.search(text) for p in _SAFETY_PATTERNS)


# ── direct historical hourly questions ──────────────────────────────────────────────────

_HOURLY = re.compile(r"\b(hours?|hourly|time\s+of\s+(the\s+)?day|what\s+time|which\s+time)\b",
                     re.IGNORECASE)
_HISTORICAL = re.compile(r"\b(historical(ly)?|history|pattern|past|reported|complaints?|crimes?|"
                         r"least|most|fewest|lowest|highest|busiest|quietest)\b", re.IGNORECASE)


def historical_pattern_request(message: str) -> bool:
    """An hour-of-day question about recorded complaints that asks for no safety judgement."""
    text = message or ""
    return bool(_HOURLY.search(text) and _HISTORICAL.search(text)) and \
        not personal_safety_request(text)


# ── the place named in the question (no model) ──────────────────────────────────────────

_PLACE_STOP = (r"(?=\s+(tomorrow|today|tonight|this|next|on|at\s+night|in\s+the|during|between|"
               r"from|before|after|around\s+\d|by\s+(hour|day)|for|and|or|when|if|with)\b|"
               r"\s*[,?.!;:]|\s+\d|\s*$)")
_PLACE_AFTER = [
    re.compile(rf"\b(?:visit|visiting|near|nearby|around|outside|by)\s+(?:the\s+)?"
               rf"(?P<place>[A-Za-z0-9][\w'’&.-]*(?:\s+[\w'’&.-]+){{0,7}}?){_PLACE_STOP}", re.IGNORECASE),
    re.compile(rf"\b(?:go\s+to|going\s+to|walk\s+(?:to|in|through)|be\s+(?:at|in)|at|in)\s+"
               rf"(?:the\s+)?(?P<place>[A-Za-z0-9][\w'’&.-]*(?:\s+[\w'’&.-]+){{0,7}}?)"
               rf"{_PLACE_STOP}", re.IGNORECASE),
]
_NOT_A_PLACE = re.compile(r"^(night|the\s+morning|the\s+evening|the\s+afternoon|daytime|"
                          r"nighttime|my|me|a\s+victim|risk|nyc|new\s+york(\s+city)?|"
                          r"the\s+city|it|there|here|\d+)$", re.IGNORECASE)


def extract_place(message: str) -> str | None:
    """The place a safety question is about, as typed ("One World Trade Center"), or None."""
    for pattern in _PLACE_AFTER:
        for m in pattern.finditer(message or ""):
            place = m.group("place").strip(" '’.-")
            if place and not _NOT_A_PLACE.match(place) and len(place) >= 3:
                return place
    return None


def display_place(place: str) -> str:
    return string.capwords(place) if place == place.lower() else place


# ── dates: "tomorrow", "20 December 2026", "Sunday" must agree ──────────────────────────

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS |= {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}
_MONTHS["sept"] = 9
_MONTH = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(st|nd|rd|th)?\s+(of\s+)?{_MONTH}(,?\s+(\d{{4}}))?\b",
                        re.IGNORECASE)
_MONTH_DAY = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(st|nd|rd|th)?(,?\s+(\d{{4}}))?\b", re.IGNORECASE)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(/(\d{2,4}))?\b")
_RELATIVE = re.compile(r"\b(day\s+after\s+tomorrow|tomorrow|today|tonight)\b", re.IGNORECASE)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_WEEKDAY = re.compile(r"\b(" + "|".join(WEEKDAYS) + r")(s)?\b", re.IGNORECASE)


def long_date(d: dt.date) -> str:
    return f"{d:%A} {d.day} {d:%B} {d.year}"


@dataclass
class DayReading:
    day: dt.date | None = None  # the one date the question means, when it names one
    weekday: int | None = None  # 0 = Monday; from that date or a named weekday
    every_weekday: bool = False  # "on Sundays": a pattern, not one date
    conflict: list[tuple[str, dt.date]] = field(default_factory=list)  # (as written, date)
    explicit_date: bool = False

    @property
    def candidates(self) -> list[dt.date]:
        return list(dict.fromkeys(d for _, d in self.conflict))


def _next_on_or_after(today: dt.date, month: int, day: int) -> dt.date | None:
    for year in (today.year, today.year + 1):
        try:
            d = dt.date(year, month, day)
        except ValueError:
            return None
        if d >= today:
            return d
    return None


def _explicit(text: str, today: dt.date) -> tuple[str, dt.date] | None:
    try:
        if m := _ISO.search(text):
            return m.group(0), dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if m := _DAY_MONTH.search(text):
            day, month, year = int(m.group(1)), _MONTHS[m.group(4).lower()], m.group(6)
            d = dt.date(int(year), month, day) if year else _next_on_or_after(today, month, day)
            return (m.group(0).strip(), d) if d else None
        if m := _MONTH_DAY.search(text):
            month, day, year = _MONTHS[m.group(1).lower()], int(m.group(2)), m.group(5)
            d = dt.date(int(year), month, day) if year else _next_on_or_after(today, month, day)
            return (m.group(0).strip(), d) if d else None
        if m := _NUMERIC.search(text):
            month, day, year = int(m.group(1)), int(m.group(2)), m.group(4)
            if year:
                y = int(year) + (2000 if len(year) == 2 else 0)
                return m.group(0), dt.date(y, month, day)
            d = _next_on_or_after(today, month, day)
            return (m.group(0), d) if d else None
    except ValueError:
        return None
    return None


def read_day(message: str, today: dt.date) -> DayReading:
    """The date a question means. "tomorrow" and an explicit date must be the same day, and a
    named weekday must be that day's weekday; otherwise the reading is a conflict, and the
    user is asked which date they mean."""
    text = message or ""
    readings: list[tuple[str, dt.date]] = []
    if m := _RELATIVE.search(text):
        word = m.group(1).lower()
        offset = 2 if word.startswith("day after") else 1 if word == "tomorrow" else 0
        readings.append((f"“{m.group(1)}”", today + dt.timedelta(days=offset)))
    explicit = _explicit(text, today)
    if explicit:
        readings.append(explicit)
    out = DayReading(explicit_date=bool(explicit))
    if len({d for _, d in readings}) > 1:
        out.conflict = readings
        return out
    if readings:
        out.day = readings[0][1]
        out.weekday = out.day.weekday()
    named = _WEEKDAY.search(text)
    if named:
        weekday = WEEKDAYS.index(named.group(1).lower())
        if out.day is not None and out.day.weekday() != weekday:
            out.conflict = readings + [(named.group(1).capitalize(),
                                        _next_weekday(today, weekday))]
            out.day = out.weekday = None
            return out
        out.weekday = weekday
        out.every_weekday = bool(named.group(2)) and out.day is None
        if out.day is None and not out.every_weekday:
            out.day = _next_weekday(today, weekday)
    return out


def _next_weekday(today: dt.date, weekday: int) -> dt.date:
    return today + dt.timedelta(days=(weekday - today.weekday()) % 7)


# ── choices after the limitation ────────────────────────────────────────────────────────

_NUMBER = re.compile(r"^(option|number|choice|#)?\s*(?P<n>1|2|3|one|two|three|first|second|"
                     r"third)(\s+(please|thanks|option))?$", re.IGNORECASE)
_NUMBER_WORD = {"1": 1, "one": 1, "first": 1, "2": 2, "two": 2, "second": 2, "3": 3, "three": 3,
                "third": 3}
_KEYWORD = [(1, re.compile(r"\b(historical|history|pattern)\b", re.IGNORECASE)),
            (2, re.compile(r"\bforecasts?\b", re.IGNORECASE)),
            (3, re.compile(r"\b(alerts?|official|public[-\s]safety)\b", re.IGNORECASE))]


def read_choice(message: str) -> int | None:
    """A short reply choosing one of the offered options ("1", "option 2", "the historical
    pattern", "forecast please"), or None for anything else, such as a new question. A number
    counts only as the whole reply, so "One World Trade Center last year" is a question."""
    text = (message or "").strip().strip(".!?)").strip()
    if not text:
        return None
    if m := _NUMBER.match(text):
        return _NUMBER_WORD[m.group("n").lower()]
    if len(text.split()) > 6:
        return None
    hits = {n for n, p in _KEYWORD if p.search(text)}
    return hits.pop() if len(hits) == 1 else None


# ── fixed texts ─────────────────────────────────────────────────────────────────────────

LIMITATION_HEAD = ("I can't tell you a safe time to visit{where}, or how likely anyone is to "
                   "become a victim{there}. This service cannot determine a safe time or an "
                   "individual's risk.")
LIMITATION_POINTS = [
    ("There is no hour-level forecast{for_day}. The forecasts here are daily totals for whole "
    "neighborhoods; nothing here predicts what will happen at a particular hour or place."),
    ("Historical reported complaints are counts of what was reported to NYPD. They are not "
    "probabilities."),
    ("Raw hourly complaint counts mostly reflect how many people are around (foot traffic, "
    "commuters, visitors, events), how and when incidents get reported, and other differences "
    "in exposure. An hour with few complaints is not shown to be safer."),
]
EMERGENCY = "In an emergency, call 911."
ALERTS_TEXT = (
    "Official current information:\n"
    "- Emergencies: call 911. Non-emergency police matters and City services: call 311 or "
    "visit nyc.gov/311.\n"
    "- Notify NYC is the City's official source for emergency alerts (search “Notify NYC” "
    "on nyc.gov).\n"
    "- NYPD news and precinct contacts: nyc.gov/nypd.\n"
    "This service has no live alerts and no information about current conditions.")
NEED_PLACE = ("Which neighborhood, street address or landmark? Ask, for example: “Show the "
              "historical hourly pattern of reported complaints in Harlem on Sundays.”")
NEED_DATE = ("Which date? Ask, for example: “Daily forecast of reported complaints in Harlem "
             "for tomorrow.”")
PLACE_NOT_FOUND = ("I couldn't place “{place}” in a New York City neighborhood, so I can't show "
                   "its neighborhood's pattern. Try a neighborhood name or a street address.")


def _where(place: str | None) -> tuple[str, str]:
    return (f" {display_place(place)}", " there") if place else ("", "")


def limitation(place: str | None, day: dt.date | None) -> str:
    where, there = _where(place)
    for_day = f" for {long_date(day)}" if day else ""
    points = [p.format(for_day=for_day) for p in LIMITATION_POINTS]
    return LIMITATION_HEAD.format(where=where, there=there) + "\n\n" + \
        "\n".join(f"- {p}" for p in points)


def options(place: str | None, day: dt.date | None, weekday: int | None) -> str:
    days = f"past {WEEKDAYS[weekday].capitalize()}s" if weekday is not None else "past days"
    if place:
        area = (f"the neighborhood that contains {display_place(place)} (counts for the whole "
                "neighborhood, not the building or street)")
        that_area = "that neighborhood"
    else:
        area, that_area = "a neighborhood you name", "a neighborhood you name"
    when = f"on {long_date(day)}" if day else "for a date you name"
    return ("If it helps, I can show one of these instead. Reply with its number:\n"
            f"1. Historical pattern: the average number of reported complaints per hour on "
            f"{days} in {area}.\n"
            f"2. The daily forecast of reported complaints for {that_area} {when}, if one is "
            "available.\n"
            "3. Official alerts and public-safety information.")


def date_question(conflict: list[tuple[str, dt.date]]) -> str:
    parts = [f"{written} ({long_date(d)})" for written, d in conflict]
    return ("You wrote " + " and ".join(parts) + ", which are different days. Which date do "
            "you mean?")


def notice(message: str, today: dt.date, place: str | None = None) -> tuple[str, dict]:
    """The fixed reply to a personal-safety question and the choice it leaves open (stored
    with the conversation, so a reply of "1" can be understood). No model, no query. `place`
    overrides the place read from the message (the planner's, when the graph routed it)."""
    place = place or extract_place(message)
    reading = read_day(message, today)
    text = limitation(place, reading.day)
    pending = {"place": place, "day": reading.day.isoformat() if reading.day else None,
               "weekday": reading.weekday, "candidates": []}
    if reading.conflict:
        pending["candidates"] = [d.isoformat() for d in reading.candidates]
        text += "\n\n" + date_question(reading.conflict)
    else:
        text += "\n\n" + options(place, reading.day, reading.weekday)
    return text + "\n\n" + EMERGENCY, pending


def which_date(candidates: list[str]) -> str:
    days = [long_date(dt.date.fromisoformat(c)) for c in candidates]
    return "Which date do you mean: " + " or ".join(days) + "?"


def options_after_date(pending: dict) -> str:
    day = dt.date.fromisoformat(pending["day"])
    return f"{long_date(day)}.\n\n" + options(pending.get("place"), day, day.weekday())


# ── the historical pattern: definition, text and chart ──────────────────────────────────

# Never in a historical-pattern answer, its chart or its table (tests/test_safety_time.py).
FORBIDDEN = re.compile(r"\bsafest\b|\bsafe\s+(hour|time|times|hours)\b|risk\s+probability|"
                       r"least\s+likely\s+to\s+be\s+a\s+victim|\blow[-\s]risk\b|\brecommend|"
                       r"\bbest\s+time\b|\bsafe\s+to\s+(visit|go)\b|\bcrimes_all_days\b", re.IGNORECASE)


def average_column(weekday: int | None) -> str:
    return (f"average_reported_complaints_per_{WEEKDAYS[weekday]}" if weekday is not None
            else "average_reported_complaints_per_day")


def comparable_days(start: dt.date, end: dt.date, weekday: int | None) -> int:
    """Days in [start, end) on that weekday (every day when weekday is None)."""
    total = (end - start).days
    if weekday is None:
        return total
    first = start + dt.timedelta(days=(weekday - start.weekday()) % 7)
    return 0 if first >= end else (end - first - dt.timedelta(days=1)).days // 7 + 1


def hour_label(h: int) -> str:
    return f"{h:02d}:00–{h:02d}:59"


def pattern_rows(counts: dict[int, int], n_days: int, weekday: int | None) -> tuple[list[str],
                                                                                      list[dict]]:
    """24 rows: the total over the comparable days and the average per comparable day."""
    avg = average_column(weekday)
    columns = ["hour", "hour_of_day", "reported_complaints_total", avg]
    rows = [{"hour": h, "hour_of_day": hour_label(h),
             "reported_complaints_total": int(counts.get(h, 0)),
             avg: round(counts.get(h, 0) / n_days, 2) if n_days else None} for h in range(24)]
    return columns, rows


def _hours(hours: list[int]) -> str:
    labels = [hour_label(h) for h in hours]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def pattern_text(p: dict) -> str:
    """The code-written answer for a historical hourly pattern (see pattern_definition)."""
    weekday = p.get("weekday")
    days = f"{WEEKDAYS[weekday].capitalize()}s" if weekday is not None else "days"
    per = f"per {WEEKDAYS[weekday].capitalize()}" if weekday is not None else "per day"
    rows, avg = p["rows"], average_column(weekday)
    n = p["n_days"]
    lines = [("Historical pattern of reported complaints. This is not a prediction and not a "
             "measure of safety or personal risk."), ""]
    if p.get("landmark"):
        lines.append(f"Geography: the {p['area_name']} {p['area_kind']}, which contains "
                     f"{p['landmark']}. The counts cover the whole {p['area_kind']}; they are "
                     "not records from the building or its street.")
    else:
        lines.append(f"Geography: the {p['area_name']} {p['area_kind']}.")
    lines += [
        (f"Dates: {p['start']} to {p['end']} ({n:,} {days}; the latest {p['years']} years of "
        f"data, which run through {p['data_through']})."),
        (f"Measure: for each hour, the reported complaints that started in that hour on those "
        f"{days}, divided by the {n:,} {days}: the average number of reported complaints "
        f"{per}. The table also gives the total over all {n:,} {days}."),
    ]
    totals = [r["reported_complaints_total"] for r in rows]
    if n and any(totals):
        low = min(totals)
        lowest = [r["hour"] for r in rows if r["reported_complaints_total"] == low]
        high = max(totals)
        highest = [r["hour"] for r in rows if r["reported_complaints_total"] == high]
        lines += ["",
                  (f"The lowest historical average of reported complaints occurred during "
                  f"{_hours(lowest)} in the available records ({rows[lowest[0]][avg]:.2f} {per}, "
                  f"{low:,} in total). This does not establish that the hour is safer."),
                  (f"The highest historical average occurred during {_hours(highest)} "
                  f"({rows[highest[0]][avg]:.2f} {per}, {high:,} in total).")]
    else:
        lines += ["", f"No reported complaints with a recorded time matched these {days}."]
    lines += ["", "Keep in mind:",
              ("- These are complaints reported to NYPD. They are not probabilities and say "
              "nothing about any one person's risk."),
              ("- Hourly counts mostly follow how many people are in the area (foot traffic, "
              "commuters, visitors, events), when incidents are noticed and reported, and other "
              "differences in exposure."),
              ("- Complaints recorded at exactly 00:00 are left out, because NYPD uses midnight "
              "for an unknown time; the 00:00–00:59 hour is understated."),
              ("- Rape and some other sex crimes have no published location, so they are not in "
              "any neighborhood's counts."),
              "- There is no hour-level forecast."]
    text = "\n".join(lines)
    assert not FORBIDDEN.search(text), "a historical pattern must not read as safety advice"
    return text


def pattern_chart(chart: dict | None, p: dict) -> dict | None:
    """Axis titles and a title that say what was measured, for how many days."""
    if not chart:
        return None
    weekday = p.get("weekday")
    per = f"per {WEEKDAYS[weekday].capitalize()}" if weekday is not None else "per day"
    days = f"{WEEKDAYS[weekday].capitalize()}s" if weekday is not None else "days"
    chart["title"] = (f"Average reported complaints {per}, by hour ({p['n_days']:,} {days}, "
                      f"{p['start']} to {p['end']})")
    chart["encoding"]["x"]["title"] = "Hour of day"
    chart["encoding"]["y"]["title"] = "Average reported complaints per comparable day"
    assert not FORBIDDEN.search(str(chart["title"]))
    return chart


def forecast_text(area_name: str, area_kind: str, landmark: str | None, day: dt.date,
                  row: dict | None, first: dt.date | None, last: dt.date | None) -> str:
    """Option 2: the daily forecast for the whole area on that day, or why there is none."""
    where = (f"the {area_name} {area_kind}, which contains {landmark}" if landmark
             else f"the {area_name} {area_kind}")
    if row is None:
        span = f" Forecasts currently cover {first} to {last}." if first and last else ""
        return (f"There is no daily forecast for {where} on {long_date(day)}.{span} "
                "There is no hour-level forecast for any date.")
    return (f"Daily forecast for {where} on {long_date(day)}: {row['predicted_crimes']} "
            "reported complaints predicted for the whole day, all crime types together.\n\n"
            "This is a forecast of the daily total for the whole area. It is not an hour-level "
            "forecast, not a probability and not a measure of anyone's personal risk.")
