"""Forecast requests: the slots a forecast needs, filled deterministically across turns.

A forecast needs a target (a crime type the models forecast, a category rollup, or all
reported complaints), an area (one the forecast tables cover, or explicitly citywide) and a
window (the next 7 days unless the user names one). Missing slots are asked for with fixed
text: no model call and no forecast query until every slot is filled. The partly filled
request is stored as structured state (`State.forecast_slots`); a short reply such as
"murder", "Brooklyn" or "next week" fills or replaces only the slot it names. Prior answers
are never re-read to recover context.

When the forecast query runs, `classify` says why a window has no rows (not generated, outside
the horizon, a stale pipeline) so an empty result is never presented as zero or as "no
records".
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from nyc_crime_rag import labels, resolve

# What the forecast models predict (airflow nyc_crime_scripts/taxonomy.py
# FORECAST_CRIME_TYPES and ROLLUPS; tests check the two lists agree).
FORECAST_CRIME_TYPES = (
    "Petit Larceny", "Harassment", "Misdemeanor Assault", "Grand Larceny", "Criminal Mischief",
    "Felony Assault", "Dangerous Drugs", "Robbery", "Burglary", "Motor Vehicle Theft",
    "Public Order Offenses", "Dangerous Weapons",
)
FORECAST_CATEGORIES = ("Violent", "Property", "Drug", "Weapons")
# Catalog crime types without a forecast of their own, by what taxonomy.py says about them
# (tests derive both from the taxonomy). Said to the user; never substituted silently.
# - counted in a category rollup (ROLLUPS: violent / property / drug / weapon counts):
COUNTED_IN = {"Murder": "Violent", "Kidnapping": "Violent", "Negligent Homicide": "Violent",
              "Offenses Against The Person": "Violent", "Arson": "Property", "Fraud": "Property", "Forgery": "Property",
              "Criminal Trespass": "Property", "Possession Of Stolen Property": "Property", "Theft Fraud": "Property",
              "Theft Of Services": "Property", "Unauthorized Use Of A Vehicle": "Property", "Jostling": "Property",
              "Cannabis": "Drug"}
# - in a category that has no rollup forecast (only in all reported complaints):
IN_NO_CATEGORY_FORECAST = {
    "Rape": "Sex offense", "Sex Crimes": "Sex offense", "Prostitution": "Sex offense",
    **dict.fromkeys(("Alcohol Law Violation", "Disorderly Conduct", "Escape", "Gambling", "Loitering",
                     "Offenses Against Public Administration"), "Public order"),
    **dict.fromkeys(("Administrative Code", "For Other Authorities", "Health Code", "Impaired Driving", "Miscellaneous Penal Law",
                     "Offenses Involving Children", "Other Offense", "Other State Laws", "Traffic Infraction",
                     "Vehicle And Traffic Laws"), "Other")}
AREA_TYPES = ("borough", "precinct", "council_district", "neighborhood")
DEFAULT_DAYS = 7
MAX_HORIZON_DAYS = 150  # studio.py MAX_HORIZON: days past the latest NYPD data

# Reasons an answer is not a forecast (logged as categories, never with the question).
MISSING_SLOT = "missing_required_slot"
UNSUPPORTED_CRIME_TYPE = "unsupported_crime_type"
UNSUPPORTED_GEOGRAPHY = "unsupported_geography"
NOT_GENERATED = "forecast_not_generated"
OUTSIDE_HORIZON = "outside_forecast_horizon"
STALE = "forecast_pipeline_stale"
NO_MATCH = "no_matching_forecast"

METHOD_NOTE = (
    "How these forecasts are made: LightGBM models trained per area type (precinct, council "
    "district, neighborhood) on NYPD complaint data. Per crime type, a Poisson model gives the "
    "expected daily count and quantile models give a likely range (10th to 90th percentile); "
    "daily totals come from a separate Poisson model without a range. Borough and citywide "
    "figures add up neighborhood forecasts. Forecasts reach up to 150 days past the latest "
    "NYPD data, so later days rest on older data. They are expected counts of reported "
    "complaints, not certainties.")

FORECAST_WORDS = re.compile(
    r"\b(forecast\w*|predict\w*|projections?|ml\s+model|machine[\s-]+learning|"
    r"pron[oó]stic\w*|predic\w*|previsi[oó]n\w*)\b", re.IGNORECASE)
ML_WORDS = re.compile(r"\b(ml|machine[\s-]+learning|models?|modelos?|"
                      r"aprendizaje\s+autom[aá]tico|algorithm\w*|algoritmo\w*)\b", re.IGNORECASE)
_CITYWIDE = re.compile(
    r"\b(city[\s-]?wide|all\s+of\s+(nyc|new\s+york(\s+city)?|the\s+city)|the\s+(whole|entire)\s+"
    r"city|(the\s+)?whole\s+of\s+nyc|new\s+york\s+city|nyc|toda\s+la\s+ciudad|"
    r"toda\s+nueva\s+york|(la\s+)?ciudad\s+de\s+nueva\s+york|nueva\s+york)\b", re.IGNORECASE)
_ALL_CRIMES = re.compile(
    r"\b(all\s+(reported\s+)?(crimes?|complaints?)|total(\s+(crimes?|complaints?))?|"
    r"overall|every\s+crime|any\s+crime|todos\s+los\s+delitos|total\s+de\s+delitos)\b",
    re.IGNORECASE)
_NOT_ALL_CRIMES = re.compile(r"\b(?:not|instead\s+of|rather\s+than)\s+(?:for\s+)?"
                             r"(?=(?:all|every|any)\b)[^,.;]*", re.IGNORECASE)
# "excluding robbery", "not only the robberies": the words an exclusion covers.
_EXCLUDES = re.compile(r"\b(?:except|excluding|exclude|excludes|other\s+than|besides|without|"
                       r"not|excepto|salvo|sin)\b((?:\s+[\w-]+){1,4})", re.IGNORECASE)
_COMPARES = re.compile(r"\b(compar\w*|versus|vs|than|against|relative\s+to|difference)\b",
                       re.IGNORECASE)
# Category words ("drugs" and "weapons" stay the crime types, as everywhere else).
# Spanish crime type words the shared vocabulary lacks.
_ES_TYPE_WORDS = {"drogas": "Dangerous Drugs", "armas": "Dangerous Weapons"}
_CATEGORY_WORDS = {"violent": "Violent", "violence": "Violent", "violentos": "Violent",
                   "violentas": "Violent", "property": "Property", "propiedad": "Property"}
# Words a slot-only reply may contain besides the slots themselves.
_FILLER = {
    "what", "about", "how", "and", "for", "in", "at", "of", "on", "please", "instead", "then",
    "use", "using", "with", "try", "ok", "okay", "yes", "the", "a", "an", "me", "show", "give",
    "crime", "crimes", "complaint", "complaints", "reported", "same", "but", "now", "just",
    "only", "do", "it", "that", "ml", "model", "models", "machine", "learning", "by", "area",
    "y", "para", "en", "de", "el", "la", "los", "las", "del", "con", "usando", "un", "una",
    "por", "favor", "sobre", "qué", "que", "tal", "modelo", "delitos", "delito",
}
_TYPE_WORDS = {w for t in (*resolve.CRIME_TYPES, *FORECAST_CRIME_TYPES)
               for w in resolve._key(t).split()} | set(_CATEGORY_WORDS) | set(_ES_TYPE_WORDS) | {
    "crimes", "category", "categories", "rollup", "categoría", "categoria",
    "categorías"}
# A reply naming one of these is a new question, not a slot: the planner reads it.
_NOT_A_SLOT = re.compile(
    r"\b(how\s+many|how\s+much|why|when|where|which|who|last|past|previous|ago|since|"
    r"between|compare|compared|versus|vs|rate|per|ranking|rank|safest|dangerous(?!\s+(drugs?|weapons?))|"
    r"cu[aá]ntos?|por\s+qu[eé]|d[oó]nde|cu[aá]ndo)\b|\b(19|20)\d{2}\b", re.IGNORECASE)
_SPANISH = re.compile(
    r"[¿¡ñáéíóú]|\b(pron[oó]stico|predicci[oó]n|asesinatos?|homicidios?|robos?|delitos?|"
    r"pr[oó]xim[oa]s?|semana|ma[nñ]ana|d[ií]as|usando|modelo|qu[eé]|para|en\s+el|de\s+la)\b",
    re.IGNORECASE)

# Forward windows ("next week", "tomorrow", "the next 10 days").
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "fourteen": 14, "thirty": 30, "un": 1, "una": 1,
        "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
        "nueve": 9, "diez": 10, "catorce": 14, "treinta": 30}
_N_DAYS = re.compile(
    r"\b(?:next|coming|following|pr[oó]xim[oa]s|siguientes)\s+(\d{1,3}|" + "|".join(_NUM)
    + r")\s+(days?|weeks?|d[ií]as|semanas)\b", re.IGNORECASE)
_WEEK = re.compile(r"\b((next|this|coming|the\s+following)\s+week|(la\s+)?pr[oó]xima\s+semana|"
                   r"(la\s+)?semana\s+que\s+viene|esta\s+semana)\b", re.IGNORECASE)
_MONTH = re.compile(r"\b(next|coming)\s+month\b|\b(el\s+)?pr[oó]ximo\s+mes\b", re.IGNORECASE)
_TOMORROW = re.compile(r"\b(tomorrow|ma[nñ]ana)\b", re.IGNORECASE)
_TODAY = re.compile(r"\b(today|tonight|hoy|esta\s+noche)\b", re.IGNORECASE)
_PERIOD_WORDS = {"next", "this", "coming", "following", "week", "weeks", "day", "days", "month",
                 "tomorrow", "today", "tonight", "próxima", "proxima", "próximos", "proximos",
                 "próximas", "proximas", "próximo", "proximo", "siguientes", "semana", "semanas",
                 "días", "dias", "mes", "mañana", "manana", "hoy", "noche", "esta", "viene",
                 "que", *_NUM}


@dataclass
class Window:
    start: dt.date
    end: dt.date
    phrase: str


def forward_window(message: str, today: dt.date) -> Window | None:
    """A forecast window named in the message, in New York dates."""
    m = _N_DAYS.search(message)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _NUM[m.group(1).lower()]
        days = n * (7 if m.group(2).lower().startswith(("week", "semana")) else 1)
        days = max(1, min(days, MAX_HORIZON_DAYS))
        return Window(today + dt.timedelta(days=1), today + dt.timedelta(days=days), m.group(0))
    m = _WEEK.search(message)
    if m:
        return Window(today + dt.timedelta(days=1), today + dt.timedelta(days=DEFAULT_DAYS),
                      m.group(0))
    m = _MONTH.search(message)
    if m:
        return Window(today + dt.timedelta(days=1), today + dt.timedelta(days=30), m.group(0))
    m = _TOMORROW.search(message)
    if m and not re.search(r"\bpor\s+la\s+ma[nñ]ana\b", message, re.IGNORECASE):
        return Window(today + dt.timedelta(days=1), today + dt.timedelta(days=1), m.group(0))
    m = _TODAY.search(message)
    if m:
        return Window(today, today, m.group(0))
    return None


def default_window(today: dt.date) -> Window:
    return Window(today + dt.timedelta(days=1), today + dt.timedelta(days=DEFAULT_DAYS),
                  "the next 7 days")


# Where a forecast period came from (stored in the slots, shown in the evidence). A period the
# planner wrote is never one of these: only the user's own words or the fixed default count.
PERIOD_USER = "user_explicit"            # named in this message
PERIOD_PRESERVED = "follow_up_preserved"  # named by the user earlier in this request
PERIOD_DEFAULT = "deterministic_default"  # not named: the next 7 days, disclosed

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4,
    "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11,
    "diciembre": 12,
}
_MON = r"(?P<{0}>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_D = r"(?P<{0}>[0-3]?\d)(?:st|nd|rd|th)?"
_Y = r"(?:,?\s+(?:de\s+|del\s+)?(?P<{0}>20\d{{2}}))?"
_ISO_DATE = r"(?P<{0}y>20\d{{2}})-(?P<{0}m>[01]?\d)-(?P<{0}d>[0-3]?\d)"
_TO = r"\s*(?:-|–|—|\bto\b|\bthrough\b|\bthru\b|\buntil\b|\btill\b|\band\b|\bal\b|\ba\b|" \
      r"\bhasta\b|\by\b)\s*"


def _named(p: str) -> str:
    """One named date: 'December 20', 'Dec 20th, 2026', '20 December', '20 de diciembre',
    '2026-12-20'. Group names carry the prefix p."""
    return (r"(?:" + _ISO_DATE.format(p + "i") + r"|"
            + _MON.format(p + "m1") + r"\s+" + _D.format(p + "d1") + r"\b" + _Y.format(p + "y1")
            + r"|" + _D.format(p + "d2") + r"\s+(?:of\s+|de\s+)?" + _MON.format(p + "m2")
            + r"\b" + _Y.format(p + "y2") + r")")


# Most specific first: ranges, then one date.
_RANGES = [
    # December 20-24 / December 20 to 24, 2026
    re.compile(r"\b(?:from\s+|between\s+)?" + _MON.format("m") + r"\s+" + _D.format("d")
               + _TO + _D.format("d_b") + r"\b" + _Y.format("y")
               + r"(?!\s*(?:of\s+|de\s+)?[a-z])", re.IGNORECASE),
    # del 20 al 24 de diciembre / 20 to 24 December
    re.compile(r"\b(?:del?\s+|from\s+|between\s+|entre\s+(?:el\s+)?)?" + _D.format("d")
               + _TO + r"(?:el\s+)?" + _D.format("d_b") + r"\s+(?:of\s+|de\s+)?"
               + _MON.format("m") + r"\b" + _Y.format("y"), re.IGNORECASE),
    # any two named dates joined by to / through / and / al / hasta
    re.compile(r"\b(?:from\s+|between\s+|del?\s+|desde\s+(?:el\s+)?|entre\s+(?:el\s+)?)?"
               + _named("a_") + _TO + r"(?:el\s+)?" + _named("b_"), re.IGNORECASE),
]
_ONE_DATE = re.compile(r"\b(?:on\s+|el\s+|for\s+|para\s+el\s+)?" + _named("a_"), re.IGNORECASE)


def _nearest(month: int, day: int, year: str | None, today: dt.date) -> dt.date | None:
    """A month and day, in the year given, else in the year that puts it nearest today."""
    years = [int(year)] if year else [today.year - 1, today.year, today.year + 1]
    found = []
    for y in years:
        try:
            found.append(dt.date(y, month, day))
        except ValueError:
            continue
    return min(found, key=lambda d: abs((d - today).days)) if found else None


def _month(word: str) -> int:
    return _MONTHS[word.lower().rstrip(".")]


def _date_of(g: dict, p: str, today: dt.date) -> dt.date | None:
    if g.get(p + "iy"):
        try:
            return dt.date(int(g[p + "iy"]), int(g[p + "im"]), int(g[p + "id"]))
        except ValueError:
            return None
    for i in ("1", "2"):
        if g.get(p + "m" + i):
            return _nearest(_month(g[p + "m" + i]), int(g[p + "d" + i]), g.get(p + "y" + i),
                            today)
    return None


def named_window(message: str, today: dt.date) -> Window | None:
    """A named date or date range in the message (English or Spanish), or None."""
    for i, rx in enumerate(_RANGES):
        m = rx.search(message)
        if not m:
            continue
        g = m.groupdict()
        if i < 2:
            month = _month(g["m"])
            start = _nearest(month, int(g["d"]), g.get("y"), today)
            end = _nearest(month, int(g["d_b"]), g.get("y"), today)
        else:
            start, end = _date_of(g, "a_", today), _date_of(g, "b_", today)
        if not start or not end:
            continue
        if end < start and not g.get("y"):
            try:
                end = end.replace(year=end.year + 1)  # Dec 30 to Jan 2
            except ValueError:
                continue
        if end < start:
            continue
        return Window(start, end, m.group(0).strip())
    m = _ONE_DATE.search(message)
    if m:
        day = _date_of(m.groupdict(), "a_", today)
        if day:
            return Window(day, day, m.group(0).strip())
    m = _WEEKEND.search(message)
    if m:
        wd = today.weekday()  # Monday 0 .. Sunday 6
        sat = today - dt.timedelta(days=wd - 5) if wd >= 5 else today + dt.timedelta(days=5 - wd)
        if wd >= 5 and m.group(1).lower().startswith(("next", "coming", "el")):
            sat += dt.timedelta(days=7)  # said during a weekend: the following one
        return Window(max(sat, today), sat + dt.timedelta(days=1), m.group(0).strip())
    m = _WHOLE_MONTH.search(message)
    if m:
        name, year = m.group("m") or m.group("m2"), m.group("y") or m.group("y2")
        if name.lower() == "may" and not year and re.match(
                r"\s+(be|have|not|i|we|you|it|also)\b", message[m.end():], re.IGNORECASE):
            return None  # "for may be": the verb
        month = _month(name)
        first = _nearest(month, 1, year, today)
        if not year and first and first < today.replace(day=1):
            first = first.replace(year=first.year + 1)  # "in March": the next March
        if first:
            last = (first.replace(year=first.year + (month == 12), month=month % 12 + 1)
                    - dt.timedelta(days=1))
            return Window(first, last, m.group(0).strip())
    return None


# "this weekend", "next weekend", "este fin de semana": the coming Saturday and Sunday.
_WEEKEND = re.compile(r"\b(this|next|coming|este|el\s+pr[oó]ximo)\s+(weekend|fin\s+de\s+semana)\b",
                      re.IGNORECASE)
# A whole month: "in March", "during March 2027", "March 2027", "en marzo (de 2027)".
_WHOLE_MONTH = re.compile(
    r"\b(?:(?:in|during|for|en|durante|para)\s+(?:the\s+month\s+of\s+|el\s+mes\s+de\s+)?"
    + _MON.format("m") + r"\b" + _Y.format("y")
    + r"|" + _MON.format("m2") + r",?\s+(?:de\s+)?(?P<y2>20\d{2}))\b", re.IGNORECASE)


def names_past_period(message: str, today: dt.date) -> bool:
    """The message names a period that has already ended ("murder prediction for 2023",
    "last year", "December 1 to 5"): historical data, not a forecast. Words only."""
    w = named_window(message, today)
    if w:
        return w.end < today
    years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", message)]
    if years and max(years) < today.year:
        return True
    try:
        rel = resolve.relative_period(message, today, today)
    except resolve.PeriodUnavailable:
        return False
    return bool(rel and rel.start < today)


def explicit_window(message: str, today: dt.date) -> Window | None:
    """The period the user's own words name (never the planner's): a named date or range,
    then a forward window ("tomorrow", "next week", "the next 10 days", Spanish forms)."""
    return named_window(message, today) or forward_window(message, today)


def spanish(message: str) -> bool:
    return bool(_SPANISH.search(message))


def is_forecast_request(message: str) -> bool:
    return bool(FORECAST_WORDS.search(message))


# ── crime types ───────────────────────────────────────────────────────────────────────


def target_name(crime_type: str) -> str | None:
    """A catalog crime type or category -> the name the forecast tables use; None if the
    models don't forecast it."""
    if crime_type in FORECAST_CRIME_TYPES or crime_type in FORECAST_CATEGORIES:
        return crime_type
    return None


def unsupported(crime_types: list[str]) -> list[str]:
    return [t for t in crime_types if target_name(t) is None]


def types_in(message: str) -> list[str]:
    """Crime types and categories a short reply names (catalog names)."""
    found = list(resolve.crime_types_in_text(message))
    for word in re.findall(r"[a-záéíóúñ]+", message.lower()):
        cat = _CATEGORY_WORDS.get(word) or _ES_TYPE_WORDS.get(word)
        if cat and cat not in found:
            found.append(cat)
    return category_override(message, found)


def names_all_crimes(message: str) -> bool:
    """The words ask for all reported complaints: "all crimes" always; "total complaints"
    unless a crime type is named ("total complaints of robbery" is robbery)."""
    found = [m.group(0).lower() for m in _ALL_CRIMES.finditer(_NOT_ALL_CRIMES.sub(" ", message))]
    if any(not f.startswith(("total", "overall")) for f in found):
        return True
    return any(f not in ("total", "overall") for f in found) and not types_in(message)


def asks_all_crimes(message: str) -> bool:
    """As names_all_crimes, or a bare "total"/"overall" with no crime type named. A bare word
    never replaces a crime type the request already has (see `apply`): there it is a sum."""
    return names_all_crimes(message) or (
        bool(_ALL_CRIMES.search(_NOT_ALL_CRIMES.sub(" ", message))) and not types_in(message))


def _lists_type_and_total(message: str) -> bool:
    """"robbery and total", "total vs burglary": two series, not a sum of one."""
    for m in _ALL_CRIMES.finditer(message):
        before = re.search(r"([\w-]+)\s*(?:,|&|\+|/|\b(?:and|or|plus|vs\.?|versus|y|o)\b)\s*"
                           r"(?:the\s+)?$", message[:m.start()], re.IGNORECASE)
        after = re.match(r"\s*(?:,|&|\+|/|\b(?:and|or|plus|vs\.?|versus|y|o)\b)\s*(?:the\s+)?"
                         r"([\w-]+)", message[m.end():], re.IGNORECASE)
        if any(x and types_in(x.group(1)) for x in (before, after)):
            return True
    return False


def named_types(message: str, places: list[str]) -> list[str]:
    """Crime types and categories the message names, outside its place names."""
    text = message
    for place in places:
        text = re.sub(re.escape(place), " ", text, flags=re.IGNORECASE)
    found = list(resolve.crime_types_in_text(text))
    # "violent crime", not any "property" ("near a property I own").
    for m in re.finditer(r"\b(violent|property)\s+(?:crimes?|offen[sc]es?|complaints?)\b", text,
                         re.IGNORECASE):
        if m.group(1).capitalize() not in found:
            found.append(m.group(1).capitalize())
    return category_override(message, found)


# A crime type and the rollup the same word can mean: either reading is the planner's choice.
_SAME_WORD = ({"Dangerous Drugs", "Drug"}, {"Dangerous Weapons", "Weapons"})


def keep_named_type(plan: dict, message: str, today: dt.date) -> tuple[dict, str | None]:
    """A planned forecast with the crime type the user named: (plan, question to ask).

    When the message names exactly one crime type and the planner left it out or changed it,
    the user's type is restored. Several named types with none planned are asked about, never
    guessed. Nothing is touched in a message that isn't a forecast request, or that names a
    past period, compares, excludes a type, asks for all crimes or is a privacy request."""
    if plan.get("intent") != "forecast" or plan.get("other_dataset") or \
            not is_forecast_request(message) or names_past_period(message, today) or \
            _COMPARES.search(message) or names_all_crimes(message) or \
            _lists_type_and_total(message) or resolve.privacy_request(message) or \
            any(types_in(m.group(1)) for m in _EXCLUDES.finditer(message)):
        return plan, None
    named = named_types(message, [p for p in plan.get("places") or [] if isinstance(p, str) and p])
    planned = {t for name in plan.get("crime_types") or []
               for t in resolve.crime_type(str(name)) or []}
    if len(named) == 1:
        if planned == set(named) or any(planned | set(named) == same for same in _SAME_WORD):
            return plan, None
        return {**plan, "crime_types": named}, None
    if named and not planned:
        return plan, (f"Which crime type should I forecast: {', '.join(named[:-1])} or "
                      f"{named[-1]}? Each one is a separate forecast.")
    return plan, None


# "the drug category", "weapons rollup", "categoría de drogas": the rollup, not the crime type
# ("drugs" alone and "dangerous drugs" stay the Dangerous Drugs crime type).
_NAMED_CATEGORY = [
    (re.compile(r"\bdrugs?\s+(category|categories|rollup)\b|\bcategor(y|ies|[ií]a)\s+"
                r"(of\s+|de\s+)?(drugs?|drogas)\b", re.IGNORECASE), "Drug", "Dangerous Drugs"),
    (re.compile(r"\bweapons?\s+(category|categories|rollup)\b|\bcategor(y|ies|[ií]a)\s+"
                r"(of\s+|de\s+)?(weapons?|armas)\b", re.IGNORECASE), "Weapons",
     "Dangerous Weapons"),
]


def category_override(message: str, types: list[str]) -> list[str]:
    """Types with a named category ("drug category") read as that rollup."""
    out = list(types)
    for rx, category, crime_type in _NAMED_CATEGORY:
        if rx.search(message):
            if not re.search(rf"\b{crime_type}\b", message, re.IGNORECASE):
                out = [t for t in out if t != crime_type]
            if category not in out:
                out.append(category)
    return out


# ── a short reply that only fills slots ─────────────────────────────────────────────────


@dataclass
class Reply:
    """The slots a short reply names; None fields are left as they were."""
    crime_types: list[str] | None = None
    all_crimes: bool = False
    bare_total: bool = False  # only the word "total": a sum when a crime type is already set
    places: list[dict] | None = None
    citywide: bool = False
    window: Window | None = None
    ambiguous: dict | None = None  # {"name": ..., "options": [...]}
    asks_method: bool = False
    forecast_word: bool = False
    fields: list[str] = field(default_factory=list)


Lookup = Callable[[str], Awaitable[dict]]


async def read_reply(message: str, today: dt.date, lookup: Lookup) -> Reply | None:
    """The slots a short reply fills, or None when it is a new question for the planner.

    Deterministic: crime type words, forward-window words, citywide words, and what is left
    over looked up as one NYC area. Anything else (a year, "how many", an unknown name) is not
    a slot reply."""
    text = message.strip().rstrip("?.!¿¡").strip()
    if not text or len(text.split()) > 10 or resolve.privacy_request(message):
        return None
    window = explicit_window(text, today)
    if window:  # "between Dec 20 and Dec 24, 2026" is a period, not a new question
        text = text.replace(window.phrase, " ")
    if _NOT_A_SLOT.search(text):
        return None
    reply = Reply(forecast_word=is_forecast_request(text), asks_method=bool(ML_WORDS.search(text)))
    if window:
        reply.window, reply.fields = window, ["period"]
    if _lists_type_and_total(text):
        return None
    if asks_all_crimes(text):
        reply.all_crimes, reply.crime_types = True, []
        reply.bare_total = not names_all_crimes(text) and "overall" not in text.lower()
        reply.fields.append("crime_types")
    else:
        types = types_in(text)
        if types:
            reply.crime_types = types
            reply.fields.append("crime_types")
    text = _ALL_CRIMES.sub(" ", text)
    if _CITYWIDE.search(text):
        reply.citywide, reply.places = True, []
        reply.fields.append("places")
        text = _CITYWIDE.sub(" ", text)
    text = FORECAST_WORDS.sub(" ", text)
    words = [w for w in re.findall(r"[\wáéíóúñ'’.-]+", text)
             if w.lower() not in _FILLER and w.lower() not in _TYPE_WORDS
             and w.lower() not in _PERIOD_WORDS and not resolve.crime_types_in_text(w)]
    leftover = " ".join(words).strip(" .-")
    if leftover:
        if reply.citywide:
            return None  # "citywide and Queens": not a slot reply
        res = await lookup(leftover)
        if res.get("ambiguous"):
            reply.ambiguous = {"name": leftover, "options": list(res["ambiguous"])}
        elif res.get("primary"):
            reply.places = [{"mentioned": leftover,
                             **{k: v for k, v in res.items() if k != "ambiguous"}}]
        else:
            return None  # not a place we know: a new question, or a place the planner reads
        reply.fields.append("places")
    if not reply.fields and not reply.forecast_word:
        return None
    return reply


# ── an explicit, complete forecast request (no planner) ─────────────────────────────────


@dataclass
class Explicit:
    """A forecast request whose every slot the user's own words name unambiguously."""
    crime_type: str
    place: dict  # {"mentioned", "primary", "candidates"}: resolved by the area lookup
    window: Window


# Anything that makes a request more than "one crime type, one numbered area, one date range"
# goes to the planner: comparisons, rankings, several areas, rates, history, where/why.
_NOT_EXPLICIT = re.compile(
    r"\b(compare[ds]?|comparison|versus|vs|rank\w*|safest|safer|dangerous(?!\s+(drugs?|weapons?))"
    r"|per\s+(capita|resident|person|100|million)|rates?|neighbou?rhoods|precincts|districts|"
    r"boroughs|areas|each\s+(area|precinct|neighbou?rhood|district|borough)|by\s+(area|precinct|"
    r"neighbou?rhood|district|borough)|which|where|why|actual|actuals|observed|happened|"
    r"last|past|previous|ago|since|yesterday|historical|history)\b", re.IGNORECASE)
# A list next to the area reference: "the 75th Precinct and Bushwick", "Bushwick or the 75th".
_LIST_AFTER = re.compile(r"^\s*(,|&|\+|/|\b(and|or|vs\.?|versus|plus|compared|with|to)\b)",
                         re.IGNORECASE)
_LIST_BEFORE = re.compile(r"(,|&|\+|/|\b(and|or|vs\.?|versus|plus|with|to|than))\s+(the\s+)?$",
                          re.IGNORECASE)
_AREA_PREPOSITION = re.compile(r"\b(in|at|for|of|within|inside|across|near|around)\s+$",
                               re.IGNORECASE)
# Another place named with a locative ("in Bushwick", "near Prospect Park"); the words that
# may follow these prepositions in an explicit request without naming a place:
_LOCATIVE = re.compile(r"\b(in|at|near|around|inside|within|across)\s+(?:the\s+)?([\w'’.-]+)",
                       re.IGNORECASE)
_LOCATIVE_OK = {"a", "an", "each", "every", "all", "total", "full", "order", "terms", "plain",
                "short", "detail", "particular", "words", "addition", "advance", "case",
                "daily", "one", "your", "this", "that", "these", "those", "it", "them"}


async def explicit_request(message: str, today: dt.date, lookup: Lookup) -> Explicit | None:
    """The slots of a forecast request that names, in its own words, a forecast, exactly one
    supported crime type, exactly one numbered area (precinct, council district or
    neighborhood code) and exactly one calendar date or date range not yet past; otherwise
    None and the planner reads the message as before.

    Built only from the readers the planner path already uses (forecast words, crime type
    vocabulary, the named-date window, the area lookup's own reference patterns), so the two
    paths cannot disagree about what a word means. Ambiguous, unsupported, incomplete,
    historical, comparative, Spanish and privacy requests are never read here."""
    if resolve.privacy_request(message) or spanish(message) or not is_forecast_request(message):
        return None
    if _NOT_EXPLICIT.search(message) or asks_all_crimes(message) or \
            _lists_type_and_total(message) or _CITYWIDE.search(message) or \
            re.search(r"\bshoot|\bshot\b|\bgun", message, re.IGNORECASE):
        return None
    window = named_window(message, today)
    if window is None or window.end < today or names_past_period(message, today):
        return None
    rest = message.replace(window.phrase, " ")
    if named_window(rest, today) or forward_window(rest, today) or _WHOLE_MONTH.search(rest) \
            or _WEEKEND.search(rest):
        return None  # a second period
    types = types_in(message)
    if len(types) != 1 or target_name(types[0]) is None:
        return None  # none, several, or one the models don't forecast: the planner asks
    from nyc_crime_rag.knowledge.lookup import BOROUGHS, direct_references_in

    refs = direct_references_in(rest)
    if len(refs) != 1:
        return None
    ref = refs[0]
    before, after = rest[:ref.start()], rest[ref.end():]
    if _LIST_AFTER.search(after) or _LIST_BEFORE.search(before):
        return None
    lead = _AREA_PREPOSITION.search(before)
    others = (before[:lead.start()] if lead else before) + " " + after
    if any(re.search(rf"\b{re.escape(b)}\b", others, re.IGNORECASE) for b in BOROUGHS):
        return None
    if any(m.group(2).lower() not in _LOCATIVE_OK for m in _LOCATIVE.finditer(others)):
        return None  # another place named with "in", "at", "near" ...
    mentioned = re.sub(r"^the\s+", "", ref.group(0).strip(), flags=re.IGNORECASE)
    res = await lookup(mentioned)
    primary = res.get("primary")
    if not primary or res.get("ambiguous") or primary.get("area_type") not in (
            "precinct", "council_district", "neighborhood"):
        return None
    place = {"mentioned": mentioned, **{k: v for k, v in res.items() if k != "ambiguous"}}
    return Explicit(crime_type=types[0], place=place, window=window)


# ── stored state ──────────────────────────────────────────────────────────────────────


def from_last(last: dict | None) -> dict:
    """Slots of the previous answered forecast (e.g. one replayed from the answer cache)."""
    sem = (last or {}).get("semantic") or {}
    if sem.get("intent") != "forecast":
        return {}
    places = list((last or {}).get("places") or [])
    source = (last or {}).get("period_source")
    if source not in (PERIOD_USER, PERIOD_PRESERVED):
        source = PERIOD_DEFAULT  # not recorded as the user's: re-anchored, never trusted
    return {"status": "complete", "plan": sem, "places": places,
            "citywide": not places, "all_crimes": not sem.get("crime_types"),
            "rejected_types": [], "period_defaulted": source == PERIOD_DEFAULT,
            "period_source": source, "language": "en"}


def period_source(slots: dict) -> str:
    """The stored provenance (slots from before provenance was recorded: from the flag)."""
    src = slots.get("period_source")
    if src in (PERIOD_USER, PERIOD_PRESERVED, PERIOD_DEFAULT):
        return src
    return PERIOD_DEFAULT if slots.get("period_defaulted") or not (
        (slots.get("plan") or {}).get("time_start")) else PERIOD_PRESERVED


def resolve_period(plan: dict, window: Window | None, prior: dict | None,
                   today: dt.date) -> tuple[str, str, str]:
    """(start, end, source) of a forecast period. Only the user's words count: a window named
    in this message; else one the user named earlier in this request (kept as it was); else
    the next 7 days. Dates the planner wrote are never used."""
    if window:
        return window.start.isoformat(), window.end.isoformat(), PERIOD_USER
    prev = (prior or {}).get("plan") or {}
    if prior and period_source(prior) != PERIOD_DEFAULT and prev.get("time_start") \
            and prev.get("time_end"):
        return str(prev["time_start"]), str(prev["time_end"]), PERIOD_PRESERVED
    w = default_window(today)
    return w.start.isoformat(), w.end.isoformat(), PERIOD_DEFAULT


def apply(slots: dict, reply: Reply, today: dt.date) -> tuple[dict, list[str]]:
    """The stored request with only the slots the reply names replaced."""
    plan = dict(slots.get("plan") or {})
    out = {**slots, "plan": plan}
    changed: list[str] = []
    if reply.crime_types is not None and not (reply.bare_total and plan.get("crime_types")):
        plan["crime_types"] = list(reply.crime_types)
        out["all_crimes"] = reply.all_crimes
        out["rejected_types"] = []
        changed.append("crime_types")
    if reply.places is not None:
        out["places"] = list(reply.places)
        out["citywide"] = reply.citywide
        plan["places"] = [p["mentioned"] for p in reply.places]
        changed.append("places")
    # A window named now replaces the period; a named one is kept as it was; a default one is
    # re-anchored to today.
    start, end, source = resolve_period(plan, reply.window, slots, today)
    plan["time_start"], plan["time_end"] = start, end
    out["period_source"], out["period_defaulted"] = source, source == PERIOD_DEFAULT
    if reply.window:
        changed.append("period")
    out["ambiguous"] = reply.ambiguous
    out["asks_method"] = bool(slots.get("asks_method") or reply.asks_method)
    return out, changed


# ── the gate: every slot filled? ────────────────────────────────────────────────────────


@dataclass
class Gate:
    ready: bool
    reason: str | None = None
    missing: list[str] = field(default_factory=list)
    reply: str | None = None
    # resolved by a default and said to the user (not missing): ["period"]
    defaulted: list[str] = field(default_factory=list)


def _list(items: list[str], es: bool) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (" y " if es else " and ") + items[-1]


def _targets_text(es: bool) -> str:
    cats = [{"Violent": "Violent", "Property": "Property", "Drug": "Drug",
             "Weapons": "Weapons"}[c] for c in FORECAST_CATEGORIES]
    if es:
        return (f"Puedo pronosticar estos tipos de delito: {_list(list(FORECAST_CRIME_TYPES), True)}; "
                f"las categorías {_list(cats, True)}; o el total de denuncias.")
    return (f"I can forecast these crime types: {_list(list(FORECAST_CRIME_TYPES), False)}; "
            f"the {_list(cats, False)} categories; or all reported complaints.")


AREA_QUESTION = ("Which area should I use: a borough, an NYPD precinct, a council district, a "
                 "neighborhood, or citywide?")
AREA_QUESTION_ES = ("¿Para qué zona: un distrito (borough), una comisaría (precinct), un "
                    "distrito del concejo, un vecindario o toda la ciudad?")


def _window_text(slots: dict, es: bool) -> str:
    plan = slots.get("plan") or {}
    start, end = plan.get("time_start"), plan.get("time_end")
    if slots.get("period_defaulted"):
        return (f"Si no indicas fechas, usaré los próximos 7 días ({start} a {end})." if es else
                f"If you don't name a period, I'll use the next 7 days ({start} to {end}).")
    return (f"Período: {start} a {end}." if es else f"Period: {start} to {end}.")


def _target_label(slots: dict, es: bool) -> str:
    types = (slots.get("plan") or {}).get("crime_types") or []
    if types:
        names = [(f"la categoría {t}" if es else f"the {t} category")
                 if t in FORECAST_CATEGORIES else t for t in types]
        return _list(names, es)
    return "todas las denuncias" if es else "all reported complaints"


def gate(slots: dict, es: bool = False) -> Gate:
    """Ready to query, or the fixed question/reply for what is missing or unsupported."""
    plan = slots.get("plan") or {}
    types = list(plan.get("crime_types") or [])
    rejected = list(slots.get("rejected_types") or []) + unsupported(types)
    rejected = list(dict.fromkeys(labels.crime_type(t) or ("ese tipo de delito" if es else "that crime type") for t in rejected))
    places = slots.get("places") or []
    has_area = bool(places) or bool(slots.get("citywide"))
    window = _window_text(slots, es)
    defaulted = ["period"] if slots.get("period_defaulted") else []
    if slots.get("ambiguous"):
        amb = slots["ambiguous"]
        q = (f'Ese nombre coincide con varias zonas: {_list(amb["options"], True)}. '
             "¿Cuál quieres?" if es else
             f'That name matches several areas: {_list(amb["options"], False)}. '
             "Which one do you mean?")
        return Gate(False, MISSING_SLOT, ["area"], q, defaulted)
    bad_geo = [labels.area(p) or ("ese lugar" if es else "that place") for p in places
               if (p.get("primary") or {}).get("area_type") not in AREA_TYPES]
    if rejected:
        missing = ["crime_type"] + ([] if has_area else ["area"])
        notes = [f"{t} complaints are counted in the {COUNTED_IN[t]} category" if t in COUNTED_IN
                 else f"{t} complaints are in no category forecast, only in all reported "
                      "complaints" for t in rejected
                 if t in COUNTED_IN or t in IN_NO_CATEGORY_FORECAST]
        notes_es = [f"las denuncias de {t} se cuentan en la categoría {COUNTED_IN[t]}"
                    if t in COUNTED_IN else f"las denuncias de {t} no están en ninguna "
                    "categoría pronosticada, solo en el total de denuncias" for t in rejected
                    if t in COUNTED_IN or t in IN_NO_CATEGORY_FORECAST]
        counted = bool(notes)
        within, within_es = "; ".join(notes), "; ".join(notes_es)
        if es:
            head = (f"No hay un pronóstico propio para {_list(rejected, True)}"
                    + (f" ({within_es})" if counted else "") + ". " + _targets_text(True))
            ask = "¿Qué tipo de delito" + ("" if has_area else " y qué zona") + " quieres?"
        else:
            head = (f"The forecast models don't predict {_list(rejected, False)} on its own"
                    + (f" ({within})" if counted else "") + ". " + _targets_text(False))
            ask = ("Which of these should I forecast" + ("" if has_area else ", and for which "
                   "area (a borough, precinct, council district, neighborhood, or citywide)")
                   + "?")
        return Gate(False, UNSUPPORTED_CRIME_TYPE, missing, f"{head} {ask} {window}", defaulted)
    if bad_geo:
        q = (f"No tengo pronósticos para {_list(list(dict.fromkeys(bad_geo)), True)}. {AREA_QUESTION_ES}" if es else
             f"Forecasts aren't available for {_list(list(dict.fromkeys(bad_geo)), False)}: they cover boroughs, NYPD "
             f"precincts, council districts, neighborhoods and the whole city. {AREA_QUESTION}")
        return Gate(False, UNSUPPORTED_GEOGRAPHY, ["area"], f"{q} {window}", defaulted)
    if not has_area:
        # A defaulted window is resolved (and disclosed), not missing: only the area is.
        target = _target_label(slots, es)
        q = (f"Puedo pronosticar denuncias de {target}. {AREA_QUESTION_ES} {window}" if es else
             f"I can forecast reported complaints for {target}. {AREA_QUESTION} {window}")
        return Gate(False, MISSING_SLOT, ["area"], q, defaulted)
    return Gate(True, defaulted=defaulted)


# ── coverage: why a window has no forecast rows ───────────────────────────────────────


@dataclass
class Coverage:
    first: dt.date | None
    last: dt.date | None
    generated: dt.date | None = None  # latest data date the newest batch was trained on
    targets: frozenset[str] | None = None  # targets present (None: not tracked by the source)


@dataclass
class Availability:
    reason: str | None  # None: the window (or part of it) is covered
    start: dt.date | None = None
    end: dt.date | None = None
    partial: bool = False
    missing_targets: list[str] = field(default_factory=list)


def classify(start: dt.date, end: dt.date, today: dt.date, cov: Coverage | None,
             targets: list[str]) -> Availability:
    """Covered (possibly clamped) or the reason there is nothing to show."""
    if cov is None or cov.first is None or cov.last is None:
        return Availability(NOT_GENERATED)
    missing = [t for t in targets if cov.targets is not None and t not in cov.targets]
    if targets and len(missing) == len(targets):
        return Availability(NOT_GENERATED, missing_targets=missing)
    if start > cov.last or end < cov.first:
        # Nothing for tomorrow means the nightly run has fallen behind; otherwise the window
        # is simply past the forecast horizon (or before the first forecast).
        reason = STALE if cov.last < today + dt.timedelta(days=1) else OUTSIDE_HORIZON
        return Availability(reason, missing_targets=missing)
    lo, hi = max(start, cov.first), min(end, cov.last)
    return Availability(None, lo, hi, (lo, hi) != (start, end), missing)


def unavailable_reply(av: Availability, asked: tuple[dt.date, dt.date], cov: Coverage | None,
                      target: str, area: str, es: bool = False) -> str:
    """Fixed text for a forecast that can't be shown. Never "zero", never "no records"."""
    a, b = asked
    rng = (f"{cov.first} to {cov.last}" if cov and cov.first and cov.last else None)
    if av.reason == NOT_GENERATED:
        if es:
            return (f"No hay pronósticos generados para {target} en {area}. "
                    "No es una predicción de cero: el pronóstico no existe.")
        return (f"There are no forecasts generated for {target} in {area}. This is not a "
                "forecast of zero: the forecast doesn't exist.")
    if av.reason == STALE:
        if es:
            return (f"Los pronósticos no están actualizados: el último día pronosticado es "
                    f"{cov.last}, así que no hay pronóstico para {a} a {b}. "
                    "No es una predicción de cero.")
        return (f"The forecasts are out of date: the latest forecast day is {cov.last}, so "
                f"there is no forecast for {a} to {b} yet. This is not a forecast of zero.")
    if av.reason == OUTSIDE_HORIZON:
        if es:
            return (f"No hay pronósticos para {a} a {b}. Hay pronósticos de {rng}. "
                    "¿Quieres usar esas fechas?")
        return (f"There are no forecasts for {a} to {b}. Forecasts are available from {rng}. "
                "Would you like a window in that range?")
    # NO_MATCH: covered dates, but no rows for this area and target
    if es:
        return (f"No se encontraron filas de pronóstico para {target} en {area} entre {a} y "
                f"{b}, aunque hay pronósticos de {rng}. No es una predicción de cero.")
    return (f"No forecast rows were found for {target} in {area} from {a} to {b}, although "
            f"forecasts exist for {rng}. This is not a forecast of zero; the rows are missing.")
