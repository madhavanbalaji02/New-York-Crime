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

from nyc_crime_rag import resolve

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
COUNTED_IN = {"Murder": "Violent", "Kidnapping": "Violent", "Arson": "Property",
              "Fraud": "Property", "Forgery": "Property", "Criminal Trespass": "Property"}
# - in a category that has no rollup forecast (only in all reported complaints):
IN_NO_CATEGORY_FORECAST = {"Rape": "Sex offense", "Sex Crimes": "Sex offense"}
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
    r"\b(all\s+(crimes?|complaints?|reported\s+crimes?)|total(\s+(crimes?|complaints?))?|"
    r"overall|every\s+crime|any\s+crime|todos\s+los\s+delitos|total\s+de\s+delitos)\b",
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
    if not text or len(text.split()) > 10 or _NOT_A_SLOT.search(text) or \
            resolve.privacy_request(message):
        return None
    reply = Reply(forecast_word=is_forecast_request(text), asks_method=bool(ML_WORDS.search(text)))
    window = forward_window(text, today)
    if window:
        reply.window, reply.fields = window, ["period"]
        text = text.replace(window.phrase, " ")
    if _ALL_CRIMES.search(text):
        reply.all_crimes, reply.crime_types = True, []
        reply.fields.append("crime_types")
        text = _ALL_CRIMES.sub(" ", text)
    else:
        types = types_in(text)
        if types:
            reply.crime_types = types
            reply.fields.append("crime_types")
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


# ── stored state ──────────────────────────────────────────────────────────────────────


def from_last(last: dict | None) -> dict:
    """Slots of the previous answered forecast (e.g. one replayed from the answer cache)."""
    sem = (last or {}).get("semantic") or {}
    if sem.get("intent") != "forecast":
        return {}
    places = list((last or {}).get("places") or [])
    return {"status": "complete", "plan": sem, "places": places,
            "citywide": not places, "all_crimes": not sem.get("crime_types"),
            "rejected_types": [], "period_defaulted": False, "language": "en"}


def apply(slots: dict, reply: Reply, today: dt.date) -> tuple[dict, list[str]]:
    """The stored request with only the slots the reply names replaced."""
    plan = dict(slots.get("plan") or {})
    out = {**slots, "plan": plan}
    changed: list[str] = []
    if reply.crime_types is not None:
        plan["crime_types"] = list(reply.crime_types)
        out["all_crimes"] = reply.all_crimes
        out["rejected_types"] = []
        changed.append("crime_types")
    if reply.places is not None:
        out["places"] = list(reply.places)
        out["citywide"] = reply.citywide
        plan["places"] = [p["mentioned"] for p in reply.places]
        changed.append("places")
    if reply.window:
        plan["time_start"], plan["time_end"] = (reply.window.start.isoformat(),
                                                reply.window.end.isoformat())
        out["period_defaulted"] = False
        changed.append("period")
    elif out.get("period_defaulted") or not plan.get("time_start"):
        # A default window is re-anchored to today; a named one is kept as it was.
        w = default_window(today)
        plan["time_start"], plan["time_end"] = w.start.isoformat(), w.end.isoformat()
        out["period_defaulted"] = True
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
    rejected = list(dict.fromkeys(rejected))
    places = slots.get("places") or []
    has_area = bool(places) or bool(slots.get("citywide"))
    window = _window_text(slots, es)
    defaulted = ["period"] if slots.get("period_defaulted") else []
    if slots.get("ambiguous"):
        amb = slots["ambiguous"]
        q = (f'"{amb["name"]}" coincide con varias zonas: {_list(amb["options"], True)}. '
             "¿Cuál quieres?" if es else
             f'"{amb["name"]}" matches several areas: {_list(amb["options"], False)}. '
             "Which one do you mean?")
        return Gate(False, MISSING_SLOT, ["area"], q, defaulted)
    bad_geo = [p.get("mentioned") or p["primary"]["name"] for p in places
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
        q = (f"No tengo pronósticos para {_list(bad_geo, True)}. {AREA_QUESTION_ES}" if es else
             f"Forecasts aren't available for {_list(bad_geo, False)}: they cover boroughs, NYPD "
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
