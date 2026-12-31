"""The structured semantic plan, deterministic routing and deterministic follow-ups.

The planner (one LLM call) extracts *what* is asked: dataset, metric, dimensions, period,
places, crime types, filters. Everything after that is code:

* `normalize()` corrects the planner with keyword rules that must never depend on a model
  (per-capita and "safest" questions are rates; shootings have their own dataset; adjacency
  needs the graph). Measure, comparison and ranking are separate fields that compose: "the
  lowest rates in 2024 and the percent change from 2023" keeps `metric=rate_per_100k` and
  records the comparison (`comparison`, `include_percent_change`) and the ranking
  (`top_n`, `sort`, `ranking_period`) beside it, instead of overwriting the measure.
* `route()` picks the specialist from the plan's fields, not from the model's opinion:
  PostgreSQL by default, Neo4j only for genuine graph relationships, forecasts and
  definitions by intent.
* `merge_follow_up()` modifies the previous turn's stored plan instead of trusting a rewritten
  question: "what about 2023?" changes the period, "same for Brooklyn" the place, "only
  robberies" the crime types, "chart that by month" the time grain, "compare it with last year"
  the comparison. Everything the new message doesn't mention is inherited exactly.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Literal

from pydantic import BaseModel, Field

Dataset = Literal["complaints", "arrests", "demographics", "shootings", "subway", "compstat",
                  "forecast", "glossary"]
Metric = Literal["count", "rate_per_100k", "share", "arrests_per_100_complaints", "trend",
                 "ranking", "percent_change", "forecast", "per_million_riders"]
Dimension = Literal["year", "month", "day_of_week", "hour", "borough", "precinct",
                    "neighborhood", "council_district", "crime_type", "crime_category",
                    "law_category", "age_group", "sex", "race", "station"]
TimeGrain = Literal["none", "year", "month", "day_of_week", "hour"]
Comparison = Literal["none", "previous_year", "same_period_last_year", "between_periods",
                     "between_areas"]

CATEGORIES = ("Property", "Violent", "Weapons", "Drug", "Sex offense", "Public order", "Other")
# Areas with fewer residents than this never get a per-resident rate (parks, cemeteries,
# airports); a question may ask for a higher floor, never a lower one.
MIN_RATE_POPULATION = 1000
# Measures a period comparison must not replace with the count-change metric.
KEPT_UNDER_COMPARISON = ("rate_per_100k", "share", "arrests_per_100_complaints",
                         "per_million_riders")
AREA_DIMENSIONS = ("borough", "precinct", "neighborhood", "council_district")
PERIOD_DIMENSIONS = ("year", "month", "day_of_week", "hour")


class SemanticFields(BaseModel):
    """Structured fields the planner fills in alongside the existing Plan fields."""

    dataset: Dataset = "complaints"
    metric: Metric = "count"
    dimensions: list[Dimension] = Field(default_factory=list)
    time_grain: TimeGrain = "none"
    comparison: Comparison = "none"
    top_n: int | None = None
    sort: Literal["desc", "asc"] | None = None
    requires_graph_relationships: bool = False
    # Filters with a fixed vocabulary
    law_category: Literal["Felony", "Misdemeanor", "Violation"] | None = None
    completed: bool | None = None
    subway_premises: bool = False
    role: Literal["victim", "suspect"] | None = None
    age_group: Literal["<18", "18-24", "25-44", "45-64", "65+"] | None = None
    sex: Literal["Male", "Female"] | None = None
    shooting_measure: Literal["incidents", "victims"] = "incidents"
    clarification: str | None = None


class DerivedFields(BaseModel):
    """Fields only `normalize()` sets, from the words of the question (never the planner).

    They let one plan carry a measure, a period comparison and a ranking at the same time.
    """

    # Report the percent change between the two compared periods, of the primary measure
    # (counts, or rates when metric=rate_per_100k).
    include_percent_change: bool = False
    # The year whose values order a ranking over two compared periods (default: the later).
    ranking_period: int | None = None
    # Rate rankings: the smallest residential population an area needs (never below 1,000),
    # and residential areas only (no parks, cemeteries, airports or Rikers Island).
    min_population: int | None = None
    residential_only: bool = False


DERIVED_DEFAULTS = DerivedFields().model_dump()


# ── keyword rules (never left to the model) ─────────────────────────────────────────────

_RATE = re.compile(r"\b(per\s*capita|per\s+(100,?000|100k|resident|person|head)|crime\s+rate|"
                   r"rates?\b|safest|most\s+dangerous|least\s+dangerous|dangerous|"
                   r"lowest\s+crime|highest\s+crime\s+rate|"
                   # Spanish: "más seguro", "más peligroso", "tasa de criminalidad", "por cada 100.000"
                   r"m[aá]s\s+segur|menos\s+segur|peligros|tasa\s+de\s+(criminalidad|delitos?|"
                   r"cr[ií]menes?|delincuencia)|por\s+cada\s+100|per\s+c[aá]pita)",
                   re.IGNORECASE)
_SAFETY_WORDS = re.compile(r"\b(safest|safe|safer|most\s+dangerous|dangerous|unsafe|"
                           r"segur[oa]s?|insegur[oa]s?|peligros[oa]s?)\b", re.IGNORECASE)
_SHOOTING = re.compile(r"\bshoot|\bshot\b|\bgunfire\b|\bgunshot", re.IGNORECASE)
_PEOPLE_SHOT = re.compile(r"\b(people|persons?|victims?)\s+(were\s+)?shot\b|\bshooting\s+victims?",
                          re.IGNORECASE)
_GRAPH = re.compile(r"\b(adjacent|neighbou?ring|bordering|borders?|next\s+to|surrounding|"
                    r"within\s+(one|two|three|\d)\s+(borders?|hops?)|nearby\s+(precincts|"
                    r"neighbou?rhoods|districts))\b", re.IGNORECASE)
_PCT_CHANGE = re.compile(r"\b(percent(age)?\s+change|by\s+what\s+percent|how\s+much\s+did\b.*"
                         r"\b(change|rise|fall|drop|increase|decrease)|change\s+from\s+\d{4}\s+to)",
                         re.IGNORECASE)
_SAME_PERIOD = re.compile(r"\b(same\s+period\s+last\s+year|this\s+year\s+(compared|vs\.?|versus)|"
                          r"up\s+or\s+down\s+this\s+year|year[\s-]to[\s-]date)", re.IGNORECASE)
_RANK_YEAR = re.compile(r"\b(rank|ranked|ranking|order|ordered|sort|sorted)\b[^.?!]{0,40}?"
                        r"\bby\s+(the\s+|their\s+|its\s+)?((19|20)\d{2})\b", re.IGNORECASE)
_MIN_RESIDENTS = re.compile(r"\b(fewer|less)\s+than\s+(\d{1,3}(,\d{3})+|\d+)\s+"
                            r"(residents|people|inhabitants)\b", re.IGNORECASE)
_WHICH_AREAS = re.compile(r"\b(which|what)\s+(\w+\s+){0,3}?(neighbou?rhoods?|precincts?|"
                          r"boroughs?|council\s+districts?)\b", re.IGNORECASE)
_AREA_WORD = {"neighborhood": "neighborhood", "neighbourhood": "neighborhood",
              "precinct": "precinct", "borough": "borough", "council": "council_district"}
_SUBWAY_RIDERS = re.compile(r"\bper\s+(million\s+)?riders?\b|\bridership\b", re.IGNORECASE)
_ARREST_RATE = re.compile(r"\barrests?\s+(rate|per\s+(100\s+)?complaints?)|\barrest\s+rate",
                          re.IGNORECASE)


# "How many women were arrested": a count of arrests. A person in the question does not turn it into
# the profiles of victims and suspects in complaints, which are other records with other totals.
_ARRESTED = re.compile(r"\b(arrest(s|ed|ees?|ing)?|arrestos?|arrestad[oa]s?|detenid[oa]s?)\b", re.IGNORECASE)
_IN_COMPLAINTS = re.compile(r"\b(victims?|suspects?|complaints?|report(s|ed|ing)?|v[ií]ctimas?|"
                            r"sospechos[oa]s?|denuncias?|denunciad[oa]s?)\b", re.IGNORECASE)


def counts_arrests(p: dict, message: str) -> bool:
    """The question counts arrests. Read from the message; from the standalone question only when the
    message names no records itself ("and men?"). Next to other records ("suspects arrested") the
    planner must have read arrests too, and arrests next to victims stay with the victims."""
    text = message if _ARRESTED.search(message) or _IN_COMPLAINTS.search(message) else \
        str(p.get("standalone_question") or "")
    others = {m[0].lower() for m in _IN_COMPLAINTS.finditer(text)}
    planned = p.get("dataset") == "arrests" or bool(p.get("about_arrests"))
    return bool(_ARRESTED.search(text)) and (not others or planned and not any(
        w.startswith(("victim", "víctima")) for w in others))


_LOW = re.compile(r"\b(safest|least\s+dangerous|lowest|fewest|least\s+(crime|crimes|reported)|"
                  r"m[aá]s\s+segur[oa]s?|menos\s+peligros[oa]s?|menor|menos\s+(delitos|"
                  r"cr[ií]menes|denuncias))\b", re.IGNORECASE)
_HIGH = re.compile(r"\b(most\s+dangerous|highest|most|biggest|largest|busiest|"
                   r"m[aá]s\s+peligros[oa]s?|mayor|m[aá]s\s+(delitos|cr[ií]menes|denuncias))\b",
                   re.IGNORECASE)


def mentions_safety(text: str) -> bool:
    return bool(_SAFETY_WORDS.search(text or ""))


def normalize(plan: dict, message: str) -> dict:
    """Deterministic corrections of the planner's semantic fields (returns a new dict)."""
    p = {**DERIVED_DEFAULTS, **plan}
    text = f"{message}\n{p.get('standalone_question', '')}"
    intent = p.get("intent")
    if intent == "forecast":
        p["dataset"], p["metric"] = "forecast", "forecast"
    elif intent == "definition":
        p["dataset"] = "glossary"
    if intent != "data":
        return p
    if _SHOOTING.search(text):
        p["dataset"], p["other_dataset"] = "shootings", True
        if _PEOPLE_SHOT.search(text):
            p["shooting_measure"] = "victims"
    elif _SUBWAY_RIDERS.search(text):
        p["dataset"], p["metric"], p["other_dataset"] = "subway", "per_million_riders", True
    elif (p.get("about_people") or p.get("dataset") == "demographics") and \
            counts_arrests(p, message):
        p["dataset"] = "arrests"
    elif p.get("about_people") and p.get("dataset") not in ("demographics",):
        p["dataset"] = "demographics"
    elif p.get("about_arrests") and p.get("dataset") == "complaints":
        p["dataset"] = "arrests"
    if _ARREST_RATE.search(text):
        p["dataset"], p["metric"] = "arrests", "arrests_per_100_complaints"
    if _RATE.search(text) and p.get("metric") not in ("arrests_per_100_complaints",
                                                      "per_million_riders", "share"):
        # "safest", "most dangerous", "per capita", "crime rate": population-adjusted, always.
        p["metric"] = "rate_per_100k"
    if p.get("metric") in ("rate_per_100k", "ranking", "count", "per_million_riders",
                           "arrests_per_100_complaints", "share") and not p.get("sort"):
        # The direction of a ranking is never left to the model: "lowest rate" once came back
        # highest first because the planner omitted the sort.
        if _LOW.search(text):
            p["sort"] = "asc"
        elif _HIGH.search(text):
            p["sort"] = "desc"
    if _GRAPH.search(text):
        p["requires_graph_relationships"] = True
    if _SAME_PERIOD.search(text):
        p["comparison"] = "same_period_last_year"
    elif _PCT_CHANGE.search(text) or p.get("metric") == "percent_change":
        # A change is a comparison of the measure, not a measure of its own: a rate, share or
        # ratio question keeps its measure ("the percentage change in the rate"); only a count
        # question uses the count-change metric. (The compiler compares rates; for the others
        # it declines, so the guarded fallback answers instead of a count change.)
        p["include_percent_change"] = True
        if p.get("metric") not in KEPT_UNDER_COMPARISON:
            p["metric"] = "percent_change"
        if p.get("comparison") in (None, "none"):
            p["comparison"] = "between_periods"
    if p.get("time_grain") not in (None, "none") and p["time_grain"] not in p.get("dimensions", []):
        p["dimensions"] = [p["time_grain"], *p.get("dimensions", [])]
    _area_dimension(p, text)
    _rate_population(p, text)
    p["ranking_period"] = _ranking_period(p, text)
    return p


def _area_dimension(p: dict, text: str) -> None:
    """"Which five neighborhoods ..." is a question about neighborhood rows, even when the
    planner leaves out the dimension: without it the answer would be one citywide total."""
    if p.get("places") or any(d in AREA_DIMENSIONS for d in p.get("dimensions") or []):
        return
    if not (p.get("top_n") or p.get("sort") or p.get("metric") in ("ranking", "rate_per_100k")):
        return
    m = _WHICH_AREAS.search(text)
    if m:
        word = m.group(3).lower().split()[0].rstrip("s")
        p["dimensions"] = [*(p.get("dimensions") or []), _AREA_WORD[word]]


def _rate_population(p: dict, text: str) -> None:
    if p.get("metric") != "rate_per_100k":
        p["min_population"], p["residential_only"] = None, False
        return
    floor = MIN_RATE_POPULATION
    m = _MIN_RESIDENTS.search(text)
    if m:
        floor = max(floor, int(m.group(2).replace(",", "")))
    p["min_population"], p["residential_only"] = floor, True


def compares_periods(plan: dict) -> bool:
    """The plan asks for two periods side by side (and the compiler must return both)."""
    return (plan.get("comparison") in ("previous_year", "same_period_last_year")
            or plan.get("metric") == "percent_change"
            or bool(plan.get("include_percent_change")))


def _ranking_period(p: dict, text: str) -> int | None:
    """The year that orders a ranking over two compared periods: the one the question names
    ("rank them by the 2024 rate"), otherwise the later period."""
    ranks = p.get("top_n") or p.get("sort") or p.get("metric") in ("ranking", "rate_per_100k")
    if not (compares_periods(p) and ranks and p.get("time_end")):
        return None
    try:
        first, last = int(str(p.get("time_start") or p["time_end"])[:4]), int(p["time_end"][:4])
    except ValueError:
        return None
    if first == last:  # one year compared with the year before it
        first -= 1
    m = _RANK_YEAR.search(text)
    if m and first <= int(m.group(3)) <= last:
        return int(m.group(3))
    return last


# ── routing ─────────────────────────────────────────────────────────────────────────────


def route(plan: dict, ctx: dict) -> str:
    """graph | compiled | sql | forecast | visit | knowledge | clarify | none.

    `compiled` means "PostgreSQL, deterministic compiler first"; the agent falls back to the
    guarded LLM SQL writer (`sql`) only when the compiler declines the plan.
    """
    intent = plan.get("intent")
    if intent in ("greeting", "off_topic"):
        return "none"
    if plan.get("clarification"):
        return "clarify"
    if intent == "definition":
        return "knowledge"
    if intent == "forecast":
        return "forecast"
    if intent == "visit":
        return "visit"
    if plan.get("requires_graph_relationships") and ctx.get("graph_ok", True):
        return "graph"
    return "compiled"


# ── follow-ups ──────────────────────────────────────────────────────────────────────────

_FOLLOW_UP = re.compile(
    r"^\s*(and|what\s+about|how\s+about|same\s+(for|in|but)|only|just|now|chart\s+(that|it)|"
    r"plot\s+(that|it)|show\s+(that|it)|break\s+(that|it)\s+down|compare\s+(that|it)|"
    r"and\s+for|vs\.?|versus|by\s+(month|year|hour|day|borough|precinct|neighbou?rhood))\b",
    re.IGNORECASE)
_YEAR = re.compile(r"\b(20\d{2}|19\d{2})\b")
_TIME_WORDS = re.compile(r"\b(last\s+year|this\s+year|so\s+far|last\s+\d+\s+(days|weeks|months)|"
                         r"january|february|march|april|may|june|july|august|september|"
                         r"october|november|december|since|between|from\s+\d{4})\b", re.IGNORECASE)
_GRAIN = [
    (re.compile(r"\b(by|per|each|every)\s+month|\bmonthly\b", re.IGNORECASE), "month"),
    (re.compile(r"\b(by|per|each|every)\s+year|\byearly\b|\bannual(ly)?\b", re.IGNORECASE), "year"),
    (re.compile(r"\b(by|per|each|every)\s+hour|\bhourly\b|time\s+of\s+day", re.IGNORECASE), "hour"),
    (re.compile(r"\b(by|per)\s+(day\s+of\s+(the\s+)?week|weekday)", re.IGNORECASE), "day_of_week"),
]
_AREA_DIM = [
    (re.compile(r"\bby\s+borough", re.IGNORECASE), "borough"),
    (re.compile(r"\bby\s+precinct", re.IGNORECASE), "precinct"),
    (re.compile(r"\bby\s+neighbou?rhood", re.IGNORECASE), "neighborhood"),
    (re.compile(r"\bby\s+(council\s+)?district", re.IGNORECASE), "council_district"),
    (re.compile(r"\bby\s+(crime\s+)?type", re.IGNORECASE), "crime_type"),
]
_LAST_YEAR_CMP = re.compile(r"\b(compare|compared|vs\.?|versus|against)\b.*\b(last|previous|"
                            r"prior)\s+year\b|\byear[\s-]over[\s-]year\b", re.IGNORECASE)
_CHART = re.compile(r"\b(chart|plot|graph|visuali[sz]e)\b", re.IGNORECASE)
_LAW = {"felon": "Felony", "misdemeanou?r": "Misdemeanor", "violation": "Violation"}

# Crime type words a follow-up can name ("only robberies", "and how many burglaries?").
CRIME_TYPE_WORDS = {
    "robber": ["Robbery"], "burglar": ["Burglary"], "murder": ["Murder"],
    "homicide": ["Murder"], "felony assault": ["Felony Assault"],
    "misdemeanor assault": ["Misdemeanor Assault"],
    "assault": ["Felony Assault", "Misdemeanor Assault"], "grand larcen": ["Grand Larceny"],
    "petit larcen": ["Petit Larceny"], "larcen": ["Petit Larceny", "Grand Larceny"],
    "theft": ["Petit Larceny", "Grand Larceny"], "shoplift": ["Petit Larceny"],
    "car theft": ["Motor Vehicle Theft"], "vehicle theft": ["Motor Vehicle Theft"],
    "rape": ["Rape"], "arson": ["Arson"], "drug": ["Dangerous Drugs"],
    "weapon": ["Dangerous Weapons"], "harassment": ["Harassment"], "fraud": ["Fraud"],
    "vandal": ["Criminal Mischief"], "criminal mischief": ["Criminal Mischief"],
    "trespass": ["Criminal Trespass"], "forger": ["Forgery"], "kidnap": ["Kidnapping"],
    "sex crime": ["Sex Crimes"],
    # Spanish
    "robos": ["Robbery"], "asesinato": ["Murder"], "homicidio": ["Murder"],
    "allanamiento": ["Burglary"], "hurto": ["Petit Larceny", "Grand Larceny"],
    "agresi": ["Felony Assault", "Misdemeanor Assault"],
}


def crime_types_in(text: str) -> list[str]:
    """Crime types named in the text, longest phrase first (so 'felony assault' beats
    'assault')."""
    low = text.lower()
    found: list[str] = []
    for word in sorted(CRIME_TYPE_WORDS, key=len, reverse=True):
        # A word start, not any substring: "grapes" and "skyscrapers" are not about rape.
        rx = re.compile(rf"\b{re.escape(word)}")
        if rx.search(low):
            low = rx.sub(" ", low)
            found += [t for t in CRIME_TYPE_WORDS[word] if t not in found]
    return found


def is_follow_up(message: str, plan: dict, previous: dict | None) -> bool:
    if not previous or plan.get("intent") not in ("data", "forecast"):
        return False
    if previous.get("intent") in ("data", "forecast") and plan["intent"] != previous["intent"]:
        # "what about a murder prediction?" after a count: a new request, not a change to the
        # previous one (merging would keep the previous intent).
        return False
    if plan.get("refers_to_previous_result"):
        return True
    return bool(_FOLLOW_UP.search(message)) and len(message.split()) <= 12


def _year_range(years: list[int]) -> tuple[str, str]:
    return f"{min(years)}-01-01", f"{max(years)}-12-31"


def merge_follow_up(previous: dict, plan: dict, message: str,
                    types_in=None) -> tuple[dict, list[str]]:
    """Apply the latest message to the previous structured plan.

    Returns (merged plan, the fields that changed). Fields the message doesn't mention keep
    the previous plan's values, including the places (and so their resolved entities).
    """
    merged = {**previous}
    changed: list[str] = []
    merged["standalone_question"] = plan.get("standalone_question") or message
    merged["intent"] = previous.get("intent", plan.get("intent"))
    merged["refers_to_previous_result"] = True
    merged["clarification"] = None

    years = [int(y) for y in _YEAR.findall(message)]
    if years and not _LAST_YEAR_CMP.search(message):
        merged["time_start"], merged["time_end"] = _year_range(years)
        changed.append("period")
    elif _TIME_WORDS.search(message) and plan.get("time_start"):
        merged["time_start"], merged["time_end"] = plan.get("time_start"), plan.get("time_end")
        changed.append("period")

    named = [p for p in plan.get("places", []) if p and p.lower() in message.lower()]
    if named:
        merged["places"], merged["buildings"] = named, []
        changed.append("places")

    types = (types_in or crime_types_in)(message)
    if types:
        merged["crime_types"] = types
        changed.append("crime_types")
    for stem, law in _LAW.items():
        if re.search(rf"\b{stem}", message, re.IGNORECASE):
            merged["law_category"] = law
            changed.append("law_category")

    for rx, grain in _GRAIN:
        if rx.search(message):
            merged["time_grain"] = grain
            dims = [d for d in merged.get("dimensions", []) if d not in PERIOD_DIMENSIONS]
            merged["dimensions"] = [grain, *dims]
            if merged.get("metric") in ("count", "ranking"):
                merged["metric"] = "trend" if grain != "none" else merged["metric"]
            changed.append("time_grain")
            break
    for rx, dim in _AREA_DIM:
        if rx.search(message):
            merged["dimensions"] = [*[d for d in merged.get("dimensions", []) if d != dim], dim]
            changed.append("dimensions")

    if _LAST_YEAR_CMP.search(message):
        merged["comparison"] = "previous_year"
        changed.append("comparison")
    if _CHART.search(message):
        merged["wants_chart"] = "yes"
        changed.append("chart")
    return merged, changed


def shift_year(iso: str, years: int) -> str:
    d = dt.date.fromisoformat(iso)
    try:
        return d.replace(year=d.year + years).isoformat()
    except ValueError:  # 29 February
        return d.replace(year=d.year + years, day=28).isoformat()
