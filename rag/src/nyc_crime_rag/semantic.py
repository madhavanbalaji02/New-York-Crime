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


_VICTIMS = re.compile(r"\b(victims?|v[ií]ctimas?)\b", re.IGNORECASE)
_SUSPECTS = re.compile(r"\b(suspects?|sospechos[oa]s?)\b", re.IGNORECASE)
_NOT_ARRESTED = re.compile(r"\b(not|never|n[o']t|without|no|nunca|sin)\s+(yet\s+|ever\s+|being\s+|been\s+|fueron\s+|han\s+sido\s+|ser\s+)*"
                           r"(arrested|arrestad[oa]s?|detenid[oa]s?)\b|n['’]t\s+(ever\s+|been\s+)*arrested\b", re.IGNORECASE)
# "suspects and arrests", "arrested or named": two kinds of records, not arrested suspects
_EITHER = re.compile(r"\b(suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?)\s+(and|or|vs\.?|versus|than|y|o)\s+(the\s+|los\s+|las\s+)?\w+", re.IGNORECASE)
_NAMED = re.compile(r"\b(suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?|named|recorded|listed|reported|identified)$", re.IGNORECASE)
_SPANISH = re.compile(r"[¿¡ñ]|\b(mujer(es)?|hombres?|cu[aá]nt[oa]s?|arrestad[oa]s?|detenid[oa]s?|v[ií]ctimas?|sospechos[oa]s?|sexo|"
                      r"g[eé]nero|edad(es)?|menores|a[nñ]os|s[oó]lo)\b", re.IGNORECASE)
ASK = {  # English, Spanish
    "link": ("Arrests are not linked to victims or to suspects named in complaints. Which should I count: people arrested, victims, or suspects?",
             "Los arrestos no están vinculados con víctimas ni con sospechosos de denuncias. ¿Qué cuento: personas arrestadas, víctimas o sospechosos?"),
    "suspects": ("Do you mean suspects who were arrested, or suspects named in complaints? They are separate records.",
                 "¿Se refiere a sospechosos arrestados o a sospechosos de las denuncias? Son registros distintos."),
    "who": ("Do you mean victims, suspects, or people arrested? Please name the group with your choice, for example: women among the victims.",
            "¿Se refiere a víctimas, sospechosos o personas arrestadas? Nombre el grupo con su elección, por ejemplo: mujeres entre las víctimas."),
    "field": ("Those records don't hold that detail about people, so I can't apply it to this figure.",
              "Esos registros no tienen ese dato sobre las personas, así que no puedo aplicarlo a esta cifra."),
    "exclude": ("Should I count only women, only men, or show both?", "¿Cuento solo mujeres, solo hombres, o muestro ambos?"),
    "groups": ("I can count one sex in one age group, but I can't add up two different groups. Which one should I count?",
               "Puedo contar un sexo en un grupo de edad, pero no sumar dos grupos distintos. ¿Cuál cuento?"),
    "ages": ("Ages are recorded in these groups: under 18, 18-24, 25-44, 45-64 and 65 or older. Which one should I use?",
             "Las edades se registran en estos grupos: menores de 18, 18-24, 25-44, 45-64 y 65 o más. ¿Cuál uso?"),
    "race": ("I can't count one race on its own. Should I break victims or suspects down by race instead?",
             "No puedo contar una sola raza. ¿Desgloso víctimas o sospechosos por raza?"),
    "years": ("Victim and suspect profiles are recorded by whole year only. Which year should I use?",
              "Los perfiles de víctimas y sospechosos solo existen por año completo. ¿Qué año uso?"),
    "two": ("I can break a figure down by at most two things at once. Which two should I use?",
            "Puedo desglosar una cifra por dos datos como máximo. ¿Cuáles dos uso?"),
}


def ask(kind: str, message: str) -> str:
    return ASK[kind][bool(_SPANISH.search(message))]


def records_named(message: str) -> str | None:
    """The records about people that the words name: "arrests", "victim", "suspect", "link" (both
    named, and the data does not connect them) or None."""
    arrested, victims, suspects = (bool(rx.search(message)) for rx in (_ARRESTED, _VICTIMS, _SUSPECTS))
    if _NOT_ARRESTED.search(message) or arrested and victims:
        return "link"
    if arrested and suspects:
        apart = any(_NAMED.search(m[0]) for m in _EITHER.finditer(message))
        return "link" if apart or re.search(r"\b(complaints?|denuncias?)\b", message, re.IGNORECASE) else "arrests"
    if victims and suspects:
        return None
    return "arrests" if arrested else "victim" if victims else "suspect" if suspects else None


def counts_arrests(p: dict, message: str, follow_up: bool = False) -> bool:
    """The question counts arrests. Read from the message; from the standalone question only when the
    message names no records itself ("and men?") and there is no earlier turn whose records it keeps."""
    text = message if follow_up or _ARRESTED.search(message) or _IN_COMPLAINTS.search(message) else \
        str(p.get("standalone_question") or "")
    if records_named(text) != "arrests":
        return False
    others = {m[0].lower() for m in _IN_COMPLAINTS.finditer(text) if not _SUSPECTS.fullmatch(m[0])}
    return not others or p.get("dataset") == "arrests" or bool(p.get("about_arrests"))


_LOW = re.compile(r"\b(safest|least\s+dangerous|lowest|fewest|least\s+(crime|crimes|reported)|"
                  r"m[aá]s\s+segur[oa]s?|menos\s+peligros[oa]s?|menor|menos\s+(delitos|"
                  r"cr[ií]menes|denuncias))\b", re.IGNORECASE)
_HIGH = re.compile(r"\b(most\s+dangerous|highest|most|biggest|largest|busiest|"
                   r"m[aá]s\s+peligros[oa]s?|mayor|m[aá]s\s+(delitos|cr[ií]menes|denuncias))\b",
                   re.IGNORECASE)


def mentions_safety(text: str) -> bool:
    return bool(_SAFETY_WORDS.search(text or ""))


def normalize(plan: dict, message: str, follow_up: bool = False) -> dict:
    """Deterministic corrections of the planner's semantic fields (returns a new dict). `follow_up`:
    the plan was merged into the previous one, so its records are settled."""
    p = {**DERIVED_DEFAULTS, **plan, "records_checked": True}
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
    elif records_named(message) == "link" and not _ARREST_RATE.search(text):
        p["clarification"] = p.get("clarification") or ask("link", message)
    elif (p.get("about_people") or p.get("dataset") == "demographics" or _SUSPECTS.search(message)) and \
            counts_arrests(p, message, follow_up):
        p["dataset"] = "arrests"
        p["role"] = "suspect" if _SUSPECTS.search(message) or follow_up and p.get("role") == "suspect" else None
    elif not follow_up and records_named(message) in ("victim", "suspect") and not _ARRESTED.search(text) and \
            (p.get("dataset") == "arrests" or p.get("about_arrests")):
        p["dataset"] = "demographics"  # victims and suspects named, and no arrest: the planner's slip
    elif p.get("about_people") and p.get("dataset") not in ("demographics",):
        p["dataset"] = "demographics"
    elif p.get("about_arrests") and p.get("dataset") == "complaints":
        p["dataset"] = "arrests"
    if p.get("dataset") == "demographics" and not follow_up:
        named = records_named(message)
        p["role"] = named if named in ("victim", "suspect") else p.get("role")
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
    return bool(_FOLLOW_UP.search(message) or only_demographics(message)) and len(message.split()) <= 12


# ── who is counted, changed by a follow-up ──────────────────────────────────────────────

_WOMEN = r"(?:wom[ae]n|females?|girls?|mujer(?:es)?|femenin[oa]s?|ni[nñ]as)"
_MEN = r"(?:m[ae]n|males?|boys?|hombres?|varon(?:es)?|masculin[oa]s?)"
_SEXES = re.compile(rf"\b(?:(?P<w>{_WOMEN})|(?P<m>{_MEN}))\b", re.IGNORECASE)
_BY = r"(?:by|per|each|every|for\s+each|por|cada|which|what|qu[eé])\s+(?:the\s+)?"
_BY_SEX = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:sex(?:es|o)?|genders?|g[eé]nero)\b|\b(?:sex|gender)\s+(?:breakdown|split)\b", re.IGNORECASE)
_BY_AGE = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:ages?|edad(?:es)?)\b|\bage\s+(?:breakdown|split)\b|\bhow\s+old\b", re.IGNORECASE)
_BY_RACE = re.compile(rf"\b{_BY}(?:\w+\s+(?:and|y)\s+)?(?:races?|ethnicity|raza)\b", re.IGNORECASE)
_ALSO = re.compile(r"\b(?:also|too|as\s+well|tambi[eé]n|adem[aá]s)\b", re.IGNORECASE)
_ONE_RACE = re.compile(r"\b(?:black|white|hispanic|latin[oa]s?|asian)\s+(?:people|persons?|wom[ae]n|m[ae]n|victims?|suspects?|arrestees)\b", re.IGNORECASE)
_NOT_JUST = re.compile(rf"\b(?:not|no)\s+(?:just|only|solo|s[oó]lo)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_INSTEAD = re.compile(rf"\b(?:instead\s+of|rather\s+than|en\s+vez\s+de|en\s+lugar\s+de)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_NOT_SEX = re.compile(rf"\b(?:not|no|non|except|excluding|exclude|without|besides|other\s+than|excepto|sin|menos)\s+(?:the\s+|las\s+|los\s+|counting\s+|including\s+)*(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_HARMED = re.compile(rf"\b(?:against|contra)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_ALL_SEXES = re.compile(r"\b(?:all|any|either|every)\s+(?:sex(?:es)?|genders?)\b|\bregardless\s+of\s+(?:sex|gender)\b|\b(?:ambos|todos\s+los)\s+sexos\b", re.IGNORECASE)
_ALL_AGES = re.compile(r"\b(?:all|any)\s+ages?(?:\s+groups?)?\b|\bregardless\s+of\s+age\b|\btodas\s+las\s+edades\b", re.IGNORECASE)
_PEOPLE = re.compile(r"\b(?<!those )(?<!these )(?<!same )(?:people|persons|everyone|everybody|anyone|personas|gente|todo\s+el\s+mundo)\b", re.IGNORECASE)
_AGES = (
    ("<18", r"(?:under|below|younger\s+than)\s+(?:the\s+age\s+of\s+)?18|<\s*18|minors|juveniles?|child(?:ren)?|kids|ni[nñ]os|menores(?:\s+de\s+(?:18|edad))?"),
    ("18-24", r"18\s*(?:-|–|to|and|through|a|y)\s*24"), ("25-44", r"25\s*(?:-|–|to|and|through|a|y)\s*44"),
    ("45-64", r"45\s*(?:-|–|to|and|through|a|y)\s*64"),
    ("65+", r"65\s*(?:\+|(?:and|or|y|o)\s+(?:over|older|above|up|m[aá]s|mayores))|(?:over|above)\s+65|mayores\s+de\s+65|m[aá]s\s+de\s+65|seniors|elderly"),
)
_AGE = [(band, re.compile(rf"(?<![\w-])(?:{rx})(?![\w-])", re.IGNORECASE)) for band, rx in _AGES]
_YOUNG = re.compile(r"\b(?:girls?|boys?|ni[nñ]as)\b", re.IGNORECASE)
_ADULT_SEX = re.compile(r"\b(?:wom[ae]n|females?|m[ae]n|males?|mujer(?:es)?|hombres?)\b", re.IGNORECASE)
_TWO_GROUPS = re.compile(rf"\b(?:{_WOMEN}|{_MEN})\s+(?:and|or|y|o)\s+(?:the\s+|los\s+)?(?:child(?:ren)?|kids|minors|ni[nñ]os|menores|seniors|the\s+elderly)\b|"
                         rf"\b(?:child(?:ren)?|kids|minors|ni[nñ]os|menores|seniors)\s+(?:and|or|y|o)\s+(?:the\s+|las\s+|los\s+)?(?:{_WOMEN}|{_MEN})\b", re.IGNORECASE)
_OTHER_AGE = re.compile(r"\b(?:under|over|below|above|younger\s+than|older\s+than|aged?|ages|menores\s+de|mayores\s+de|de)\s+\d{1,2}\b(?!\s*(?:%|percent))|"
                        r"\b\d{1,2}\s*(?:-|to|a)\s*\d{1,2}\s*(?:years?|a[nñ]os)\b|\b(?:adults?|teen\w*|adultos?|adolescentes?)\b", re.IGNORECASE)
_FILLER = re.compile(r"\b(?:and|y|what|how|about|qu[eé]|tal|only|just|now|solo|s[oó]lo|solamente|ahora|both|ambos|the|los|las|el|la|de|of|for|in|en|para|by|por|"
                     r"not|no|people|persons?|personas|group|grupo|aged?|ages|years?|a[nñ]os?|old|or|o|instead|then|please|show|me|break|down|it|that|split|"
                     r"victims?|v[ií]ctimas?|suspects?|sospechos[oa]s?|arrest\w*|detenid[oa]s?|were|was|compare|vs|versus|entre|among|(?:19|20)\d\d)\b|[^\w]+", re.IGNORECASE)


def demographics_asked(message: str) -> dict:
    """What a message says about who is counted. Keys only for what it names: `sex` and `age_group` (a
    value, or None for everybody), `by` (breakdowns), `ask` (a question back is needed)."""
    out: dict = {"by": [d for d, rx in (("sex", _BY_SEX), ("age_group", _BY_AGE), ("race", _BY_RACE)) if rx.search(message)]}
    text = _INSTEAD.sub(" ", message)
    if _NOT_JUST.search(text) or _ALL_SEXES.search(text):
        out["sex"] = None
    elif _NOT_SEX.search(text):
        out["ask"] = "exclude"
    else:
        named = {"Female" if m["w"] else "Male" for m in _SEXES.finditer(text)}
        if len(named) == 1:
            out["sex"] = named.pop()
        elif named:  # "both men and women": a row for each
            out["by"] = list(dict.fromkeys(["sex", *out["by"]]))
    bands = [band for band, rx in _AGE if rx.search(message)]
    if len(bands) == 1:
        out["age_group"] = bands[0]
    elif bands or _OTHER_AGE.search(message):
        out["ask"] = "ages"
    elif _ALL_AGES.search(message):
        out["age_group"] = None
    elif _YOUNG.search(text) and not _ADULT_SEX.search(text):
        out["age_group"] = "<18"
    if _TWO_GROUPS.search(message):
        out["ask"] = "groups"
    if _ONE_RACE.search(message):
        out["ask"] = "race"
    if _PEOPLE.search(message):  # "people under 18" after a question about women: everybody of that age
        out.setdefault("sex", None)
        out.setdefault("age_group", None)
    return out if len(out) > 1 or out["by"] else {}


def only_demographics(message: str) -> bool:
    """A message that says nothing but who to count ("By sex?", "¿Y hombres?") changes the question before it."""
    if not demographics_asked(message):
        return False
    rest = message
    for rx in (_BY_SEX, _BY_AGE, _BY_RACE, _ALL_SEXES, _ALL_AGES, *(rx for _, rx in _AGE), _SEXES, _PEOPLE, _FILLER):
        rest = rx.sub(" ", rest)
    return not rest.strip()


def _whole_years(plan: dict) -> bool:
    start, end = str(plan.get("time_start") or ""), str(plan.get("time_end") or "")
    return not (start or end) or start.endswith("-01-01") and end.endswith("-12-31")


def _change_people(merged: dict, message: str, previous_question: str | None = None) -> tuple[dict, list[str], str | None]:
    """Apply what a follow-up says about who is counted: which records, and their sex and age. A new
    value replaces the old one, and a breakdown by sex or age lifts the old filter on it, unless the
    message itself keeps one ("women by sex"). Returns the plan, what changed and what to ask."""
    p, changed = {**merged}, []
    if not p.get("records_checked") and p.get("dataset") == "demographics" and records_named(str(previous_question or "")) == "arrests":
        # A conversation begun before arrests were told apart from victims: its records were wrong.
        merged = {**merged, "dataset": "arrests", "role": None, "about_arrests": True, "about_people": False}
        p = {**merged}
    said, named, before = demographics_asked(message), records_named(message), merged.get("dataset")
    if merged.get("intent") != "data":
        return p, changed, None
    if before in ("arrests", "demographics"):  # the records are settled: a leftover flag must not move them ("and in 2022?")
        p["about_arrests"], p["about_people"] = before == "arrests", before == "demographics"
    if not said and not named:
        return p, changed, None
    if named == "link" and not _ARREST_RATE.search(message):
        return p, changed, "link"
    if named == "suspect" and before == "arrests":
        if merged.get("role") != "suspect":
            return p, changed, "suspects"
        named = None  # the arrested suspects the conversation is about
    if named == "arrests" and before in ("complaints", "demographics", "arrests"):
        p["dataset"], p["role"] = "arrests", "suspect" if _SUSPECTS.search(message) else None
    elif named in ("victim", "suspect") and before in ("complaints", "demographics", "arrests"):
        p["dataset"], p["role"] = "demographics", named
        if not _whole_years(p):
            return p, changed, "years"
    if (p.get("dataset"), p.get("role")) != (before, merged.get("role")):
        changed.append("records")
        p["about_arrests"], p["about_people"] = p["dataset"] == "arrests", p["dataset"] == "demographics"
    if said.get("ask"):
        return p, changed, said["ask"]
    if not said:
        return p, changed, None
    ds = p.get("dataset")
    lifts_nothing = not said["by"] and not any(said.get(k) for k in ("sex", "age_group"))
    if ds not in ("arrests", "demographics"):
        return p, changed, None if lifts_nothing else "who" if ds == "complaints" else "field"
    if p.get("metric") in ("arrests_per_100_complaints", "rate_per_100k") and not lifts_nothing or "race" in said["by"] and ds == "arrests":
        return p, changed, "field"
    if ds == "arrests" and _HARMED.search(message):
        return p, changed, "link"
    dims = [d for d in p.get("dimensions") or [] if d]
    for key in ("sex", "age_group"):
        if key in said:
            p[key] = said[key]
            dims = [d for d in dims if d != key or key in said["by"]]
            changed.append(key)
        elif key in said["by"]:
            p[key] = None
    if said["by"]:
        kept = dims if _ALSO.search(message) else [d for d in dims if d not in ("sex", "age_group", "race")]
        dims = list(dict.fromkeys([*kept, *said["by"]]))
        changed.append("dimensions")
        if len(dims) > 2:
            return p, changed, "two"
    p["dimensions"] = dims
    if not dims and (p.get("metric") == "ranking" or p.get("metric") == "share" and not (p.get("sex") or p.get("age_group"))):
        p["metric"], p["top_n"], p["sort"] = "count", None, None  # nothing left to rank or to take a share of
    return p, changed, None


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
    merged, people, question = _change_people(merged, message, previous.get("standalone_question"))
    if question:
        merged["clarification"] = ask(question, message)
    return merged, changed + people


def shift_year(iso: str, years: int) -> str:
    d = dt.date.fromisoformat(iso)
    try:
        return d.replace(year=d.year + years).isoformat()
    except ValueError:  # 29 February
        return d.replace(year=d.year + years, day=28).isoformat()
