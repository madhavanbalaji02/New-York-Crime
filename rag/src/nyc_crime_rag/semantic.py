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

from nyc_crime_rag import counted, dates, prompts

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
    # How several areas combine: each its own figure, together (one total) or within (the part
    # that lies in all of them). See compiler.Scope.
    area_mode: Literal["each", "together", "within"] = "each"
    cut_places: list[str] = Field(default_factory=list)  # areas to leave out
    # "every precinct except the 75th": only records whose precinct is known, never those without one
    cut_within: Literal["borough", "precinct", "council_district", "neighborhood"] | None = None
    types_left_out: list[str] = Field(default_factory=list)  # "thefts but not grand larcenies"
    with_home: bool = False  # bordering areas: the area itself is a row too
    language: str = "en"  # of the question: an answer is never reused for another language
    scope_note: str = ""  # said under the answer: a wider area or a dropped limit, on request
    with_city: bool = False  # the whole city as one more figure beside the areas
    # A share: the plan fields that are the part ("... were in the subway"). None: not said.
    share_part: list[str] | None = None
    rank_by_percent: bool = False  # a ranking of changes by percent, not by count


# ── keyword rules (never left to the model) ─────────────────────────────────────────────

_RATE = re.compile(r"\b(per\s*capita|per\s+(100,?000|100k|resident|person|head)|crime\s+rate|"
                   r"rates?\b|safest|(?:(?:most|least)\s+)?dangerous(?!\s+(?:weapons?|drugs?))|"
                   r"lowest\s+crime|highest\s+crime\s+rate|"
                   # Spanish: "más seguro", "más peligroso", "tasa de criminalidad", "por cada 100.000"
                   r"m[aá]s\s+segur|menos\s+segur|peligros|tasa\s+de\s+(criminalidad|delitos?|"
                   r"cr[ií]menes?|delincuencia)|por\s+cada\s+100|per\s+c[aá]pita)",
                   re.IGNORECASE)
_SAFETY_WORDS = re.compile(r"\b(safest|safe|safer|(?:most\s+)?dangerous(?!\s+(?:weapons?|drugs?))|unsafe|"
                           r"segur[oa]s?|insegur[oa]s?|peligros[oa]s?)\b", re.IGNORECASE)
_SHOOTING = re.compile(r"\bshoot|\bshot\b|\bgunfire\b|\bgunshot", re.IGNORECASE)
_PEOPLE_SHOT = re.compile(r"\b(people|persons?|victims?)\s+(were\s+)?shot\b|\bshooting\s+victims?",
                          re.IGNORECASE)
_GRAPH = re.compile(r"\b(adjacent|neighbou?ring|bordering|borders?|next\s+to(?!\s+(?:the\s+|each\s+)?(?:city\w*|overall|average|total|other|figure|number|rate))|surround(?:ing|s)?|touch(?:es|ing)?|"
                    r"(?:precincts?|neighbou?rhoods?|districts?)\s+(?:that\s+are\s+|right\s+|just\s+)?(?:around|close\s+(?:by|to)|near|nearest|beside)|"
                    r"within\s+(?:one|two|three|four|five|\d)\s+(?:precincts?|neighbou?rhoods?|districts?)|"
                    r"adjoin(?:s|ing)?|abut(?:s|ting)?|shar(?:e|es|ing)\s+(?:an?\s+)?(?:border|boundary|edge|line)s?|contiguous|closest\s+to|nearest(?:\s+to)?|within\s+(one|two|three|\d)\s+(borders?|hops?)|nearby\s+(precincts|"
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
_SUBWAY_RIDERS = re.compile(r"\b(?:per|(?:for\s+)?(?:each|every))\s+(?:one\s+)?(?:million\s+)?(?:subway\s+)?(?:riders?|rides|passengers?)\b|"
                            r"\bridership\b|\bpor\s+(?:cada\s+)?mill[oó]n\s+de\s+(?:viajes|pasajeros)\b", re.IGNORECASE)
_RESIDENTS = re.compile(r"\bresidents?\b|\bcapita\b|\b100,?000\b|\b100k\b|\bpeople\b|\bpopulation\b", re.IGNORECASE)
_STATION = re.compile(r"\bstations?\b|\bestaci(?:[oó]n|ones)\b", re.IGNORECASE)
_BY_STATION = re.compile(r"\b(?:by|each|every|per|which|what|por|cada|qu[eé])\s+(?:\w+\s+){0,2}?(?:stations?|estaci(?:[oó]n|ones))\b", re.IGNORECASE)
_ARREST_RATE = re.compile(r"\barrests?\s+(rate|per\s+(100\s+)?complaints?)|\barrest\s+rate",
                          re.IGNORECASE)


_LOW = re.compile(r"\b(safest|least\s+dangerous|lowest|fewest|least\s+(crime|crimes|reported)|"
                  r"m[aá]s\s+segur[oa]s?|menos\s+peligros[oa]s?|menor|menos\s+(delitos|"
                  r"cr[ií]menes|denuncias))\b", re.IGNORECASE)
_HIGH = re.compile(r"\b(most\s+dangerous|highest|most|biggest|largest|busiest|"
                   r"m[aá]s\s+peligros[oa]s?|mayor|m[aá]s\s+(delitos|cr[ií]menes|denuncias))\b",
                   re.IGNORECASE)


_MOVED = re.compile(r"\b(?:increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|r(?:ise|ises|ose|isen|ising)|(?<!next )(?<!last )(?<!this )f(?:all|alls|ell|"
                    r"allen|alling)(?=\s*(?:$|[?.,]|in|from|the\s+most|most|by|between))|drop(?:s|ped|ping)?|"
                    r"declin(?:e|es|ed|ing)|gr(?:ew|ow|own|owing|owth)|go(?:ne|ing)?\s+(?:up|down)|went\s+(?:up|down)|"
                    r"up\s+or\s+down|chang(?:e|es|ed)|worsen(?:ed)?|improv(?:e|ed))\b", re.IGNORECASE)
_DOWN = re.compile(r"\b(?:decreas|fell\b|fall|drop|declin|down\b|improv|reduc)", re.IGNORECASE)
_UP = re.compile(r"\b(?:increas|r(?:ise|ose|isen|ising)|grew|grow|up\b|worse)", re.IGNORECASE)
_BY_PERCENT = re.compile(r"\b(?:percent(?:age)?|fastest|rate\s+of\s+(?:change|increase|decrease))\b|%", re.IGNORECASE)
_SHARE_WORDS = re.compile(r"\b(?:what|which)\s+(?:share|percent(?:age)?|proportion|portion|fraction|%)\s+of\b", re.IGNORECASE)
_SHARE = re.compile(
    r"\b(?:share|percent(?:age)?|proportion|portion|fraction|%|how\s+much)\s+of\s+(?P<whole>.+?)\s+(?:(?:were|was|are|is|had|"
    r"have|involved?|(?!(?:report|record|commit|register|log|count|fil|publish|charg)\w*\b)\w{3,}ed(?=\s+(?:in|on|inside)\b)|c[ao]me\s+from|happen(?:s|ed)?|occur(?:s|red)?|(?:takes?|took)\s+place)\b)\s*"
    r"(?P<part>.*)", re.IGNORECASE | re.DOTALL)
_COMPLETED = re.compile(r"\b(?:attempted|completed|attempts?)\b", re.IGNORECASE)
_AGE = re.compile(r"\b(?:under\s+18|18\s*(?:to|-|–|and)\s*24|25\s*(?:to|-|–|and)\s*44|45\s*(?:to|-|–|and)\s*64|"
                  r"65\s*(?:\+|and\s+(?:over|older|up)|or\s+(?:over|older))|over\s+6[45]|minors?|juveniles?|teen\w*|seniors?)",
                  re.IGNORECASE)
_SEX = re.compile(r"\b(?:wom[ae]n|females?|girls?|m[ae]n|males?|boys?|mujer(?:es)?|hombres?)\b", re.IGNORECASE)
_WOMEN = re.compile(r"\b(?:wom[ae]n|females?|girls?|mujer(?:es)?)\b", re.IGNORECASE)


def limits_in(text: str) -> set[str]:
    """The plan fields a piece of text sets."""
    from nyc_crime_rag import scope

    f, out = scope.find(text), set()
    if f.areas or f.cut:
        out.add("areas")
    if f.subway:
        out.add("subway_premises")
    if crime_types_in(text) or re.search(r"\b(?:violent|property)\s+crimes?\b", text, re.IGNORECASE):
        out.add("crime_types")
    if any(re.search(rf"\b{stem}", text, re.IGNORECASE) for stem in _LAW):
        out.add("law_category")
    for rx, key in ((_COMPLETED, "completed"), (_AGE, "age_group"), (_SEX, "sex")):
        if rx.search(text):
            out.add(key)
    return out


_PCT = r"(?:share|percent(?:age)?|proportion|portion|fraction|%)"
_SHARE_FORMS = (
    # "Of all robberies in 2025, what percentage were in Brooklyn?"
    re.compile(rf"\b(?:out\s+)?of\s+(?P<whole>[^?]+?),?\s+(?:what|which)\s+{_PCT}\s+"
               r"(?:(?:were|was|are|is|had|have|happened|occurred|took\s+place|came\s+from)\b)?\s*(?P<part>.*)",
               re.IGNORECASE | re.DOTALL),
    _SHARE,
    # "robberies as a share of crime in Brooklyn", "robbery's share of crime in Brooklyn"
    re.compile(rf"(?P<part>[^?.,]+?)(?:['’]s?)?\s+(?:as\s+an?\s+)?{_PCT}\s+of\s+(?P<whole>.+)", re.IGNORECASE | re.DOTALL),
    # "the robbery share in Brooklyn"
    re.compile(rf"(?P<part>[^?.,]+?)\s+{_PCT}\s+(?:in|for)\s+(?P<whole>.+)", re.IGNORECASE | re.DOTALL),
)


def share_part(text: str) -> list[str] | None:
    """"What share of X were Y": the plan fields of Y. None when the sentence has no such shape."""
    m = next((m for rx in _SHARE_FORMS if (m := rx.search(text or ""))), None)
    if not m:
        return None
    whole, part = limits_in(m["whole"]), limits_in(m["part"])
    if whole & part - {"areas"}:
        return ["both"]  # two crime types, one inside the other: one list can't hold both
    return sorted(part - whole)


def mentions_safety(text: str) -> bool:
    return bool(_SAFETY_WORDS.search(text or ""))


_ENGLISH = re.compile(r"\b(?:the|how|many|what|which|were|was|is|are|did|does|in|of|for|and|by|show|with|compare|there|from|to)\b", re.IGNORECASE)


def language(message: str) -> str:
    """"en", "es", or a mark of its own for anything else: an answer is reused only for its language."""
    from nyc_crime_rag import scope

    if scope.spanish(message) or re.search(r"\b(?:cu[aá]nt[oa]s|hubo|en\s+20\d\d|robos|delitos)\b", message, re.IGNORECASE):
        return "es"
    return "en" if _ENGLISH.search(message) or not re.search(r"[^\W\d_]{3,}", message) or crime_types_in(message) else "other: " + message[:40].lower()


def normalize(plan: dict, message: str) -> dict:
    """Deterministic corrections of the planner's semantic fields (returns a new dict)."""
    from nyc_crime_rag import scope

    p = {**DerivedFields().model_dump(), **plan}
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
    elif _counts_subway_records(p, message, text):
        # Ridership figures hold complaints per million riders and nothing else. A share, or a count
        # that is not about stations, is counted from the complaint records in the subway.
        p["dataset"], p["other_dataset"], p["subway_premises"] = "complaints", False, True
        if p.get("metric") == "share":
            p["dimensions"] = [d for d in p.get("dimensions") or [] if d != "station"]
    else:
        p["dataset"] = _records(p, message)
        p["about_arrests"], p["about_people"] = p["dataset"] == "arrests", p["dataset"] == "demographics"
        if p["dataset"] == "arrests" and (not _WHOSE.search(message) or counted.records_named(message) == "arrests"):
            p["role"] = None  # the planner's leftover, or "suspects arrested": arrest records hold the people arrested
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
    low, high = _LOW.search(message), _HIGH.search(message)
    if p.get("sort") and p.get("dimensions") and bool(low) != bool(high) and not _MOVED.search(message):
        p["sort"] = "asc" if low else "desc"  # the direction is in the words, whatever the planner sent
    if _GRAPH.search(text):
        p["requires_graph_relationships"] = True
    p["with_home"] = bool(p.get("requires_graph_relationships")) and scope.includes_home(message)
    p["language"] = language(message)
    if p.get("dataset") == "subway" and p.get("metric") == "rate_per_100k" and not _RESIDENTS.search(message):
        p["metric"] = "per_million_riders"  # the only rate the ridership figures hold
    if p.get("metric") == "share":
        part = share_part(message)
        if part is None:
            part = share_part(p.get("standalone_question") or "")
        if part is None and not _SHARE_WORDS.search(message) and limits_in(message) <= {"areas"}:
            part = plan.get("share_part")  # "what about Brooklyn?": the same share, somewhere else
        p["share_part"] = part
    elif _SHARE_WORDS.search(message) and not _PCT_CHANGE.search(text) and \
            p.get("metric") in ("count", "ranking", None):
        p["metric"], p["share_part"] = "share", share_part(message)
    if _SAME_PERIOD.search(text):
        p["comparison"] = "same_period_last_year"
    elif _PCT_CHANGE.search(text) or p.get("metric") == "percent_change":
        # A change is a comparison of the measure, not a measure of its own: a rate, share or
        # ratio question keeps its measure ("the percentage change in the rate"); only a count
        # question uses the count-change metric. (The compiler compares rates; for the others
        # it declines instead of answering with a count change.)
        p["include_percent_change"] = True
        if p.get("metric") not in KEPT_UNDER_COMPARISON:
            p["metric"] = "percent_change"
        if p.get("comparison") in (None, "none"):
            p["comparison"] = "between_periods"
    if p.get("comparison") == "between_periods" and not compares_periods(p) and \
            "year" not in (p.get("dimensions") or []) and p.get("time_grain") in (None, "none") and \
            str(p.get("time_start"))[:4] != str(p.get("time_end"))[:4]:
        # "2024 vs 2023": two figures, never the two years added together.
        named = {m for m in re.findall(r"\b(?:19|20)\d{2}\b", message)}
        if len(named) == 2 or p.get("metric") == "rate_per_100k":
            p["include_percent_change"] = True
        else:
            p["dimensions"] = [*(p.get("dimensions") or []), "year"]
    if p.get("time_grain") not in (None, "none") and p["time_grain"] not in p.get("dimensions", []):
        p["dimensions"] = [p["time_grain"], *p.get("dimensions", [])]
    if _MOVED.search(message) and p.get("metric") in ("count", "ranking", "trend", "percent_change") and \
            p.get("time_grain") in (None, "none") and "year" not in (p.get("dimensions") or []):
        # "saw robbery increase": a change, even when the planner made it a count.
        if not compares_periods(p):
            several = p.get("time_start") and p.get("time_end") and p["time_start"][:4] != p["time_end"][:4]
            p["comparison"] = "between_periods" if several else "previous_year"
            p["include_percent_change"] = True
        if p.get("dimensions"):
            p["sort"] = "asc" if _DOWN.search(message) and not _UP.search(message) else "desc"
    if compares_periods(p) and p.get("metric") == "percent_change" and p.get("dimensions"):
        p["sort"] = p.get("sort") or "desc"
    if compares_periods(p) and p.get("dimensions") and p.get("metric") in ("percent_change", "ranking", "count"):
        p["rank_by_percent"] = bool(_BY_PERCENT.search(message))
    if p.get("dataset") == "subway" and p.get("metric") == "per_million_riders" and not p.get("dimensions") and \
            re.search(r"\b(?:which|what)\s+(?:subway\s+|train\s+)?stations\b", message, re.IGNORECASE):
        p["dimensions"] = ["station"]  # one row for each station, whatever the planner left out
    _area_dimension(p, text)
    _rate_population(p, text)
    p["ranking_period"] = _ranking_period(p, text)
    return p


ARRESTED = re.compile(r"(?<!not )(?<!just )\b(?:arrest(?:s|ed|ees?)|(?:taken|took|put|held)\s+(?:\w+\s+)?in(?:to)?\s+(?:police\s+)?custody|apprehended|"
                       r"arrestos?|arrestad[oa]s?|detenid[oa]s?|detenciones)\b", re.IGNORECASE)
# "robberies with no arrest", "led to an arrest": complaints, and a link the data does not have
_ARREST_LINK = re.compile(r"\b(?:complaints?|reports?|reported|crimes|incidents?|with(?:out)?|lead|led|leads|result\w*|end(?:ed)?)\b", re.IGNORECASE)
_WHOSE = re.compile(r"\b(?:victims?|suspects?|v[ií]ctimas?|sospechosos?)\b", re.IGNORECASE)


def _records(p: dict, message: str) -> str:
    """Which records are counted. The records named in the words or chosen by the planner come first;
    that a question is "about people" decides nothing by itself: people are arrested, robbed, shot
    and suspected, and each of those is a set of records of its own.

    arrests       arrested people, also by age or sex
    demographics  victims and suspects of complaints, by age, sex or race
    complaints    reported crimes, whoever they happened to"""
    said, planned = positive(message), p.get("dataset") or "complaints"
    arrested, whose = bool(ARRESTED.search(said)), bool(_WHOSE.search(said))
    if planned == "arrests" or p.get("about_arrests"):
        return "demographics" if whose and not arrested else "arrests"
    if arrested and not whose and (planned == "demographics" or not _ARREST_LINK.search(message)) and planned in ("complaints", "demographics"):
        return "arrests"
    if planned == "complaints" and p.get("about_people") and (
            whose or p.get("role") or p.get("age_group") or p.get("sex") or {"age_group", "sex", "race"} & set(p.get("dimensions") or [])):
        return "demographics"  # complaints hold no age, sex or race of their own
    return planned


def _counts_subway_records(p: dict, message: str, text: str) -> bool:
    """The planner chose the ridership figures for a question they cannot hold and the complaint
    records can. (Riders in the question were handled before this.)"""
    if p.get("dataset") != "subway":
        return False
    if p.get("metric") == "share":
        return not _BY_STATION.search(message)
    return p.get("metric") in ("count", "trend", "ranking", "percent_change") and not _STATION.search(text) \
        and "station" not in (p.get("dimensions") or [])


# ── breakdowns that hold one value ───────────────────────────────────────────────────────

_ROWS_BY = {"year": r"years?|yearly|annual(?:ly)?|año", "month": r"months?|monthly|mes(?:es)?", "borough": r"boroughs?|distritos?",
             "precinct": r"precincts?|comisar[ií]as?", "neighborhood": r"neighbou?rhoods?|barrios?",
             "council_district": r"(?:council\s+)?districts?", "crime_type": r"(?:crime\s+)?types?|offen[sc]es?|crimes|kinds?|tipos?|delitos?",
             "crime_category": r"categor(?:y|ies)|types?|categor[ií]as?", "law_category": r"categor(?:y|ies)|class(?:es)?|severity|levels?|categor[ií]as?",
             "sex": r"sex(?:es)?|genders?|sexo", "age_group": r"ages?|age\s+groups?|edad(?:es)?"}


def asks_by(dim: str, message: str) -> bool:
    """The words ask for rows of this kind: "by borough", "each precinct", "which month", "monthly"."""
    word = _ROWS_BY.get(dim)
    return bool(word and re.search(
        rf"\b(?:by|each|every|per|across|list|all|separate|por|cada)\s+(?:[\w-]+\s+){{0,3}}?(?:{word})\b|"
        rf"\b(?:which|what|qu[eé])\s+(?:[\w-]+\s+)?(?:{word})\b", message or "", re.IGNORECASE)
        or dim in ("year", "month") and re.search(r"\b(?:yearly|annually|monthly)\b(?!\s+average)", message or "", re.IGNORECASE))


def _holds_one(dim: str, plan: dict, keys: list, start, end) -> bool:
    """A limit of the plan leaves this breakdown exactly one value, and the query applies that limit."""
    from nyc_crime_rag import areas

    types = plan.get("crime_types") or []
    if dim in AREA_DIMENSIONS:
        if plan.get("area_mode") == "within":
            return any(k[0] == dim for k in keys)
        if len(keys) == 1:
            return keys[0][0] == dim or dim == "borough" and len(areas.boroughs_of(keys[0])) == 1
        # each area is a block of its own, with its name on every row
        return plan.get("area_mode") == "each" and len(keys) > 1 and {k[0] for k in keys} == {dim}
    if dim == "year":
        return start.year == end.year
    if dim == "month":
        return (start.year, start.month) == (end.year, end.month)
    if dim == "crime_type":
        return len(types) == 1 and types[0] not in CATEGORIES
    if dim == "crime_category":
        return len(types) == 1 and types[0] in CATEGORIES
    return dim in ("law_category", "sex", "age_group") and bool(plan.get(dim))


_COUNT_OF = re.compile(r"\b(?:how\s+many|(?:total\s+)?number\s+of|cu[aá]nt[oa]s)\b", re.IGNORECASE)
_ROWS_MEANT = re.compile(r"\b(?:by|per|each|every|all|both|break\w*|broken|split|group\w*|separate\w*|respectively|compare[ds]?|comparison|versus|vs|than|or|between|most|least|fewest|"
                         r"highest|lowest|top|bottom|rank\w*|where|when|which|what|trend\w*|chart|graph|plot|table|list|map|kinds?|types?|categor\w+|cada|qu[eé]|entre|m[aá]s|menos|d[oó]nde|tabla|gr[aá]fic[oa])\b", re.IGNORECASE)


def _one_figure(dim: str, plan: dict, message: str) -> bool:
    """"How many women were arrested": one total. Rows by crime type or sex that no word asks for are the
    planner's own, and turn the answer into the list. Any word that can mean rows keeps them."""
    return dim in ("crime_type", "crime_category", "law_category", "sex", "age_group", "race", "borough", "precinct", "neighborhood", "council_district") \
        and plan.get("metric") in ("count", None) and not plan.get("top_n") and len(plan.get("crime_types") or []) < 2 and len(plan.get("places") or []) < 2 \
        and bool(_COUNT_OF.search(message)) and not _ROWS_MEANT.search(message) and len(_sexes(message)) < 2


def drop_unasked(plan: dict, message: str, had: tuple[str, ...] = ()) -> dict:
    """The plan of a plain "how many" question without the rows nobody asked for. The limits stay, so
    the total is the same. `had`: breakdowns the conversation already showed."""
    dims = list(plan.get("dimensions") or [])
    if plan.get("intent") != "data" or plan.get("requires_graph_relationships") or plan.get("average_per") or compares_periods(plan) or plan.get("dataset") == "compstat":
        return plan
    asked = [d for d in dims if asks_by(d, message)]  # "arrests by sex": rows by sex, and not by crime type as well
    spare = {d for d in dims if asked and d not in asked and d in _ROWS_BY and d not in PERIOD_DIMENSIONS and plan.get("metric") in ("count", None) and not plan.get("top_n")
             and not re.search(rf"\b(?:{_ROWS_BY[d]})\b", message, re.IGNORECASE)}
    left = [d for d in dims if d in had or d not in spare and not _one_figure(d, plan, message)]
    return plan if left == dims else {**plan, "dimensions": left, **({} if left else {"sort": None})}


def _sexes(message: str) -> set[bool]:
    return {bool(_WOMEN.search(m[0])) for m in _SEX.finditer(message)}


def drop_single_values(plan: dict, places: list[dict], message: str, start, end, had: tuple[str, ...] = ()) -> dict:
    """The plan without breakdowns that can only hold one value ("by borough" for the Bronx alone).

    The planner adds them unasked, and each one counts against how far a figure can be broken down.
    The limit that leaves the one value stays in the plan, so the figure is the same. A breakdown is
    kept when the words ask for it, when it was there before this follow-up (`had`), when it can
    hold more than one value, and when a ranking would be left with nothing to rank."""
    dims = list(plan.get("dimensions") or [])
    if plan.get("intent") != "data" or not dims or plan.get("requires_graph_relationships") or plan.get("average_per") \
            or plan.get("dataset") == "compstat":
        return plan
    keys = [(a["area_type"], a["name"] if a["area_type"] == "borough" else a["id"]) for x in places
            if (a := x.get("primary")) and not x.get("cut")]
    if len(keys) != len([x for x in places if not x.get("cut")]):
        return plan  # a place nobody could look up: nothing is known about it
    comparing = compares_periods(plan)
    spare = [d for d in dims if d not in had and not asks_by(d, message) and not (comparing and d in PERIOD_DIMENSIONS)
             and _holds_one(d, plan, keys, start, end)]
    left = [d for d in dims if d not in spare]
    if len(keys) > 1 and plan.get("area_mode") == "each" and not left:
        left = [d for d in dims if d == keys[0][0]]  # one list of the areas, not a block for each
        if left == ["borough"]:
            left = []  # boroughs named one by one are compared by name already
    if left == dims or not left and (plan.get("metric") == "ranking" or plan.get("top_n")):
        return plan
    return {**plan, "dimensions": left, **({"time_grain": "none"} if plan.get("time_grain") not in left else {}),
            **({} if left else {"sort": None})}


def _area_dimension(p: dict, text: str) -> None:
    """"Which five neighborhoods ..." is a question about neighborhood rows, even when the
    planner leaves out the dimension: without it the answer would be one citywide total."""
    asked = {_AREA_WORD[m.group(3).lower().split()[0].rstrip("s")] for m in _WHICH_AREAS.finditer(text)}
    dims = [d for d in p.get("dimensions") or [] if d in AREA_DIMENSIONS]
    if len(asked) == 1 and dims and not asked & set(dims):  # "which neighborhood", planned by precinct
        p["dimensions"] = [*asked, *(d for d in p["dimensions"] if d not in AREA_DIMENSIONS)]
    if p.get("places") or dims:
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
    """graph | compiled | forecast | visit | knowledge | clarify | none.

    `compiled` is PostgreSQL through the deterministic compiler, which answers or says what it
    can't apply. `graph` reads which areas share a border from the graph with one fixed query
    and has the compiler count them: never answered without that limit, whatever the graph's
    state. No model writes a query on any route.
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
    if plan.get("requires_graph_relationships"):
        return "graph"
    return "compiled"


# ── follow-ups ──────────────────────────────────────────────────────────────────────────

_FOLLOW_UP = re.compile(
    r"^\s*(and|what\s+about|how\s+about|same\s+(for|in|but)|only|just|now|chart\s+(that|it)|"
    r"plot\s+(that|it)|show\s+(that|it)|break\s+(that|it)\s+down|compare\s+(that|it)|"
    r"and\s+for|vs\.?|versus|by\s+(month|year|hour|day|borough|precinct|neighbou?rhood))\b",
    re.IGNORECASE)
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
    (re.compile(r"\bby\s+category", re.IGNORECASE), "crime_category"),
    (re.compile(r"\bby\s+age", re.IGNORECASE), "age_group"),
    (re.compile(r"\bby\s+(sex|gender)", re.IGNORECASE), "sex"),
    (re.compile(r"\bby\s+race", re.IGNORECASE), "race"),
]
_LAST_YEAR_CMP = re.compile(r"\b(compare|compared|vs\.?|versus|against)\b.*\b(last|previous|"
                            r"prior)\s+year\b|\byear[\s-]over[\s-]year\b", re.IGNORECASE)
_CHART = re.compile(r"\b(chart|plot|graph|visuali[sz]e)\b", re.IGNORECASE)
# The seven major felonies of the NYPD's own reports.
MAJOR_SEVEN = ("Murder", "Rape", "Robbery", "Felony Assault", "Burglary", "Grand Larceny", "Motor Vehicle Theft")
_LAW = {"felon": "Felony", "misdemeanou?r": "Misdemeanor", "violation": "Violation"}

# Crime type words a follow-up can name ("only robberies", "and how many burglaries?").
CRIME_TYPE_WORDS = {
    "robber": ["Robbery"], "robbed": ["Robbery"], "burgled": ["Burglary"], "burglari": ["Burglary"], "mugging": ["Robbery"], "stickup": ["Robbery"], "stick-up": ["Robbery"], "holdup": ["Robbery"], "hold-up": ["Robbery"], "breaking and entering": ["Burglary"],
    "housebreaking": ["Burglary"], "break-in": ["Burglary"], "break in": ["Burglary"], "aggravated assault": ["Felony Assault"], "simple assault": ["Misdemeanor Assault"], "petty theft": ["Petit Larceny"], "petty larcen": ["Petit Larceny"],
    "petit theft": ["Petit Larceny"], "grand theft auto": ["Motor Vehicle Theft"], "grand theft": ["Grand Larceny"], "burglar": ["Burglary"], "murder": ["Murder"],
    "homicide": ["Murder"], "negligent homicide": ["Negligent Homicide"],
    "vehicular homicide": ["Negligent Homicide"], "felony assault": ["Felony Assault"],
    "misdemeanor assault": ["Misdemeanor Assault"],
    "assault": ["Felony Assault", "Misdemeanor Assault"], "grand larcen": ["Grand Larceny"],
    "petit larcen": ["Petit Larceny"], "larcen": ["Petit Larceny", "Grand Larceny"],
    "theft": ["Petit Larceny", "Grand Larceny"], "shoplift": ["Petit Larceny"],
    "car theft": ["Motor Vehicle Theft"], "vehicle theft": ["Motor Vehicle Theft"],
    "auto theft": ["Motor Vehicle Theft"], "stolen car": ["Motor Vehicle Theft"],
    "stolen vehicle": ["Motor Vehicle Theft"], "cars were stolen": ["Motor Vehicle Theft"],
    "larceny of motor vehicle": ["Motor Vehicle Theft"], "larceny auto": ["Motor Vehicle Theft"],
    "theft of service": ["Theft Of Services"], "theft fraud": ["Theft Fraud"], "theft-fraud": ["Theft Fraud"],
    "stolen property": ["Possession Of Stolen Property"],
    "unauthorized use of a vehicle": ["Unauthorized Use Of A Vehicle"],
    "prostitution": ["Prostitution"], "gambling": ["Gambling"], "cannabis": ["Cannabis"],
    "marijuana": ["Cannabis"], "weed": ["Cannabis"], "impaired driving": ["Impaired Driving"], "drunk driving": ["Impaired Driving"],
    "drunken driving": ["Impaired Driving"], "dwi": ["Impaired Driving"], "dui": ["Impaired Driving"],
    "disorderly conduct": ["Disorderly Conduct"], "loitering": ["Loitering"], "jostling": ["Jostling"],
    "alcohol law": ["Alcohol Law Violation"], "health code": ["Health Code"],
    "administrative code": ["Administrative Code"], "traffic infraction": ["Traffic Infraction"],
    "traffic law": ["Vehicle And Traffic Laws"], "public order offense": ["Public Order Offenses"],
    "miscellaneous penal law": ["Miscellaneous Penal Law"], "other state law": ["Other State Laws"],
    "offenses against public administration": ["Offenses Against Public Administration"],
    "offenses against the person": ["Offenses Against The Person"],
    "offenses involving children": ["Offenses Involving Children"],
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


_CUE = (r"(?:\bnon[\s-]?(?=[a-z])|\b(?:but\s+)?not\s+(?!(?:just|only|sure|necessarily|to\s+mention|in|from|near)\b)(?:(?:counting|including|for|a|an|the|any)\s+)*|"
        r"\b(?:except(?:ing)?(?:\s+for)?|exclud(?:e|es|ing)|other\s+than|besides|apart\s+from|aside\s+from|without|minus|ignor(?:e|ing)|leaving\s+out|leave\s+out|"
        r"omit(?:ting)?|(?:do\s+not|don['’]t)\s+(?:count|include|want)|that\s+(?:are|were)(?:n['’]t|\s+not)|excepto|salvo|sin(?:\s+contar)?)\s+(?:the\s+|any\s+|all\s+|for\s+)*)")
_LEFT_OUT = re.compile(_CUE + r"(?P<w>[^,.;:?!]{2,60})", re.IGNORECASE)
_LEFT_END = re.compile(r"\s+(?:in|during|for|from|on|at|were|was|are|is|did|had|has|have|saw|recorded|there|en|durante)\b.*$|\s+(?:19|20)\d{2}\b.*$", re.IGNORECASE)
_LEFT_KIND = re.compile(r"\b(?:violent|violence|property|felon\w*|misdemeanou?rs?|violations?|completed|attempted|arrests?|shootings?|crimes?|"
                        r"wom[ae]n|females?|m[ae]n|males?|minors?|juveniles?|children|teen\w*|seniors?)\b", re.IGNORECASE)


def left_out(text: str) -> list[tuple[tuple[int, int], str]]:
    """(where, words) of every crime type, category or group of people the text leaves out. Areas
    and dates left out are read by scope.py and periods.py."""
    out = []
    for m in _LEFT_OUT.finditer(text):
        words = _LEFT_END.sub("", m["w"])
        if crime_types_in(words) or _LEFT_KIND.search(words):
            out.append(((m.start(), m.start("w") + len(words)), words))
    return out


def positive(text: str) -> str:
    """The text without what it leaves out: "thefts but not grand larcenies" -> "thefts"."""
    for (a, b), _ in left_out(text):
        text = text[:a] + " " * (b - a) + text[b:]
    return text


def categories_in(text: str) -> list[str]:
    """Violent or property crime, also "violent felonies" (the felony part is a field of its own)."""
    return [cat for word, cat in (("violent", "Violent"), ("property", "Property"))
            if re.search(rf"\b{word}\s+(?:crimes?|offen[sc]es|complaints|incidents|arrests|felon(?:y|ies)|misdemeanou?rs?)\b|\bcr[ií]menes\s+violentos\b" if cat == "Violent" else
                         rf"\b{word}\s+(?:crimes?|offen[sc]es|complaints|incidents|arrests|felon(?:y|ies)|misdemeanou?rs?)\b", text, re.IGNORECASE)]


_FAMILIES = ({"Felony Assault", "Misdemeanor Assault"}, {"Petit Larceny", "Grand Larceny"})


def assault_or_theft(types: list[str]) -> bool:
    """One everyday word that means both types: "assaults", "thefts"."""
    return set(types) in _FAMILIES


# Every crime type the data has: the planner's own list, so the two can never differ.
CRIME_TYPES = tuple(t.strip() for t in prompts.CRIME_TYPES.split(","))


def crime_types_in(text: str) -> list[str]:
    """Crime types named in the text, longest phrase first (so 'felony assault' beats
    'assault')."""
    low = text.lower()
    found: list[str] = []
    for word in sorted(CRIME_TYPE_WORDS, key=len, reverse=True):
        # A word start, not any substring: "grapes" and "skyscrapers" are not about rape.
        # Nor a word that only starts like one: "weedless".
        rx = re.compile(rf"\b{re.escape(word)}(?!less|like|wide)")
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
    return bool(_FOLLOW_UP.search(message) or counted.only_demographics(message)) and len(message.split()) <= 12


def _year_range(years: list[int]) -> tuple[str, str]:
    return f"{min(years)}-01-01", f"{max(years)}-12-31"


_ALL_CRIMES = re.compile(r"\b(?:all|any|total|every)\s+(?:the\s+)?(?:reported\s+)?(?:crimes?|complaints?|offenses|types)\b|"
                         r"\b(?:all|every)\s+(?:crime\s+)?types?\b|\btodos\s+los\s+delitos\b", re.IGNORECASE)
_WHICH_DIM = re.compile(r"\b(?:which|what(?!\s+about)|each|every|per)\s+(?:\w+\s+){0,2}?(neighbou?rhood|precinct|borough|council\s+district|"
                        r"district|month|year|hour|crime\s+type|crime)s?\b", re.IGNORECASE)
_DIM_WORD = {"neighborhood": "neighborhood", "neighbourhood": "neighborhood", "precinct": "precinct",
             "borough": "borough", "council": "council_district", "district": "council_district", "month": "month",
             "year": "year", "hour": "hour", "crime": "crime_type"}


def _follow_up_dates(merged: dict, previous: dict, plan: dict, message: str, changed: list[str]) -> bool:
    """The period the message names, over the previous one. True when it set or compared dates."""
    years, before = sorted(set(dates.years(message))), previous.get("time_start")
    last = int(before[:4]) if before else None
    compare = re.search(r"\b(?:compare[ds]?|comparison|vs\.?|versus|against|than|change[ds]?)\b", message, re.IGNORECASE)
    if len(years) == 1 and compare and last and last == int((previous.get("time_end") or before)[:4]) and \
            years[0] != last and dates.whole_years(before, previous.get("time_end")):
        merged["time_start"], merged["time_end"] = _year_range([years[0], last])
        merged |= {"comparison": "between_periods", "include_percent_change": True}
        if merged.get("metric") not in KEPT_UNDER_COMPARISON:
            merged["metric"] = "percent_change"
        changed += ["period", "comparison"]
        return True
    step = dates.shift(message)
    if step is not None and not years and last and not _LAST_YEAR_CMP.search(message):
        merged["time_start"] = shift_year(before, step)
        merged["time_end"] = shift_year(previous.get("time_end") or before, step)
        changed.append("period")
        return True
    if _LAST_YEAR_CMP.search(message):
        return False
    if not years and not dates.months(message):
        if dates.PARTIAL.search(message) and plan.get("time_start") and (
                plan.get("time_start"), plan.get("time_end")) != (before, previous.get("time_end")):
            merged["time_start"], merged["time_end"] = plan["time_start"], plan["time_end"]
            changed.append("period")
            return True
        return False
    year = years[0] if len(years) == 1 else last if not years else None
    if dates.months(message) and year:
        span = dates.month_span(message, year)
        if span:
            merged["time_start"], merged["time_end"] = span
            changed.append("period")
            return True
        if plan.get("time_start") and plan["time_start"][:4] == str(year):
            merged["time_start"], merged["time_end"] = plan["time_start"], plan.get("time_end")
            changed.append("period")
            return True
    if years:
        merged["time_start"], merged["time_end"] = _year_range(years)
        same = plan.get("time_start") and plan.get("time_end") and not dates.whole_years(
            plan["time_start"], plan["time_end"])
        if same and (dates.months(message) or dates.PARTIAL.search(message)):
            merged["time_start"], merged["time_end"] = plan["time_start"], plan["time_end"]
        changed.append("period")
        return True
    return False


def _follow_up_people(merged: dict, plan: dict, message: str, changed: list[str]) -> None:
    """Which records and whose: arrests, shootings, victims, age, sex, attempted or completed."""
    def dataset(name: str, **more) -> None:
        if merged.get("dataset") != name or more:
            merged.update({"dataset": name, "about_arrests": name == "arrests",
                           "about_people": name == "demographics", "other_dataset": name == "shootings", **more})
        changed.append("dataset")

    if _ARREST_RATE.search(message):
        dataset("arrests", metric="arrests_per_100_complaints")
    elif re.search(r"\barrest|\barrestos?\b|\bdeten", message, re.IGNORECASE) and not counted.links(merged, message):
        dataset("arrests")
    elif _SHOOTING.search(message):
        dataset("shootings", crime_types=[],
                shooting_measure="victims" if _PEOPLE_SHOT.search(message) else "incidents")
    elif counted.unclear(merged, message) or counted.links(merged, message):
        pass  # asked about (counted.question): the records stay as they are until then
    elif re.search(r"\b(?:victims?|suspects?)\b", message, re.IGNORECASE) and merged.get("dataset") != "shootings":
        dataset("demographics", role="suspect" if re.search(r"\bsuspects?\b", message, re.IGNORECASE) else "victim")
    elif re.search(r"\b(?:complaints|reports)\b", message, re.IGNORECASE) and merged.get("dataset") in (
            "arrests", "demographics"):
        dataset("complaints", role=None)  # an age or sex limit stays, and is declined if it can't be applied
    if _AGE.search(message) and plan.get("age_group"):
        merged["age_group"] = plan["age_group"]
        changed.append("age_group")
    changed += counted.change(merged, message)
    m = _COMPLETED.search(message)
    if m and re.search(r"\b(?:include|also|too|as\s+well|add|both|plus|with)\b", message, re.IGNORECASE):
        merged["completed"] = None  # "now include the completed ones too": all of them
        changed.append("completed")
    elif m:
        merged["completed"] = m[0].lower().startswith("complet")
        changed.append("completed")


def _follow_up_measure(merged: dict, plan: dict, message: str, changed: list[str]) -> None:
    """"Which precinct there had the most?", "per capita?", "what share were in the subway?"."""
    if _RATE.search(message) and merged.get("metric") != "arrests_per_100_complaints":
        merged["metric"] = "rate_per_100k"
        changed.append("metric")
    elif _SHARE_WORDS.search(message) or plan.get("metric") == "share" and re.search(
            r"\b(?:share|percent(?:age)?|proportion|fraction)\b|%", message, re.IGNORECASE):
        merged["metric"], merged["share_part"] = "share", share_part(message)
        changed.append("metric")
    elif re.search(r"\bhow\s+many\b", message, re.IGNORECASE) and merged.get("metric") in (
            "rate_per_100k", "share", "percent_change"):
        merged |= {"metric": "count", "comparison": "none", "include_percent_change": False}
        changed.append("metric")
    m = _WHICH_DIM.search(message)
    ranks = _LOW.search(message) or _HIGH.search(message)
    if m:
        dim = _DIM_WORD[m[1].lower().split()[0]]
        merged["dimensions"] = [dim]
        merged["time_grain"] = dim if dim in PERIOD_DIMENSIONS else "none"
        if ranks and merged.get("metric") in ("count", "trend", "ranking"):
            merged["metric"] = "ranking"
        elif merged.get("metric") == "trend" and dim not in PERIOD_DIMENSIONS:
            merged["metric"] = "count"
        merged["top_n"] = plan.get("top_n")
        changed.append("dimensions")
    elif ranks and merged.get("dimensions") and (n := _FEW.search(message)):
        words = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
        merged["top_n"] = int(n[1]) if n[1].isdigit() else words.index(n[1].lower()) + 1  # "just the lowest two"
    if ranks and (m or merged.get("dimensions")):
        merged["sort"] = "asc" if _LOW.search(message) else "desc"
        changed.append("sort")


_REPEAT = re.compile(r"\b(?:again|repeat|once\s+more|show\s+(?:me\s+)?(?:that|it|the\s+(?:table|query|chart))|"
                     r"table|otra\s+vez)\b", re.IGNORECASE)


_FEW = re.compile(r"\b(?:lowest|highest|top|bottom|least|most|fewest)\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d{1,2})\b", re.IGNORECASE)
_ITSELF = re.compile(r"\b(?:just|only|itself|alone|solo|s[oó]lo|mism[oa])\b", re.IGNORECASE)


def repeats(message: str) -> bool:
    """The message asks for the same result again."""
    return bool(_REPEAT.search(message))


def merge_follow_up(previous: dict, plan: dict, message: str,
                    types_in=None, period: dict | None = None) -> tuple[dict, list[str]]:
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

    if period:  # the dates of the message, read by code (resolve.follow_up_period)
        merged |= period
        changed.append("period")
    elif not _follow_up_dates(merged, previous, plan, message, changed) and \
            _TIME_WORDS.search(message) and plan.get("time_start") and not _LAST_YEAR_CMP.search(message):
        merged["time_start"], merged["time_end"] = plan.get("time_start"), plan.get("time_end")
        changed.append("period")

    named = [p for p in plan.get("places", []) if p and p.lower() in message.lower()]
    if merged.get("requires_graph_relationships") and _ITSELF.search(message) and (named or plan.get("places")):
        # "just the 75th itself": the area named, no longer the ones around it
        named = named or list(plan["places"])
        merged |= {"requires_graph_relationships": False, "dimensions": [d for d in merged.get("dimensions") or [] if d not in AREA_DIMENSIONS]}
    if named:
        merged["places"], merged["buildings"] = named, []
        changed.append("places")

    whole, message = message, positive(message)
    out = [t for _, words in left_out(whole) for t in crime_types_in(words)]
    types = (types_in or crime_types_in)(message) or categories_in(message)
    had = list(previous.get("crime_types") or [])
    if out and not types and (rest := [t for t in had if t not in out]) and set(out) & set(had):
        types = rest  # "without the burglaries"
        merged["types_left_out"] = out
    new = [t for t in plan.get("crime_types") or [] if t not in had]
    if not types and not out and new and new == list(plan.get("crime_types") or []):
        types = new  # a name only the planner knew ("what about fare evasion?")
    narrow = bool(re.search(r"\b(?:only|just)\b", message, re.IGNORECASE))
    law = next((v for stem, v in _LAW.items() if re.search(rf"\b{stem}", message, re.IGNORECASE)
                and not re.search(rf"\b{stem}\w*\s+assault", message, re.IGNORECASE)), None)
    if types:
        merged["crime_types"] = types
        if not narrow and not law:
            merged["law_category"] = None
        if merged.get("dataset") == "shootings" and not _SHOOTING.search(message):
            merged |= {"dataset": "complaints", "other_dataset": False, "shooting_measure": "incidents"}
        changed.append("crime_types")
    elif _ALL_CRIMES.search(message):
        merged["crime_types"], merged["law_category"] = [], None
        changed.append("crime_types")
    if law:
        merged["law_category"] = law
        if not types and not narrow:
            merged["crime_types"] = []  # "what about felonies?" is all felonies
        changed.append("law_category")
    if merged["intent"] == "data":
        _follow_up_people(merged, plan, message, changed)
        _follow_up_measure(merged, plan, message, changed)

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
        merged["include_percent_change"] = True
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
