"""Scope: which places and locations a question names, and whether an answer names the same ones.

The rule: the question says what was asked; only the compiled query says what was covered; an
answer may name only what was covered. Everything here is code, no model.

* `find()` reads the limits from the user's own words: precincts, council districts, boroughs,
  neighborhoods, ranges of them, the subway, areas to leave out, "citywide", and kinds of place
  the service cannot filter by (bars, parks, one station, part of a precinct, ZIP codes ...).
* `reconcile()` compares them with the planner's plan before any query. A dropped area with one
  meaning is put back; areas that overlap, are added up or are left out are recorded as such;
  anything not understood beside an area becomes a question. Nothing is widened silently.
* `follow_up()` turns "the 75th?", "only the Manhattan part" or "same for Queens" into a change
  of the previous scope.
* `check_turn()` compares the question with what the query covered (the compiler's own record,
  `Compiled.description`), and `answer_problems()` compares the written answer with it.

The compiler (compiler.py) guarantees the other half: every limit in the plan is in the query.
"""

from __future__ import annotations

import csv
import difflib
import itertools
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from nyc_crime_rag import labels
from nyc_crime_rag.areas import (
    BOROUGHS,
    Key,
    contains,
    crosses,
    exists,
    key_of,
    numbered,
)

HERE = Path(__file__).parent
WHOLE_CITY = "citywide (all five boroughs)"


# ── names ────────────────────────────────────────────────────────────────────────────────

NAMED_PRECINCTS = {"midtown south": 14, "midtown north": 18, "central park": 22}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower().replace("’", "'")).strip()


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


@lru_cache
def hoods() -> dict[str, str]:
    """NTA code -> official name (2020 NTAs; a fixed list, bundled with the code)."""
    with open(HERE / "knowledge" / "nta_names.csv", newline="") as f:
        return {r["code"]: r["name"] for r in csv.DictReader(f)}


@lru_cache
def _not_residential() -> frozenset:
    """Parks, cemeteries, airports and Rikers Island: never part of a rate ranking."""
    with open(HERE / "knowledge" / "nta_names.csv", newline="") as f:
        return frozenset(("neighborhood", r["code"]) for r in csv.DictReader(f)
                         if r["kind"] != "residential")


# Pieces of hyphenated names that are not places on their own.
_SHARDS = {"co", "op city", "green", "wood cemetery", "north", "pier", "south", "east", "west"}
# Names that are also ordinary words or people's names: only after "in", "near", ...
_GENERIC = {"madison", "concourse", "corona", "melrose", "belmont", "clifton", "arlington",
            "charleston", "bedford", "travis", "hoffman", "rugby", "utopia", "calvary",
            "allerton", "bruckner", "farragut", "erasmus", "norwood", "chelsea", "hollis",
            "woodrow", "glendale", "hillcrest", "clinton", "country club", "civic center",
            "city line", "park hill", "the battery", "les", "lic", "ues", "uws", "jamaica",
            "highland park", "united nations", "flushing"}


@lru_cache
def _names() -> dict[str, frozenset]:
    """A neighborhood name, part of one, or an everyday alias -> the NTAs it can mean."""
    out: dict[str, set] = {}
    by_name: dict[str, list[str]] = {}
    for code, name in hoods().items():
        by_name.setdefault(name, []).append(code)
        plain = re.sub(r"\s*\([^)]*\)", "", name)
        for part in {name, plain, *re.split(r"-| & ", plain)}:
            k = norm(part)
            if k and k not in _SHARDS:
                out.setdefault(k, set()).add(code)
    aliases = yaml.safe_load((HERE / "knowledge" / "aliases.yaml").read_text())
    for alias, areas in aliases.items():
        out.setdefault(norm(alias), set()).update(c for a in areas for c in by_name.get(a, []))
    found = {k: {("neighborhood", c) for c in v} for k, v in out.items()}
    for k, n in NAMED_PRECINCTS.items():
        found.setdefault(k, set()).add(("precinct", n))
    return {k: frozenset(v) for k, v in found.items() if k not in {norm(b) for b in BOROUGHS}}


@lru_cache
def _name_rx() -> re.Pattern:
    alts = ["[\\W_]+".join(map(re.escape, k.split())) for k in sorted(_names(), key=len, reverse=True)]
    # Not the start of a street name ("Flatbush Avenue"); a neighborhood's own "(North)" stays.
    return re.compile(rf"(?<![\w-])(?:{'|'.join(alts)})(?:\s*\((?:North|South|East|West|Central)\))?"
                      r"(?![\w])(?!\s+(?:ave|avenue|blvd|boulevard|st|street|rd|road|pkwy|parkway|"
                      r"expressway|bridge|station|drive|river|turnpike|lane|plaza)\b)", re.IGNORECASE)


_UNITS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth"]
_TENS = {"twent": 20, "thirt": 30, "fort": 40, "fift": 50, "sixt": 60, "sevent": 70,
         "eight": 80, "ninet": 90}


@lru_cache
def _number_words() -> dict[str, int]:
    w = {u: i for i, u in enumerate(_UNITS, 1)}
    for stem, t in _TENS.items():
        w[f"{stem}ieth"] = t
        for i, u in enumerate(_UNITS[:9], 1):
            w[f"{stem}y {u}"] = t + i
    out = dict(w)
    for prefix in ("one hundred ", "one hundred and ", "hundred "):
        out |= {prefix + k: 100 + v for k, v in w.items() if v <= 23}
    return out | {"one hundredth": 100}


def _word_rx() -> str:
    return "|".join(r"[\s-]+".join(k.split()) for k in sorted(_number_words(), key=len, reverse=True))


_ORD = r"\d{1,3}(?:st|nd|rd|th)"
_TO = r"(?:\bto\b|\bthrough\b|\bthru\b|\buntil\b|\bhasta\b|-|–)"
_RANGE = re.compile(rf"(\d{{1,3}})(?:st|nd|rd|th)?\s*{_TO}\s*(?:the\s+)?#?(\d{{1,3}})", re.IGNORECASE)
# "18 to 24 year olds", "ages 25-44", "under 18", "9 to 5": numbers that are not areas.
_NOT_AREAS = re.compile(
    r"\b(?:ages?|aged|people|between\s+the\s+ages\s+of)\s+\d{1,2}(?:\s*(?:to|-|–|and|through)\s*\d{1,2})?\b|"
    r"\b\d{1,2}(?:\s*(?:to|-|–|and|through|or)\s*\d{1,2})?[\s-]*(?:years?|yrs?)(?:[\s-]+olds?)?\b|"
    r"\b(?:under|over)\s+\d{1,2}\b|\b\d{1,2}\s*(?:to|-|–|and|through)\s*\d{1,2}\s*(?:s\b|[ap]\.?m\b)",
    re.IGNORECASE)
_SEP = r"\s*(?:,\s*(?:and\s+|or\s+)?|/|&|\band\b|\bor\b|\by\b|\bvs\.?|\bversus\b|\bnor\b|" + _TO + r")\s*(?:the\s+)?"
_PCT = r"(?:police\s+)?(?:precincts?|precintos?|comisar[ií]as?|pcts?\.?)"
_COUNCIL = (r"(?:(?:city\s+)?council(?:\s+districts?)?|\bcds?|distritos?\s+(?:del\s+consejo|"
            r"municipal(?:es)?|concejal(?:es)?))")
_PRECINCTS = re.compile(
    rf"\b(?:(?P<a>{_ORD}(?:{_SEP}{_ORD})*)\s+{_PCT}\b|(?P<b>\d{{1,3}})\s+(?:precinct|pct)\b|"
    rf"(?:(?<=the )|(?<=in ))(?P<e>\d{{1,3}}(?:{_SEP}\d{{1,3}})+)\s+(?:precincts|pcts)\b|"
    rf"{_PCT}\s*(?:numbers?\s*|numbered\s*|no\.?\s*|nums?\.?\s*|#\s*|from\s+|(?P<btw>between\s+))?(?P<c>\d{{1,3}}(?!\d)(?:st|nd|rd|th)?"
    rf"(?:{_SEP}#?\d{{1,3}}\b(?!\s*(?:%|others?\b|more\b|years?\b|months?\b|weeks?\b|days?\b)))*)|(?P<d>{_word_rx()})\s+precinct\b)", re.IGNORECASE)
_NAMED_PCT = re.compile(rf"\b(?P<a>{'|'.join(k.replace(' ', r'\s+') for k in NAMED_PRECINCTS)})\s+"
                        rf"(?:police\s+)?{_PCT}\b", re.IGNORECASE)
_COUNCILS = re.compile(
    rf"\b(?:{_COUNCIL}\s*(?:numbers?\s*|no\.?\s*|#\s*|from\s+|(?P<btw>between\s+))?(?P<a>\d{{1,2}}(?!\d)(?:{_SEP}#?\d{{1,2}}\b)*)|"
    rf"(?P<b>{_ORD}(?:{_SEP}{_ORD})*)\s+(?:city\s+)?council\s+districts?\b)", re.IGNORECASE)
_NTA = re.compile(r"\b(?:MN|BX|BK|QN|SI)\d{4}\b", re.IGNORECASE)
_BOROUGH = re.compile(
    r"\b(?:(?P<Manhattan>manhattan|new\s+york\s+county)|(?P<Bronx>(?:the\s+)?bronx(?:\s+county)?)|"
    r"(?P<Brooklyn>brooklyn|kings\s+county)|(?P<Queens>queens(?:\s+county)?)|"
    r"(?P<Staten>staten\s+island|richmond\s+county))\b", re.IGNORECASE)
_BOROUGH_ABBR = re.compile(r"\b(?:(?P<Brooklyn>BK|bk|bklyn)|(?P<Bronx>BX|bx)|(?P<Queens>QNS|qns))\b")
# Areas the data is not published by, or that have no exact boundary here.
_REGION = re.compile(
    r"\b(?:(?:north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?|upper|lower|central|downtown|"
    r"uptown|outer|inner|(?:north|south)[\s-]?(?:east|west)(?:ern)?)\s+(?:part\s+of\s+)?(?:the\s+)?"
    r"(?:manhattan|bronx|brooklyn|queens|staten\s+island)|outer\s+boroughs?|"
    # NYPD patrol boroughs and compass halves: "Brooklyn North", "Manhattan South"
    r"(?:manhattan|bronx|brooklyn|queens|staten\s+island)\s+(?:north|south|east|west)\b(?!\s+(?:of|side|end)\b)|"
    r"(?:community|school|congressional|assembly|senate|police|fire|transit|business\s+improvement)"
    r"\s+(?:boards?|districts?)(?:\s*#?\s*\d{1,3})?|patrol\s+boroughs?(?:\s+\w+){0,3}|"
    r"(?:police\s+service\s+area|psa)\s*#?\s*\d+|"
    r"zip\s*(?:codes?)?\s*#?\s*\d{5}|\b1[01]\d{3}\s+(?:zip|area)\b(?:\s*codes?)?|(?<=\bin )1[01]\d{3}(?=\s*(?:[?.,;]|$|in\b|during\b|last\b|from\b)))",
    re.IGNORECASE)
_BARE_DISTRICT = re.compile(r"\bdistricts?\s*#?\s*\d{1,2}\b", re.IGNORECASE)
_STREET = (r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Parkway|Pkwy|Expressway|Bridge|Tunnel|"
           r"Zoo|College|University|Museum|Library|Mall|Terminal|Hospital|Courthouse|Highway|Station|"
           r"Drive|Turnpike|Lane|Plaza)")
_LANDMARK = re.compile(
    rf"(?<![\w-])(?:\d+(?:-\d+)?\s+)?(?:[A-Z][\w.'’-]*\s+|\d+(?:st|nd|rd|th)\s+){{1,4}}{_STREET}\b\.?|"
    rf"\b\d+(?:st|nd|rd|th)\s+(?:(?i:street|st|avenue|ave))\b|"
    r"(?<=\b[oO]n )(?:the\s+)?Broadway\b(?!\s+Junction)|(?<=\b[aA]long )Broadway\b")

# ── location filters ─────────────────────────────────────────────────────────────────────

_SUBWAY = re.compile(
    r"\bsubways?(?:\s+(?:stations?|system|trains?|cars?|platforms?|lines?))?\b|\bunderground\b|"
    r"\b(?:on|in|aboard)\s+(?:the\s+)?trains?\b|\btrain\s+stations?\b|\ben\s+el\s+(?:metro|subte)\b|"
    r"\bdel\s+metro\b", re.IGNORECASE)
_TRANSIT = re.compile(r"\b(?:(?:mass|public)\s+transit|transit\s+system|(?:in|on)\s+(?:the\s+)?transit|"
                      r"mta\b|(?:just|only|about)\s+(?:the\s+)?trains?\b|transporte\s+p[uú]blico)", re.IGNORECASE)
_NEAR = re.compile(r"\b(?:near(?:by)?|around|next\s+to|close\s+to|by|cerca\s+de)\s+(?:the\s+|a\s+|an\s+|"
                   r"any\s+|del?\s+)?$", re.IGNORECASE)
_KIND = (r"bars?|night\s?clubs?|clubs?|parks?|playgrounds?|(?:high\s+|public\s+|elementary\s+)?schools?|"
         r"colleges?|universit(?:y|ies)|hospitals?|hotels?|motels?|restaurants?|(?:department\s+|"
         r"grocery\s+|convenience\s+|liquor\s+|chain\s+|retail\s+)?stores?|shops?|supermarkets?|bodegas?|"
         r"delis?|banks?|atms?|airports?|bus(?:es)?(?:\s+(?:stops?|stations?|terminals?))?|ferr(?:y|ies)|"
         r"taxis?|cabs?|parking\s+(?:lots?|garages?)|gas\s+stations?|sidewalks?|highways?|"
         r"housing\s+projects?|apartments?(?:\s+buildings?)?|homes?|houses?|residences?|"
         r"(?:homeless\s+)?shelters?|church(?:es)?|synagogues?|mosques?|offices?|construction\s+sites?|"
         r"elevators?|lobb(?:y|ies)|gyms?|pharmac(?:y|ies)|(?:shopping\s+)?malls?|beach(?:es)?|bridges?|"
         r"tunnels?|bares|parques|escuelas|tiendas|autobuses|hoteles")
# "the L train", "the 7 line": one line of the subway, which no table separates.
_LINE = re.compile(r"\b(?-i:[A-GJLMNQRSWZ]|[1-7])\s+(?:trains?|line)\b", re.IGNORECASE)
_INDOORS = re.compile(r"\b(?:in|out)[\s-]?doors?\b|\bon\s+(?:the\s+)?streets?\b", re.IGNORECASE)
# The same kinds of place without a preposition: "Brooklyn bars", "park robberies".
_KIND_ALONE = re.compile(rf"\b(?P<k>{_KIND})\b", re.IGNORECASE)
_KIND_OK = {"house", "houses", "home", "homes", "office", "offices", "bank", "banks", "club", "clubs",
            "bus", "taxi", "cab", "shop", "store", "stores", "bridge", "bridges"}
_PREMISES = re.compile(
    rf"\b(?:in|at|inside|aboard|within|on|en)\s+(?:(?:the|a|an|any|all|public|private|local|city|nyc|"
    rf"los|las|el|la)\s+){{0,3}}(?P<a>{_KIND}|street)\b(?!\s+(?:of|in\s+which|district|precinct))|"
    r"\b(?P<b>public\s+housing|nycha(?:\s+(?:housing|buildings?|developments?))?)\b|"
    r"\b(?P<c>residential|commercial|bank|street|bus|park|school|gas\s+station)\s+"
    r"(?=robber|burglar|assault|theft|thefts|larcen|crimes?\b)", re.IGNORECASE)
_CITYWIDE = re.compile(
    r"\b(?:city[\s-]?wide|(?:the\s+)?(?:whole|entire)\s+city|city\s+(?:as\s+a\s+whole|overall|total|"
    r"average)|all\s+of\s+(?:nyc|new\s+york(?:\s+city)?|the\s+city)|across\s+(?:all\s+of\s+)?(?:nyc|"
    r"new\s+york\s+city|the\s+(?:whole\s+|entire\s+)?city)|toda\s+la\s+ciudad)\b", re.IGNORECASE)
_CITY = re.compile(r"\b(?:nyc|new\s+york(?:\s+city)?|the\s+city|la\s+ciudad)\b", re.IGNORECASE)
_REST = re.compile(r"\b(?:(?:the\s+)?rest\s+of\s+(?:the\s+)?(?:city|nyc|new\s+york|manhattan|bronx|"
                   r"brooklyn|queens|staten\s+island)|(?:the\s+)?rest\s+of\s+the\s+(?:boroughs|precincts|districts|neighbou?rhoods)|(?:the\s+)?(?:other|remaining)\s+(?:\w+\s+)?(?:boroughs?|"
                   r"precincts?|neighbou?rhoods?|districts?|areas?)|elsewhere\s+in\s+(?:the\s+)?(?:city|nyc))\b",
                   re.IGNORECASE)
_OTHERS_ONLY = re.compile(r"^\W*(?:and|what\s+about|how\s+about)?\s*the\s+others?\W*$", re.IGNORECASE)

# ── exclusions ───────────────────────────────────────────────────────────────────────────

_FILL = (r"(?:(?:for|those|these|the|ones|any|anything|crimes?|complaints?|incidents?|robberies|in|at|"
         r"on|of|from|reported|that|which|happened|occurred|were|are|took|place|all|inside|de|en|el|la|"
         r"los|las|del|area|borough|borough\s+of)\s+){0,6}")
_CUT = re.compile(
    r"(?:\b(?P<swap>instead\s+of|rather\s+than|not|forget(?:ting)?(?:\s+about)?|en\s+vez\s+de)|\b(?:except(?:ing)?|exclud(?:e|es|ing)|"
    r"excl\.?|other\s+than|outside(?:\s+of)?|besides|apart\s+from|aside\s+from|without(?:\s+(?:counting|including))?|minus|less|"
    r"(?:do\s+not|don['’]?t|never)\s+(?:count|include|want|add|consider)|"
    r"(?:tak(?:e|es|ing)|strip(?:ping)?)\s+(?:away|out)|skip(?:s|ping)?|subtract(?:s|ing)?|disregard(?:s|ing)?|"
    r"remov(?:e|es|ing)|deduct(?:s|ing)?|drop(?:s|ping)?|"
    r"leaving\s+out|leave\s+out|ignor(?:e|ing)|omit(?:ting)?|(?:any|every)where\s+but|all\s+but|neither|nor|"
    r"(?:any|every|each|all)\s+(?:the\s+)?(?:other\s+)?(?:boroughs?|precincts?|districts?|neighbou?rhoods?|areas?|places?)\s+but|"
    r"but\s+not|no\s+longer|not\s+(?:in|from|including|counting|inside|just|only|on)|isn['’]t\s+in|"
    r"aren['’]t\s+in|weren['’]t\s+in|wasn['’]t\s+in|excepto|salvo|fuera\s+de|sin(?:\s+contar)?|"
    r"menos\s+en))\s+" + _FILL + r"$|\bnon[\s-]$", re.IGNORECASE)
# "exclude parks, cemeteries, airports, Rikers Island": the list may start with other words.
_CUT_LIST = re.compile(r"\b(?:exclud(?:e|es|ing)|except(?:ing)?|leav(?:e|ing)\s+out|omit(?:ting)?|"
                       r"excepto|salvo)\s+(?:[\w\s'-]{1,40},\s*)+(?:(?:and|or|y)\s+)?(?:the\s+)?$",
                       re.IGNORECASE)
_CUT_AFTER = re.compile(r"^\s*(?:(?:is|are|was|were|being|gets?)\s+)?(?:excluded|removed|omitted|subtracted|not\s+(?:included|counted)|"
                        r"excluid[oa]s?|(?:(?:left|taken|carved|cut|kept|ruled)\s+)?out|aside)\b", re.IGNORECASE)
_JOIN = re.compile(r"^\s*(?:,|and|or|nor|&|/|,\s*(?:and|or)|y|o)\s*(?:in\s+|from\s+)?(?:the\s+)?$",
                   re.IGNORECASE)
_ABOVE = re.compile(r"\babove[\s-]?ground\b|\bstreet[\s-]level\b", re.IGNORECASE)
_PREP = re.compile(r"(?:\b(?:in|near|around|from|for|of|at|within|inside|outside|across|and|or|vs\.?|"
                   r"versus|than|to|with|except|excluding|en|de|did|does|has|had|is|was)|[,/&])\s+(?:the\s+)?$",
                   re.IGNORECASE)


@dataclass(frozen=True)
class Mention:
    text: str
    kind: str  # area | region | landmark
    keys: frozenset
    start: int
    end: int
    cut: str = ""  # "": wanted; "out": excluded; "swap": replaced by another area ("not X, Y")

    @property
    def label(self) -> str:
        if self.kind == "area" and len(self.keys) == 1:
            return label(next(iter(self.keys)))
        return self.text


def label(key: Key) -> str:
    kind, v = key
    if kind == "precinct":
        return f"the {_ordinal(int(v))} Precinct"
    if kind == "council_district":
        return f"Council District {v}"
    if kind == "neighborhood":
        return hoods().get(str(v), str(v))
    return "the Bronx" if v == "Bronx" else str(v)


def _called(m: Mention) -> str | None:
    """What a reply may call a place without exact figures: a listed name, or a region's own words
    ("Patrol Borough Brooklyn North"), which only match a closed pattern. A street is not named."""
    return m.text if m.kind == "region" else labels.known(m.text)


def name(m: Mention) -> str:
    """The mention as the place resolver reads it."""
    if len(m.keys) == 1:
        kind, v = next(iter(m.keys))
        if kind == "precinct":
            return f"{_ordinal(int(v))} Precinct" if re.search(r"\d", m.text) or \
                norm(m.text) not in NAMED_PRECINCTS else m.text
        if kind in ("council_district", "borough"):
            return f"Council District {v}" if kind == "council_district" else str(v)
    return m.text


def lookup_name(text: str) -> str:
    """"CD 22" is written "Council District 22" where names are looked up."""
    if not re.fullmatch(r"\s*cd\s*#?\s*\d{1,2}\s*", text, re.IGNORECASE):
        return text
    return f"Council District {int(re.sub(r'[^0-9]', '', text))}"


@dataclass
class Found:
    areas: list[Mention] = field(default_factory=list)
    cut: list[Mention] = field(default_factory=list)
    swapped: list[Mention] = field(default_factory=list)
    cut_type: str = ""  # "other than robberies": a crime type to leave out
    # "fewer than Queens", "is Manhattan the borough with the most": compared with every area of
    # its kind, so not a limit on the query
    beside: list[Mention] = field(default_factory=list)
    near: list[Mention] = field(default_factory=list)  # "near the 14th Precinct"
    regions: list[Mention] = field(default_factory=list)
    landmarks: list[Mention] = field(default_factory=list)
    subway: bool = False
    subway_cut: bool = False
    subway_near: bool = False
    transit: bool = False
    premises: list[str] = field(default_factory=list)
    citywide: bool = False
    city: bool = False
    rest: str = ""

    @property
    def names_scope(self) -> bool:
        return bool(self.areas or self.cut or self.cut_type or self.regions or self.subway or self.subway_cut
                    or self.premises or self.rest or self.transit or self.subway_near)


def _numbers(s: str, kind: str, between: bool = False) -> list[int]:
    """The numbers a list names, ranges filled in: "40 to 44, 60" is 40, 41, 42, 43, 44 and 60."""
    out: list[int] = []
    if between:
        ends = [int(x) for x in re.findall(r"\d+", s)]
        return numbered(kind, min(ends), max(ends)) if len(ends) == 2 else ends
    for m in _RANGE.finditer(s):
        out += numbered(kind, int(m[1]), int(m[2]))
    return sorted(set(out + [int(x) for x in re.findall(r"\d+", _RANGE.sub(" ", s))]))


def _raw_mentions(text: str) -> list[Mention]:
    got: list[Mention] = []
    text = _NOT_AREAS.sub(lambda m: " " * len(m[0]), text)

    def add(m: re.Match, kind: str, keys) -> None:
        got.append(Mention(m.group(0).strip(), kind, frozenset(keys), m.start(), m.end()))

    for m in _PRECINCTS.finditer(text):
        nums = _numbers(m["a"] or m["b"] or m["c"] or m["e"] or "", "precinct", bool(m["btw"]))
        if m["d"]:
            words = " ".join(re.split(r"[\s-]+", m["d"].lower()))
            if words in ("first", "second", "third") and not m["d"][0].isupper():
                continue  # "the first precinct to ..."
            nums = [_number_words()[words]]
        for n in nums:
            # A number no precinct has is asked about, never dropped (that would be citywide).
            add(m, *(("area", [("precinct", n)]) if exists(("precinct", n)) else ("region", [])))
    for m in _NAMED_PCT.finditer(text):  # "Midtown South" alone may be the neighborhood; this can't
        add(m, "area", [("precinct", NAMED_PRECINCTS[norm(m["a"])])])
    for m in _COUNCILS.finditer(text):
        for n in _numbers(m["a"] or m["b"], "council_district", bool(m["btw"])):
            add(m, *(("area", [("council_district", n)]) if exists(("council_district", n))
                     else ("region", [])))
    for m in _NTA.finditer(text):
        add(m, "area", [("neighborhood", m.group(0).upper())])
    for m in _LANDMARK.finditer(text):
        add(m, "landmark", [])
    for m in _name_rx().finditer(text):
        plain = norm(re.sub(r"\([^)]*\)", "", m.group(0)))
        if plain in _GENERIC and not (_PREP.search(text[:m.start()]) and m.group(0)[0].isupper()) \
                and not re.search(r"\bin\s+$", text[:m.start()], re.IGNORECASE):
            continue
        add(m, "area", _names().get(norm(m.group(0))) or _names().get(plain) or ())
    for m in _REGION.finditer(text):
        add(m, "region", [])
    for rx in (_BOROUGH, _BOROUGH_ABBR):
        for m in rx.finditer(text):
            b = next(k for k, v in m.groupdict().items() if v)
            add(m, "area", [("borough", "Staten Island" if b == "Staten" else b)])
    for m in _BARE_DISTRICT.finditer(text):
        add(m, "region", [])
    for m in re.finditer(r"\b[A-Za-z]{6,}\b", text):  # "brookyln", "manhatan"
        close = difflib.get_close_matches(m[0].lower(), ("manhattan", "brooklyn", "queens"), n=1, cutoff=0.86)
        if close and m[0].lower() != close[0]:
            add(m, "area", [("borough", close[0].capitalize())])
    # Longest first; on a tie the earlier rule wins. One match may name several areas (a list).
    kept: list[Mention] = []
    for m in sorted(got, key=lambda x: -(x.end - x.start)):
        clash = [k for k in kept if m.start < k.end and k.start < m.end]
        if not clash or (m.kind == "area" and all((k.start, k.end) == (m.start, m.end)
                                                  and k.kind == "area" for k in clash)
                         and next(iter(m.keys), ("",))[0] in ("precinct", "council_district")
                         and len(m.keys) == 1):
            kept.append(m)
    return sorted(dict.fromkeys(kept), key=lambda x: x.start)


_KIND_WORD = {"precinct": r"precincts?", "borough": r"boroughs?", "council_district":
              r"(?:council\s+)?districts?", "neighborhood": r"neighbou?rhoods?"}
_CLOSE_TO = re.compile(r"\b(?:near|nearby|close\s+to|next\s+to|cerca\s+de)\s+(?:the\s+|el\s+|la\s+)?$", re.IGNORECASE)


_CUT_CRIME = re.compile(r"\b(?:other\s+than|except(?:\s+for)?|excluding|besides|apart\s+from|aside\s+from|"
                        r"without|not\s+counting|not\s+including|leaving\s+out|minus)\s+(?:the\s+|any\s+)?"
                        r"\w+(?:\s+\w+)?", re.IGNORECASE)


_BARE_CUT = re.compile(rf"\bthe\s+(?P<a>{_ORD}(?:{_SEP}{_ORD})*)(?!\s*(?:of\b|street|st\b|ave|century|{_PCT}|{_COUNCIL}))", re.IGNORECASE)


def _bare_cuts(text: str, had: list[Mention]) -> list[Mention]:
    """"Which Bronx precincts ..., not counting the 40th": a number alone, left out of precincts."""
    if not re.search(rf"\b{_PCT}", text, re.IGNORECASE):
        return []
    return [Mention(m["a"], "area" if exists(("precinct", n)) else "region", frozenset([("precinct", n)] if exists(("precinct", n)) else []), m.start("a"), m.end("a"))
            for m in _BARE_CUT.finditer(text) if _CUT.search(text[:m.start("a")]) and not any(k.start < m.end() and m.start() < k.end for k in had)
            for n in _numbers(m["a"], "precinct")]


def _names_crime(text: str) -> bool:
    from nyc_crime_rag.semantic import crime_types_in

    return bool(crime_types_in(text))


def _is_beside(text: str, m: Mention) -> bool:
    """The area is measured against every area of its kind ("which borough had fewer than Queens")."""
    kinds = {k[0] for k in m.keys}
    word = _KIND_WORD.get(kinds.pop()) if len(kinds) == 1 else None
    if not word:
        return False
    if re.search(r"\bthan\s+(?:in\s+)?(?:the\s+)?$", text[:m.start], re.IGNORECASE):
        return bool(re.search(rf"\b(?:which|what|how\s+many)\s+(?:other\s+)?{word}\b", text[:m.start], re.IGNORECASE))
    return bool(re.search(r"^\W*(?:is|was|does|did)\s+(?:the\s+)?$", text[:m.start], re.IGNORECASE) and re.match(
        rf"\s+(?:still\s+)?(?:the\s+|have\s+the\s+)(?:\w+\s+){{0,3}}{word}\s+with\b|\s+(?:still\s+)?the\s+"
        rf"(?:most|least|worst|highest|lowest)\s+\w+\s+{word}\b", text[m.end:], re.IGNORECASE))


def find(text: str) -> Found:
    """The place and location constraints in one message, in the user's own words."""
    text = text or ""
    f = Found()
    mentions, previous = [], None
    raw = _raw_mentions(text)
    for m in sorted([*raw, *_bare_cuts(text, raw)], key=lambda x: x.start):
        before = text[:m.start]
        cut = ""
        c = _CUT.search(before)
        if c and _names_crime(c[0]):  # "other than robberies in Brooklyn" leaves out a crime
            f.cut_type = c[0].strip()
        elif c:
            cut = "swap" if c.groupdict().get("swap") else "out"
        elif _CUT_LIST.search(before) or _CUT_AFTER.search(text[m.end:]):
            cut = "out"
        elif previous and previous.cut and (previous.start == m.start or
                                            _JOIN.match(text[previous.end:m.start])):
            cut = previous.cut
            if cut == "swap" and re.match(r"^\s*,\s*$", text[previous.end:m.start]):
                cut = ""  # "not Manhattan, Brooklyn"
        previous = Mention(m.text, m.kind, m.keys, m.start, m.end, cut)
        mentions.append(previous)
    wanted = [m for m in mentions if not m.cut and m.kind == "area"]
    for m in mentions:
        if m.cut == "swap" and wanted and not any(
                contains(p, k) for w in wanted for p in w.keys for k in m.keys):
            f.swapped.append(m)  # a correction: the other area is what counts
        elif m.cut:
            f.cut.append(m)
        elif m.kind == "area" and _is_beside(text, m):
            f.beside.append(m)
        else:
            if m.kind == "area" and _CLOSE_TO.search(text[:m.start]):
                f.near.append(m)
            {"area": f.areas, "region": f.regions, "landmark": f.landmarks}[m.kind].append(m)
    rest = text
    for m in mentions:  # names never supply location words ("Sunset Park", "Co-op City")
        rest = rest[:m.start] + "\x00" * (m.end - m.start) + rest[m.end:]
    for m in _SUBWAY.finditer(rest):
        if _CUT.search(rest[:m.start()]) or _CUT_AFTER.search(rest[m.end():]):
            f.subway_cut = True
        elif _NEAR.search(rest[:m.start()]):
            f.subway_near = True
        else:
            f.subway = True
    f.subway_cut = f.subway_cut or bool(_ABOVE.search(rest))
    w = _CUT_CRIME.search(rest)
    if w and _names_crime(w[0]):
        f.cut_type = w[0].strip()
    f.transit = bool(_TRANSIT.search(rest)) and not (f.subway or f.subway_cut)
    for m in _PREMISES.finditer(rest):
        f.premises.append((m["a"] or m["b"] or m["c"]).lower())
    for rx in (_LINE, _INDOORS):
        f.premises += [m[0].lower() for m in rx.finditer(rest)]
    f.premises += [m["k"].lower() for m in _KIND_ALONE.finditer(rest) if m["k"].lower() not in _KIND_OK]
    f.premises = list(dict.fromkeys(f.premises))
    f.citywide, f.city = bool(_CITYWIDE.search(rest)), bool(_CITY.search(rest))
    r = _REST.search(text) or _OTHERS_ONLY.search(text)
    f.rest = r.group(0).strip() if r else ""
    return f


def qualifiers(text: str, areas: list[Mention]) -> tuple[list[Mention], list[Mention]]:
    """(boroughs that only say where the area before them is, contradictory ones):
    "the 75th Precinct in Brooklyn" is the precinct, not the precinct and all of Brooklyn."""
    ok, bad = [], []
    for a, b in itertools.pairwise(areas):
        first = next(iter(a.keys), ("",)) if len(a.keys) == 1 else ("",)
        if first[0] == "borough" and re.fullmatch(r"(?:['’]s)?\s+", text[a.end:b.start]) and \
                any(contains(first, k) for k in b.keys):
            ok.append(a)  # "the Bronx's 44th Precinct"
            continue
        if not (len(b.keys) == 1 and next(iter(b.keys))[0] == "borough"):
            continue
        if any(k[0] == "borough" for k in a.keys):
            continue
        if re.match(r"^\s*(?:,|\(|in|of|,\s*in|,?\s*located\s+in|en)\s*(?:the\s+)?$",
                    text[a.end:b.start], re.IGNORECASE):
            parent = next(iter(b.keys))
            (ok if any(contains(parent, k) for k in a.keys) else bad).append(b)
    return ok, bad


def close(a: str, b: str) -> bool:
    """Two spellings of one name."""
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.82


def _tokens_in(small: str, big: str) -> bool:
    return bool(small) and f" {small} " in f" {big} "


def named_by(text: str, m: Mention) -> bool:
    """The place name `text` (a plan's place, or one the resolver looked up) names `m`."""
    if m.kind != "area":
        a, b = norm(text), norm(m.text)
        return _tokens_in(a, b) or _tokens_in(b, a)
    if any(x.keys == m.keys for x in _raw_mentions(text) if x.kind == "area"):
        return True
    from nyc_crime_rag.resolve import borough

    b = borough(text)
    if b:
        return ("borough", b) in m.keys
    return _tokens_in(norm(m.text), norm(text))


# ── replies ──────────────────────────────────────────────────────────────────────────────


def spanish(message: str) -> bool:
    from nyc_crime_rag import safety

    return bool(safety.spanish(message))


def _join(names: list[str], es: bool = False) -> str:
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + (" y " if es else " and ") + names[-1]


class Ask(str):
    """A question back about a limit that could not be applied. `kind` says what the limit is about:
    it stays with the conversation until a message removes it or names another of that kind.
    `yes`: the question offers the figure without the limit, so "yes" takes it."""

    kind: str
    yes: bool

    def __new__(cls, text: str, kind: str, yes: bool = False):
        out = super().__new__(cls, text)
        out.kind, out.yes = kind, yes
        return out


def _cut_reply(what: str, es: bool) -> str:
    if es:
        return (f"Todavía no puedo dejar fuera {what} de un total, así que no voy a dar una cifra que "
                "lo incluya. Puedo dar el total completo, o las cifras por distrito (borough) para "
                "comparar. ¿Cuál prefiere?")
    return (f"I can't leave {what} out of a figure yet, so I won't give one that includes it. I can "
            "give the full total, or a breakdown by borough to compare. Which would you like?")


def _premises_reply(kind: str, es: bool) -> str:
    if es:
        return (f"No puedo limitar las cifras a ese tipo de lugar ({kind}): el único filtro de lugar es "
                "el metro. ¿Quiere la cifra para todos los lugares?")
    return (f"I can't limit figures to that kind of place ({kind}). The only location filter I have is "
            "the subway. Would you like the figure for all locations instead?")


def limitation(what: list[str], message: str = "", covered: str = "") -> str:
    """No figure: the scope that was asked for could not be confirmed."""
    es = spanish(message) if message else False
    names = _join(what, es)
    if es:
        return (f"No pude confirmar una cifra solo para {names}, así que no doy ninguna. Puede "
                "preguntar de nuevo con el lugar y las fechas, por ejemplo: robos en el 14th Precinct "
                "en junio de 2025.")
    seen = f" (the query covered {covered})" if covered else ""
    return (f"I couldn't confirm a figure for {names} alone{seen}, so I'm not giving one. You can ask "
            "again with the place and dates, for example: robberies in the 14th Precinct in June 2025.")


# ── how the areas of one question fit together ───────────────────────────────────────────

# Words that may stand directly before an area without changing what is counted. Any other word
# there may be a limit nobody listed ("skipping", "bar", "shy of"), so it is asked about.
_PLAIN_BEFORE = re.compile(
    r"(?:^|[\s(\"'“¿¡,;:/&.?!-])(?:need|want|in|at|from|for|of|on|across|within|inside|into|to|through|between|"
    r"among|and|or|nor|vs\.?|versus|than|with|against|by|plus|is|was|are|were|did|does|do|has|had|have|"
    r"will|would|can|could|the|a|two|three|four|five|six|seven|eight|nine|ten|all|both|each|every|only|just|also|then|now|same|that|this|which|what|"
    r"where|how|when|if|as|like|see|show|chart|plot|map|graph|give|me|get|list|compare|compared|about|"
    r"rank|whole|entire|overall|total|totals|count|counts|number|numbers|rate|rates|many|much|crime|"
    r"crimes|complaints?|incidents?|cases?|reports?|arrests?|shootings?|felon(?:y|ies)|misdemeanors?|"
    r"violations?|victims?|suspects?|ones?|there|area|areas|borough|boroughs|county|nyc|city|york|"
    r"citywide|please|hey|hi|ok|okay|and\/or|bordering|borders?|overlaps?|adjacent|neighbou?ring|surrounding|"
    r"touch(?:es|ing)?|tell|mean|above\s+or\s+below|over\s+or\s+under|safest|safe|dangerous|near|nearby|around|beside|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"en|de|del|la|el|los|las|y|o|hubo|entre|para|por|con|a[nñ]o|\d[\w,.%]*)\s*$|^\W*$|[,;:(?.!/&\"“-]\s*$",
    re.IGNORECASE)
_AFTER_ODD = re.compile(
    r"^\s*(?:is|are|was|were|being|gets?|got)?\s*(?!(?:left|taken|carved|cut|kept|ruled)\s+out)\w+(?:ed|en)?\s+"
    r"(?:out|off|aside|away|apart)\b|^\s*(?:not\s+(?:wanted|needed|there)|exempt|barred|skipped|dropped|"
    r"notwithstanding)\b", re.IGNORECASE)
_PART_OF = re.compile(
    r"\b(?:half|halves|sides?|third|quarter|corners?|edges?|ends?|sections?|sectors?|portions?|parts?|"
    r"stretch|outskirts|tip|center|centre|middle|north|south|east|west|rest|bits?|slices?|chunks?)\s+"
    r"(?:of|in)\s+(?:the\s+)?$", re.IGNORECASE)
_DISTANCE = re.compile(
    r"\b(?:miles?|blocks?|feet|foot|ft|meters?|metres?|km|kilomet(?:er|re)s?|yards?|minutes?|walk|walking\s+"
    r"distance|radius|distance|vicinity|proximity|steps)\s+(?:of|from|to|around)\s+(?:the\s+)?$", re.IGNORECASE)
_WITHIN_WORD = re.compile(r"\b(?:the\s+)?(?:part|parts|portion|portions|section|share)\s+of\s+(?:the\s+)?$",
                          re.IGNORECASE)
_OF_CRIME = re.compile(r"^['’]s?\s+(?:\w+\s+)?(?:crimes?|complaints?|arrests?|offen[sc]es|robber\w+|burglar\w+|"
                       r"assaults?|larcen\w+|thefts?|murders?|felonies|shootings?)\b", re.IGNORECASE)  # "a portion of Brooklyn's crime"
_ITS_PART = re.compile(r"^(?:['’]s)?\s+(?:part|portion|section|side|half|piece)\b", re.IGNORECASE)
_IN_BETWEEN = re.compile(r"^\s*(?:,|\(|that\s+(?:is|are|lies?|falls?)\s+(?:in|inside|within)|(?:that\s+)?overlap(?:s|ping)?(?:\s+with)?|in|inside|within|"
                         r"of|,\s*in|,?\s*located\s+in|en)\s*(?:the\s+)?$", re.IGNORECASE)
_TOGETHER = re.compile(r"\b(?:combined|together(?!\s+with)|altogether|in\s+total|put\s+together|summed|"
                       r"added\s+(?:up|together)|sum\s+of|total\s+(?:for|of|across|in)\s+(?:both|all)|"
                       r"collectively|juntos|en\s+total|sumados)\b", re.IGNORECASE)
_BORDER = re.compile(r"\b(?:adjacent(?:\s+to)?|neighbou?ring|neighbou?rs?|bordering|borders?|next\s+to(?!\s+(?:the\s+|each\s+)?(?:city\w*|overall|average|total|other|figure|number|rate))|"
                     r"surrounding|surrounds?|touch(?:es|ing)?|adjoin(?:s|ing)?|abut(?:s|ting)?|shar(?:e|es|ing)\s+(?:an?\s+)?(?:border|boundary|edge|line)s?|contiguous|vecin[oa]s?|colindantes?)\b", re.IGNORECASE)
_FAR_BORDER = re.compile(r"\b(?:closest|nearest)\b|\b(?:one|two|three|four|five|[2-9])\s+(?:over|away|out|removed)\b|\b(?:two|three|four|five|[2-9])\s+(?:\w+\s+)?(?:nearest|closest)\b|"
                         r"\bwithin\s+(?:one|two|three|four|five|\d)\s+(?:precincts?|neighbou?rhoods?|districts?)\b|"
                         r"\b(?:within\s+)?(?:two|three|four|five|[2-9])\s+(?:borders?|hops?|steps?|"
                         r"(?:precincts?|neighbou?rhoods?|districts?)\s+(?:away|over))\b|"
                         r"\bneighbou?rs?\s+of\s+(?:its\s+|the\s+|their\s+)?neighbou?rs?\b", re.IGNORECASE)
_WITH_HOME = re.compile(r"\b(?:than|with|to|against|vs\.?|versus|and)\s+(?:all\s+)?(?:its|the|their|those|"
                        r"that\s+of\s+its)\s+(?:\w+\s+)?(?:neighbou?r|border|adjacent|surround)", re.IGNORECASE)
_ELSEWHERE = re.compile(r"\b(?:borough|precinct|district|neighbou?rhood|area)\s+(?:that\s+)?(?:it|that|this)\s*"
                        r"(?:['’]s|is|was|lies)\s+in\b|\bits\s+(?:borough|precinct|district|neighbou?rhood)\b",
                        re.IGNORECASE)


def asks_total(text: str) -> bool:
    return bool(_TOGETHER.search(text))


def _one(m: Mention) -> Key | None:
    return next(iter(m.keys)) if len(m.keys) == 1 else None


_ABOUT_ME = re.compile(r"^(?:I|I['’](?:m|ve)|We|We['’](?:re|ve)|My|Our)\b|^(?:It['’]?s|It\s+is|This\s+is|That['’]?s)\s+(?:just\s+)?for\s+(?:an?|my|our|the)\b(?!.*\b(?:ones?|cases?|victims?|suspects?)\b)", re.IGNORECASE)
_ASKING = re.compile(r"\b(?:need|want|like|look\w*|interested|mean|only|just|car(?:e|es|ing)|focus\w*|limit\w*|includ\w*|"
                     r"exclud\w*|ignor\w*|count\w*|skip\w*|leav\w*|questions?|talking|after|figures?|numbers?|data|stat\w*|"
                     r"compar\w*|show|tell|give|know|wonder\w*|curious|about|crimes?|except|without)\b|\d", re.IGNORECASE)
# "My landlord swears crime is up.": what somebody says about crime as a whole, not a part of the question
_HEARSAY = re.compile(r"^(?!.*\b(?:only|just|except|but|mean|care)\b)[^.?!,;:\d]{0,60}\bcrime\s+(?:is|was|has\s+been|keeps|went|got)\s+(?:\w+\s+){0,2}\w+[.!]$", re.IGNORECASE)
_BACK = re.compile(r"\b(?:that|those|these|this|such|similar|same|like|it|them|then|also)\b", re.IGNORECASE)
_LEAD = re.compile(r"^(?:As\s+an?\s+(?!percent|share|proportion|fraction|ratio|rate)[^,.?!\d]{3,60},|"
                   r"(?:Due\s+to|Because\s+of)\s+[^,.?!\d]{3,60}?(?:,|(?=\s+I\s+(?:need|want|would))))", re.IGNORECASE)
_BECAUSE_ME = re.compile(r"\bbecause\s+(?:I|I['’]m|we|we['’]re|my|our)\b[^.?!,;:\d]*", re.IGNORECASE)


def asked(text: str) -> str:
    """The message without what its writer says about themselves ("My kids go to school in Queens.
    How many robberies ...?"). Used only for limits and dates: a place named there still counts.
    A sentence stays whenever it could be part of the request."""
    out = _BECAUSE_ME.sub(" ", _LEAD.sub(" ", text.strip()))
    parts = re.split(r"(?<=[.!:;?])\s+", out)
    if len(parts) < 2:
        return out
    kept = [s for s in parts if not _HEARSAY.match(s) and not _ABOUT_ME.match(s) or s.endswith("?")
            or not _HEARSAY.match(s) and (_ASKING.search(s) and not re.match(r"I['’]?\s?a?m\s+asking\s*:?$", s.strip(), re.IGNORECASE))
            or any(_names_crime(w) for w in re.findall(r"[A-Za-z]+", s))]
    rest = " ".join(kept)
    said = any(_names_crime(w) for w in re.findall(r"[A-Za-z]+", rest)) or re.search(r"\bcrimes?\b", rest, re.IGNORECASE)
    return rest if kept and said and not _BACK.search(rest) else out


def odd(text: str, areas: list[Mention]) -> tuple[str, Mention] | None:
    """("part" | "distance" | "word", area): a limit written beside an area that no filter here
    applies ("the northern half of", "a mile from", "bar", "knocked off")."""
    if len(areas) == 2 and joined(text, areas) == "within":
        return None  # "the Manhattan part of Council District 8": both limits are applied
    for m in areas:
        before, after = text[:m.start], text[m.end:]
        if _DISTANCE.search(before):
            return "distance", m
        if _PART_OF.search(before) and not _OF_CRIME.match(after) and not (_WITHIN_WORD.search(before)
                                            and _IN_BETWEEN.match(_gap(text, m, areas))):
            return "part", m
        if _AFTER_ODD.match(after):
            return "word", m
        bare = re.sub(r"(?:\bthe\s+|\bel\s+|\bla\s+)$", "", before, flags=re.IGNORECASE)
        if not _PLAIN_BEFORE.search(bare) and not _names_crime(bare[-30:].split()[-1] if bare.split() else ""):
            word = bare.split()[-1].strip("'’s") if bare.split() else ""
            if not any(a.end >= len(bare.rstrip("'’s ")) - 1 and a.start < len(bare) for a in areas if a is not m):
                return ("word", m) if word and word.lower() not in ("add", "adding", "include", "now", "show", "try") else None
    return None


def _gap(text: str, m: Mention, areas: list[Mention]) -> str:
    nxt = next((a for a in areas if a.start >= m.end), None)
    return text[m.end:nxt.start] if nxt else "none"


def joined(text: str, areas: list[Mention]) -> str:
    """How several areas combine: "within" (in all of them), "together" (one total) or "each"."""
    if len(areas) < 2:
        return "each"
    a, b = _one(areas[0]), _one(areas[1])
    if len(areas) == 2 and a and b:
        gap = text[areas[0].end:areas[1].start]
        if _ITS_PART.match(gap):  # "the Manhattan part of Council District 8"
            return "within"
        if b[0] == "borough" and crosses(b, a) and (after := _ITS_PART.match(text[areas[1].end:])) and (
                re.match(r"\s+of\s+(?:it|that|this)\b", text[areas[1].end + after.end():], re.IGNORECASE) or re.search(r"\bits\s+$", gap, re.IGNORECASE)):
            return "within"  # "Council District 8 ... the Manhattan side of it", "its Queens side"
        if _IN_BETWEEN.match(gap) and not contains(b, a) and (
                crosses(b, a) or a[0] != b[0] and b[0] != "borough"):
            return "within"
    return "together" if _TOGETHER.search(text) else "each"


# ── before the query: question against plan ──────────────────────────────────────────────

_NYC = re.compile(r"^\s*(?:the\s+)?(?:nyc|new\s+york(?:\s+city)?(?:,?\s*ny)?|city|city[\s-]?wide|"
                  r"whole\s+city|entire\s+city|all\s+(?:five\s+)?boroughs)\s*$", re.IGNORECASE)
_SHARE_OF_CITY = re.compile(r"\b(?:share|percent(?:age)?|proportion|fraction|%)\b", re.IGNORECASE)
_THERE = re.compile(r"\b(?:there|that\s+(?:area|precinct|borough|neighbou?rhood|district|place)|this\s+"
                    r"(?:area|precinct|borough|neighbou?rhood|district)|(?:the\s+)?same\s+(?:area|place|"
                    r"precinct|borough|neighbou?rhood|district)|of\s+(?:those|these|them)|those|allí|ahí)\b",
                    re.IGNORECASE)
_ADD = re.compile(r"\b(?:add(?:ing)?|also|plus|as\s+well|too|compare[ds]?|vs\.?|versus|against|along\s+with|"
                  r"together\s+with|both|include|también)\b", re.IGNORECASE)
_WIDEN = re.compile(r"\b(?:not\s+(?:just|only)|all\s+locations|every\s+location|anywhere|"
                    r"any\s+location|everywhere)\b", re.IGNORECASE)


def _left_out_already(plan: dict, f: Found) -> bool:
    """A rate ranking of neighborhoods leaves out parks, cemeteries, airports and Rikers Island
    by itself, so asking for that is met, not a limit the query lacks."""
    return (plan.get("metric") == "rate_per_100k" and "neighborhood" in (plan.get("dimensions") or [])
            and all(m.keys and m.keys <= _not_residential() for m in f.cut))


def _said(n: str, message: str) -> bool:
    """The planner's place has some support in the user's words (typos allowed)."""
    words = [w for w in norm(n).split() if w not in ("the", "precinct", "council", "district", "of", "new")]
    text = norm(message).split()
    digits = {str(int(d)) for d in re.findall(r"\d+", message)}
    said = _number_words()
    digits |= {str(said[w]) for w in re.findall(r"[a-z]+(?:-[a-z]+)?", message.lower()) if w in said}
    for w in words:
        d = re.match(r"\d+", w)
        if d and str(int(d[0])) in digits:
            return True
        if not d and (w in text or difflib.get_close_matches(w, text, n=1, cutoff=0.78)):
            return True
    initials = "".join(w[0] for w in norm(n).split())
    return len(initials) > 1 and initials in text


_LEFT_OUT = re.compile(r"\b(?:except\w*|exclud\w+|besides|other\s+than|apart\s+from|aside\s+from|leav\w+\s+out|without|outside|"
                       r"not\s+(?:counting|including))\b", re.IGNORECASE)
_BOROUGH_WORD = re.compile(r"\bboroughs?\b", re.IGNORECASE)
_EVERYWHERE = re.compile(r"\b(?:every|all|each|any)\s+(?:\w+\s+){0,2}?(?:boroughs?|precincts?|neighbou?rhoods?|districts?)\b|"
                         r"\b(?:every|any)where\b|\bboroughs?\s+(?:other\s+than|except|excluding|besides|outside|but)\b", re.IGNORECASE)


def without_written_out(plan: dict, message: str) -> dict:
    """"Every borough except Brooklyn" written out by the planner as the other four: the words name
    only what is left out, so the list is dropped and the exclusion itself is applied. Only areas
    nobody named, of the same kind as the one left out; any other addition is still asked about."""
    f = find(message)
    kinds = {k[0] for m in f.cut if m.kind == "area" for k in m.keys}
    if plan.get("intent") != "data" or not kinds:
        return plan

    def written_out(n) -> bool:
        m = _raw_mentions(n) if isinstance(n, str) else []
        return len(m) == 1 and m[0].kind == "area" and bool(m[0].keys) and {k[0] for k in m[0].keys} <= kinds and \
            not any(named_by(n, x) for x in [*f.areas, *f.cut]) and not _said(n, message)

    return {**plan, "places": [n for n in plan.get("places") or [] if not written_out(n)]}


_OF_KIND = re.compile(r"\b(?:every|each|all|any|other|remaining|rest\s+of(?:\s+the)?|the|four|three|two|which|what|across|in|of)\s+(?:the\s+)?(?:(?:other|remaining|four|three|two|city['’]s|nyc|police)\s+)*"
                      r"(?:(?P<borough>boroughs)|(?P<precinct>precincts)|(?P<council_district>(?:council\s+)?districts)|(?P<neighborhood>neighbou?rhoods))\b|"
                      r"\b(?:every|each|any)\s+(?:other\s+|single\s+)?(?:(?P<b1>borough)|(?P<p1>precinct)|(?P<c1>(?:council\s+)?district)|(?P<n1>neighbou?rhood))\b", re.IGNORECASE)


def named_kind(message: str) -> str | None:
    """What an exclusion takes areas away from: "every borough except Queens" -> "borough", areas each
    known by name. None when it is the city, or a larger area: "the city except Queens"."""
    f = find(message)
    if not f.cut:
        return None
    rest = message
    for m in [*f.areas, *f.cut]:  # "except the 73rd and 75th precincts" names areas, not every precinct
        rest = rest[:m.start] + " " * (m.end - m.start) + rest[m.end:]
    kinds = {next(k for k, v in x.groupdict().items() if v)[0] for x in _OF_KIND.finditer(rest)}
    kinds &= {k[0][0] for m in f.cut for k in m.keys}
    return _AREA_KIND[kinds.pop()] if len(kinds) == 1 else None


def other_boroughs(plan: dict, message: str) -> dict:
    """Boroughs left out of the whole city, where the question is about boroughs or needs whole areas.

    "Every borough except Brooklyn" is the other four, the same as naming them: a record with no borough
    is in none of them, so it is not counted. "The city except Brooklyn" is every record not in Brooklyn,
    also those with no borough, and the answer says so. (`named_kind` tells the two apart.)"""
    cut = {n for n in plan.get("cut_places") or [] if n in BOROUGHS}
    if not cut or len(cut) != len(plan["cut_places"]) or plan.get("places") or plan.get("buildings") or \
            plan.get("requires_graph_relationships"):
        return plan
    dims = list(plan.get("dimensions") or [])
    rate, worded = plan.get("metric") == "rate_per_100k", named_kind(message) == "borough"
    if not (worded or rate) or plan.get("top_n") or plan.get("sort") or plan.get("metric") == "ranking":
        return plan
    if "borough" not in dims or _TOGETHER.search(message) or plan.get("metric") == "share" or rate and not worded:
        return {**plan, "places": [b for b in BOROUGHS if b not in cut], "cut_places": [], "cut_within": None, "area_mode": "together",
                "dimensions": [d for d in dims if d != "borough"]}
    return plan


def _counts_the_rest(f: Found) -> bool:
    """"Forget about Queens ... the other four boroughs": five less the ones left out."""
    m = re.search(r"\b(one|two|three|four|1|2|3|4)\s+boroughs?$", f.rest, re.IGNORECASE)
    n = {"one": 1, "two": 2, "three": 3, "four": 4}.get(m[1].lower()) or int(m[1]) if m else 0
    return bool(n) and n == len(BOROUGHS) - len({_one(x) for x in f.cut})


def reconcile(plan: dict, message: str, follow_up: bool = False,
              before: tuple[str, ...] = ()) -> tuple[dict, str | None]:
    """(plan with the constraints the planner dropped put back, or a question to ask).
    `before`: names of the previous turn's areas, which the message may point back to."""
    p, es = dict(plan), spanish(message)
    data = p.get("intent") == "data"
    f = find(message)
    s = find(p.get("standalone_question") or "")
    names = [n for n in p.get("places") or [] if isinstance(n, str) and n.strip() and not _NYC.match(n)]
    if names_range(message):
        # "precincts 40 to 52" written out by the planner: no precinct is numbered 51
        names = [n for n in names if not (g := _raw_mentions(n)) or any(m.keys for m in g)]
        p["places"] = [n for n in p.get("places") or [] if n in names or not isinstance(n, str) or _NYC.match(n)]
    known = names + [str(b) for b in p.get("buildings") or []]

    if f.cut_type and not p.get("types_left_out"):
        return p, Ask("I can't leave one crime type out of a total. I can give the total for all crimes and the "
                   "figure for that type separately. Would that help?" if not es else
                   "No puedo dejar fuera un tipo de delito de un total. Puedo dar el total y la cifra de ese "
                   "tipo por separado. ¿Le sirve?", "left out", True)
    if f.cut and not _left_out_already(p, f):
        ask = _read_cut(p, f, message, es)
        if ask:
            return p, Ask(ask, "left out", True)
        names = [n for n in p.get("places") or [] if isinstance(n, str) and n.strip() and not _NYC.match(n)]
        known = names + [str(b) for b in p.get("buildings") or []]
    if f.near and data and not p.get("requires_graph_relationships"):
        n = f.near[0].label
        return p, Ask(f"I can't draw a line around \"near {n}\". I can count {n} itself, or show the "
                   "areas that border it. Which would you like?" if not es else
                   f"No puedo delimitar \"cerca de {n}\". Puedo contar {n}, o las áreas vecinas. "
                   "¿Cuál prefiere?", "place")
    if f.rest and f.cut and not f.areas and (_LEFT_OUT.search(message) or all(m.cut == "out" for m in f.cut) or _counts_the_rest(f)) and re.search(r"boroughs?$|precincts?$|districts?$|neighbou?rhoods?$|city$|nyc$|new\s+york$", f.rest, re.IGNORECASE) and \
            all(k[0] == (named_kind(message) or "borough") for m in f.cut for k in m.keys):
        f.rest = ""  # "the other boroughs, not counting Brooklyn": said which
    if f.rest or (follow_up and _ELSEWHERE.search(message)):
        return p, Ask("Which boroughs, precincts or neighborhoods do you mean? Please name them: I can't "
                   "work out which ones you mean safely." if not es else
                   "¿Qué distritos, comisarías o barrios quiere decir? Nómbrelos, por favor.", "place")
    if f.subway_cut and not (_WIDEN.search(message) and not f.subway):
        return p, Ask(_cut_reply("el metro" if es else "the subway", es), "premises", True)
    if p.get("intent") != "visit":
        if p.get("metric") == "rate_per_100k" and "neighborhood" in (p.get("dimensions") or []) and \
                re.search(r"\b(?:exclud|except|leav|omit)", message, re.IGNORECASE):
            # those rankings hold residential areas only, so leaving out parks and airports is met
            f.premises = [k for k in f.premises if not re.match(r"park|airport", k)]
        if f.premises and not find(asked(message)).premises:
            f.premises = []  # "My kids go to school in Queens" is not a limit
        if f.premises and not all(any(k in norm(b) for b in known) for k in f.premises):
            return p, Ask(_premises_reply(f.premises[0], es), "premises", True)
        if f.transit or f.subway_near:
            return p, Ask(_premises_reply("cerca del metro o transporte público" if es else
                                          "near the subway" if f.subway_near else "all public transit", es), "premises", True)
    for m in [*f.regions, *f.landmarks]:
        if p.get("intent") == "forecast" and re.search(rf"{_PCT}|{_COUNCIL}", m.text, re.IGNORECASE):
            continue  # a number no area has: the forecast lookup says there is no such forecast
        kept = [n for n in known if named_by(n, m)]
        if m.kind == "landmark" and data and norm(m.text) in ("broadway", "the broadway") and any(norm(n) == "broadway" for n in names):
            p["places"] = [n for n in p.get("places") or [] if norm(n) != "broadway"]  # a street, not Murray Hill-Broadway Flushing
            p["buildings"] = [*(p.get("buildings") or []), m.text]
            continue
        if m.kind == "landmark" and not kept and data:
            p["buildings"] = [*(p.get("buildings") or []), m.text]  # said there: no figure that narrow
            continue
        wide = [n for n in kept if norm(n) != norm(m.text) and (_BOROUGH.fullmatch(n.strip()) or m.kind == "region")]
        if not kept or wide or (m.kind == "region" and not _BOROUGH.search(m.text)):
            return p, Ask(f"No tengo cifras exactas para {_called(m) or 'ese lugar'}. ¿Puede dar un barrio, un número de "
                       "comisaría (precinct), un distrito del consejo o un borough?" if es else
                       f"I don't have exact figures for {_called(m) or 'that place'}. Could you give a neighborhood, a "
                       "precinct number, a council district or a borough?", "place")
    if data:
        strange = odd(message, f.areas)
        if strange:
            what, m = strange
            if what == "word":
                return p, Ask(f"I'm not sure how you want {m.label} treated. Should I count only {m.label}, or "
                           f"everything except {m.label}?" if not es else
                           f"No estoy seguro de cómo tratar {m.label}. ¿Cuento solo {m.label}, o todo menos "
                           f"{m.label}?", "place")
            return p, Ask(f"I can't give figures for {'part of' if what == 'part' else 'a distance from'} "
                       f"{m.label}: there is no such boundary in the data. Would {m.label} as a whole help?"
                       if not es else f"No puedo dar cifras para parte de {m.label}. ¿Le sirve {m.label} completo?", "place", True)

    # areas: the user's own words first; the planner's rewrite when they name none ("there")
    text, areas = message, f.areas
    if not areas and not f.citywide:
        text, areas = p.get("standalone_question") or "", s.areas
    ok, bad = qualifiers(text, areas)
    mode = joined(text, [a for a in areas if a not in ok])
    if bad and mode != "within":
        inner = next(a for a in areas if a.end <= bad[0].start and a not in bad)
        return p, Ask(f"{inner.label[0].upper() + inner.label[1:]} is not in {bad[0].label}. Which one do "
                   "you mean?" if not es else
                   f"{inner.label} no está en {bad[0].label}. ¿Cuál quiere decir?", "place")
    share = data and bool(p.get("metric") == "share" or _SHARE_OF_CITY.search(message))
    if data and not follow_up:
        p["with_city"] = bool(f.areas) and f.citywide and not share
    if f.citywide and not areas:
        names = []
    if f.beside and not areas:  # every area of that kind, not only the one it is compared with
        kind = next(iter(f.beside[0].keys))[0]
        names = [n for n in names if not any(named_by(n, m) for m in f.beside)]
        p["top_n"] = None
        if kind not in (p.get("dimensions") or []):
            p["dimensions"] = [*(p.get("dimensions") or []), kind]
    areas = [m for m in areas if m not in ok]
    if data and not follow_up or mode != "each":
        p["area_mode"] = mode
    drop = {next(iter(m.keys))[1] for m in [*ok, *f.swapped, *f.cut] if len(m.keys) == 1
            and next(iter(m.keys))[0] == "borough"}
    kept = []
    for n in names:
        if any(named_by(n, m) for m in areas):
            if len([1 for m in areas if m.keys & {k for x in _raw_mentions(n) for k in x.keys}]) < 2:
                kept.append(n)  # "precincts 40 to 44" as one name is split into its areas below
            continue
        b = _BOROUGH.fullmatch(n.strip())
        if b and (next(k for k, v in b.groupdict().items() if v).replace("Staten", "Staten Island")
                  in drop or any(_tokens_in(norm(n), norm(m.text)) for m in areas)):
            continue  # a qualifier, a replaced area, or a borough left over from a longer name
        if any(named_by(n, m) for m in [*f.swapped, *f.cut]):
            continue
        if data and not follow_up and not _said(n, message):
            if f.city or f.citywide:
                continue  # the message says the whole city; the planner added an area
            if not any(norm(n) == norm(x) for x in before):
                # The planner's own words are never repeated: only an area the code knows is named.
                m = _raw_mentions(n)
                if len(m) == 1 and norm(m[0].text) == norm(n):
                    return p, (f"Did you mean {m[0].label}, or the whole city?" if not es else
                               f"¿Se refiere a {m[0].label}, o a toda la ciudad?")
                return p, ("Which area do you mean, or do you mean the whole city?" if not es else
                           "¿A qué zona se refiere, o quiere decir toda la ciudad?")
        kept.append(n)
    known = kept + [str(b) for b in p.get("buildings") or []]
    p["places"] = list(dict.fromkeys(
        kept + [name(m) for m in areas if not any(named_by(n, m) for n in known)]))
    if p.get("area_mode"):
        # the areas in the order they were said: "A in B" is a part of A
        order = {name(m): i for i, m in enumerate(areas)}
        p["places"].sort(key=lambda n: next((order[name(m)] for m in areas if named_by(n, m)), 99))

    if (f.subway or (s.subway and not _WIDEN.search(message))) and data and p.get("dataset") != "subway":
        p["subway_premises"] = True  # the compiler declines it where the records cannot say
    elif (f.subway or s.subway) and p.get("intent") == "forecast":
        return p, ("Forecasts are not made for the subway. I can count reported complaints in the subway "
                   "instead. Would that help?" if not es else
                   "No hay pronósticos para el metro. Puedo contar las denuncias en el metro. ¿Le sirve?")
    return p, None


def _read_cut(p: dict, f: Found, message: str, es: bool) -> str | None:
    """Records the areas to leave out in the plan, or returns the question to ask."""
    if p.get("intent") != "data" or any(m.kind != "area" or not m.keys for m in f.cut):
        return _cut_reply(_join([m.label for m in f.cut], es), es)
    if p.get("requires_graph_relationships"):
        return _cut_reply(_join([m.label for m in f.cut], es), es)
    said = {x for a in f.areas if (x := _one(a))}
    cuts = {x for m in f.cut if (x := _one(m))}
    if both := said & cuts:
        what = _join([label(k) for k in sorted(both, key=str)], es)
        return (f"Your question both asks for {what} and leaves it out. Which areas should I count?" if not es else
                f"La pregunta pide {what} y también lo deja fuera. ¿Qué zonas cuento?")
    if {("borough", b) for b in BOROUGHS} <= cuts:
        return ("That leaves out all five boroughs, so there is nothing left to count. Which areas should I count?" if not es else
                "Eso deja fuera los cinco boroughs. ¿Qué zonas cuento?")
    if len(said) > 1 and len(said) == len(f.areas) and {k[0] for k in said | cuts} == {"borough"}:
        p["cut_places"] = []  # "Queens and the Bronx, not Brooklyn": the list leaves it out already
        p["places"] = [n for n in p.get("places") or [] if not any(named_by(n, m) for m in f.cut)]
        return None
    for m in f.cut:
        k = _one(m)
        inside = [a for a in f.areas if (x := _one(a)) and k and (
            contains(x, k) or crosses(x, k) or x[0] != k[0] and "borough" not in (x[0], k[0]))]
        if f.areas and k and not inside:
            return (f"{m.label[0].upper() + m.label[1:]} is not part of {_join([a.label for a in f.areas])}. "
                    "Which area should I count?" if not es else
                    f"{m.label} no forma parte de {_join([a.label for a in f.areas], es)}. ¿Qué área cuento?")
    p["cut_places"] = list(dict.fromkeys(name(m) for m in f.cut))
    p["cut_within"] = named_kind(message) if not f.areas else None
    p["places"] = [n for n in p.get("places") or [] if not any(named_by(n, m) for m in f.cut)]
    return None


def names_range(message: str) -> bool:
    return any(_RANGE.search(m.text) for m in find(message).areas) or bool(re.search(
        r"\bbetween\s+\d+\s+and\s+\d+", message, re.IGNORECASE))


def needs_planner(message: str) -> bool:
    """The message limits or excludes something the code-only forecast readers do not know."""
    f = find(message)
    return bool(f.cut or f.cut_type or f.rest or f.subway or f.subway_cut or f.premises or f.regions)


# ── bordering areas ──────────────────────────────────────────────────────────────────────


def asks_borders(message: str) -> bool:
    return bool(_BORDER.search(message or ""))


def border_problem(message: str) -> str | None:
    """A bordering-area question no fixed query here answers."""
    if _FAR_BORDER.search(message or ""):
        return "I only have areas that share a border directly, not areas further away"
    return None


def includes_home(message: str) -> bool:
    """"How does the 75th compare with its neighbors?": the area itself is a row too."""
    return bool(_WITH_HOME.search(message or ""))


# ── follow-ups ───────────────────────────────────────────────────────────────────────────

_BARE_NUMBER = re.compile(
    rf"\bthe\s+(?P<a>{_ORD}(?:{_SEP}{_ORD})*)(?!\s*(?:of\b|street|st\b|ave|precinct|century|{_COUNCIL}))|"
    r"^\W*(?:and|what\s+about|how\s+about|same\s+for)?\s*(?:number\s+|#\s*)?(?P<b>\d{1,3})\W*$", re.IGNORECASE)
_ONLY_PART = re.compile(r"\b(?:only|just)\b", re.IGNORECASE)


_THAT_AREA = re.compile(r"\b(?:that|this|the\s+same)\s+(?:one\s+|same\s+)?(?P<k>precinct|borough|neighbou?rhood|(?:council\s+)?district)\b|"
                        r"\bes[ea]\s+(?P<e>comisar[ií]a|distrito|barrio)\b", re.IGNORECASE)
_AREA_KIND = {"p": "precinct", "b": "borough", "n": "neighborhood", "c": "council_district", "d": "council_district"}


def shown_area(previous: dict, top: dict | None, message: str, planned: list[str]) -> tuple[dict | None, str | None]:
    """(the area a ranking put first, when the message points at it; a question when it can't be told)."""
    m = _THAT_AREA.search(message)
    kind = _AREA_KIND[(m["k"] or m["e"])[0].lower()] if m and m["k"] else None
    ranked = [d for d in previous.get("dimensions") or [] if d in _KIND_WORD]
    if m and not m["k"]:
        kind = ranked[0] if ranked else None
    if kind and kind in ranked:
        if top and top.get("kind") == kind:
            return top, None
        return None, f"Which {kind.replace('_', ' ')} do you mean? Please name it."
    if not m and top and not find(message).areas and any(norm(n) == norm(top["name"]) for n in planned):
        return top, None  # "how many robberies there?", read by the planner as the one shown
    return None, None


_PLACES = r"(?:precincts|boroughs|neighbou?rhoods|(?:council\s+)?districts|areas|places|ones)"
_COUNT_WORD = {w: i for i, w in enumerate(["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"], 2)}
_ROW_WORD = {w: i for i, ws in enumerate(("first top 1st one", "second 2nd two", "third 3rd three", "fourth 4th four", "fifth 5th five", "sixth 6th six", "seventh 7th", "eighth 8th", "ninth 9th", "tenth 10th"), 1) for w in ws.split()} | \
    {"last": -1, "bottom": -1, "final": -1}
_NTH_ROW = "|".join(w for w in _ROW_WORD if w not in ("one", "two", "three", "four", "five", "six"))
_ROW = re.compile(rf"\b(?:the\s+|that\s+)?(?P<a>{_NTH_ROW})[\s-]+(?:one|place|highest|most|lowest|fewest|worst|ranked|(?:on|in)\s+(?:the|that|this|your)\s+list)\b|\bthe\s+(?P<b>{_NTH_ROW})\s*(?:\?|$|,)|"
                  rf"\b(?:number|no\.?|\#)\s*(?P<c>one|two|three|four|five|six|\d{{1,2}})\b(?=\W*(?:$|\?|in\b|on\b|have|had|do|did))", re.IGNORECASE)
_ROWS = re.compile(rf"\b(?:those|these|the\s+same|same|all)\s+(?:(?P<n>\d{{1,2}}|{'|'.join(_COUNT_WORD)})\s+)?(?:\w+\s+)?{_PLACES}\b|\b(?:those|these|all|the\s+same)\s+(?P<n2>\d{{1,2}}|{'|'.join(_COUNT_WORD)})\b(?!\s+(?:years?|months?|days?|weeks?))|"
                   r"\b(?:of|for|in|among|between|across)\s+(?:those|these)\b(?!\s+\w*(?:ies|crimes?|arrests?|complaints?|thefts?|murders?|assaults?|years?|months?|days?|dates?))|\b(?:which|highest|lowest|most|fewest|best|worst)\s+of\s+them\b|"
                   r"\b(?:how|what)\s+(?:did|do|about|were|are)\s+(?:those|these|they)\b(?=\s*(?:do|look|compare|rank|in\b|\?|$|for\b))", re.IGNORECASE)


def shown_rows(shown: dict | None, message: str) -> tuple[list[str] | None, str | None]:
    """(the areas of the last ranking or list that the message points at, a question when they can't
    be told). (None, None) when it points at none. The rows are the ones on the page, never a new ranking."""
    if not shown or find(message).areas:
        return None, None
    rows, kind = shown["names"], shown["kind"].replace("_", " ")
    many = _ROWS.search(message)
    if many:
        n = (many["n"] or many["n2"] or "").lower()
        if n and (_COUNT_WORD.get(n) or int(n)) != len(rows) or len(rows) > 6 or shown.get("more"):
            return None, f"Which {kind}s do you mean? Please name them, up to six."
        return (rows, None) if len(rows) > 1 else (None, None)
    m = _ROW.search(message)
    if m:
        w = (m["a"] or m["b"] or m["c"]).lower()
        n = _ROW_WORD.get(w) or int(w)
        if n > len(rows) or n == -1 and (len(rows) < 2 or shown.get("more")):
            return None, f"Which {kind} do you mean? Please name it."
        return [rows[n - 1] if n > 0 else rows[-1]], None
    return None, None


def follow_up(plan: dict, previous: dict, places: list[dict], changed: list[str],
              message: str) -> tuple[dict, list[str], str | None]:
    """The place and location part of a follow-up: what the message names replaces, narrows or
    joins the previous scope; what it does not mention stays. -> (plan, changed, question)"""
    p, f = dict(plan), find(message)
    wanted = [x for x in places if not x.get("cut")]
    had = [str(x.get("mentioned") or (x.get("primary") or {}).get("name") or "") for x in wanted] \
        or [n for n in previous.get("places") or [] if isinstance(n, str)]
    was = [k for x in wanted if (k := key_of(x.get("primary")))]
    changed = list(changed)

    def mark(word: str) -> None:
        if word not in changed:
            changed.append(word)

    areas = [m for m in f.areas if m not in qualifiers(message, f.areas)[0]]
    new = [name(m) for m in areas]
    keys = [k for m in areas if (k := _one(m))]
    if not areas and (b := _BARE_NUMBER.search(message)):
        kinds = {k[0] for k in was} & {"precinct", "council_district"}
        nums = _numbers(b["a"] or b["b"], next(iter(kinds), "precinct"))
        if len(kinds) != 1:
            return p, changed, f"Do you mean {_join([f'precinct {n}' for n in nums])}, or council district?"
        kind = kinds.pop()
        if any(not exists((kind, n)) for n in nums):
            return p, changed, f"There is no such {kind.replace('_', ' ')}. Which one do you mean?"
        keys = [(kind, n) for n in nums]
        new = [f"{_ordinal(n)} Precinct" if kind == "precinct" else f"Council District {n}" for n in nums]
    if new:
        # "Only the Manhattan part": the overlap with the previous area, not all of Manhattan.
        part = any(_ITS_PART.match(message[m.end:]) for m in areas) or (
            len(keys) == 1 == len(was) and _ONLY_PART.search(message) and crosses(keys[0], was[0]))
        if part:
            if len(was) != 1 or len(keys) != 1:
                return p, changed, "Which area do you want the part of? Please name both areas."
            if contains(keys[0], was[0]):
                part, new = False, had  # all of it lies there already
            elif keys[0][0] == "borough" and not crosses(keys[0], was[0]):
                return p, changed, f"{label(was[0])[0].upper() + label(was[0])[1:]} has no part in {label(keys[0])}. Which area do you mean?"
        if part:
            p["area_mode"], new = "within", [had[0], *new]
        elif _ADD.search(message) and not f.swapped:
            new = [h for h in had if h and not any(named_by(h, m) for m in areas)
                   and h not in new] + new
            p["area_mode"] = "together" if _TOGETHER.search(message) else "each"
        else:
            p["area_mode"] = joined(message, areas)
        p["places"], p["buildings"], p["cut_places"] = list(dict.fromkeys(new)), [], []
        mark("places")
    elif f.cut and all(m.kind == "area" for m in f.cut):
        cut_keys = [k for m in f.cut if (k := _one(m))]
        # leaving out the area just counted, or "every borough except ...": the rest of the city
        if set(cut_keys) >= set(was) or _EVERYWHERE.search(message):
            p["places"] = []
        mark("places")
    elif f.beside or f.citywide or (f.city and not f.regions and not f.landmarks):
        p["places"], p["buildings"], p["cut_places"], p["area_mode"] = [], [], [], "each"
        mark("places")
    elif (_TOGETHER.search(message) or re.search(r"\b(?:total|sum)\s+(?:for|of|across|in|from)\s+(?:the|those|these|all)\s+(?:two|three|four|five|six)\b", message, re.IGNORECASE)) and len(had) > 1:
        p["area_mode"] = "together"
        mark("places")
    if f.subway:
        p["subway_premises"] = True
        mark("subway")
    elif previous.get("subway_premises") and _WIDEN.search(message):
        p["subway_premises"] = False
        mark("subway")
    return p, changed, None


_THE_TWO = re.compile(r"\bcompare\s+(?:the\s+two|both|them|these\s+two|those\s+two)\b", re.IGNORECASE)


def earlier_two(message: str, planned: list[str], asked: list[str]) -> list[str]:
    """"Compare the two": the planner's areas, when there are two and the person named each of them
    in this conversation. Never areas only the planner thought of."""
    if not _THE_TWO.search(message) or find(message).areas or len(planned) != 2:
        return []
    keys = {k for q in asked for m in find(q).areas if (k := _one(m))}
    return list(planned) if all(any(_one(m) in keys for m in find(n).areas) for n in planned) else []


def missing_reference(plan: dict, previous_places: list[dict], message: str) -> tuple[list[dict], str | None]:
    """"How many were there?" with no area in the plan: (the previous areas to keep, or a
    question when the message points at an area nobody has named)."""
    if plan.get("places") or plan.get("buildings") or plan.get("cut_places") or plan.get("intent") != "data":
        return [], None
    f = find(message)
    if f.areas or f.cut or f.regions or f.landmarks or f.rest or f.city or f.citywide or not _THERE.search(message):
        return [], None
    if any(d in ("borough", "precinct", "neighborhood", "council_district") for d in plan.get("dimensions") or []) \
            and not re.search(r"\b(?:precinct|borough|district|neighbou?rhood|area)s?\s+there\b", message, re.IGNORECASE):
        return [], None  # "how many were there in each borough"
    m = re.search(r"\b(?:that|this|same)\s+(precinct|borough|neighbou?rhood|district)\b", message, re.IGNORECASE)
    kind = {"precinct": "precinct", "borough": "borough", "district": "council_district"}.get(
        m.group(1).lower(), "neighborhood") if m else None
    fits = [x for x in previous_places if (x.get("primary") or {}).get("area_type") == kind]
    if m and not fits:
        return [], f"Which {m.group(1).lower()} do you mean? Please name it, so I count the right one."
    return (fits or list(previous_places)), None


# ── after the query: what it covered ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Covered:
    """The places and locations of a compiled query, from the compiler's own record."""

    keys: frozenset = frozenset()
    cuts: frozenset = frozenset()
    mode: str = "each"
    city: bool = True
    subway: bool = False
    neighbors_of: Key | None = None

    @staticmethod
    def of(description: dict | None) -> Covered | None:
        d = description or {}
        if "area_keys" not in d:
            return None
        def keys(xs) -> frozenset:
            return frozenset((str(k), v) for k, v in xs or [])
        k = keys(d["area_keys"])
        home = d.get("neighbors_of")
        return Covered(k, keys(d.get("cut_keys")), d.get("area_mode") or "each",
                       bool(d.get("with_city")) or not k, bool((d.get("filters") or {}).get("subway_premises")),
                       (home[0], home[1]) if home else None)

    def as_dict(self) -> dict:
        return {"area_keys": sorted(map(list, self.keys), key=str), "cut_keys": sorted(map(list, self.cuts), key=str),
                "area_mode": self.mode, "with_city": self.city and bool(self.keys),
                "filters": {"subway_premises": self.subway},
                "neighbors_of": list(self.neighbors_of) if self.neighbors_of else None}


def gaps(message: str, places: list[dict], subway: bool, cov: Covered, carried: bool = False) -> list[str]:
    """What the question or the plan holds that the query did not cover (empty: the same scope)."""
    out: list[str] = []
    want = {k for x in places if not x.get("cut") and (k := key_of(x.get("primary")))}
    cut = {k for x in places if x.get("cut") and (k := key_of(x.get("primary")))}
    if cov.neighbors_of:
        if want != {cov.neighbors_of}:
            out.append("that area's neighbors")
    elif want != set(cov.keys):
        out += [label(k) for k in want ^ set(cov.keys)]
    if cut != set(cov.cuts):
        out += [f"leaving out {label(k)}" for k in cut ^ set(cov.cuts)]
    if subway != cov.subway:
        out.append("the subway")
    f = find(message)
    skip = [*qualifiers(message, f.areas)[0]]
    all_keys = set(cov.keys) | ({cov.neighbors_of} if cov.neighbors_of else set())
    named = [str(x.get("mentioned") or "") for x in places]
    for m in f.areas:
        if m not in skip and not m.keys & all_keys and not any(named_by(n, m) for n in named):
            out.append(m.label)
    for m in f.cut:
        listed = {k[0] for k in cov.keys} == {"borough"} == {k[0] for k in m.keys} and not m.keys & cov.keys
        if m.kind == "area" and m.keys and not listed and not m.keys & set(cov.cuts) and not m.keys <= _not_residential():
            out.append(f"leaving out {m.label}")  # (the other boroughs, each named, leave it out too)
    if not carried and not f.areas and (f.citywide or f.city) and cov.keys and not want:
        out.append("the whole city")
    return list(dict.fromkeys(out))


def check_turn(state: dict) -> list[str]:
    """The last check before any figure is shown: the query's own record against the question."""
    if state.get("language") != "sql" or state.get("outcome") != "answered" or \
            state.get("route") not in ("compiled", "graph"):
        return []
    cov = Covered.of(state.get("description"))
    if cov is None:
        return ["the requested place"]
    plan = state.get("plan") or {}
    subway = bool(plan.get("subway_premises")) or plan.get("dataset") == "subway"
    message = state.get("message") or ""
    for gone in state.get("let_go") or []:  # "swap Brooklyn for the Bronx": Brooklyn is not asked for
        message = re.sub(rf"\b{re.escape(gone)}\b", "it", message, flags=re.IGNORECASE)
    return gaps(message, state.get("places") or [], subway, cov, carried=True)


_FIGURE = re.compile(r"\d")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z¿¡\"“*-])|\n+")
_SUBWAY_SAID = re.compile(r"\bsubway|\bmetro\b|\bunderground\b|\btransit\b", re.IGNORECASE)
_AS_A_WHOLE = re.compile(r"^\W*(?:as\s+a\s+whole|overall|in\s+(?:total|all|its\s+entirety)|borough[\s-]?wide)\b",
                         re.IGNORECASE)
_WHOLE_BEFORE = re.compile(r"\b(?:all\s+of|the\s+(?:whole|entire)(?:\s+(?:borough|area))?\s+of|across(?:\s+all\s+of)?|"
                           r"throughout|(?:the\s+)?(?:whole|entire))\s+(?:the\s+)?$", re.IGNORECASE)
_CITY_SAID = re.compile(r"\b(?:nyc|new\s+york\s+city|the\s+city|city[\s-]?wide|new\s+york)\b(?!['’]s)", re.IGNORECASE)


def _row_keys(rows: list[dict]) -> set[Key]:
    """Areas that label a row of the result, so an answer may name them."""
    out: set[Key] = set()
    for r in rows:
        for c in ("area", "borough", "precinct", "neighborhood", "council_district", "area_name", "station_complex"):
            v = r.get(c)
            if v is None:
                continue
            if c == "precinct" and str(v).isdigit():
                out.add(("precinct", int(v)))
            elif c == "council_district" and str(v).isdigit():
                out.add(("council_district", int(v)))
            else:
                out |= {k for m in _raw_mentions(str(v)) for k in m.keys}
    return out


def answer_problems(answer: str, ev) -> list[str]:
    """Places and locations the answer names that its query does not cover. The question is not
    evidence: naming the 14th Precinct in it does not make a citywide count the precinct's."""
    cov = Covered.of(ev.scope)
    if cov is None:
        return []
    out: list[str] = []
    keys, rows = set(cov.keys), _row_keys(ev.rows)
    home = {cov.neighbors_of} if cov.neighbors_of else set()
    said = find(answer)
    for m in [*said.areas, *said.swapped, *said.beside]:
        if m.keys & (keys | rows | home) or (cov.cuts and m.keys & set(cov.cuts)):
            continue
        if any(contains(p, k) or crosses(p, k) for p in m.keys for k in keys | rows | home):
            continue  # "the 75th Precinct in Brooklyn"; checked sentence by sentence below
        out.append(f"mentions {m.label}, which the query does not cover")
    for m in said.cut:
        if m.kind == "area" and m.keys and not m.keys & set(cov.cuts) and not m.keys <= _not_residential():
            out.append(f"says {m.label} was left out, but the query did not leave it out")
    subway_rows = any("subway" in str(v).lower() for r in ev.rows for v in r.values())
    figures = bool(_FIGURE.search(answer))
    if _SUBWAY_SAID.search(answer) and not cov.subway and not subway_rows and said.subway:
        out.append("mentions the subway, but the query covers all locations")
    if cov.subway and figures and not _SUBWAY_SAID.search(answer):
        out.append("mentions no subway limit, but every figure is for the subway only")
    if cov.cuts and figures and not all(any(k in m.keys for m in [*said.cut, *said.areas]) for k in cov.cuts):
        out.append("does not say which area was left out")
    pooled = keys if len(keys) > 1 and cov.mode in ("together", "within") else set()
    for s in _SENTENCE.split(answer):
        if not _FIGURE.search(s):
            continue
        here = find(s)
        direct = [m for m in here.areas if m.keys & (keys | rows | home)]
        if keys and not cov.city and not direct and (here.citywide or _CITY_SAID.search(s)):
            out.append("gives a citywide figure, but the query covers one area")
        for m in here.areas:
            if m.keys & (keys | rows | home):
                continue
            whole = _AS_A_WHOLE.match(s[m.end:]) or _WHOLE_BEFORE.search(s[:m.start])
            if whole or not direct:
                out.append(f"gives a figure for {m.label}, but the query covers only part of it")
        if pooled:
            got = {k for m in here.areas for k in m.keys & pooled}
            if got and got != pooled:
                out.append("names one area for a figure that " + (
                    "adds several together" if cov.mode == "together" else "covers only the part in both"))
    return list(dict.fromkeys(out))


LIMIT_KEYS = ("law_category", "completed", "age_group", "sex", "role")
_AGE_WORDS = {"<18": "under 18", "65+": "65 and over"}
_LIMIT_SAID = {
    ("completed", False): r"\battempt", ("completed", True): r"\bcompleted\b",
    ("sex", "Female"): r"\b(?:wom[ae]n|females?|girls?)\b", ("sex", "Male"): r"\b(?:m[ae]n|males?|boys?)\b",
    ("age_group", "<18"): r"\b(?:under|younger\s+than|below)\s+(?:18|the\s+age\s+of\s+18)\b|<\s?18|\bminors?\b|\bjuvenile|\bteen",
    ("age_group", "65+"): r"\b65\b", ("age_group", "18-24"): r"\b18\b.{1,8}\b24\b",
    ("age_group", "25-44"): r"\b25\b.{1,8}\b44\b", ("age_group", "45-64"): r"\b45\b.{1,8}\b64\b",
    ("law_category", "Felony"): r"\bfelon", ("law_category", "Misdemeanor"): r"\bmisdemeanou?r",
    ("law_category", "Violation"): r"\bviolation", ("role", "suspect"): r"\bsuspect",
}


def limit_words(limits: dict) -> list[str]:
    """The limits of a figure in plain words, for the header of a code-built answer."""
    words = {("completed", False): "attempted crimes", ("completed", True): "completed crimes",
             ("sex", "Female"): "women and girls", ("sex", "Male"): "men and boys",
             ("law_category", "Felony"): "felonies", ("law_category", "Misdemeanor"): "misdemeanors",
             ("law_category", "Violation"): "violations"}
    return [words.get((k, v)) or (f"ages {_AGE_WORDS.get(v, v)}" if k == "age_group" else f"{v}s")
            for k, v in limits.items() if v is not None]


def unsaid_limits(answer: str, limits: dict) -> list[str]:
    """A figure for women, minors or attempted crimes only must be called that."""
    if not limits or not _FIGURE.search(answer) or spanish(answer):
        return []
    return [f"does not say the figures cover only {limit_words({k: v})[0]}" for k, v in limits.items()
            if (rx := _LIMIT_SAID.get((k, v))) and not re.search(rx, answer, re.IGNORECASE)]


def replayable(message: str, last: dict) -> bool:
    """A stored answer may be replayed only if its own query covers what this message asks."""
    cov = Covered.of((last or {}).get("covers"))
    if cov is None:
        return not find(message).names_scope and not asks_borders(message)
    f = find(message)
    if f.cut_type or f.subway_cut or f.premises or f.rest or f.near or f.transit or f.subway_near:
        return False
    places = list(last.get("places") or [])
    subway = bool((last.get("semantic") or {}).get("subway_premises")) or \
        (last.get("semantic") or {}).get("dataset") == "subway"
    if f.subway and not cov.subway:
        return False
    if f.areas and not cov.keys and not cov.neighbors_of:
        return False
    return not gaps(message, places, subway, cov)
