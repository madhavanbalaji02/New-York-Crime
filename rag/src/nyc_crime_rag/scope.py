"""Scope preservation: an answer covers exactly the places and locations the question named.

The rule: the question says what was asked; only the query that ran says what was covered; an
answer may name only what was covered. Everything here is code, no model.

* `find()` reads the constraints from the user's own words: precincts, council districts,
  boroughs, neighborhoods, the subway, exclusions, "citywide", and kinds of place the service
  cannot filter by (bars, parks, one station, part of a borough, ZIP codes ...).
* `reconcile()` compares them with the planner's plan before any query. A dropped area with one
  meaning is put back (the resolver then looks it up or asks); anything that cannot be met
  becomes a question. Nothing is widened silently.
* `executed_sql()` / `executed_cypher()` read what a query really covers from its text: every
  scan of a data table, with the area and subway filters that apply to it. A plan, or a
  description of a query, is not evidence of what ran.
* `check_turn()` compares the two for every route before an answer is written, and
  `answer_problems()` compares the written answer with the query and its rows.

SCOPE_CHECK=off turns the whole module off (a rollback switch, see deploy/RUNBOOK.md).
"""

from __future__ import annotations

import csv
import itertools
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp

Key = tuple[str, object]  # ("precinct", 14), ("borough", "Queens"), ("neighborhood", "QN0103")
HERE = Path(__file__).parent
SUBWAY = "TRANSIT - NYC SUBWAY"
BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")
_PREFIX = {"MN": "Manhattan", "BX": "Bronx", "BK": "Brooklyn", "QN": "Queens",
           "SI": "Staten Island"}


def enabled() -> bool:
    return os.environ.get("SCOPE_CHECK", "on").strip().lower() not in ("off", "0", "false", "no")


# ── areas ────────────────────────────────────────────────────────────────────────────────

# Council districts that cross a borough line belong to both.
_COUNCIL_BOROUGHS = [(1, 7, ("Manhattan",)), (8, 8, ("Manhattan", "Bronx")),
                     (9, 10, ("Manhattan",)), (11, 18, ("Bronx",)), (19, 32, ("Queens",)),
                     (33, 48, ("Brooklyn",)), (34, 34, ("Queens",)), (49, 51, ("Staten Island",)),
                     (50, 50, ("Brooklyn",))]


def boroughs_of(key: Key) -> set[str]:
    """The borough(s) an area lies in."""
    kind, v = key
    if kind == "borough":
        return {str(v)}
    if kind == "neighborhood":
        return {_PREFIX.get(str(v)[:2], "")}
    n = int(v)
    if kind == "precinct":
        return {"Manhattan" if n <= 34 else "Bronx" if n <= 52 else "Brooklyn" if n <= 94
                else "Queens" if n <= 116 else "Staten Island"}
    return {b for lo, hi, names in _COUNCIL_BOROUGHS if lo <= n <= hi for b in names}


def contains(parent: Key, child: Key) -> bool:
    return parent[0] == "borough" and child != parent and parent[1] in boroughs_of(child)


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
_SEP = r"\s*(?:,\s*(?:and\s+|or\s+)?|/|&|\band\b|\bor\b|\by\b|\bvs\.?|\bversus\b|\bto\b)\s*(?:the\s+)?"
_PCT = r"(?:police\s+)?(?:precincts?|precintos?|comisar[ií]as?|pcts?\.?)"
_COUNCIL = (r"(?:(?:city\s+)?council(?:\s+districts?)?|\bcds?|distritos?\s+(?:del\s+consejo|"
            r"municipal(?:es)?|concejal(?:es)?))")
_PRECINCTS = re.compile(
    rf"\b(?:(?P<a>{_ORD}(?:{_SEP}{_ORD})*)\s+{_PCT}\b|(?P<b>\d{{1,3}})\s+(?:precinct|pct)\b|"
    rf"{_PCT}\s*(?:numbers?\s*|no\.?\s*|nums?\.?\s*|#\s*)?(?P<c>\d{{1,3}}(?!\d)(?:st|nd|rd|th)?"
    rf"(?:{_SEP}#?\d{{1,3}}\b(?!\s*(?:%|others?\b|more\b|years?\b|months?\b|weeks?\b|days?\b)))*)|(?P<d>{_word_rx()})\s+precinct\b)", re.IGNORECASE)
_NAMED_PCT = re.compile(rf"\b(?P<a>{'|'.join(k.replace(' ', r'\s+') for k in NAMED_PRECINCTS)})\s+"
                        rf"(?:police\s+)?{_PCT}\b", re.IGNORECASE)
_COUNCILS = re.compile(
    rf"\b(?:{_COUNCIL}\s*(?:numbers?\s*|no\.?\s*|#\s*)?(?P<a>\d{{1,2}}(?!\d)(?:{_SEP}#?\d{{1,2}}\b)*)|"
    rf"(?P<b>{_ORD}(?:{_SEP}{_ORD})*)\s+(?:city\s+)?council\s+districts?\b)", re.IGNORECASE)
_NTA = re.compile(r"\b(?:MN|BX|BK|QN|SI)\d{4}\b", re.IGNORECASE)
_BOROUGH = re.compile(
    r"\b(?:(?P<Manhattan>manhattan|new\s+york\s+county)|(?P<Bronx>(?:the\s+)?bronx(?:\s+county)?)|"
    r"(?P<Brooklyn>brooklyn|kings\s+county)|(?P<Queens>queens(?:\s+county)?)|"
    r"(?P<Staten>staten\s+island|richmond\s+county))\b", re.IGNORECASE)
_BOROUGH_ABBR = re.compile(r"\b(?:(?P<Brooklyn>BK)|(?P<Bronx>BX)|(?P<Queens>QNS))\b")
# Areas the data is not published by, or that have no exact boundary here.
_REGION = re.compile(
    r"\b(?:(?:north(?:ern)?|south(?:ern)?|east(?:ern)?|west(?:ern)?|upper|lower|central|downtown|"
    r"uptown|outer|inner|(?:north|south)[\s-]?(?:east|west)(?:ern)?)\s+(?:part\s+of\s+)?(?:the\s+)?"
    r"(?:manhattan|bronx|brooklyn|queens|staten\s+island)|outer\s+boroughs?|"
    r"(?:community|school|congressional|assembly|senate|police|fire|transit|business\s+improvement)"
    r"\s+(?:boards?|districts?)(?:\s*#?\s*\d{1,3})?|patrol\s+boroughs?(?:\s+\w+){0,3}|"
    r"(?:police\s+service\s+area|psa)\s*#?\s*\d+|"
    r"zip\s*(?:codes?)?\s*#?\s*\d{5}|(?<=\bin )1[01]\d{3}(?=\s*(?:[?.,;]|$|in\b|during\b|last\b|from\b)))",
    re.IGNORECASE)
_BARE_DISTRICT = re.compile(r"\bdistricts?\s*#?\s*\d{1,2}\b", re.IGNORECASE)
_STREET = (r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Parkway|Pkwy|Expressway|Bridge|Tunnel|"
           r"Zoo|College|University|Museum|Library|Mall|Terminal|Hospital|Courthouse|Highway|Station|"
           r"Drive|Turnpike|Lane|Plaza)")
_LANDMARK = re.compile(
    rf"\b(?:\d+\s+)?(?:[A-Z][\w.'’-]*\s+|\d+(?:st|nd|rd|th)\s+){{1,4}}{_STREET}\b\.?|"
    rf"\b\d+(?:st|nd|rd|th)\s+(?:(?i:street|st|avenue|ave))\b")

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
                   r"brooklyn|queens|staten\s+island)|(?:the\s+)?other\s+(?:\w+\s+)?(?:boroughs?|"
                   r"precincts?|neighbou?rhoods?|districts?|areas?)|elsewhere\s+in\s+(?:the\s+)?(?:city|nyc))\b",
                   re.IGNORECASE)
_OTHERS_ONLY = re.compile(r"^\W*(?:and|what\s+about|how\s+about)?\s*the\s+others?\W*$", re.IGNORECASE)

# ── exclusions ───────────────────────────────────────────────────────────────────────────

_FILL = (r"(?:(?:for|those|these|the|ones|any|anything|crimes?|complaints?|incidents?|robberies|in|at|"
         r"on|of|from|reported|that|which|happened|occurred|were|are|took|place|all|inside|de|en|el|la|"
         r"los|las|del|area|borough|borough\s+of)\s+){0,6}")
_CUT = re.compile(
    r"(?:\b(?P<swap>instead\s+of|rather\s+than|not|en\s+vez\s+de)|\b(?:except(?:ing)?|exclud(?:e|es|ing)|"
    r"excl\.?|other\s+than|outside(?:\s+of)?|besides|apart\s+from|aside\s+from|without|minus|"
    r"leaving\s+out|leave\s+out|ignor(?:e|ing)|omit(?:ting)?|(?:any|every)where\s+but|all\s+but|"
    r"but\s+not|no\s+longer|not\s+(?:in|from|including|counting|inside|just|only|on)|isn['’]t\s+in|"
    r"aren['’]t\s+in|weren['’]t\s+in|wasn['’]t\s+in|excepto|salvo|fuera\s+de|sin(?:\s+contar)?|"
    r"menos\s+en))\s+" + _FILL + r"$|\bnon[\s-]$", re.IGNORECASE)
# "exclude parks, cemeteries, airports, Rikers Island": the list may start with other words.
_CUT_LIST = re.compile(r"\b(?:exclud(?:e|es|ing)|except(?:ing)?|leav(?:e|ing)\s+out|omit(?:ting)?|"
                       r"excepto|salvo)\s+(?:[\w\s'-]{1,40},\s*)+(?:(?:and|or|y)\s+)?(?:the\s+)?$",
                       re.IGNORECASE)
_CUT_AFTER = re.compile(r"^\s*(?:is\s+|are\s+)?(?:excluded|removed|left\s+out|not\s+(?:included|counted)|"
                        r"aside|excluid[oa]s?)\b", re.IGNORECASE)
_JOIN = re.compile(r"^\s*(?:,|and|or|nor|&|/|,\s*(?:and|or)|y|o)\s*(?:in\s+|from\s+)?(?:the\s+)?$",
                   re.IGNORECASE)
_ABOVE = re.compile(r"\babove[\s-]?ground\b|\bstreet[\s-]level\b", re.IGNORECASE)
_PREP = re.compile(r"(?:\b(?:in|near|around|from|for|of|at|within|inside|outside|across|and|or|vs\.?|"
                   r"versus|than|to|with|except|excluding|en|de)|[,/&])\s+(?:the\s+)?$", re.IGNORECASE)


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


@dataclass
class Found:
    areas: list[Mention] = field(default_factory=list)
    cut: list[Mention] = field(default_factory=list)
    swapped: list[Mention] = field(default_factory=list)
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
        return bool(self.areas or self.cut or self.regions or self.subway or self.subway_cut
                    or self.premises or self.rest or self.transit or self.subway_near)


def _numbers(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", s)]


def _raw_mentions(text: str) -> list[Mention]:
    got: list[Mention] = []

    def add(m: re.Match, kind: str, keys) -> None:
        got.append(Mention(m.group(0).strip(), kind, frozenset(keys), m.start(), m.end()))

    for m in _PRECINCTS.finditer(text):
        nums = _numbers(m["a"] or m["b"] or m["c"] or "")
        if m["d"]:
            words = " ".join(re.split(r"[\s-]+", m["d"].lower()))
            if words in ("first", "second", "third") and not m["d"][0].isupper():
                continue  # "the first precinct to ..."
            nums = [_number_words()[words]]
        for n in nums:
            if 1 <= n <= 123:
                add(m, "area", [("precinct", n)])
    for m in _NAMED_PCT.finditer(text):  # "Midtown South" alone may be the neighborhood; this can't
        add(m, "area", [("precinct", NAMED_PRECINCTS[norm(m["a"])])])
    for m in _COUNCILS.finditer(text):
        for n in _numbers(m["a"] or m["b"]):
            if 1 <= n <= 51:
                add(m, "area", [("council_district", n)])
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


def find(text: str) -> Found:
    """The place and location constraints in one message, in the user's own words."""
    text = text or ""
    f = Found()
    mentions, previous = [], None
    for m in _raw_mentions(text):
        before = text[:m.start]
        cut = ""
        c = _CUT.search(before)
        if c:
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
        else:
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
    f.transit = bool(_TRANSIT.search(rest)) and not (f.subway or f.subway_cut)
    for m in _PREMISES.finditer(rest):
        f.premises.append((m["a"] or m["b"] or m["c"]).lower())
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


# ── before the query: question against plan ──────────────────────────────────────────────

_NYC = re.compile(r"^\s*(?:the\s+)?(?:nyc|new\s+york(?:\s+city)?(?:,?\s*ny)?|city|city[\s-]?wide|"
                  r"whole\s+city|entire\s+city|all\s+(?:five\s+)?boroughs)\s*$", re.IGNORECASE)
_NO_SUBWAY = {"arrests": "arrest records", "shootings": "shooting records",
              "demographics": "victim and suspect profiles", "compstat": "weekly CompStat figures",
              "forecast": "forecasts"}
_SHARE_OF_CITY = re.compile(r"\b(?:share|percent(?:age)?|proportion|fraction|%)\b.{0,40}\b(?:city|nyc|"
                            r"new\s+york|citywide)", re.IGNORECASE)
_THERE = re.compile(r"\b(?:there|that\s+(?:area|precinct|borough|neighbou?rhood|district|place)|this\s+"
                    r"(?:area|precinct|borough|neighbou?rhood|district)|(?:the\s+)?same\s+(?:area|place|"
                    r"precinct|borough|neighbou?rhood|district)|of\s+(?:those|these|them)|those|allí|ahí)\b",
                    re.IGNORECASE)
_ADD = re.compile(r"\b(?:add|also|plus|as\s+well|too|compare[ds]?|vs\.?|versus|against|along\s+with|"
                  r"together\s+with|both|include|también)\b", re.IGNORECASE)
_WIDEN = re.compile(r"\b(?:not\s+(?:just|only)|all\s+locations|every\s+location|anywhere|"
                    r"any\s+location|everywhere)\b", re.IGNORECASE)


def _left_out_already(plan: dict, f: Found) -> bool:
    """A rate ranking of neighborhoods leaves out parks, cemeteries, airports and Rikers Island
    by itself, so asking for that is met, not a limit the query lacks."""
    return (plan.get("metric") == "rate_per_100k" and "neighborhood" in (plan.get("dimensions") or [])
            and all(m.keys and m.keys <= _not_residential() for m in f.cut))


def reconcile(plan: dict, message: str) -> tuple[dict, str | None]:
    """(plan with the constraints the planner dropped put back, or a question to ask)."""
    if not enabled():
        return plan, None
    p, es = dict(plan), spanish(message)
    f = find(message)
    s = find(p.get("standalone_question") or "")
    names = [n for n in p.get("places") or [] if isinstance(n, str) and n.strip()
             and not _NYC.match(n)]
    known = names + [str(b) for b in p.get("buildings") or []]

    if f.cut and not _left_out_already(p, f):
        return p, _cut_reply(_join([m.label for m in f.cut], es), es)
    if f.rest:
        return p, ("Which boroughs, precincts or neighborhoods do you mean? Please name them: I can't "
                   "work out \"the others\" safely." if not es else
                   "¿Qué distritos, comisarías o barrios quiere decir? Nómbrelos, por favor.")
    if f.subway_cut and not (_WIDEN.search(message) and not f.subway):
        return p, _cut_reply("el metro" if es else "the subway", es)
    if p.get("intent") != "visit":
        if f.premises and not all(any(k in norm(b) for b in known) for k in f.premises):
            return p, _premises_reply(f.premises[0], es)
        if f.transit or f.subway_near:
            return p, _premises_reply("cerca del metro o transporte público" if es else
                                      "near the subway" if f.subway_near else "all public transit", es)
    for m in [*f.regions, *f.landmarks]:
        if not any(named_by(n, m) for n in known):
            return p, (f"No tengo cifras exactas para \"{m.text}\". ¿Puede dar un barrio, un número de "
                       "comisaría (precinct), un distrito del consejo o un borough?" if es else
                       f"I don't have exact figures for \"{m.text}\". Could you give a neighborhood, a "
                       "precinct number, a council district or a borough?")
        # The planner kept only the borough ("Manhattan" for "northern Manhattan"): too wide.
        wide = [n for n in known if named_by(n, m) and norm(n) != norm(m.text)
                and _BOROUGH.fullmatch(n.strip())]
        if m.kind == "region" and wide:
            return p, (f"I can't give figures for part of a borough (\"{m.text}\"). Name the "
                       "neighborhoods or precincts, or ask for the whole borough." if not es else
                       f"No puedo dar cifras para parte de un borough (\"{m.text}\"). Nombre los "
                       "barrios o comisarías, o pida el borough completo.")

    # areas: the user's own words first; the planner's rewrite when they name none ("there")
    text, areas = message, f.areas
    if not areas and not f.citywide:
        text, areas = p.get("standalone_question") or "", s.areas
    if areas and (f.citywide or (f.city and _SHARE_OF_CITY.search(message))):
        return p, ("I can't put an area beside the citywide figure in one answer yet. Should I give "
                   f"{_join([m.label for m in areas])}, or the whole city?" if not es else
                   "Todavía no puedo comparar un área con toda la ciudad en una respuesta. ¿Cuál "
                   "quiere primero?")
    ok, bad = qualifiers(text, areas)
    if bad:
        inner = next(a for a in areas if a.end <= bad[0].start and a not in bad)
        return p, (f"{inner.label[0].upper() + inner.label[1:]} is not in {bad[0].label}. Which one do "
                   "you mean?" if not es else
                   f"{inner.label} no está en {bad[0].label}. ¿Cuál quiere decir?")
    if f.citywide and not areas:
        names = []
    areas = [m for m in areas if m not in ok]
    drop = {next(iter(m.keys))[1] for m in [*ok, *f.swapped] if len(m.keys) == 1
            and next(iter(m.keys))[0] == "borough"}
    kept = []
    for n in names:
        if any(named_by(n, m) for m in areas):
            kept.append(n)
            continue
        b = _BOROUGH.fullmatch(n.strip())
        if b and (next(k for k, v in b.groupdict().items() if v).replace("Staten", "Staten Island")
                  in drop or any(_tokens_in(norm(n), norm(m.text)) for m in areas)):
            continue  # a qualifier, a replaced area, or a borough left over from a longer name
        if any(named_by(n, m) for m in f.swapped):
            continue
        kept.append(n)
    known = kept + [str(b) for b in p.get("buildings") or []]
    p["places"] = kept + [name(m) for m in areas if not any(named_by(n, m) for n in known)]

    if (f.subway or (s.subway and not _WIDEN.search(message))) and p.get("intent") != "visit":
        ds = "forecast" if p.get("intent") == "forecast" else p.get("dataset") or "complaints"
        if p.get("metric") == "arrests_per_100_complaints":
            ds = "arrests"
        if ds in _NO_SUBWAY:
            return p, (f"The {_NO_SUBWAY[ds]} here don't say what happened in the subway, so I can't "
                       "limit them to it. I can count reported complaints in the subway instead. "
                       "Would that help?" if not es else
                       "Esos datos no indican qué ocurrió en el metro. Puedo contar las denuncias en el "
                       "metro. ¿Le sirve?")
        if ds == "complaints":
            p["subway_premises"] = True
    return p, None


def needs_planner(message: str) -> bool:
    """The message limits or excludes something the code-only forecast readers do not know."""
    f = find(message)
    return enabled() and bool(f.cut or f.rest or f.subway or f.subway_cut or f.premises or f.regions)


def follow_up(plan: dict, previous: dict, places: list[dict], changed: list[str],
              message: str) -> tuple[dict, list[str]]:
    """The place and location part of a follow-up: what the message names replaces or joins the
    previous scope; what it does not mention stays."""
    if not enabled():
        return plan, changed
    p, f = dict(plan), find(message)
    had = [str(x.get("mentioned") or (x.get("primary") or {}).get("name") or "") for x in places] \
        or [n for n in previous.get("places") or [] if isinstance(n, str)]
    if f.areas:
        ok, _bad = qualifiers(message, f.areas)
        new = [name(m) for m in f.areas if m not in ok]
        if _ADD.search(message) and not f.swapped:
            new = [h for h in had if h and not any(named_by(h, m) for m in f.areas)] + new
        p["places"], p["buildings"] = list(dict.fromkeys(new)), []
        changed = [*changed, *(["places"] if "places" not in changed else [])]
    elif f.citywide or (f.city and not f.regions and not f.landmarks):
        p["places"], p["buildings"] = [], []
        changed = [*changed, *(["places"] if "places" not in changed else [])]
    if f.subway:
        p["subway_premises"] = True
        changed = [*changed, "subway"]
    elif previous.get("subway_premises") and _WIDEN.search(message):
        p["subway_premises"] = False
        changed = [*changed, "subway"]
    return p, changed


def missing_reference(plan: dict, previous_places: list[dict], message: str) -> tuple[list[dict], str | None]:
    """"How many were there?" with no area in the plan: (the previous areas to keep, or a
    question when the message points at an area nobody has named)."""
    if not enabled() or plan.get("places") or plan.get("buildings") or plan.get("intent") != "data":
        return [], None
    f = find(message)
    if f.areas or f.cut or f.regions or f.landmarks or f.rest or f.city or f.citywide or not _THERE.search(message):
        return [], None
    m = re.search(r"\b(?:that|this|same)\s+(precinct|borough|neighbou?rhood|district)\b", message, re.IGNORECASE)
    kind = {"precinct": "precinct", "borough": "borough", "district": "council_district"}.get(
        m.group(1).lower(), "neighborhood") if m else None
    fits = [x for x in previous_places if (x.get("primary") or {}).get("area_type") == kind]
    if m and not fits:
        return [], f"Which {m.group(1).lower()} do you mean? Please name it, so I count the right one."
    return (fits or list(previous_places)), None


# ── what a query covers ──────────────────────────────────────────────────────────────────

# Tables of names and population. Any other table is data, so its scans must be limited.
_LOOKUPS = {"precinct_names", "neighborhood_names", "council_district_names", ""}
_COLUMNS = {"precinct": "precinct", "precinct_id": "precinct", "precinct_name": "precinct",
            "borough": "borough", "nta_code": "neighborhood", "nta_name": "neighborhood",
            "council_district": "council_district", "council_district_id": "council_district",
            "council_district_name": "council_district", "premises": "premises",
            "area_id": "area_id", "area_type": "area_type"}


@dataclass
class Scan:
    """One read of a data table, with the area and location filters that always apply to it."""

    table: str
    limits: dict[str, frozenset] = field(default_factory=dict)
    cut: bool = False  # an area or location is excluded (NOT, <>)
    grouped: bool = False  # the area is a column of the result

    def area_keys(self) -> set[Key]:
        return {(k, v) for k, vs in self.limits.items() if k != "premises" for v in vs}

    @property
    def subway(self) -> bool:
        return self.table == "subway_station_stats" or self.limits.get("premises") == {SUBWAY}


@dataclass
class Executed:
    scans: list[Scan] = field(default_factory=list)
    readable: bool = True

    @property
    def citywide(self) -> bool:
        return any(not s.area_keys() for s in self.scans)

    def area_keys(self) -> set[Key]:
        return {k for s in self.scans for k in s.area_keys()}

    @property
    def subway(self) -> bool:
        return bool(self.scans) and all(s.subway for s in self.scans)

    @property
    def pooled(self) -> set[Key]:
        """Several areas added into one figure."""
        for s in self.scans:
            for k, vs in s.limits.items():
                if k != "premises" and len(vs) > 1 and not s.grouped:
                    return {(k, v) for v in vs}
        return set()

    def describe(self) -> str:
        if not self.scans or self.citywide:
            return "citywide records"
        return _join(sorted(label(k) for k in self.area_keys()))


def _bound(sql: str, params: dict | None) -> str:
    """The SQL with bound values written in, for reading only (never run)."""
    def lit(v) -> str:
        if isinstance(v, bool | int | float):
            return str(v)
        if isinstance(v, list | tuple):
            return "ARRAY[" + ", ".join(lit(x) for x in v) + "]"
        return "'" + str(v).replace("'", "''") + "'"
    return re.sub(r"%\((\w+)\)s", lambda m: lit((params or {}).get(m.group(1), "")), sql)


def _column(node) -> str | None:
    while isinstance(node, exp.Cast | exp.Paren | exp.Upper | exp.Lower | exp.Trim):
        node = node.this
    return _COLUMNS.get(node.name.lower()) if isinstance(node, exp.Column) else None


def _column_name(node) -> str:
    c = node.find(exp.Column) if node is not None else None
    return c.name.lower() if c is not None else ""


def _values(node) -> list[str] | None:
    while isinstance(node, exp.Paren | exp.Cast):
        node = node.this
    if isinstance(node, exp.Literal):
        return [node.this]
    if isinstance(node, exp.Any):
        return _values(node.this)
    if isinstance(node, exp.Array | exp.Tuple):
        out: list[str] = []
        for e in node.expressions:
            v = _values(e)
            if v is None:
                return None
            out += v
        return out
    return None


def _key_values(kind: str, column: str, values: list[str], like: bool) -> set | None:
    """Filter values -> area ids. None: not an exact set of areas."""
    out: set = set()
    for v in values:
        if like and not v.strip("%"):
            return None
        bare = v.strip("%") if like else v
        if kind == "premises":
            if v == SUBWAY or (like and "SUBWAY" in v.upper()):
                out.add(SUBWAY)
            else:
                out.add(v)
        elif kind == "borough":
            hit = [b for b in BOROUGHS if b.lower() == bare.lower()]
            if not hit:
                return None
            out.add(hit[0])
        elif kind == "neighborhood":
            if column == "nta_code":
                if like:
                    return None
                out.add(v)
            else:
                hits = {c for c, n in hoods().items() if
                        (bare.lower() in n.lower() if like else n.lower() == v.lower())}
                if not hits:
                    return None
                out |= hits
        else:
            n = _numbers(bare)
            if len(n) == 1 and not (like and column.endswith("_name") and v.startswith("%")):
                out.add(n[0])
            elif kind == "precinct" and norm(bare).removesuffix(" precinct") in NAMED_PRECINCTS:
                out.add(NAMED_PRECINCTS[norm(bare).removesuffix(" precinct")])
            else:
                return None
    return out or None


def _conjuncts(node) -> list:
    if node is None:
        return []
    if isinstance(node, exp.Where | exp.Having | exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    return [node]


def _limit(node) -> tuple[str, set] | str | None:
    """One condition -> (kind, ids it limits to), "cut" for an exclusion, or None."""
    if isinstance(node, exp.Paren):
        return _limit(node.this)
    if isinstance(node, exp.Or):
        a, b = _limit(node.left), _limit(node.right)
        if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0]:
            return a[0], a[1] | b[1]
        return None
    if isinstance(node, exp.Not | exp.NEQ):
        named = any(_column(c) in ("precinct", "borough", "neighborhood", "council_district", "premises")
                    for c in node.find_all(exp.Column))
        return "cut" if named and node.find(exp.Literal) else None
    if isinstance(node, exp.EQ | exp.Like | exp.ILike):
        left, right = node.this, node.expression
        if _column(left) is None and _column(right) is not None:
            left, right = right, left
        kind = _column(left)
        vals = _values(right)
    elif isinstance(node, exp.In):
        left, kind = node.this, _column(node.this)
        inner = node.args.get("query")
        if inner is not None:  # precinct IN (SELECT precinct_id FROM precinct_names WHERE ...)
            sel = inner.find(exp.Select)
            got = [x for c in _conjuncts(sel.args.get("where")) if isinstance(x := _limit(c), tuple)
                   and x[0] == kind] if sel is not None else []
            return got[0] if got else None
        vals = [x for e in node.expressions for x in (_values(e) or [None])]
        vals = None if None in vals else vals
    else:
        return None
    if kind in ("area_type", "area_id"):
        return (kind, set(vals)) if vals else None
    if not kind or not vals:
        return None
    ids = _key_values(kind, _column_name(left), vals, isinstance(node, exp.Like | exp.ILike))
    return (kind, ids) if ids else None


def _own(select: exp.Select) -> tuple[dict, bool]:
    limits: dict[str, set] = {}
    cut = False
    conds = _conjuncts(select.args.get("where"))
    for j in select.args.get("joins") or []:
        if not (j.side or "").upper():  # an inner join's condition filters like WHERE
            conds += _conjuncts(j.args.get("on"))
    for c in conds:
        x = _limit(c)
        if x == "cut":
            cut = True
        elif x is None and c.find(exp.Literal) and any(_column(n) for n in c.find_all(exp.Column)):
            cut = True  # an area condition that is not an exact set of areas: not confirmed
        elif isinstance(x, tuple):
            limits[x[0]] = limits[x[0]] & x[1] if x[0] in limits else set(x[1])
    if "area_id" in limits and limits.get("area_type") == {"precinct"}:
        limits["precinct"] = {int(v) for v in limits["area_id"] if v.isdigit()}
    limits.pop("area_id", None)
    limits.pop("area_type", None)
    return limits, cut


def _from_items(select: exp.Select) -> list:
    f = select.args.get("from") or select.args.get("from_")
    out = [f.this] if f is not None else []
    return out + [j.this for j in select.args.get("joins") or []]


def executed_sql(sql: str | None, params: dict | None = None) -> Executed:
    """What a SQL query covers. A filter counts only when it applies to every row a scan reads:
    a CASE, a FILTER clause or one side of an OR does not limit the scan."""
    try:
        tree = sqlglot.parse_one(_bound(sql or "", params), read="postgres")
    except (sqlglot.errors.SqlglotError, TypeError, ValueError):
        return Executed(readable=False)
    if tree is None:
        return Executed(readable=False)
    ctes = {c.alias_or_name.lower(): c for c in tree.find_all(exp.CTE)}
    readers: dict[str, list[exp.Select]] = {}
    for sel in tree.find_all(exp.Select):
        for item in _from_items(sel):
            if isinstance(item, exp.Table) and item.name.lower() in ctes:
                readers.setdefault(item.name.lower(), []).append(sel)

    def outer(select, seen: frozenset) -> tuple[dict, bool]:
        """This SELECT's filters plus those of every SELECT that reads its result."""
        limits, cut = _own(select)
        if id(select) in seen:
            return limits, cut
        seen = seen | {id(select)}
        above: list[exp.Select] = []
        node = select.parent
        while node is not None:
            if isinstance(node, exp.CTE):
                above = readers.get(node.alias_or_name.lower(), [])
                break
            if isinstance(node, exp.Select):
                above = [node] if any(x is y for y in _from_items(node) for x in
                                      (y, *([y.this] if isinstance(y, exp.Subquery) else []))
                                      if x is select or (isinstance(x, exp.Subquery) and
                                                         select in list(x.find_all(exp.Select)))) else []
                break
            node = node.parent
        out = {norm(e.alias_or_name).replace(" ", "_") for e in select.expressions}
        got = [outer(a, seen) for a in above]
        if got:
            for kind in set.intersection(*[set(g[0]) for g in got]):
                # Only a filter on a column this SELECT returns reaches its rows.
                if kind in limits or not any(_COLUMNS.get(c) == kind for c in out):
                    continue
                limits[kind] = set.union(*[g[0][kind] for g in got])
            cut = cut or any(g[1] for g in got)
        return limits, cut

    result = Executed()
    for sel in tree.find_all(exp.Select):
        for item in _from_items(sel):
            if not isinstance(item, exp.Table):
                continue
            table = item.name.lower()
            if table in ctes or table in _LOOKUPS:
                continue
            limits, cut = outer(sel, frozenset())
            shown = {_COLUMNS.get(c.name.lower()) for e in sel.expressions
                     if not e.find(exp.AggFunc) for c in e.find_all(exp.Column)}
            result.scans.append(Scan(table, {k: frozenset(v) for k, v in limits.items()}, cut,
                                     bool(shown & {"precinct", "borough", "neighborhood",
                                                   "council_district"})))
    return result


_CYPHER_LABEL = {"precinct": "Precinct", "council_district": "CouncilDistrict",
                 "neighborhood": "Neighborhood", "borough": "Borough"}


def cypher_names(query: str | None, key: Key) -> bool:
    """The graph query is anchored on this area: a pattern property or a WHERE condition holds
    its id or name (never a value that is only returned as a label)."""
    q = re.sub(r"/\*.*?\*/|//[^\n]*", " ", query or "", flags=re.DOTALL)
    q = re.split(r"\bRETURN\b(?![\s\S]*\bRETURN\b)", q, flags=re.IGNORECASE)[0]
    kind, v = key
    if not re.search(rf":\s*(?:\w+\|)*{_CYPHER_LABEL[kind]}\b", q):
        return False
    if kind in ("precinct", "council_district"):
        ids = [str(int(v)), f"'{int(v)}'"]
        names = [f"{_ordinal(int(v))} Precinct", f"Council District {int(v)}"]
        names += [f"{k.title()} Precinct" for k, n in NAMED_PRECINCTS.items() if n == int(v)]
        prop = "id"
    else:
        ids = [f"'{v}'", f'"{v}"'] if kind == "neighborhood" else []
        names = [hoods().get(str(v), str(v)) if kind == "neighborhood" else str(v)]
        prop = "id"
    quoted = [x for n in names for x in (f"'{n}'", f'"{n}"', "'" + n.replace("'", "\\'") + "'")]
    for p, vals in ((prop, ids), ("name", quoted)):
        for val in vals:
            x = re.escape(val)
            if re.search(rf"\{{[^}}]*\b{p}\s*:\s*{x}(?![\w'])", q) or \
                    re.search(rf"\.{p}\s*=\s*{x}(?![\w'])", q) or \
                    re.search(rf"\.{p}\s+IN\s*\[[^\]]*(?<![\w']){x}(?![\w'])", q, re.IGNORECASE):
                return True
    return False


# ── before the answer: question against query ────────────────────────────────────────────


def key_of(place: dict) -> Key | None:
    p = place.get("primary") or {}
    kind, v = p.get("area_type"), p.get("id")
    if kind == "borough":
        return kind, p.get("name")
    if kind in ("precinct", "council_district"):
        return kind, int(v)
    return (kind, str(v)) if kind == "neighborhood" else None


def _place_covers(place: dict, m: Mention) -> bool:
    k = key_of(place)
    return k in m.keys or (bool(place.get("mentioned")) and named_by(str(place["mentioned"]), m))


def unmet(message: str, places: list[dict], plan: dict | None = None) -> list[str]:
    """Areas the message names that no resolved place stands for."""
    f = find(message)
    ok, _ = qualifiers(message, f.areas)
    out = [m.label for m in [*f.areas, *f.regions] if m not in ok
           and not any(_place_covers(p, m) for p in places)]
    if _left_out_already(plan or {}, f):
        return out
    return out + [f"everywhere except {m.label}" for m in f.cut]


def sql_problems(executed: Executed, wanted: set[Key], subway: bool) -> list[str]:
    """Scopes that were asked for and that the query does not cover, or covers too narrowly.
    Labels only (area names and "the subway"), so they are safe to show and to log."""
    if not executed.readable or not executed.scans:
        return [label(k) for k in sorted(wanted, key=str)] or (["the subway"] if subway else [])
    out: list[str] = []
    seen: set[Key] = set()
    for s in executed.scans:
        if subway and not s.subway:
            out.append("the subway")
        if not subway and "premises" in s.limits:
            out.append("all locations")
        if s.cut:
            out.append("the whole area you asked about")
        got = s.area_keys()
        if not wanted:
            if got:
                out.append("the whole city")
            continue
        match = {k for k in wanted if k in got}
        kinds = {k[0] for k in match}
        extra = {k for k in got if k not in match}
        # Another limit is fine only when it contains the area ("precinct 75 AND Brooklyn").
        if not match or any(k[0] in kinds or not any(contains(k, m) for m in match) for k in extra):
            out += [label(k) for k in sorted(wanted, key=str)]
        seen |= match
    out += [label(k) for k in sorted(wanted - seen, key=str)]
    return list(dict.fromkeys(out))


def query_problems(places: list[dict], subway: bool, language: str | None, query: str | None,
                   params: dict | None = None, rows: list[dict] | None = None,
                   caveats: list[str] | None = None) -> list[str]:
    wanted = {k for p in places if (k := key_of(p))}
    if language == "cypher":
        out = [label(k) for k in sorted(wanted, key=str) if not cypher_names(query, k)]
        if subway and not re.search(r"premises\s*(?::|=|CONTAINS)\s*['\"][^'\"]*SUBWAY", query or "", re.IGNORECASE):
            out.append("the subway")
        return out
    if language == "forecast":
        shown = {str(r.get("area")) for r in rows or []}
        names = {str(p["primary"]["name"]) for p in places if p.get("primary")} or {"New York City"}
        told = " ".join(caveats or [])
        out = [n for n in sorted(names - shown) if n not in told]
        return out + (["the whole area you asked about"] if shown - names else []) + \
            (["the subway"] if subway else [])
    return sql_problems(executed_sql(query, params), wanted, subway)


def check_turn(state: dict) -> list[str]:
    """Everything the question limits its answer to that this turn's query does not cover."""
    if not enabled() or state.get("outcome") != "answered" or not state.get("query"):
        return []
    plan, message = state.get("plan") or {}, state.get("message") or ""
    places = list(state.get("places") or [])
    f = find(message)
    out = unmet(message, places, plan)
    subway = bool(plan.get("subway_premises")) or f.subway
    if f.subway_cut and not _WIDEN.search(message):
        out.append("everywhere except the subway")
    if state.get("route") == "pattern":
        used = [p for p in places if p.get("point")][:1] or places[:1]
        out += [label(k) for p in places if p not in used and (k := key_of(p))]
        return list(dict.fromkeys(out + (["the subway"] if subway else [])))
    out += query_problems(places, subway, state.get("language"), state.get("query"),
                          state.get("params"), state.get("rows"), state.get("caveats"))
    return list(dict.fromkeys(out))


# ── the written answer against the query ─────────────────────────────────────────────────

_FIGURE = re.compile(r"\d")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*¿¡])|\n+")
_SUBWAY_SAID = re.compile(r"\b(?:subway|transit|trains?|metro|underground)\b", re.IGNORECASE)


def _row_keys(rows: list[dict]) -> set[Key]:
    out: set[Key] = set()
    texts: set[str] = set()
    for r in rows:
        for c, v in r.items():
            kind = _COLUMNS.get(str(c).lower())
            if isinstance(v, str):
                texts.add(v)
            elif kind in ("precinct", "council_district") and isinstance(v, int):
                out.add((kind, v))
    for t in texts:
        out |= {k for m in _raw_mentions(t) for k in m.keys}
        out |= {("neighborhood", k) for k, n in hoods().items() if n == t}
    return out


def covered(ev) -> Executed | None:
    """What the evidence covers, from its own query; None when there is no query to read."""
    if not getattr(ev, "query", None):
        return None
    if ev.query_language == "sql":
        ex = executed_sql(ev.query, ev.params)
        return ex if ex.scans else None
    if ev.query_language == "forecast":
        keys = [k for e in ev.entities for m in _raw_mentions(e) for k in m.keys]
        limits: dict[str, set] = {}
        for k, v in keys:
            limits.setdefault(k, set()).add(v)
        return Executed([Scan("predictions", {k: frozenset(v) for k, v in limits.items()}, False, True)])
    return None


def answer_problems(answer: str, ev) -> list[str]:
    """Places and locations the answer names that its query does not cover. The question is not
    evidence: naming the 14th Precinct in it does not make a citywide count the precinct's."""
    ex = covered(ev) if enabled() else None
    if ex is None:
        return []
    out: list[str] = []
    keys, rows = ex.area_keys(), _row_keys(ev.rows)
    said = find(answer)
    named = [*said.areas, *said.cut, *said.swapped]
    direct = [m for m in named if m.keys & keys]
    for m in named:
        if m.keys & (keys | rows):
            continue
        if direct and any(contains(p, k) for p in m.keys for k in keys):
            continue  # "the 75th Precinct in Brooklyn"
        out.append(f"mentions {m.label}, which the query does not cover")
    subway_rows = any("subway" in str(v).lower() for r in ev.rows for v in r.values())
    figures = bool(_FIGURE.search(answer))
    if _SUBWAY_SAID.search(answer) and not ex.subway and not subway_rows and said.subway:
        out.append("mentions the subway, but the query covers all locations")
    if ex.subway and figures and not _SUBWAY_SAID.search(answer):
        out.append("mentions no subway limit, but every figure is for the subway only")
    pooled = ex.pooled
    for s in _SENTENCE.split(answer):
        if not _FIGURE.search(s):
            continue
        here = find(s)
        if keys and not ex.citywide and here.citywide and not any(m.keys & (keys | rows) for m in here.areas):
            out.append("mentions a citywide figure, but the query covers one area")
        if pooled:
            got = {k for m in here.areas for k in m.keys & pooled}
            if got and got != pooled:
                out.append("mentions one area for a figure that adds several together")
    return list(dict.fromkeys(out))


def evidence_gap(ev) -> list[str]:
    """Areas or locations the question names that the evidence does not cover."""
    ex = covered(ev) if enabled() else None
    if ex is None:
        return []
    f = find(ev.question)
    ok, _ = qualifiers(ev.question, f.areas)
    have = ex.area_keys() | _row_keys(ev.rows)
    out = [m.label for m in f.areas if m not in ok and not m.keys & have
           and not any(named_by(e, m) for e in ev.entities)]
    return out + (["the subway"] if f.subway and not ex.subway else [])


def replayable(message: str, events: list[dict], last: dict) -> bool:
    """A stored answer may be replayed only if its own query covers what this message asks."""
    if not enabled():
        return True
    q = next((e["data"] for e in events if e.get("event") == "query"), None)
    if not q:
        return not find(message).names_scope
    table = next((e["data"] for e in events if e.get("event") == "table"), None) or {}
    places = list(last.get("places") or [])
    f = find(message)
    if f.cut or f.subway_cut or f.premises or f.rest or unmet(message, places):
        return False
    subway = f.subway or bool((last.get("semantic") or {}).get("subway_premises"))
    return not query_problems(places, subway, q.get("language"), q.get("text"),
                              rows=table.get("rows"))
