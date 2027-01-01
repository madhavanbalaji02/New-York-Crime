"""A follow-up as explicit updates of the conversation's state.

The state is the plan of the question before: its sex, age, crime types, place, period, rows and records. A
follow-up replaces, keeps or removes parts of it, and every part it does not name is preserved. This module
reads a message as such updates only when EVERY word has a place in that structure:

  value     what a part is set to, read by the reader of that part ("men", "under 18", "Queens", "2022")
  name      the part itself ("the age", "sex filter", "the borough")
  action    keep or remove: a closed class, because the two are opposites and a wrong guess is a wrong figure
  glue      articles, pronouns, prepositions and the like
  operator  one open word that starts a clause and is joined to what follows ("flip that to men"). It can only
            mean "replace", needs a value, and needs a second vote: the planner must have reported the same
            update, quoting the word.

Anything else ("with knives", "armed men", "near schools") has no place, and the message is left to the rules
that were there before, which ask. So this can only answer more questions, never explain a word away: a word
that describes what is counted stands beside a value, where no operator can stand.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

Slot = Literal["sex", "age", "crime", "place", "period", "rows"]
# "Ditch the sex filter": code sees an edit of a named part, but not whether the word keeps or removes it.
# True takes the planner's word for the direction, False asks. Off: with a planner that is wrong about it,
# a limit would be dropped or kept against the words.
TRUST_DIRECTION = False

FIELD = {"sex": "sex", "age": "age_group", "crime": "crime_types", "place": "places", "rows": "dimensions"}


class Update(BaseModel):
    """What the planner reports for a follow-up."""

    slot: Slot
    action: Literal["replace", "keep", "remove"]
    value: str | None = None
    text: str  # words copied from the message


@dataclass(frozen=True)
class Item:
    a: int
    b: int
    slot: str
    value: object = None  # None: the part is named, not given a value
    everything: bool = False  # "everyone", "the whole city": the part without a limit


@dataclass
class Read:
    changes: dict = field(default_factory=dict)  # plan fields
    changed: list[str] = field(default_factory=list)
    period: int | None = None
    named: set[str] = field(default_factory=set)  # parts named without saying what becomes of them
    settled: set[str] = field(default_factory=set)
    let_go: list[str] = field(default_factory=list)  # places the message names only to replace or remove them


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


_GLUE = _w("by per a an the it that this these those them to into in on at for from of with is are be was were only just now then please instead back again so "
           "can could you we i me us my let show give get want would like do how about what look one same both all any every each either and but")
_KEEP = _w("keep same still retain preserve")
_REMOVE = _w("remove drop clear undo forget delete ignore skip omit without stop")
_REMOVE_TWO = re.compile(r"\b(?:leave|take)\b(?:\s+(?:the|it|that|\w+))?\s+(?:out|off|away)\b", re.IGNORECASE)
_ADD = _w("add include also too plus")  # beside what stands, not instead of it: only where nothing stands
_REPLACE = _w("change switch swap replace make use go")
_ROWS = _w("break split down")  # "break it down by month"
_EVERY = _w("all any both every either")
_INSTRUCT = (_KEEP | _REMOVE | _REPLACE | _w("add include split break leave take")) - _w("same still without")
_LET_GO = _REMOVE - _w("without skip omit stop ignore")  # "citywide without Brooklyn" leaves it out; "forget Brooklyn" does not
_LIMIT = _w("filter limit condition restriction part group")  # the part as a filter: only beside its name or value
_NAMES = {"sex": r"sex(?:es)?|genders?", "age": r"ages?|age\s+groups?", "crime": r"crimes?(?:\s+types?)?|offen[sc]es?", "place": r"boroughs?|precincts?|neighbou?rhoods?|districts?|areas?|places?",
          "period": r"years?|dates?|period", "rows": r"breakdown|split(?:ting)?|rows|totals?"}
_ROW = {"month": r"months?|monthly", "year": r"years?|yearly", "borough": r"boroughs?", "precinct": r"precincts?", "neighborhood": r"neighbou?rhoods?", "crime_type": r"crime\s+types?", "sex": r"sex|gender", "age_group": r"ages?|age\s+groups?"}
_CITY = re.compile(r"\b(?:the\s+)?(?:whole|entire)\s+city\b|\bcity[\s-]?wide\b", re.IGNORECASE)
_EVERYONE = re.compile(r"\b(?:everyone|everybody)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_BY = re.compile(r"\b(?:by|per|into)\s+(?:the\s+)?$", re.IGNORECASE)
_SPLIT = re.compile(r"\s*[,;:.]\s*|\s+(?:and|but)\s+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\$?\d[\d,.]*%?\+?|[^\w\s]")


def _items(text: str, state: dict) -> list[Item] | None:
    """Every part the text names or gives a value, by the same readers that fill a plan."""
    from nyc_crime_rag import accounting, limits, scope, semantic

    out: list[Item] = []

    def add(a: int, b: int, *rest, **more) -> None:
        if not any(x.a < b and a < x.b for x in out):
            out.append(Item(a, b, *rest, **more))

    for m in _CITY.finditer(text):
        add(*m.span(), "place", everything=True)
    for m in _EVERYONE.finditer(text):
        add(*m.span(), "sex", everything=True)
    for a in scope.find(text).areas:
        add(a.start, a.end, "place", text[a.start:a.end])
    for a in scope.find(text).cut:
        if not (first := _WORD.match(text)) or first[0].lower() not in _LET_GO or a.start is None:
            return None
        add(a.start, a.end, "place", text[a.start:a.end])
    for (lo, hi), (a, b) in limits.ages(text + " people"):  # the reader wants to see that a number is an age; the state says so here
        if (band := limits._BANDS.get((lo, hi))) is None or b > len(text):
            return None
        add(a, b, "age", band)
    for m in semantic._SEX.finditer(text):
        add(*m.span(), "sex", "Female" if semantic._WOMEN.search(m[0]) else "Male")
    for m in accounting._TYPES.finditer(text):
        if kinds := semantic.crime_types_in(m[0]):
            add(*m.span(), "crime", tuple(kinds))
    for m in _YEAR.finditer(text):
        add(*m.span(), "period", int(m[0]))
    rows = state.get("dimensions") or []
    for dim, rx in _ROW.items():
        for m in re.finditer(rf"\b(?:{rx})\b", text, re.IGNORECASE):
            if _BY.search(text[:m.start()]) or dim in rows:
                add(*m.span(), "rows", dim)
    for slot, rx in _NAMES.items():
        for m in re.finditer(rf"\b(?:{rx})\b", text, re.IGNORECASE):
            add(*m.span(), slot, everything=m[0].lower().startswith("total"))
    return sorted(out, key=lambda i: i.a)


def _records(state: dict) -> frozenset[str]:
    """Nouns for the very records the question before counted: they say nothing new."""
    if state.get("dataset") == "arrests":
        return _w("arrest arrests arrested people")
    return _w("victim victims people") if state.get("role") == "victim" else frozenset()


_DESCRIBED = re.compile(r"\b(?:with|who|whose|that)\b(.*)$", re.IGNORECASE)


def describes(state: dict, message: str) -> bool:
    """"everyone with a record": a clause about the people, with a word that is no part of the question."""
    m = _DESCRIBED.search(message)
    if not m or not (items := _items(message, state)) or not any(i.slot == "sex" and i.b <= m.start() for i in items):
        return False
    return any(w[0].lower() not in _GLUE | _records(state) and not any(i.a <= w.start() < i.b for i in items)
               for w in _WORD.finditer(message, m.start(1)) if w[0][0].isalpha())


def _voted(word: str, slot: str, value: object, reported: Iterable[Update]) -> bool:
    """The planner reported the same replacement and quoted the operator with it."""
    said = _words(value[0] if isinstance(value, tuple) else value)
    return any(u.slot == slot and u.action == "replace" and re.search(rf"\b{re.escape(word)}\b", u.text, re.IGNORECASE)
               and (theirs := _words(u.value or "")) and (said <= theirs or theirs <= said) for u in reported)


def _words(value: object) -> set[str]:
    return set(re.findall(r"[\w+<-]+", str(value).lower())) - {"the"}


def _current(state: dict, slot: str) -> object:
    if slot == "period":
        a, z = str(state.get("time_start") or ""), str(state.get("time_end") or "")
        return int(a[:4]) if a[4:] == "-01-01" and z == f"{a[:4]}-12-31" else None
    v = state.get(FIELD[slot])
    return tuple(v) if isinstance(v, list) else v


def read(state: dict, message: str, reported: list[Update]) -> Read | None:
    """The message as updates of the state, or None when a word or a part has no place in them."""
    if state.get("intent") != "data" or state.get("metric") not in ("count", "trend") or state.get("comparison") not in (None, "none") \
            or state.get("requires_graph_relationships") or state.get("cut_places") or state.get("dataset") not in ("complaints", "arrests", "demographics"):
        return None
    got, before = Read(), ""
    pieces, at = [], 0
    for m in _SPLIT.finditer(message.strip().rstrip("?.! ")):
        pieces.append((message.strip()[at:m.start()], m[0].strip().lower()))
        at = m.end()
    pieces.append((message.strip().rstrip("?.! ")[at:], ""))
    joined = ""
    for clause, then in pieces:
        if not clause:
            return None
        if (act := _clause(state, clause, before if joined == "and" else "", reported, got)) is None:
            return None
        before, joined = act, then
    return got if got.changed and got.named <= got.settled else None


def instructs(message: str) -> bool:
    """The message tells us to edit the question before. Only `read` may carry that out: an edit
    understood in part is a limit dropped."""
    for clause in _SPLIT.split(message.strip()):
        words = [w.lower() for w in re.findall(r"[^\W\d_]+", clause)]
        while words and words[0] in _w("please now just then also so ok okay and but can could you we i us let d would like to want instead"):
            words.pop(0)
        if words and words[0] in _INSTRUCT:
            return True
    return False


def _clause(state: dict, clause: str, inherited: str, reported: list[Update], got: Read) -> str | None:
    items = _items(clause, state)
    if items is None:
        return None
    toks = [(m.start(), m.end(), m[0].lower().replace("’", "'")) for m in _WORD.finditer(clause)]
    two = _REMOVE_TWO.search(clause)
    act, opened, every, set_, add, part = "", None, False, False, False, False
    records = _records(state)
    swaps = any(x.slot == y.slot and x.value is not None and y.value is not None and clause[x.b:y.a].strip().lower() in
                ("for", "for the", "with", "to", "into", "to the") for x, y in zip(items, items[1:]))
    for k, (a, b, w) in enumerate(toks):
        if any(i.a <= a < i.b for i in items):
            continue
        beside = any(x < len(toks) and x >= 0 and any(i.a <= toks[x][0] < i.b for i in items) for x in (k - 1, k + 1))
        now = "keep" if w in _KEEP else "remove" if w in _REMOVE or two and two.start() <= a < two.end() and w in ("leave", "take", "out", "off", "away") \
            or w == "no" and k + 1 < len(toks) and any(i.a <= toks[k + 1][0] < i.b and i.value is None for i in items) else ""
        if now:
            if act and act != now:
                return None
            act = now
        elif w in _GLUE or w in records or w in _REPLACE or w in _ADD or w in _ROWS and any(i.slot == "rows" and i.value is not None for i in items) or w in _LIMIT and (beside or k and toks[k - 1][2] in _GLUE and k + 1 == len(toks) and items) \
                or w in ("everything", "else") or (w in "-'\"" and len(w) == 1):
            every = every or w in _EVERY
            set_, add, part = set_ or w in _REPLACE or w in _ADD, add or w in _ADD, part or w == "part"
        elif opened is None and k == 0 and len(toks) > 1 and (toks[1][2] in _GLUE or swaps) and (swaps or toks[1][2] in _w("it that this them") or not re.search(r"(?:ed|en|ing|ly|ous|less|ful|al|ic|er|ish)$", w)):
            opened = w  # an open word where only an instruction stands
        else:
            return None
    if part and act not in ("keep", "remove"):
        return None  # "only the Manhattan part" narrows what stands: not this reader's to widen
    if opened and not act and items and all(i.value is None for i in items) and not every and not any(i.everything for i in items):
        said = {u.action for u in reported if u.slot in {i.slot for i in items} and re.search(rf"\b{re.escape(opened)}\b", u.text, re.IGNORECASE)}
        if not TRUST_DIRECTION or len(said) != 1 or said == {"replace"}:
            return None
        act, opened = said.pop(), None
    act = act or ("" if set_ or opened else inherited)
    if not items:  # "keep everything"; "please"
        return act if act in ("keep", "") and opened is None and not set_ else None
    by: dict[str, list[Item]] = {}
    for i in items:
        by.setdefault(i.slot, []).append(i)
    if opened and (act or len([s for s, v in by.items() if any(i.value is not None for i in v)]) != 1):
        if not (any(i.everything for i in items) or every):
            return None
    for slot, named in by.items():
        now = _current(state, slot)
        values = list(dict.fromkeys(i.value for i in named if i.value is not None))
        new = [v for v in values if not _same(slot, v, now)]
        if slot == "rows":
            if not _rows(state, values, any(i.everything for i in named), act, got):
                return None
        elif any(i.everything for i in named) or not values and (every or act == "remove"):
            if opened and not any(u.slot == slot and u.action == "remove" and re.search(rf"\b{re.escape(opened)}\b", u.text, re.IGNORECASE) for u in reported) \
                    or act == "keep" or slot == "period":
                return None
            _set(got, slot, None)
            if slot == "sex" and any(i.everything and _EVERYONE.match(clause[i.a:i.b]) for i in named) and state.get("age_group"):
                _set(got, "age", None)
        elif act == "remove":
            if new or not now or slot == "period":
                return None  # "drop the men" after women, "drop 2023"
            _set(got, slot, None)
        elif act == "keep":
            if new or values and not now:
                return None
        elif not values:
            got.named.add(slot)  # "the year?", "add an age limit: under 18"
            continue
        elif len(new) > 1:
            return None
        elif new:
            if opened and not _voted(opened, slot, new[0], reported):
                return None
            if now and (add or slot == "place" and not set_ and _wider(new[0], now, [i for i in named if i.value is not None and _same(slot, i.value, now)])):
                return None
            _set(got, slot, new[0])
        got.settled.add(slot)
        if slot == "place" and act != "keep":
            got.let_go += [str(i.value) for i in named if i.value is not None and _same(slot, i.value, now)]
    return act


def _wider(new: object, now: object, left: list[Item]) -> bool:
    """A borough after a smaller area, without a word that replaces: the borough's part of it, or all of it?"""
    def borough(x: object) -> bool:
        return str(x).lower().removeprefix("the ") in ("manhattan", "bronx", "brooklyn", "queens", "staten island")
    return borough(new) and not left and not all(borough(p) for p in now)  # type: ignore[attr-defined]


def _same(slot: str, value: object, now: object) -> bool:
    if slot == "place":
        return bool(now) and str(value).lower().removeprefix("the ") in {str(p).lower().removeprefix("the ") for p in now}
    return value == now


def _rows(state: dict, values: list, total: bool, act: str, got: Read) -> bool:
    have = list(state.get("dimensions") or [])
    if total or act == "remove":
        if not have or any(v not in have for v in values):
            return False
        left = [] if total or not values else [d for d in have if d not in values]
    elif act == "keep":
        return bool(have) and all(v in have for v in values)
    elif values and all(v not in have for v in values) and len(values) == 1:
        left = values
    else:
        return False
    if act != "keep" and "borough" in left and state.get("places") or "crime_type" in left and "crime_type" not in have and state.get("crime_types"):
        return False  # rows of the very thing a limit holds to one value
    for dim, name in (("sex", "sex"), ("age_group", "age_group")):
        if dim in left and dim not in have:
            got.changes[name] = None  # a row for each: for everybody
    got.changes |= {"dimensions": left, "time_grain": next((d for d in left if d in ("year", "month")), "none"), "metric": "count", "top_n": None, "sort": None}
    got.changed.append("dimensions")
    return True


def _set(got: Read, slot: str, value: object) -> None:
    if slot == "period":
        got.period = int(value)  # type: ignore[call-overload]
        got.changes |= {"time_start": f"{value}-01-01", "time_end": f"{value}-12-31"}
        got.changed.append("period")
        return
    got.changes[FIELD[slot]] = ([] if value is None else list(value) if isinstance(value, tuple) else [value]) if slot in ("crime", "place") else value
    if slot == "place":
        got.changes |= {"buildings": [], "area_mode": "each"}
    got.changed.append({"crime": "crime_types", "place": "places"}.get(slot, FIELD[slot]))
