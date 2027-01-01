"""A follow-up as explicit updates of the conversation's state.

The state is the plan of the question before: its sex, age, crime types, place, period, rows and records. A
follow-up replaces, keeps or removes parts of it, and every part it does not name is preserved. This module
reads a message as such updates only when EVERY word has a place in that structure:

  value     what a part is set to, read by the reader of that part ("men", "under 18", "Queens", "2022")
  name      the part itself ("the age", "sex filter", "the borough")
  action    keep or remove: a closed class, because the two are opposites and a wrong guess is a wrong figure
  glue      articles, pronouns, prepositions and the like
  operator  an open word or two that starts a clause ("flip that to men", "scrap the sex filter")

The planner reports each change as an operation on one part, with the words it rests on (ConstraintUpdate).
It proposes; this module decides. An operation counts only when its words stand in the message, no other
operation contradicts it, and it agrees with what the code itself reads there. Only for an operator, a word the
code does not know, is the planner's operation needed at all, and even then code limits what it may mean:

  with a new value          REPLACE, and only the value the code read
  with a part's name alone  REMOVE, and only when the message asks for nothing else. "Keep" would change
                            nothing, so it is no reading of such a message; beside another change it is,
                            and the message is asked about.

Anything else ("with knives", "armed men", "near the precinct") has no place, whatever the planner calls it, and
the message is asked about. A limit can therefore not disappear because the planner left it out.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, get_args

from pydantic import BaseModel, ValidationError, field_validator

# "cut": an area to leave out. "other": a condition no part holds. Neither can be carried out here, only noticed.
Slot = Literal["sex", "age", "crime", "place", "period", "rows", "comparison", "cut", "other"]
# Names the form itself uses for the same part (see constraints._NAMES).
_SLOT_NAMES = {"age_group": "age", "crime_type": "crime", "crime_types": "crime", "places": "place", "time_start": "period", "time_end": "period",
          "dimensions": "rows", "grouping": "rows", "time_grain": "rows", "excluded_place": "cut", "cut_places": "cut"}
Op = Literal["KEEP", "REPLACE", "REMOVE", "ADD", "CLARIFY"]
FIELD = {"sex": "sex", "age": "age_group", "crime": "crime_types", "place": "places", "rows": "dimensions", "comparison": "comparison"}


class ConstraintUpdate(BaseModel):
    """One operation the planner reports for a follow-up."""

    op: str  # one of Op, slot one of Slot: free text on the wire, so that one unknown label does not lose the whole reply
    slot: str
    value: str | None = None  # REPLACE and ADD: the new value
    evidence: str  # the words of the message it rests on, copied exactly

    @field_validator("op")
    @classmethod
    def _op(cls, v: str) -> str:
        if (v := v.strip().upper()) not in get_args(Op):
            raise ValueError("unknown operation")  # no vote: `parse` leaves it out
        return v

    @field_validator("slot")
    @classmethod
    def _slot(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in get_args(Slot) else _SLOT_NAMES.get(v, "other")


def parse(raw: object) -> list[ConstraintUpdate]:
    """The well-formed operations of a planner reply. A malformed one is no vote, never an error."""
    out = []
    for u in raw if isinstance(raw, list) else []:
        try:
            out.append(ConstraintUpdate.model_validate(u))
        except ValidationError:
            continue
    return out


def supported(reported: Iterable[ConstraintUpdate], message: str) -> list[ConstraintUpdate]:
    """The operations that quote the message and that no other operation on the same part contradicts."""
    said = " ".join(re.findall(r"[\w'+<$-]+", message.lower()))
    good = [u for u in reported if (q := " ".join(re.findall(r"[\w'+<$-]+", u.evidence.lower()))) and f" {q} " in f" {said} "]
    ops: dict[str, set[str]] = {}
    for u in good:
        ops.setdefault(u.slot, set()).add(u.op)
    return [u for u in good if len(ops[u.slot]) == 1]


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
    note: str = ""  # said with the answer when an unknown word was read as an instruction


def _w(text: str) -> frozenset[str]:
    return frozenset(text.split())


_GLUE = _w("by per a an the it that this these those them to into in on at for from of with is are be was were only just now then please instead back again so up over "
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
_LIMIT = _w("filter filters limit limits condition conditions restriction restrictions part parts group groups")  # the part as a filter: only beside its name or value
_PREPOSITION = _w("near outside inside around behind beyond within below above after before during since until through across along among between against except besides beside "
                  "under off like as than opposite towards toward where when while if because whose who which")
_LIGHT = _w("get do have")  # "get rid of the sex filter"
_COMPARED = r"comparisons?|(?:previous|prior)\s+(?:year|period)|year\s+before"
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

    if state.get("comparison") not in (None, "none"):
        for m in re.finditer(rf"\b(?:{_COMPARED})\b", text, re.IGNORECASE):
            add(*m.span(), "comparison")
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
    if any(i.a >= m.start() and i.slot in ("sex", "age") and not re.search(r"\d", message[i.a:i.b]) for i in items):
        return True  # "women with children": other people, not an age
    return any(w[0].lower() not in _GLUE | _records(state) and not any(i.a <= w.start() < i.b for i in items)
               for w in _WORD.finditer(message, m.start(1)) if w[0][0].isalpha())


def _voted(op: str, run: list[str], slot: str, votes: Iterable[ConstraintUpdate], value: object = None) -> bool:
    """The planner reported this operation and its evidence holds the operator."""
    said = _words(value[0] if isinstance(value, tuple) else value) if value is not None else set()
    return any(u.slot == slot and u.op == op and set(run) <= _words(u.evidence)
               and (value is None or (theirs := _words(u.value or "")) and (said <= theirs or theirs <= said)) for u in votes)


def _words(value: object) -> set[str]:
    return set(re.findall(r"[\w+<-]+", str(value).lower())) - {"the"}


def _current(state: dict, slot: str) -> object:
    if slot == "period":
        a, z = str(state.get("time_start") or ""), str(state.get("time_end") or "")
        return int(a[:4]) if a[4:] == "-01-01" and z == f"{a[:4]}-12-31" else None
    v = state.get(FIELD[slot])
    return tuple(v) if isinstance(v, list) else v


_JOINED = re.compile(r"(?:,?\s*(?:and|or|&|plus|as\s+well\s+as|y|o)(?:\s+(?:the|for))?)", re.IGNORECASE)


def both_sexes(message: str) -> bool:
    """"both men and women": neither stands instead of the other."""
    from nyc_crime_rag import semantic

    said = list(semantic._SEX.finditer(message))
    return any(_JOINED.fullmatch(message[x.end():y.start()].strip()) and bool(semantic._WOMEN.search(x[0])) != bool(semantic._WOMEN.search(y[0]))
               for x, y in itertools.pairwise(said))


def _clauses(message: str) -> list[tuple[str, str]]:
    """(clause, what joins the next one to it)"""
    text, out, at = message.strip().rstrip("?.! "), [], 0
    for m in _SPLIT.finditer(text):
        out.append((text[at:m.start()], m[0].strip().lower()))
        at = m.end()
    return [*out, (text[at:], "")]


def _asks_nothing(state: dict, clause: str) -> bool:
    """A clause that changes nothing by itself: "please", "keep the year", "and the borough"."""
    items = _items(clause, state)
    words = [w[0].lower() for w in _WORD.finditer(clause) if items is not None and not any(i.a <= w.start() < i.b for i in items)]
    return items is not None and all(w in _GLUE | _KEEP | _LIMIT for w in words) and \
        (any(w in _KEEP for w in words) or all(i.value is None and not i.everything for i in items))


def read(state: dict, message: str, reported: list[ConstraintUpdate]) -> Read | None:
    """The message as updates of the state, or None when a word or a part has no place in them."""
    compared = state.get("comparison") or "none"
    if state.get("intent") != "data" or state.get("metric") not in ("count", "trend", *(("percent_change",) if compared != "none" else ())) \
            or compared not in ("none", "previous_year", "between_periods") or state.get("requires_graph_relationships") or state.get("cut_places") \
            or state.get("dataset") not in ("complaints", "arrests", "demographics") or describes(state, message) or both_sexes(message):
        return None
    got, before, joined, clauses, votes = Read(), "", "", _clauses(message), supported(reported, message)
    for n, (clause, then) in enumerate(clauses):
        if not clause:
            return None
        alone = all(_asks_nothing(state, c) for k, (c, _) in enumerate(clauses) if k != n)
        if (act := _clause(state, clause, before if joined == "and" else "", votes, got, alone)) is None:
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


def edits(state: dict, message: str) -> bool:
    """An instruction about a named part of the question before, in words nothing here knows ("get rid of the
    monthly split"). Like `instructs`: read in full, or asked about, never answered as if it were not there."""
    if message.strip().endswith("?"):
        return False
    for clause, _ in _clauses(message):
        words = [(w.start(), w[0].lower()) for w in _WORD.finditer(clause)]
        items = _items(clause, state)
        if not items or not words or re.match(r"wh|how\b|is\b|are\b|was\b|were\b|did\b|does\b", words[0][1]):
            continue
        rows = state.get("dimensions") or []
        first = next((i for i in items if i.slot != "comparison" and i.value is None and not i.everything or i.slot == "comparison" or i.slot == "rows" and i.value in rows), None)
        if first and any(a < first.a and w.isalpha() and w not in _GLUE | _KEEP | _LIMIT | _REPLACE for a, w in words if not any(i.a <= a < i.b for i in items)):
            return True
    return False


def _clause(state: dict, clause: str, inherited: str, votes: list[ConstraintUpdate], got: Read, alone: bool) -> str | None:
    items = _items(clause, state)
    if items is None:
        return None
    toks = [(m.start(), m.end(), m[0].lower().replace("’", "'")) for m in _WORD.finditer(clause)]
    two = _REMOVE_TWO.search(clause)
    act, every, set_, add, part = "", False, False, False, False
    run: list[tuple[int, str]] = []  # the operator: open words before anything that is named
    same: set[int] = set()  # items kept by "same": "men of the same age"
    records = _records(state)
    swaps = any(x.slot == y.slot and x.value is not None and y.value is not None and clause[x.b:y.a].strip().lower() in
                ("for", "for the", "with", "to", "into", "to the") for x, y in zip(items, items[1:]))
    for k, (a, b, w) in enumerate(toks):
        if any(i.a <= a < i.b for i in items):
            continue
        beside = any(x < len(toks) and x >= 0 and any(i.a <= toks[x][0] < i.b for i in items) for x in (k - 1, k + 1))
        now = "keep" if w in _KEEP else "remove" if w in _REMOVE or two and two.start() <= a < two.end() and w in ("leave", "take", "out", "off", "away") \
            or w == "no" and k + 1 < len(toks) and any(i.a <= toks[k + 1][0] < i.b and i.value is None for i in items) else ""
        if w == "same" and (nxt := next((n for n, i in enumerate(items) if i.a >= b), None)) is not None:
            same.add(nxt)
        elif now:
            if act and act != now:
                return None
            act = now
        elif w in _LIMIT and not items and act == "keep":
            continue  # "keep both filters"
        elif w in _GLUE or w in records or w in _REPLACE or w in _ADD or w in _ROWS and any(i.slot == "rows" and i.value is not None for i in items) or w in _LIMIT and (beside or k and toks[k - 1][2] in _GLUE and k + 1 == len(toks) and items) \
                or w in ("everything", "else") or (w in "-'\"" and len(w) == 1):
            every = every or w in _EVERY
            set_, add, part = set_ or w in _REPLACE or w in _ADD, add or w in _ADD, part or w == "part"
        elif len(run) < 2 and (not items or b <= items[0].a) and w not in _PREPOSITION and w.isalpha() and (not run or run[-1][0] == k - 1):
            run.append((k, w))
        else:
            return None
    if part and act not in ("keep", "remove"):
        return None  # "only the Manhattan part" narrows what stands: not this reader's to widen
    opened = [w for _, w in run]
    if opened:
        after = toks[run[-1][0] + 1][2] if run[-1][0] + 1 < len(toks) else ""
        rows = state.get("dimensions") or []
        if not act and items and not every and all(i.value is None and not i.everything or i.slot == "rows" and i.value in rows for i in items):
            # a part's name alone. "Students of that age" stands there too, so what follows must be an object.
            limited = any(w in _LIMIT for *_, w in toks) or any(i.slot == "rows" and i.value is None for i in items)
            an_object = after in _w("the that this these those") or limited and (after in _LIMIT or items[0].value is None and toks[run[-1][0] + 1][0] == items[0].a
                                                                            or after in ("of", "with") and toks[0][2] in _LIGHT)
            if not an_object or not alone or not all(_voted("REMOVE", opened, i.slot, votes) for i in items):
                return None
            act, opened = "remove", []
            got.note = f'I read "{clause.strip()}" as removing that from the question before.'
        elif len(run) > 1 or run[0][0] or not (after in _GLUE or swaps) or not (
                swaps or after in _w("it that this them") or not re.search(r"(?:ed|en|ing|ly|ous|less|ful|al|ic|er|ish)$", opened[0])):
            return None
    act = act or ("" if set_ or opened else inherited)
    if not items:  # "keep everything"; "please"
        return act if act in ("keep", "") and not opened and not set_ else None
    by: dict[str, list[Item]] = {}
    for n, i in enumerate(items):
        if n not in same:
            by.setdefault(i.slot, []).append(i)
        elif i.value is not None and not _same(i.slot, i.value, _current(state, i.slot)) or _current(state, i.slot) in (None, (), []):
            return None  # "the same age" with no age before
    if same and not by:
        return "keep" if not opened and not set_ and act in ("", "keep") else None
    if opened and (act or len([s for s, v in by.items() if any(i.value is not None for i in v)]) != 1):
        if not (any(i.everything for i in items) or every):
            return None
    for slot, named in by.items():
        now = _current(state, slot)
        values = list(dict.fromkeys(i.value for i in named if i.value is not None))
        new = [v for v in values if not _same(slot, v, now)]
        if slot == "comparison" or slot == "period" and state.get("comparison") == "between_periods":
            if opened or not _compared(state, values, act, got):
                return None
        elif slot == "rows":
            if opened or not _rows(state, values, any(i.everything for i in named), act, add, got):
                return None
        elif any(i.everything for i in named) or not values and (every or act == "remove"):
            if opened and not _voted("REMOVE", opened, slot, votes) \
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
            if opened and (not _voted("REPLACE", opened, slot, votes, new[0]) or slot in ("place", "crime") and now and not swaps and toks[1][2] == "in"):
                return None
            if now and add and slot in ("place", "crime"):  # beside what stands
                _set(got, slot, (*now, *(new[0] if isinstance(new[0], tuple) else (new[0],))))  # type: ignore[misc]
                got.settled.add(slot)
                continue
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
    if slot == "rows":
        return value in (now or ())  # type: ignore[operator]
    return value == now


def _compared(state: dict, values: list, act: str, got: Read) -> bool:
    """Removing a comparison, or one of its two years."""
    if act != "remove" and not values:
        return act == "keep"
    a, z = int(str(state["time_start"])[:4]), int(str(state["time_end"])[:4])
    if state.get("comparison") == "between_periods":
        if z != a + 1 or len(values) != 1 or values[0] not in (a, z):
            return bool(got.period) and not values  # "no comparison, just 2023" needs the year: which one stays?
        _set(got, "period", ({a, z} - {values[0]}).pop() if act == "remove" else values[0])
    got.changes |= {"comparison": "none", "include_percent_change": False, "metric": "count", "ranking_period": None, "rank_by_percent": False}
    got.changed.append("comparison")
    return True


def _rows(state: dict, values: list, total: bool, act: str, add: bool, got: Read) -> bool:
    have = list(state.get("dimensions") or [])
    if total or act == "remove":
        if not have or any(v not in have for v in values):
            return False
        left = [] if total or not values else [d for d in have if d not in values]
    elif act == "keep":
        return bool(have) and all(v in have for v in values)
    elif values and all(v not in have for v in values) and len(values) == 1:
        left = [*have, *values] if add else values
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
