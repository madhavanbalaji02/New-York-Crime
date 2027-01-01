"""Does a follow-up's change stand on two readings, and does nothing else in the message limit the count?

The planner describes a follow-up twice: as operations on the question before (`updates`), and as the full question
it makes of it (its own fields). Both are only proposals. `decide` rebuilds the new state from each and compares:

  operations  the state before with REPLACE, REMOVE and ADD applied; what no operation names is unchanged
  fields      the planner's full question
  words       what the code reads by itself (the merged plan of `semantic.merge_follow_up`)

A. off: this module is not used.
B. the operations and the fields must give the same state. For comparison only, never for use: two readings by one
   model can share one mistake, and both can leave out a limit.
C. B, or one of them confirmed by the words; and then the code checks for itself that no word of the message holds
   a condition the new state does not (`unheld`), and after compiling that the query is that state (`query_problems`).

Anything else is asked about. A reading is never repaired, and agreement alone never gives a figure."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from nyc_crime_rag import accounting, counted, limits, scope, semantic, updates

MODE = "C"  # "A", "B" or "C"; the experiment sets it
PARTS = ("sex", "age", "crime", "place", "cut", "period", "rows", "comparison")
LISTS = ("crime", "place", "rows")
_GRAINS = ("year", "month", "day_of_week", "hour")
ASK = ("I understood only part of that change, so I haven't applied it. Please name the part to change and "
       "what it should be, for example the place, the year, the crime type, the sex or the age group.")


@dataclass
class Decision:
    read: updates.Read | None = None  # apply these changes
    ask: str | None = None
    why: str = ""  # a fixed label, never the user's words
    state: dict | None = None  # the validated state the query must match
    clear: bool = False  # the older reader's plan stands, although it distrusts the verb


def _place(name: object) -> str:
    s = re.sub(r"^(?:the|borough of)\s+", "", str(name).lower().strip())
    m = re.fullmatch(r"(?:precinct\s+)?(\d{1,3})(?:st|nd|rd|th)?(?:\s+precinct)?", s)
    return f"precinct {m[1]}" if m else s


def _day(iso: object, end: bool = False) -> str:
    """"2024-01-01" as the end of 2023 is the same period as "2023-12-31"."""
    s = str(iso or "")
    return f"{int(s[:4]) - 1}-12-31" if end and s[4:] == "-01-01" else s


def state(plan: dict) -> dict:
    """The parts of a plan a follow-up can change, in one form whoever wrote it."""
    comparison = plan.get("comparison") if plan.get("comparison") in ("previous_year", "same_period_last_year", "between_periods") else None
    rows = {d for d in plan.get("dimensions") or []} | ({plan["time_grain"]} if plan.get("time_grain") in _GRAINS else set())
    places = frozenset(_place(p) for p in plan.get("places") or [])
    if plan.get("comparison") == "between_areas" or len(places) > 1:
        rows -= {"borough", "precinct", "neighborhood", "council_district"}  # a row for each area named says nothing new
    return {"sex": plan.get("sex"), "age": plan.get("age_group"), "crime": frozenset(plan.get("crime_types") or []), "place": places,
            "cut": frozenset(_place(p) for p in plan.get("cut_places") or []), "period": (_day(plan.get("time_start")), _day(plan.get("time_end"), True)),
            "rows": frozenset(rows), "comparison": comparison}


def _value(slot: str, text: str | None) -> object:
    """An operation's value, read by code. None: not a value of that part."""
    t = (text or "").strip()
    if not t:
        return None
    if slot == "sex":
        return {"male": "Male", "men": "Male", "female": "Female", "women": "Female"}.get(t.lower())
    if slot == "age":
        return t if t in updates_bands() else None
    if slot == "crime":
        kinds = semantic.crime_types_in(t)
        return frozenset(kinds) if kinds else None
    if slot == "place":
        found = scope.find(t)
        return frozenset(_place(t[a.start:a.end]) for a in found.areas) if found.areas and not found.cut else None
    if slot == "period":
        if m := re.fullmatch(r"(\d{4})", t):
            return f"{m[1]}-01-01", f"{m[1]}-12-31"
        m = re.fullmatch(r"(\d{4}-\d\d-\d\d)\s*(?:\.\.|to|/|-|–)\s*(\d{4}-\d\d-\d\d)", t)
        return (_day(m[1]), _day(m[2], True)) if m else None
    if slot == "rows":
        t = {"monthly": "month", "months": "month", "yearly": "year", "years": "year", "age": "age_group", "crime": "crime_type"}.get(t.lower(), t.lower())
        return frozenset([t]) if t in updates._ROW else None
    return None


def updates_bands() -> set[str]:
    return set(limits._BANDS.values())


def _one_year(period: tuple) -> int | None:
    a, z = period
    return int(a[:4]) if a[4:] == "-01-01" and z == f"{a[:4]}-12-31" else None


def _settle(before: dict, now: dict) -> dict:
    """One year out of a comparison between two leaves nothing to compare."""
    if now["comparison"] == "between_periods" and now["period"] != before["period"] and _one_year(now["period"]):
        now["comparison"] = None
    return now


def by_operations(before: dict, ops: list[updates.ConstraintUpdate], fields: dict) -> tuple[dict | None, dict]:
    """(the state the operations give, {list part: what ADD put beside it}); None when one cannot be carried out."""
    now, added = dict(before), {}
    for u in ops:
        if u.slot in ("cut", "other"):
            return None, added  # a condition no part holds, whatever is to be done with it
        value, had = _value(u.slot, u.value), before[u.slot]
        if u.op == "CLARIFY" or u.value and value is None and u.op != "KEEP":
            return None, added
        if u.op == "KEEP":
            continue
        if u.op == "REMOVE":
            if u.slot == "period" or not had and had is not None or had is None:
                return None, added  # nothing there to remove
            if value is not None and u.slot in LISTS:
                if not value <= had:
                    return None, added
                now[u.slot] = had - value
            else:
                now[u.slot] = frozenset() if u.slot in LISTS else None
        elif u.op == "ADD":
            if value is None or u.slot not in LISTS and had is not None or u.slot == "comparison" or value == had:
                return None, added  # "add" beside a single value would take its place: not for the code to choose
            if u.slot in LISTS:
                added[u.slot] = value
                now[u.slot] = had | value
            else:
                now[u.slot] = value
        elif u.slot == "comparison":
            return None, added
        else:
            if value is None:  # "the whole city": no value to name; the fields must say what stands there
                if u.slot not in ("place", "sex", "age") or fields[u.slot] not in (None, frozenset()):
                    return None, added
                value = frozenset() if u.slot in LISTS else None
            if value == had:
                return None, added
            now[u.slot] = value
    return _settle(before, now), added


def _agree(x: dict, fields: dict, added: dict) -> bool:
    """ADD: the fields may show only what was added. Every other part must be the same."""
    return all(x[p] == fields[p] or p in added and added[p] <= fields[p] <= x[p] for p in PARTS if p != "cut")


_COMPARE = re.compile(rf"\b(?:compar\w*|versus|vs|{updates._COMPARED})\b", re.IGNORECASE)


def ungrounded(x: dict, before: dict, previous: dict, message: str, words: dict | None) -> str | None:
    """The part whose change has no source in the message, or None. Every changed part must be named there, and a new
    value must be one the code reads there itself: two readings by one model can agree on a value nobody mentioned."""
    items = updates._items(message, previous)
    if items is None:
        return "unread part"
    named: dict[str, set] = {}
    for i in items:
        v = named.setdefault(i.slot, set())
        if i.value is not None:
            v.update(i.value if isinstance(i.value, tuple) else [_place(i.value) if i.slot == "place" else i.value])
    asked = counted.demographics_asked(message)
    for key, p in (("sex", "sex"), ("age_group", "age")):
        if key in asked:
            named.setdefault(p, set()).update([asked[key]] if asked[key] else [])
    for dim, rx in updates._ROW.items():  # "each month", "month by month"
        if re.search(rf"\b(?:{rx})\b", message, re.IGNORECASE):
            named.setdefault("rows", set()).add(dim)
    for p in PARTS:
        if x[p] == before[p]:
            continue
        if p == "period":
            year, was = _one_year(x[p]), _one_year(before[p])
            stepped = bool(_A_YEAR_BACK.search(message)) and year and was and year == was - 1 and not named.get(p)
            if not (year in named.get(p, set()) or words and words[p] == x[p] or stepped):
                return p
        elif p == "comparison":
            if not (_COMPARE.search(message) or _settle(before, {**x, p: before[p]})[p] is None):
                return p
        elif p not in named:
            return p
        elif p in LISTS:
            if not x[p] - before[p] <= named[p]:
                return p
        elif x[p] is not None and x[p] not in named[p]:
            return p
    return None


_BESIDE = re.compile(r"\b(?:too|also|plus|as\s+well|next\s+to|beside|alongside|together\s+with|add(?:ed|ing)?|includ(?:e|ing))\b", re.IGNORECASE)
_TIES = frozenset(["for", "with", "without", "in", "at", "near", "on", "from", "of", "by", "to", "who", "whom", "whose", "that", "which", "where", "when", "while", "during", "after", "before", "inside", "outside", "around", "because", "if", "than", "as", "about"])


def unheld(plan: dict, message: str, claims: list[dict], ops: list[updates.ConstraintUpdate], previous: dict) -> str | None:
    """A condition in the message that the new state does not hold, found by code. Independent of both readings:
    an operation can excuse only its own verb, by position, never a word that describes what is counted."""
    if any(c.get("kind") in ("unsupported", "ambiguous") for c in claims):
        return "limit reported"
    if updates.describes(previous, message):
        return "describes people"
    found = [d for c in (None, claims) for d in limits.unsupported({**plan, "refers_to_previous_result": True}, scope.asked(message), c)]
    if any(d.kind != "words" for d in found):
        return "known limit"
    items = updates._items(message, previous)
    if items is None:
        return "unread part"
    toks = [(m.start(), m.end(), m[0].lower()) for m in updates._WORD.finditer(message)]
    plain_words = updates._GLUE | updates._KEEP | updates._ADD | updates._REMOVE | updates._REPLACE | _TIES | updates._w("reported recorded total more no not count counting see")
    for (a, _, w), (c, _, noun) in itertools.pairwise(toks):  # "first arrests": an ordinary word, and here it says which ones are counted
        if (noun in updates._records(previous) or any(i.slot == "crime" and i.a <= c < i.b for i in items)) and w[0].isalpha() and w not in plain_words \
                and not any(i.a <= a < i.b for i in items):
            return "described records"
    for d in found:
        words = re.findall(r"[\w'’-]+", d.phrase.lower())  # not read back out of the reply's wording, which may point at the words next to it
        at = next((k for k, t in enumerate(toks) if words and t[2] == words[0]), None)
        if len(words) != 1 or at is None or not _is_verb(toks, at, items, ops):
            return "unknown word"
    return None


def _is_verb(toks: list, k: int, items: list, ops: list[updates.ConstraintUpdate]) -> bool:
    """The word is what the message does, not what it counts: the speaker's own verb ("I only care about"), the
    first word of a quoted operation before its object ("open it to women"), or said of a part's bare name ("the sex
    doesn't matter"). Never after a preposition, and never beside a value ("armed men", "women released")."""
    a, b, word = toks[k]
    before = [t[2] for t in toks[:k]]
    if before and before[-1] in _TIES:
        return False
    start = [w for w in before if w not in updates._w("ok okay so now and but then please just only really also well")]
    if start in (["i"], ["we"]):
        return True
    touching = [i for i in items if i.b <= a and not message_gap(toks, i.b, a) or i.a >= b and not message_gap(toks, b, i.a)]
    if any(i.value is not None for i in touching):
        return False
    for u in ops:
        said = re.findall(r"[\w'’-]+", u.evidence.lower())
        if word not in said:
            continue
        lead = said[:said.index(word)]
        if all(w in updates._w("can could you we please now just then and ok so") for w in lead) and not any(i.b <= a for i in items):
            return True
        named = [i for i in items if i.b <= a and i.slot == u.slot]
        if u.op == "REMOVE" and named and all(i.value is None for i in items if i.b <= a) and not any(
                t[2] in _TIES for t in toks if named[-1].b <= t[0] < a):
            return True
    return False


_WHO = re.compile(r"\b(?:who|whose|whom)\b(.*)$|\b(?:people|persons?|ones|those|victims?|suspects?|men|women|guys|folks?)\s+(?:with|without|that|having)\b(.*)$", re.IGNORECASE)


def _about_others(message: str) -> bool:
    """"... who had kids": a person word inside a clause about the people counted is about somebody else."""
    m = _WHO.search(message)
    said = (m[1] or m[2] or "") if m else ""
    return bool(said) and not re.search(r"\d", said) and bool({"sex", "age_group"} & set(counted.demographics_asked(said)))


_WHOSE = re.compile(r"\b(?:who|whose|whom)\b(.*)$", re.IGNORECASE | re.DOTALL)
_BE = updates._w("is are was were be been has have had do did does not that got")


def _unread_clause(plan: dict, message: str) -> bool:
    """A who/whose clause narrows the people or the cases counted: each word of it has to be one the code can read."""
    if not (m := _WHOSE.search(message)):
        return False
    items = updates._items(message, plan) or []
    known = updates._GLUE | updates._KEEP | updates._ADD | updates._records(plan) | _BE
    return any(w[0][0].isalpha() and w[0].lower() not in known and not any(i.a <= m.start(1) + w.start() < i.b for i in items)
               for w in updates._WORD.finditer(m[1]))


def unreflected(x: dict, before: dict, plan: dict, message: str) -> str | None:
    """Every value the code can read in the message must stand in the new state, or have stood in the old one and gone."""
    asked = counted.demographics_asked(message)
    if x["sex"] is not None and updates.both_sexes(message):
        return "sex"
    for key, p in (("sex", "sex"), ("age_group", "age")):
        v = asked.get(key)
        if asked.get("ask") or v and x[p] != v and not (before[p] == v and x[p] != before[p]) and not (
                p == "sex" and x[p] is None and before[p] not in (None, v) and _BESIDE.search(message)):
            return p  # "the women too" after men: both, so no sex is right
    for i in updates._items(message, plan) or []:
        if i.value is None or i.slot in ("sex", "age", "rows"):
            continue
        if i.slot == "period":
            ok = any(z[0][:4] <= str(i.value) <= z[1][:4] for z in (x["period"], before["period"]))
        else:
            v = {_place(i.value)} if i.slot == "place" else set(i.value)
            ok = v <= x[i.slot] | before[i.slot]
        if not ok:
            return i.slot
    return None


def _tied(plan: dict, message: str) -> bool:
    """A preposition with an object the code cannot place: "near a school", "during storms"."""
    items = updates._items(message, plan) or []
    known = updates._GLUE | updates._KEEP | updates._ADD | updates._LIMIT | updates._records(plan) | updates._w("else everything total number figure count year years well")
    tied = False
    for m in updates._WORD.finditer(message):
        w = m[0].lower()
        if w in _TIES:
            tied = True
        elif w in ("a", "an", "the", "any", "some", "this", "that", "my", "our") and tied:
            continue
        else:
            if tied and w[0].isalpha() and w not in known and not _COMPARE.fullmatch(w) and not any(i.a <= m.start() < i.b for i in items):
                return True
            tied = False
    return False


def message_gap(toks: list, a: int, b: int) -> bool:
    """A word stands between the two positions."""
    return any(a <= t[0] < b for t in toks)


def _read(previous: dict, before: dict, x: dict, fields_plan: dict, ops: list[updates.ConstraintUpdate]) -> updates.Read:
    got = updates.Read()
    for p in ("sex", "age"):
        if x[p] != before[p]:
            updates._set(got, p, x[p])
    if x["crime"] != before["crime"]:
        had = list(previous.get("crime_types") or [])
        updates._set(got, "crime", tuple([t for t in had if t in x["crime"]] + sorted(x["crime"] - set(had))) or None)
    if x["place"] != before["place"]:
        names = {_place(n): n for n in [*(fields_plan.get("places") or []), *(str(u.value) for u in ops if u.slot == "place" and u.value), *(previous.get("places") or [])]}
        order = [_place(n) for n in previous.get("places") or []]
        updates._set(got, "place", tuple(names.get(p, p) for p in sorted(x["place"], key=lambda p: (p not in order, p))) or None)
        got.let_go = [str(n) for n in previous.get("places") or [] if _place(n) not in x["place"]]
    if x["comparison"] != before["comparison"]:
        got.changes |= {"comparison": "none", "include_percent_change": False, "metric": "count", "ranking_period": None, "rank_by_percent": False}
        got.changed.append("comparison")
    if x["period"] != before["period"]:
        got.changes |= {"time_start": x["period"][0], "time_end": x["period"][1]}
        got.changed.append("period")
    if x["rows"] != before["rows"]:
        left = [d for d in previous.get("dimensions") or [] if d in x["rows"]]
        left += sorted(x["rows"] - set(left))
        got.changes |= {"dimensions": left, "time_grain": next((d for d in left if d in ("year", "month")), "none"), "metric": "count", "top_n": None, "sort": None}
        got.changed.append("dimensions")
    return got


def applies(previous: dict, message: str) -> bool:
    """A plain count, whose whole state is the parts above. Anything else keeps the reader it has."""
    return previous.get("intent") == "data" and previous.get("dataset") in ("complaints", "arrests", "demographics") and \
        previous.get("metric") in ("count", "trend", "percent_change") and not previous.get("requires_graph_relationships") and \
        not previous.get("top_n") and not previous.get("cut_places") and not counted.only_demographics(message)


def _confirms(fields: dict, words: dict, before: dict, previous: dict, message: str) -> bool:
    """The fields say what the code read, apart from parts they leave empty: one the code did read, every part of a mere
    fragment (no dates at all: not a full question), or one the message does not touch and every word of it is read."""
    empty = (None, frozenset(), ("", ""))
    fragment = fields["period"] == ("", "") != before["period"]
    items = updates._items(message, previous) or []
    known = updates._GLUE | updates._KEEP | updates._ADD | updates._records(previous)
    read = all(not m[0][0].isalpha() or m[0].lower() in known or any(i.a <= m.start() < i.b for i in items) for m in updates._WORD.finditer(message))
    return all(fields[p] == words[p] or words[p] != before[p] and fields[p] in (*empty, before[p])
               or fields[p] in empty and (fragment or read and p not in {i.slot for i in items}) for p in PARTS if p != "cut")


_OTHER = ("dataset", "role", "subway_premises", "completed", "law_category", "metric", "area_mode", "requires_graph_relationships", "top_n", "sort",
          "types_left_out", "average_per", "ranking_period", "buildings", "shooting_measure", "with_city", "with_home", "share_part")


def outside(previous: dict, merged: dict) -> bool:
    """The code read a change of something that is none of the parts here (the subway, attempted crimes, other records).
    That reader, with its own checks of every word, stays in charge."""
    def v(plan: dict, k: str) -> object:
        x = plan.get(k)
        return "count" if k == "metric" and x in ("trend", "percent_change") else "complaints" if k == "dataset" and not x else \
            None if x in (None, "", [], "each", "incidents") or x is False and k != "completed" else x
    return any(v(previous, k) != v(merged, k) for k in _OTHER)


_SAID = (
    (re.compile(r"(?<!you )\bguys?\b", re.IGNORECASE), "men"), (re.compile(r"\b(?:ladies|lady)\b", re.IGNORECASE), "women"),
    # "older ones, 45 to 64": the numbers say which ages, the words before them only describe those
    (re.compile(r"\b(?:young|old)(?:er)?(?:\s+(?:adults?|ones|people))?\s*,?\s*(?=(?:aged?\s+)?\d\d\s*(?:-|–|to)\s*\d\d\b)", re.IGNORECASE), ""),
)
_A_YEAR_BACK = re.compile(r"\bback\s+(?:a|one|1)\s+year\b|\b(?:a|one|1)\s+year\s+back\b", re.IGNORECASE)


def plain(text: str) -> str:
    """The same words as the readers know them. Only for a value that stands in the text: nothing is added."""
    for rx, by in _SAID:
        text = rx.sub(by, text)
    return text


_LEAVES_OUT = updates._w("leave leaving out off exclude excluding except without minus skip omit drop remove cut")


def only_leaves_out(message: str) -> bool:
    """"Leave out the 75th precinct": an area the code reads as left out, and nothing else said."""
    found = scope.find(message)
    spans = [(a.start, a.end) for a in [*found.cut, *found.areas] if a.start is not None]
    return bool(found.cut) and all(any(a <= m.start() < b for a, b in spans) or m[0].lower() in updates._GLUE | _LEAVES_OUT
                                   for m in updates._WORD.finditer(message))


def decide(previous: dict, message: str, raw: dict, reported: list[updates.ConstraintUpdate], merged: dict | None) -> Decision:
    """`raw`: the planner's fields; `merged`: the code's own reading, None when it asks."""
    before, fields = state(previous), state(raw)
    if MODE == "C":
        message, reported = plain(message), [u.model_copy(update={"evidence": plain(u.evidence)}) for u in reported]
    if MODE == "C" and (_about_others(message) or _unread_clause(previous, message)):
        return Decision(ask=ASK, why="describes people")
    if MODE == "C" and _tied(previous, accounting._SUBWAY.sub(" ", message) if merged and merged.get("subway_premises") else message):
        return Decision(ask=ASK, why="tied word")
    if MODE == "C" and merged and outside(previous, merged):
        return Decision(why="another part")  # only after the clauses above: that reader takes "whose victim moved away" for the victims' records
    ops = updates.supported(reported, message)
    if MODE == "B":
        x, added = by_operations(before, ops, fields) if len(ops) == len(reported) and ops else (None, {})
        if x is None or x == before or not _agree(x, fields, added):
            return Decision(ask=ASK, why="readings differ")
        return Decision(read=_read(previous, before, x, raw, ops), why="agreed", state=x)
    words = state(merged) if merged else None
    if words and words["cut"] != before["cut"]:
        return Decision(why="exclusion", clear=only_leaves_out(message) and {**words, "cut": before["cut"]} == before)  # the planner has no field for an area to leave out: only the code reads it, by its strict rules
    if len(ops) != len(reported):
        return Decision(ask=ASK, why="operation without evidence")
    active, added = [u for u in ops if u.op != "KEEP" or u.slot in ("cut", "other")], {}
    if active:
        x, added = by_operations(before, ops, fields)
        if x is None or x == before:
            return Decision(ask=ASK, why="operation cannot be carried out")
        if not _agree(x, fields, added) and x != words:
            return Decision(ask=ASK, why="readings differ")
    elif fields == before and words and words != before:
        if _BESIDE.search(message) or words["comparison"] and any(i.slot == "period" and i.value for i in updates._items(message, previous) or []):
            return Decision(ask=ASK, why="add or replace")  # a year beside a comparison: of the two, or instead of them?
        return Decision(why="words alone")  # the planner saw no change; the code read one by its own strict rules
    elif fields == before:
        return Decision(ask=ASK, why="no change found")
    elif words and words != before and _confirms(fields, words, before, previous, message):
        if _BESIDE.search(message) and any(before[p] and not before[p] <= words[p] for p in ("crime", "place")):
            return Decision(ask=ASK, why="add or replace")  # "count burglaries too": nothing may go, and no operation says ADD
        return Decision(why="words confirmed")  # the fields say what the code read, or left that part empty: its reader checks every word
    elif fields["cut"] == before["cut"] and all(fields[p] or p == "comparison" or fields[p] == before[p] for p in PARTS):
        x = fields  # every change is a value, and `ungrounded` looks for it in the message; a part that only went away needs an operation
    else:
        return Decision(ask=ASK, why="change without evidence")
    if _BESIDE.search(message) and not added and any(x[p] and before[p] and x[p] != before[p] for p in ("sex", "crime", "place")):
        return Decision(ask=ASK, why="add or replace")
    if part := ungrounded(x, before, previous, message, words):
        return Decision(ask=ASK, why=f"{part} without a source")
    got = _read(previous, before, x, raw, ops)
    if part := unreflected(x, before, previous, message):
        return Decision(ask=ASK, why=f"{part} not held")
    if why := unheld({**previous, **got.changes}, message, raw.get("constraints") or [], active, previous):
        return Decision(ask=ASK, why=why)
    return Decision(read=got, why="agreed", state=x)


def query_problems(want: dict, plan: dict, places: list[dict], sql: str, params: dict) -> list[str]:
    """The compiled query against the validated state: every filter of it there, and no other."""
    out = []
    got = state({**plan, "places": [p.get("mentioned") for p in places if not p.get("cut")]})
    out += [f"{p} of the plan" for p in PARTS if p not in ("rows", "cut") and got[p] != want[p]]
    flat = [v for x in (params or {}).values() for v in (x if isinstance(x, list | tuple) else [x])]
    if {v for v in flat if v in _TYPES()} != set(want["crime"]):
        out.append("crime type")
    if {v for v in flat if v in updates_bands()} != ({want["age"]} if want["age"] else set()):
        out.append("age")
    if {v[0] for v in flat if v in ("M", "F", "Male", "Female")} != ({want["sex"][0]} if want["sex"] else set()):
        out.append("sex")
    if want["comparison"] is None and want["period"][0] not in map(str, flat) and int(want["period"][0][:4]) not in flat:
        out.append("period")
    if ("month" in want["rows"]) != bool(re.search(r"\bmonth\b", sql, re.IGNORECASE)):
        out.append("rows")
    return out


def _TYPES() -> set[str]:
    from nyc_crime_rag.prompts import CRIME_TYPES
    return {t.strip() for t in CRIME_TYPES.split(",")}
