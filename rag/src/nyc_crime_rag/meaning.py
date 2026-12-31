"""Does the plan hold what the question limits? The part of the check that needs no list of English words.

accounting.py finds the words that stand where a limit stands. This module compares such a phrase with
the plan, whose fields are few and known:

* explained: the phrase says what a field of the plan already holds. "For every 100,000 people" is the
  rate; "vehicles got stolen" is motor vehicle theft; "the Manhattan side of it" is the overlap of two areas;
* a restriction: the phrase narrows the count and no field holds it. "Per 100,000 commuters",
  "motorcycles were stolen", "basements only", "limited to electronics", "victims of arrested robbers".
  Those are named to the user, and no figure is given.

A phrase is explained only by the plan that goes to the compiler, never by what the planner says about
itself, so a planner that drops a limit without a word is still caught."""

from __future__ import annotations

import re

from nyc_crime_rag import scope

Span = tuple[int, int]
_I = re.IGNORECASE

# ── explained by the plan ───────────────────────────────────────────────────────────────

# The whole class of things a crime type is about. Never a part of it: a motorcycle or a van is a kind
# of vehicle the data does not tell apart.
_CLASS = {"Motor Vehicle Theft": re.compile(r"\b(?:(?:motor\s+)?vehicles?|automobiles?|autos?|cars?)\b", _I)}
_PEOPLE = re.compile(r"\b(?:folks?|individuals?|human\s+beings?)\b", _I)  # the same as "people"
_RESIDENTS = r"(?:people|persons?|residents?|inhabitants?|population|habitantes|residentes|personas)"
_BASE = re.compile(rf"\b(?:per|for\s+(?:every|each)|(?:out\s+of|in|among)\s+(?:every|each)|every|each|por\s+cada)\s+(?:100,?000|100\s?k|(?:one\s+|a\s+)?hundred\s+thousand)\b"
                   rf"(?:\s+(?P<ok>(?:\w+\s+)?{_RESIDENTS}(?:\s+(?:who\s+|that\s+)?(?:live|living|reside|residing))?)\b|[\s-]+(?P<w>[^\W\d_]+))?", _I)
_SAID_UNDER_18 = re.compile(r"\b(?:under|below|younger\s+than)\s+(?:18|eighteen)\b", _I)
_PART = re.compile(r"\b(?:sides?|part|portion|section|half)(?:\s+of(?:\s+it)?)?\b", _I)


_THEFTS = {"Motor Vehicle Theft", "Grand Larceny", "Petit Larceny"}
_TAKEN = re.compile(r"\b(?:stolen|stole|steal(?:ing|s)?|swiped|thieves)\b", _I)
_ONES = re.compile(r"\bones?\b(?!\s+(?:in\s+)?(?:year|month|total|chart|table|by|of|borough|precinct|area|neighbou?rhood|single|number|figure|or|more|time|day|week|place|hundred|thousand))"
                   r"(?<!which one)(?<!that one)(?<!this one)(?<!number one)(?<!any one)(?<!each one)", _I)
_YOUNG = re.compile(r"\b(?:teen(?:ager)?s?|youths?|kids?|children|adolescents?)\b", _I)


def counted(plan: dict, message: str) -> list[Span]:
    """Words that name the thing counted, given the plan."""
    types = plan.get("crime_types") or []
    rx = [_PEOPLE]
    if len(types) == 1 and types[0] in _CLASS:
        rx.append(_CLASS[types[0]])
    if types and set(types) <= _THEFTS:
        rx.append(_TAKEN)
    if plan.get("age_group") == "<18" and _SAID_UNDER_18.search(message):
        rx.append(_YOUNG)  # "teenagers, I mean under 18": the words give the group themselves
    out = [m.span() for r in rx for m in r.finditer(message)]
    if ones := list(_ONES.finditer(message)):  # "just the ones with witnesses", "(daylight ones)": the crimes again
        out += [m.span() for m in ones if re.search(r"\w", message[:m.start()])]
    return out


def explained(plan: dict, message: str) -> list[Span]:
    """Phrases that say what a field of the plan already holds."""
    out: list[Span] = []
    if plan.get("metric") == "rate_per_100k":
        out += [m.span("ok") if m["ok"] else (m.start(), m.end()) for m in _BASE.finditer(message) if not _other_base(m)]
        out += [(m.start(), m.end()) for m in _BASE.finditer(message) if m["ok"]]
    if plan.get("area_mode") == "within":
        out += [m.span() for m in _PART.finditer(message)]
    return out


# ── restrictions no field holds ─────────────────────────────────────────────────────────

_SMALL_WORDS = ("in on at of for from by to and or the a an is are was were did does do has had have during within across between since than with that which who "
                "en de por para y o la el")
_SMALL = frozenset(_SMALL_WORDS.split())


def _other_base(m: re.Match) -> bool:
    return bool(m["w"]) and m["w"].lower() not in _SMALL and not scope.find(m["w"]).areas


_NARROWED = re.compile(r"\b(?:limit(?:ed|ing)?|restrict(?:ed|ing)?|confin(?:ed|ing)|narrow(?:ed|ing)?(?:\s+down)?|filter(?:ed|ing)?(?:\s+down)?)\s+(?:it\s+|them\s+|this\s+|that\s+)?(?:to|by|for|on)\s+", _I)
_ONLY = re.compile(r"\b(?:only|solely|exclusively|strictly|alone)\b", _I)
_BY_POLICE = re.compile(r"\b(?:(?:police|cops?|officers?|nypd)(?:[\s-]+involved)?\s+(?:shootings?|killings?|assaults?|homicides?|murders?)|(?:shot|killed|assaulted|robbed)\s+by\s+(?:the\s+|an?\s+)?(?:police|cops?|officers?|nypd))\b"
                        r"(?!\s+(?:data|reports?|figures?|numbers?|stat\w*|records?|complaints?|arrests?|counts?))", _I)
def restrictions(plan: dict, message: str) -> list[Span]:
    """Phrases whose shape alone says that they narrow the count, and that no field can hold."""
    out = [m.span() for m in _BY_POLICE.finditer(message)]
    if plan.get("metric") == "rate_per_100k":
        out += [m.span() for m in _BASE.finditer(message) if _other_base(m)]
    return out


def narrowed(toks: list, text: str) -> list[tuple[int, int]]:
    """"basements only", "limited to electronics", ", at gunpoint": (first, last) token of each phrase
    that narrows the question and holds a word nobody could place. `toks` are accounting's tokens."""
    out: list[tuple[int, int]] = []

    def odd(i: int) -> bool:
        return toks[i].tag in ("unknown", "situated")

    for m in _NARROWED.finditer(text):
        i = next((k for k, t in enumerate(toks) if t.a >= m.end()), None)
        j = i
        while j is not None and j < len(toks) and j - i < 5 and toks[j].tag != "stop":
            if odd(j):
                out.append((j, j))
                break
            j += 1
    for m in _ONLY.finditer(text):
        i = next((k for k, t in enumerate(toks) if t.a == m.start()), None)
        if i is None:
            continue
        j = i - 1
        while j >= 0 and odd(j):
            j -= 1
        if j < i - 1 and not (j >= 0 and toks[j].text.lower() in ("i", "we", "you", "my", "our")):
            out.append((j + 1, i - 1))  # "scooters only"
        k = i + 1
        while k < len(toks) and toks[k].text.lower() in _SMALL:
            k += 1
        if k < len(toks) and odd(k) and not (i and toks[i - 1].text.lower() in ("i", "we", "you")):
            out.append((k, k))  # "only scooters"
    for m in _TAKEN.finditer(text):  # "stolen packages": what was taken, unless it is the crime type itself
        i = next((k for k, t in enumerate(toks) if t.a == m.start()), None)
        if m[0].lower() == "stolen" and i is not None and i + 1 < len(toks) and odd(i + 1):
            out.append((i, i + 1))
    out += told_apart(toks)
    start = 0
    for i in range(len(toks) + 1):  # a fragment of its own at the end: "robberies in 2024, gunpoint"
        if i == len(toks) or toks[i].tag == "stop" or toks[i].text in "()":
            last = i == len(toks) or toks[i].text in ".?!)"
            part = [k for k in range(start, i) if toks[k].text.lower() not in _SMALL and toks[k].tag != "aux"]
            if last and start and part and len(part) <= 3 and all(odd(k) and toks[k].text[0].isalpha() for k in part) and toks[start - 1].text in ",;:(" \
                    and any(t.tag == "noun" for t in toks[:start - 1]):
                out.append((part[0], part[-1]))
            start = i + 1
    return out


# What is said of every crime in the count, or of the count itself. Any other verb about them picks some out.
_SAID_OF_ALL = frozenset(["happened", "occurred", "reported", "recorded", "committed", "registered", "logged", "filed", "counted", "compared", "combined", "documented", "listed", "published", "tracked", "noted", "noticed", "received", "handled", "increased", "decreased", "declined", "changed", "dropped", "climbed", "peaked", "jumped", "surged", "dipped", "doubled", "halved", "trended", "improved", "worsened", "moved", "grouped", "sorted", "ranked", "ordered", "added", "totaled", "totalled", "summed", "based", "needed", "wanted", "asked", "observed", "suffered", "experienced"])
_PAST = frozenset(["made", "went", "led", "took", "ran", "cost", "lay", "kept", "left", "stood", "became", "got", "caught", "brought", "drew", "won", "lost", "sent", "turned"])


def told_apart(toks: list) -> list[tuple[int, int]]:
    """"Robberies in Brooklyn in 2024 remained open", "... made headlines": a verb of its own about the
    crimes counted, after their place and dates, picks some of them out."""
    out = []
    for i, t in enumerate(toks[:-1]):
        low = t.text.lower()
        if t.tag not in ("plain", "situated", "unknown") or low in _SAID_OF_ALL or not (low in _PAST or re.fullmatch(r"[a-z]{3,}ed", low)):
            continue
        j = i - 1
        while j >= 0 and (toks[j].tag == "known" or toks[j].text.lower() in _SMALL):
            j -= 1
        if j < 0 or toks[j].tag != "noun" or i - j < 2 or toks[i - 1].tag != "known" or toks[i + 1].tag not in ("plain", "situated", "unknown"):
            continue
        if not any(x.text.lower() in ("in", "on", "at", "during", "for", "from", "since", "en") for x in toks[j + 1:i]):
            continue  # "how many assaults Brooklyn racked up": said of the area
        if low == "took" and toks[i + 1].text.lower() == "place" or toks[i + 1].text.lower() in _SMALL:
            continue
        out.append((i, i + 1))
    return out


def head(toks: list) -> tuple[int, int] | None:
    """The thing counted when the question names one no field knows: "how many veterans were robbed"."""
    for i in range(len(toks) - 2):
        if toks[i].text.lower() == "how" and toks[i + 1].text.lower() == "many":
            j = i + 2
            while j < len(toks) and toks[j].tag not in ("aux", "tie", "not", "stop", "noun") and j - i < 7:
                j += 1
            if j < len(toks) and toks[j].tag in ("noun", "stop"):
                continue
            last = j - 1
            if last >= i + 2 and toks[last].tag in ("unknown", "situated"):
                return next(k for k in range(i + 2, j) if toks[k].tag in ("unknown", "situated")), last
    return None
