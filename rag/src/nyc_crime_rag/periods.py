"""The period a message asks for, read by code: every date in it, how they join, and nothing lost.

One period is what a query can hold. Dates that make one period ("March of last year", "since 2022
but before 2025", "2025 excluding December") are read as it; two periods of the same length a
year or more apart are a comparison; anything else ("June and August", "2021 to 2024 except 2022")
is said to be separate periods, never pooled into the span that covers them.
"""

from __future__ import annotations

import calendar
import datetime as dt
import itertools
import re
from dataclasses import dataclass, field

FIRST = dt.date(2006, 1, 1)
_EN = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
       "november", "december")
_ES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
       "noviembre", "diciembre")
_MONTHS = {n: i + 1 for names in (_EN, _ES) for i, n in enumerate(names)} | \
    {n[:3]: i + 1 for i, n in enumerate(_EN)} | {"sept": 9}
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "twelve": 12, "a": 1, "an": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6}
_N = r"(?:\d{1,3}|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")"
_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "last": 4, "final": 4,
        "primer": 1, "segundo": 2, "tercer": 3, "cuarto": 4, "último": 4, "ultimo": 4, "primera": 1, "segunda": 2}
_LONG = "|".join([*(n for n in _EN if n not in ("may", "march")), *_ES])
_SHORT = "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_M = rf"(?:{_LONG}|may|march|(?:{_SHORT})\b\.?)"
_OF = r"(?:\s*,\s*|\s+(?:of|in|de|del|for)\s+(?:the\s+)?|\s+)"
_YEAR = (rf"(?:(?:19|20)\d{{2}}(?!\d|s\b|,\d|\s*%|\.\d)|(?:the\s+)?(?:last|this|previous|past|current|prior)\s+year(?!s)|(?:el\s+)?a[nñ]o\s+pasado|"
         rf"este\s+a[nñ]o|{_N}\s+years?\s+ago|hace\s+{_N}\s+a[nñ]os?)")
_DAYNO = r"\d{1,2}(?:st|nd|rd|th)?(?![\d:])"
# Each reader: (name, pattern). Earlier ones win where two overlap.
_READERS = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in (
    ("skip", (r"\bas\s+of\s+(?:today|now)\b|\b(?:up\s+)?(?:to|until|till)\s+(?:date|now|today)\b|\bso\s+far\b(?!\s+this)|\bhasta\s+(?:hoy|ahora)\b|"
             r"\b(?:2020|2010)\s+census\b|\bcensus\s+(?:of\s+)?(?:2020|2010)\b")),
    ("iso", r"\b(?P<iy>\d{4})-(?P<im>\d{2})-(?P<id>\d{2})\b"),
    ("us", r"\b(?P<um>\d{1,2})/(?P<ud>\d{1,2})/(?P<uy>\d{4})\b"),
    ("md", rf"\b(?P<m>{_M})\s*(?P<d>{_DAYNO})(?!\s*(?:to|-|–|through)\s*\d{{4}})(?:{_OF}(?P<y>{_YEAR}))?"),
    ("dm", rf"\b(?P<d>{_DAYNO})\s+(?:of\s+|de\s+)?(?P<m>{_M})(?![a-z])(?:{_OF}(?P<y>{_YEAR}))?"),
    ("part", rf"\b(?:the\s+|el\s+|la\s+)?(?P<o>{'|'.join(_ORD)})\s+(?P<u>quarter|half|trimestre|semestre|mitad)(?:{_OF}(?P<y>{_YEAR}))?"),
    ("part", rf"\bq(?P<q>[1-4])\b(?:{_OF}(?P<y>{_YEAR}))?|\b(?P<y2>(?:19|20)\d{{2}})\s*q(?P<q2>[1-4])\b"),
    ("ends", rf"\b(?:the\s+)?(?P<e>first|last|final)\s+(?P<n>{_N})\s+(?P<u>months?|weeks?|days?){_OF}(?P<y>{_YEAR})"),
    ("season", (rf"\b(?:(?P<rel>last|this|past)\s+)?(?P<s>summer|spring|autumn|winter|verano|primavera|oto[nñ]o|invierno|"
               rf"(?:(?<=the )|(?<=last )|(?<=this )|(?<=in )|(?<=during )|(?<=of ))fall|fall(?=\s+(?:of\s+)?(?:19|20)\d{{2}}))"
               rf"(?:{_OF}(?P<y>{_YEAR}))?(?!\s+(?:of|in)\b)")),
    ("month", rf"(?:(?P<rel>last|this|past|previous)\s+)?(?<![a-z])(?P<m>{_LONG}|(?:{_SHORT})\b\.?)(?![a-z])(?:{_OF}(?P<y>{_YEAR}))?"),
    # "may" and "march" are also ordinary words: they need a date word beside them
    ("month", (rf"(?:(?<=\bin )|(?<=\bto )|(?<=\band )|(?<=\bfrom )|(?<=\bsince )|(?<=\bthrough )|(?<=\bbetween )|(?<=\bduring )|"
              rf"(?<=\bor )|(?<=\blast )|(?<=\bjust )|(?<=\bonly )|(?<=\bof )|(?<=\bfor )|(?<=\bby )|(?<=\buntil )|(?<=\bbefore )|"
              rf"(?<=\bafter )|(?<=\bevery )|(?<=\beach )|(?<=\bexcluding )|(?<=\bexcept )|(?<=\bwithout )|(?<=-)|(?<=–))(?P<m>may|march)(?![a-z])(?:{_OF}(?P<y>{_YEAR}))?|"
              rf"\b(?P<m2>may|march)(?=\s+(?:\d|to\b|through\b|of\b|and\s+\w+\s+\d)){_OF}?(?P<y3>{_YEAR})?")),
    ("decade", r"\b(?:the\s+)?(?P<dec>(?:19|20)\d0)s\b"),
    ("ever", (r"\b(?:ever|all[\s-]time|in\s+(?:its\s+|the\s+)?history|on\s+record|since\s+(?:records\s+began|the\s+beginning)|"
             r"(?:in|over|across)\s+all\s+(?:the\s+)?years|(?:over|through(?:out)?)\s+the\s+years)\b")),
    ("year", rf"(?<![\d$#,.])\b(?P<y>{_YEAR})"),
)]
# Dates this reader does not turn into a period; the planner's dates are then checked, not replaced.
_LOOSE = re.compile(r"\b(?:weeks?|weekends?|holidays?|christmas|thanksgiving|halloween|easter|new\s+year['’]?s|quarters?|early|mid|late|"
                    r"beginning|end\s+of|start\s+of|semanas?|navidad|earlier|later|before\s+that|after\s+that|"
                    r"(?:following|next|preceding)\s+(?:year|month))\b|"
                    r"\b(?:year|month)\s+(?:before|after|earlier|later)\b|\bhalf\b(?=\s+of\s+(?:19|20)\d)", re.IGNORECASE)
_RANGE = re.compile(r"^\s*,?\s*(?:back\s+)?(?:to|through|thru|until|till|up\s+to|-|–|a|al|hasta)\s*(?:the\s+)?(?:(?:start|end|beginning)\s+of\s+)?$",
                    re.IGNORECASE)
_AND = re.compile(r"^\s*(?:,|and|or|&|/|y|o|vs\.?|versus|,\s*(?:and|or)|(?:compared|relative)\s+(?:to|with)|than(?:\s+in)?|against|with|over)"
                  r"\s*(?:in\s+|for\s+|the\s+|en\s+)?$", re.IGNORECASE)
_SINCE = re.compile(r"\b(?:since|from|starting(?:\s+in)?|beginning(?:\s+in)?|desde)\s+(?:the\s+(?:start|beginning)\s+of\s+|el\s+|en\s+)?$",
                    re.IGNORECASE)
_AFTER = re.compile(r"\b(?:after|post|later\s+than|despu[eé]s\s+de)[\s-]+(?:the\s+)?$", re.IGNORECASE)
_BEFORE = re.compile(r"\b(?:before|prior\s+to|pre|earlier\s+than|antes\s+de(?:l)?)[\s-]+(?:the\s+)?$", re.IGNORECASE)
_UNTIL = re.compile(r"\b(?:until|till|through|thru|up\s+to|by|hasta)\s+(?:the\s+end\s+of\s+)?$", re.IGNORECASE)
_NOT = re.compile(r"\b(?:exclud(?:e|es|ing)|except(?:ing)?(?:\s+for)?|other\s+than|besides|apart\s+from|aside\s+from|without|"
                  r"(?:not|don['’]t|do\s+not)\s+(?:count(?:ing)?|includ(?:e|ing)|in)|leaving\s+out|leave\s+out|minus|skip(?:ping)?|"
                  r"ignor(?:e|ing)|omit(?:ting)?|but\s+not(?:\s+in)?|excepto|salvo|sin(?:\s+contar)?|menos)\s+(?:for\s+|in\s+|the\s+|en\s+)*$",
                  re.IGNORECASE)
_EVERY = re.compile(r"\b(?:every|each|cada)\s+$", re.IGNORECASE)
_YEARLY = re.compile(r"\b(?:each|every|per|cada)\s+(?:year|a[nñ]o)\b", re.IGNORECASE)
_RANK_BY = re.compile(r"\bby\s+(?:the\s+|their\s+|its\s+)?(?:19|20)\d{2}\s+(?:rate|count|total|number|figure)s?\b", re.IGNORECASE)
_LAST_N = re.compile(rf"\b(?:last|past|previous|[uú]ltim[oa]s)\s+(?P<n>\d{{1,3}}|{'|'.join(k for k in _NUM if k not in ('a', 'an', 'un', 'una'))})\s+"
                     r"(?:full\s+|calendar\s+)?(?:days?|weeks?|months?|years?|d[ií]as?|semanas?|mes(?:es)?|a[nñ]os?)\b", re.IGNORECASE)
_LAST_UNIT = re.compile(r"\b(?:(?:this|last|past|previous)\s+(?:month|week)|yesterday|today|tonight|ayer|hoy|este\s+mes|"
                        r"(?:el\s+)?mes\s+pasado|(?:la\s+)?semana\s+pasada)\b", re.IGNORECASE)
_LATEST_FULL = re.compile(r"\b(?:the\s+)?(?:latest|last|most\s+recent)\s+(?:full|complete)\s+year\b", re.IGNORECASE)


@dataclass(frozen=True)
class Span:
    start: dt.date
    end: dt.date
    kind: str  # year | month | day | other
    a: int = 0
    b: int = 0


@dataclass
class Reading:
    """none: no date named; one: one period; pair: two periods to set side by side; separate:
    several periods no one query covers; years or run: neighboring ones; until: an end with no
    start; backwards: it ends before it starts; loose: dates only the planner may read."""

    kind: str
    spans: list[Span] = field(default_factory=list)
    at: list[tuple[int, int]] = field(default_factory=list)  # where the dates stand in the text

    @property
    def start(self) -> dt.date:
        return self.spans[0].start

    @property
    def end(self) -> dt.date:
        return self.spans[-1].end


def _mend(y: int, m: int) -> dt.date:
    return dt.date(y, m, calendar.monthrange(y, m)[1])


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUM[s.lower()]


def _year(text: str | None, today: dt.date) -> int | None:
    if not text:
        return None
    low = text.lower()
    if m := re.search(r"\d{4}", low):
        return int(m[0])
    if m := re.search(rf"({_N})\s+(?:years?\s+ago|a[nñ]os?)", low):
        return today.year - _num(m[1])
    return today.year if re.search(r"this|current|este", low) else today.year - 1


@dataclass
class _Atom:
    name: str
    a: int
    b: int
    year: int | None  # None: not said beside it
    make: object  # year -> (start, end) or None
    kind: str


def _atom(name: str, m: re.Match, today: dt.date) -> _Atom | None:
    g = {k: v for k, v in m.groupdict().items() if v}
    y = _year(g.get("y") or g.get("y2") or g.get("y3"), today)

    def atom(kind, make, year=y):
        return _Atom(name, m.start(), m.end(), year, make, kind)

    if name == "iso":
        return atom("day", lambda _: (dt.date(int(g["iy"]), int(g["im"]), int(g["id"])),) * 2, int(g["iy"]))
    if name == "us":
        return atom("day", lambda _: (dt.date(int(g["uy"]), int(g["um"]), int(g["ud"])),) * 2, int(g["uy"]))
    if name in ("md", "dm"):
        mo, d = _MONTHS[g["m"].lower().rstrip(".")], int(re.match(r"\d+", g["d"])[0])
        return atom("day", lambda y: (dt.date(y, mo, d),) * 2)
    if name == "part":
        q = g.get("q") or g.get("q2")
        half = not q and re.match("half|semestre|mitad", g["u"], re.IGNORECASE)
        n = int(q) if q else _ORD[g["o"].lower()]
        if half:
            n = 2 if n == 4 else n
            return atom("other", lambda y: (dt.date(y, 6 * n - 5, 1), _mend(y, 6 * n))) if n < 3 else None
        return atom("other", lambda y: (dt.date(y, 3 * n - 2, 1), _mend(y, 3 * n)))
    if name == "ends":
        n, unit, first = _num(g["n"]), g["u"][0].lower(), g["e"].lower() == "first"
        if unit == "m":
            return atom("other", lambda y: (dt.date(y, 1, 1), _mend(y, n)) if first else (dt.date(y, 13 - n, 1), dt.date(y, 12, 31))) \
                if 1 <= n <= 12 else None
        days = dt.timedelta(days=n * (7 if unit == "w" else 1) - 1)
        return atom("other", lambda y: (dt.date(y, 1, 1), dt.date(y, 1, 1) + days) if first else
                    (dt.date(y, 12, 31) - days, dt.date(y, 12, 31)))
    if name == "season":
        s = g["s"].lower()
        if s.startswith(("winter", "invierno")):
            return atom("loose", None)  # "winter 2024": which December?
        rel = (g.get("rel") or "").lower()
        first = 6 if s.startswith(("summer", "verano")) else 3 if s.startswith(("spring", "primavera")) else 9
        if rel and y is None:
            y = today.year - (rel != "this" and _mend(today.year, first + 2) >= today)
        return atom("season", lambda y: (dt.date(y, first, 1), _mend(y, first + 2)), y)
    if name == "month":
        mo = _MONTHS[(g.get("m") or g["m2"]).lower().rstrip(".")]
        if g.get("rel") and y is None and re.match("last|past|previous", g["rel"], re.IGNORECASE):
            y = today.year - (mo >= today.month)
        elif g.get("rel") and y is None:
            y = today.year
        return atom("month", lambda y: (dt.date(y, mo, 1), _mend(y, mo)), y)
    if name == "decade":
        d = int(g["dec"])
        return atom("other", lambda _: (dt.date(d, 1, 1), dt.date(d + 9, 12, 31)), d)
    if name == "ever":
        return atom("ever", lambda _: (FIRST, dt.date.max), 0)
    return atom("year", lambda y: (dt.date(y, 1, 1), dt.date(y, 12, 31)))


def _atoms(text: str, today: dt.date, relative) -> tuple[list[_Atom], list[tuple[int, int]]]:
    taken: list[tuple[int, int]] = []
    skipped: list[tuple[int, int]] = []
    out: list[_Atom] = []

    def free(a, b) -> bool:
        return not any(a < y and x < b for x, y in taken)

    for m in _RANK_BY.finditer(text):
        taken.append(m.span())
        skipped.append(m.span())
    for m in _LATEST_FULL.finditer(text):
        taken.append(m.span())
        out.append(_Atom("rel", *m.span(), 0, lambda _: (dt.date(today.year - 1, 1, 1), dt.date(today.year - 1, 12, 31)), "year"))
    for name, rx in _READERS[:8]:  # the forms that may hold "last three months of 2024"
        for m in rx.finditer(text):
            if free(*m.span()):
                taken.append(m.span())
                if name == "skip":
                    skipped.append(m.span())
                elif at := _atom(name, m, today):
                    out.append(at)
    for rx in (_LAST_N, _LAST_UNIT):
        for m in rx.finditer(text):
            if free(*m.span()):
                got = relative(m[0])
                if got:
                    taken.append(m.span())
                    out.append(_Atom("rel", *m.span(), 0, lambda _, got=got: got, "other"))
    for name, rx in _READERS[8:]:
        for m in rx.finditer(text):
            if m.end() > m.start() and free(*m.span()) and (at := _atom(name, m, today)):
                taken.append(m.span())
                out.append(at)
    return sorted(out, key=lambda x: x.a), skipped


def read(text: str, today: dt.date, relative, default_year: int | None = None,
         base: tuple[dt.date, dt.date] | None = None) -> Reading:
    """The dates of `text`. `relative(phrase)` gives (start, end) of "last month", "past 30 days".
    `default_year` is the year of a month or quarter that names none (a follow-up's), `base` the
    period a date is left out of when the text names no other ("without December?")."""
    atoms, skipped = _atoms(text, today, relative)
    at = [(x.a, x.b) for x in atoms] + skipped
    if not atoms:
        return Reading("loose" if _LOOSE.search(text) else "none", [], at)
    blank = text
    for a, b in at:
        blank = blank[:a] + " " * (b - a) + blank[b:]
    if _LOOSE.search(blank) or any(x.kind == "loose" for x in atoms):
        return Reading("loose", _spans([x for x in atoms if x.kind != "loose"], default_year, today), at)
    # A year that only says which year a month is in ("in 2025, how many in June?") is not a period.
    part = [x for x in atoms if x.kind in ("month", "season", "part", "day")]
    open_years = [z for z in atoms if z.kind == "year" and any(rx.search(text[:z.a]) for rx in (_SINCE, _AFTER, _BEFORE))]
    if part and (_YEARLY.search(text) or any(x.kind == "season" and text[x.b:x.b + 1] == "s" for x in part)
                 or any(x.year is None and not any(rx.search(text[:x.a]) for rx in (_SINCE, _AFTER, _BEFORE, _UNTIL)) for x in part) and open_years):
        return Reading("separate", _spans(part, today.year, today), at)  # "in June since 2022": the same month of several years
    bare = [x for x in atoms if x.year is None]
    if bare:
        for i, x in enumerate(atoms):
            if x.year is not None:
                continue
            near = [z for z in atoms[i + 1:] if z.year] or [z for z in reversed(atoms[:i]) if z.year]
            x.year = near[0].year if near else default_year
            if near and near[0].kind == "year" and near[0].name != "rel" and not _NOT.search(text[:x.a]) and not (
                    near[0].a > x.a and _linked(text, x, near[0])):
                near[0].kind = "used"
        atoms = [x for x in atoms if x.kind != "used"]
    try:
        return _join(text, atoms, today, at, base)
    except ValueError:  # 30 February
        return Reading("loose", [], at)


def _linked(text: str, x, y) -> bool:
    gap = text[x.b:y.a]
    return bool(_RANGE.match(gap) or _AND.match(gap)) and not re.match(r"^\s*,\s*$", gap)


def _spans(atoms: list[_Atom], default_year: int | None, today: dt.date) -> list[Span]:
    out = []
    for x in atoms:
        y = x.year if x.year is not None else default_year
        if y is None:
            continue
        try:
            s = x.make(y)
        except ValueError:
            continue
        out.append(Span(s[0], min(s[1], today), x.kind, x.a, x.b))
    return out


def _join(text: str, atoms: list[_Atom], today: dt.date, at: list[tuple[int, int]], base=None) -> Reading:
    if any(x.year is None for x in atoms):
        return Reading("loose", [], at)
    spans: list[Span] = []
    outs: list[Span] = []
    lower, upper = None, None
    i = 0
    excluding = False
    while i < len(atoms):
        x = atoms[i]
        s, e = x.make(x.year)
        e = max(s, min(e, dt.date(today.year, 12, 31)))
        before = text[:x.a]
        gap = text[x.b:atoms[i + 1].a] if i + 1 < len(atoms) else None
        a, b = x.a, x.b
        if gap is not None and (_RANGE.match(gap) or (re.search(r"\b(?:between|entre)\s+(?:the\s+)?$", before, re.IGNORECASE)
                                                      and re.match(r"^\s*(?:and|y)\s*(?:the\s+)?$", gap, re.IGNORECASE))):
            z = atoms[i + 1]
            ze = z.make(z.year)[1]
            if s > ze and x.year == z.year:  # "November to February 2025"
                s, _ = x.make(x.year - 1)
            e, b = min(ze, dt.date(today.year, 12, 31)), z.b
            i += 1
            if s > e:
                return Reading("backwards", [Span(s, e, "range", a, b)], at)
        elif _SINCE.search(before) and x.name != "ever":
            lower = max(lower or FIRST, s)
            i += 1
            continue
        elif _AFTER.search(before):
            lower = max(lower or FIRST, e + dt.timedelta(days=1))
            i += 1
            continue
        elif _BEFORE.search(before):
            upper = min(upper or today, s - dt.timedelta(days=1))
            i += 1
            continue
        elif _UNTIL.search(before) and (lower or not spans):
            if lower is None:
                return Reading("until", [Span(s, e, x.kind, a, b)], at)
            upper = min(upper or today, e)
            i += 1
            continue
        if _EVERY.search(before) and x.kind in ("month", "season"):
            return Reading("separate", [Span(s, e, x.kind, a, b)], at)
        prev = atoms[i - 1] if i else None
        excluding = bool(_NOT.search(before)) or (excluding and prev is not None and bool(
            _AND.match(text[(outs[-1].b if outs else prev.b):x.a])))
        (outs if excluding else spans).append(Span(s, e, x.kind if b == x.b else "range", a, b))
        i += 1
    if lower or upper:
        spans.append(Span(lower or FIRST, upper or today, "range"))
    if not spans and outs and base:
        spans.append(Span(*base, "range"))
    if not spans:
        # Only a period to leave out: of what is for the planner's dates to say.
        return Reading("separate", outs, at)
    spans = list(dict.fromkeys(spans))
    uniq: list[Span] = []
    for s in spans:
        if not any((s.start, s.end) == (u.start, u.end) for u in uniq):
            uniq.append(s)
    # "in 2025 ... in June 2025": the part is what is asked for only when nothing joins them
    whole = [s for s in uniq if not any(o is not s and s.start <= o.start and o.end <= s.end for o in uniq)]
    if len(whole) < len(uniq):
        order = sorted(uniq, key=lambda s: s.a)
        if any(_linked(text, x, y) for x, y in itertools.pairwise(order)):
            return Reading("separate", order, at)  # "June 2025 against all of 2025"
    parts = sorted(whole, key=lambda s: s.start)
    if outs:
        if len(parts) != 1:
            return Reading("separate", parts, at)
        s, away = parts[0], []
        for o in sorted(outs, key=lambda o: o.start):  # "excluding November and December" is one stretch
            if away and o.start <= away[-1].end + dt.timedelta(days=1):
                away[-1] = Span(away[-1].start, max(o.end, away[-1].end), "range", away[-1].a, o.b)
            else:
                away.append(o)
        for o in away:
            if o.end < s.start or o.start > s.end:
                continue
            if o.start <= s.start and o.end >= s.end:
                return Reading("separate", [s], at)
            if o.end >= s.end:
                s = Span(s.start, o.start - dt.timedelta(days=1), "range", s.a, s.b)
            elif o.start <= s.start:
                s = Span(o.end + dt.timedelta(days=1), s.end, "range", s.a, s.b)
            else:
                return Reading("separate", [s], at)
        return Reading("one", [s], at)
    if len(parts) == 1:
        return Reading("one", parts, at)
    joined = all(b.start <= a.end + dt.timedelta(days=1) for a, b in itertools.pairwise(parts))
    if len(parts) == 2 and not joined and _twins(*parts):
        return Reading("pair", parts, at)
    if joined and all(p.kind == "year" for p in parts):
        return Reading("years", parts, at)
    return Reading("run" if joined else "separate", parts, at)


def _twins(a: Span, b: Span) -> bool:
    """The same dates in two years."""
    return (a.start.month, a.start.day) == (b.start.month, b.start.day) and a.start.year != b.start.year and (
        a.end.month == b.end.month and (a.end.day == b.end.day or a.end.month == 2)) and \
        a.end.year - a.start.year == b.end.year - b.start.year
