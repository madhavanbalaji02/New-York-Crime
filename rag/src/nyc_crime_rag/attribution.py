"""Does each figure of a written answer stand beside its own area, period, measure and limits?

claims.py proves that a number in the text is a number of the result. A right number can still be
given to the wrong thing: another row's area, a month the query never singled out, "arrests" for
complaints, "fewest" for the most. Every figure here is checked with its complete identity: the row
it comes from, what the query counted and what it was limited to.
"""

from __future__ import annotations

import itertools
import re

from nyc_crime_rag import claims as rules
from nyc_crime_rag import scope, semantic

_CLAUSE = re.compile(r";|:|,(?!\d)|\band\b|\bwhile\b|\bwhereas\b|\bbut\b|\bthan\b|\bcompared\s+(?:to|with)\b|\bversus\b|\bvs\b\.?|\bfollowed\s+by\b|"
                     r"\bahead\s+of\b|\bagainst\b|\by\b|\bmientras\b|\bpero\b|\bque\b", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:not|no|never|without|rather\s+than|instead\s+of|does\s+not|do\s+not|isn['’]t|aren['’]t|don['’]t|doesn['’]t|excluding|except|"
                      r"unlike|sin|excluyendo|cannot|can['’]t)\b[^.;,]{0,60}$", re.IGNORECASE)
_HIGH = re.compile(r"\b(?:the\s+)?(?<!second[ -])(?<!third[ -])(?<!at )(?:most(?!\s+(?:of|recent|recently|precincts|areas|likely))|highest|largest|greatest|biggest|led\b|leading)\b", re.IGNORECASE)
_LOW = re.compile(r"\b(?:the\s+)?(?<!second[ -])(?<!third[ -])(?<!at )(?:fewest|lowest|smallest|least)\b", re.IGNORECASE)
_PER_PEOPLE = re.compile(r"\bper\s+(?:100,?000|100k|capita|resident|person|head)\b|\bper-capita\b|\bpor\s+cada\s+100", re.IGNORECASE)
_MONTHS = re.compile(r"\b(" + "|".join(k for k in sorted(rules._MONTH_NUM, key=len, reverse=True) if len(k) > 3) + r")\b", re.IGNORECASE)
_LIMIT_WORDS = (
    # (words in the text, the limit they claim, its values, breakdown that also allows them)
    (re.compile(r"\battempted\b|\bintentad[oa]s?\b", re.IGNORECASE), "completed", (False,), ()),
    (re.compile(r"\bcompleted\s+(?=\w*(?:robber|burglar|crime|assault|larcen|theft|offen))|\bconsumad[oa]s?\b", re.IGNORECASE), "completed", (True,), ()),
    (re.compile(r"\b(?:women|woman|females?|girls)\b", re.IGNORECASE), "sex", ("Female",), ("sex",)),
    (re.compile(r"\b(?:men|males?|boys)\b", re.IGNORECASE), "sex", ("Male",), ("sex",)),
    (re.compile(r"\b(?:under\s+18|minors|juveniles|children|teenagers?)\b", re.IGNORECASE), "age_group", ("<18",), ("age_group",)),
    (re.compile(r"\bfelon(?:y|ies)\b(?!\s+assault)", re.IGNORECASE), "law_category", ("Felony",), ("law_category",)),
    (re.compile(r"\bmisdemeanou?rs?\b(?!\s+assault)", re.IGNORECASE), "law_category", ("Misdemeanor",), ("law_category",)),
)
_UNRECORDED = (
    (re.compile(r"\b(?:at\s+gun\s?point|gun\s?point|with\s+(?:a\s+)?(?:guns?|kni(?:fe|ves)|weapons?)|armed\s+robber\w*)\b", re.IGNORECASE), ()),
    (re.compile(r"\b(?:and|or)\s+killed\b|\bfatal(?:ly)?\b|\bkilled\b", re.IGNORECASE), ("Murder", "Negligent Homicide")),
    (re.compile(r"\b(?:at\s+night|overnight|in\s+the\s+(?:morning|evening|afternoon)|on\s+weekends?)\b", re.IGNORECASE), ("hour", "day_of_week")),
    (re.compile(r"\b(?:led|resulted|ended)\s+(?:to|in)\s+(?:an?\s+)?arrests?\b", re.IGNORECASE), ("arrests",)),
)


def _label_rx(label: str) -> re.Pattern | None:
    plain = re.sub(r"\s*\(.*?\)\s*", " ", label).strip()
    plain = re.sub(r"^the\s+", "", plain, flags=re.IGNORECASE)
    if len(plain) < 3 or plain.isdigit():
        return None
    rx = re.escape(plain).replace(r"\ ", r"\s+")
    m = re.match(r"(\d+(?:st|nd|rd|th))\s+Precinct$", plain, re.IGNORECASE)
    return re.compile(rf"(?<!\w){m[1]}\b(?:\s+Precinct)?" if m else rf"(?<!\w){rx}(?!\w)", re.IGNORECASE)


def _labels(table: rules.Table, col: str) -> list[tuple[str, re.Pattern]]:
    seen = dict.fromkeys(str(r[col]) for r in table.rows if r.get(col) is not None)
    out = [(rules.norm(v), rx) for v in sorted(seen, key=len, reverse=True) if (rx := _label_rx(v))]
    return out


def _mentions(text: str, labels: list[tuple[str, re.Pattern]]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for name, rx in labels:
        for m in rx.finditer(text):
            if not any(a < m.end() and m.start() < b for a, b, _ in out):
                out.append((m.start(), m.end(), name))
    return sorted(out)


def _swapped(sentence: str, numbers: list[tuple[int, str, list]], table: rules.Table) -> list[str]:
    """Figures given to another row's area or type in a sentence that names several."""
    out: list[str] = []
    for col in table.dims():
        if col in ("year", "month", "hour", *rules._DATE_COLS) or col.endswith("_period"):
            continue
        said = _mentions(sentence, _labels(table, col))
        if len({n for *_, n in said}) < 2:
            continue
        masked = sentence
        for a, b, _ in said:
            masked = masked[:a] + "\x00" * (b - a) + masked[b:]
        cuts = [0, *[m.end() for m in _CLAUSE.finditer(masked)], len(sentence)]
        clauses = [(a, b) for a, b in itertools.pairwise(cuts) if b > a]
        figures = [(p, raw, c) for p, raw, c in numbers if c]
        if re.search(r"\brespectively\b|\brespectivamente\b", sentence, re.IGNORECASE) and len(figures) == len(said):
            pairs = [(f, [s[2]]) for f, s in zip(figures, said, strict=True)]
        else:
            pairs = []
            for f in figures:
                i = next(k for k, (a, b) in enumerate(clauses) if a <= f[0] < b)
                a, b = clauses[i]
                here = [s for s in said if a <= s[0] < b]
                close = [s for s in said if s[1] <= f[0] and re.fullmatch(r"['’]?s?\s*[(\[]\s*", sentence[s[1]:f[0]])]
                if close:
                    pairs.append((f, [close[-1][2]]))
                elif len({s[2] for s in here}) == 1:
                    pairs.append((f, [here[0][2]]))
                elif here:
                    inside = [x for x in figures if a <= x[0] < b]
                    pairs.append((f, [here[inside.index(f)][2]] if len(inside) == len(here) else [s[2] for s in here]))
                else:
                    before = [s[2] for s in said if s[1] <= a][-1:]
                    after = [s[2] for s in said if s[0] >= b][:1]
                    pairs.append((f, before + after))
        for (_, raw, checked), names in pairs:
            rows = {rules.norm(r[col]) for c in checked for r in c.rows if r.get(col) is not None}
            if rows and names and not rows & set(names):
                out.append(f"{raw} is given to {names[0]}, but it is another row's figure")
    return out


def _superlative(sentence: str, numbers, table: rules.Table, descending: bool | None) -> list[str]:
    if table.comparison:
        return []
    high, low = _HIGH.search(sentence), _LOW.search(sentence)
    if bool(high) == bool(low):
        return []
    dims = [d for d in table.dims() if d not in ("year", "month", "hour")]
    metrics = [c for c in table.columns if table.kinds.get(c) != "dimension" and c != "population"]
    said = _mentions(sentence, _labels(table, dims[0])) if len(dims) == 1 else []
    names = {n for *_, n in said}
    if len(names) != 1 or not metrics:
        return []
    word = high or low
    before = sentence[:word.start()]
    if _NEGATED.search(before) or re.search(r"\b(?:among|one\s+of|second|third|fourth|fifth|\d(?:nd|rd|th)|next)[\s-]+$", before, re.IGNORECASE):
        return []
    cols = {str((c.claim.get("evidence") or {}).get("column")) for *_, cs in numbers for c in cs} & set(metrics)
    col = cols.pop() if len(cols) == 1 else metrics[-1] if len(metrics) == 1 else None
    if col is None:
        return []
    values = {rules.norm(r[dims[0]]): r[col] for r in table.rows if isinstance(r.get(col), int | float)}
    mine = values.get(next(iter(names)))
    if mine is None:
        return []
    best = max(values.values()) if high else min(values.values())
    cut_wrong = (table.limited or table.truncated) and descending is not None and descending != bool(high)
    if mine != best or cut_wrong:
        return [f"says '{word[0].strip()}' of a row that is not"]
    return []


def problems(answer: str, checked: list, ev, table: rules.Table) -> list[str]:
    """What the prose attaches to a figure that its query did not count."""
    out: list[str] = []
    cols, dims = set(ev.columns), set(table.dims())
    order = re.findall(r"ORDER\s+BY\s+(?:[\w.\"(), ]+?\s+IN\s+\([^)]*\),\s+)?[\w.\"]+\s+(ASC|DESC)\b", ev.query or "", re.IGNORECASE)
    descending = order[-1].upper() == "DESC" if order else None
    span = rules.period_bounds(ev.period)
    windows = [w for w in [span, *(rules.period_bounds(v) for v in (ev.comparison or {}).values())] if w]
    context = " ".join([*ev.entities, *ev.caveats])
    figures_at = rules.text_numbers(answer)
    cov = scope.Covered.of(ev.scope)
    for a, b in rules._sentences(answer):
        sentence = answer[a:b]
        numbers = [(pos - a, raw, [c for c in checked if any(rules._close(v, x, tol) or rules._close(v, -x, tol) for x, _ in c.values)])
                   for v, tol, raw, pos in figures_at if a <= pos < b]
        bound = [n for n in numbers if n[2]]
        out += _superlative(sentence, bound, table, descending)
        if not bound:
            continue
        out += _swapped(sentence, bound, table)

        def says(rx: re.Pattern, sentence=sentence) -> re.Match | None:
            return next((m for m in rx.finditer(sentence) if not _NEGATED.search(sentence[:m.start()])), None)

        counted = ev.dataset if ev.query_language == "sql" else None
        if counted == "complaints" and "arrests" not in " ".join(cols) and says(re.compile(r"\barrest(?:s|ed)?\b|\barrestos?\b", re.IGNORECASE)):
            out.append("says arrests, but the figures are complaints")
        if counted == "arrests" and "complaints" not in " ".join(cols) and not re.search(r"\barrest|\bdeten", answer, re.IGNORECASE):
            out.append("does not say that the figures are arrests")
        if "shooting_incidents" in cols and says(re.compile(r"\b\d[\d,]*\s+(?:people|persons|victims)\b", re.IGNORECASE)):
            out.append("says people, but the figures are shooting incidents")
        if "people_shot" in cols and says(re.compile(r"\b\d[\d,]*\s+(?:shootings?|(?:shooting\s+)?incidents?)\b", re.IGNORECASE)):
            out.append("says shootings, but the figures are people shot")
        if counted and not any("per_100k" in c for c in cols) and says(_PER_PEOPLE):
            out.append("calls a count a rate per resident")
        if ev.query_language == "sql":
            for rx, key, values, by in _LIMIT_WORDS:
                m = says(rx)
                if m and ev.limits.get(key) not in values and not dims & set(by) and m[0].lower() not in context.lower() \
                        and not any(m[0].lower() in str(t).lower() for t in ev.crime_types):
                    out.append(f"says '{m[0]}', which the figures are not limited to")
            for rx, by in _UNRECORDED:
                m = says(rx)
                if m and not set(by) & (dims | cols | set(ev.crime_types)) and m[0].lower() not in context.lower():
                    out.append(f"says '{m[0]}', which the records do not hold")
            out += _month(sentence, bound, table, windows)
            if "%" in sentence and ev.share_part and "share_pct" in cols:
                got = semantic.share_part(sentence)
                if got and got != ["both"] and set(got) != set(ev.share_part):
                    out.append("turns the share around: the part and the whole are not those of the question")
        if cov and cov.cuts:
            for m in scope.find(sentence).areas:
                if m.keys & set(cov.cuts) and not m.keys & set(cov.keys):
                    out.append(f"gives a figure for {m.label}, which was left out")
    return list(dict.fromkeys(out))


def _month(sentence: str, bound, table: rules.Table, windows) -> list[str]:
    """A month beside a figure is that row's month, or the period the query covered."""
    text = rules._blank_dates(sentence)
    dated = [d for d in rules._written_dates(sentence)]
    named = [(m.start(), rules._MONTH_NUM[m[1].lower()]) for m in _MONTHS.finditer(text)
             if not (m[1].lower() in ("may", "march") and not m[1][0].isupper()) and not any(d[0] <= m.start() < d[1] for d in dated)]
    if not named or not windows:
        return []
    said = {n for _, n in named}
    if "month" in table.dims():
        rows = {r.get("month") for _, _, cs in bound for c in cs for r in c.rows}
        return [] if not rows or rows & said else ["gives a figure to another month than its row's"]
    if any(c in table.dims() for c in (*rules._DATE_COLS,)):
        return []
    for s, e in windows:
        inside = {(s.month + i - 1) % 12 + 1 for i in range((e.year - s.year) * 12 + e.month - s.month + 1)}
        if said == {s.month, e.month} or (said == inside and len(inside) <= 3):
            return []
        at, one = named[0]
        if len(said) == 1 and (one == e.month and re.search(r"\b(?:through|to|until|ending(?:\s+in)?|hasta)\s*(?:the\s+end\s+of\s+)?$", text[:at], re.IGNORECASE)
                               or one == s.month and re.search(r"\b(?:since|from|starting(?:\s+in)?|desde)\s*$", text[:at], re.IGNORECASE)):
            return []
    ends = {m for s, e in windows for m in (s.month, e.month)}
    if len(windows) > 1 and said <= ends and all(s.month == e.month for s, e in windows[1:]):
        return []
    return ["names a month the query did not single out"]
