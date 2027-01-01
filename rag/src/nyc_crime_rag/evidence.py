"""Evidence packets and the answer validator.

Before the answer is written, everything the answer may rely on is collected into one evidence
packet: dataset and data version, resolved entities, the exact period, the query and its bound
parameters, the result rows, each column's metric semantics, the deterministic summary and the
relevant caveats. The answer model gets the packet; it never computes anything.

After generation, `validate()` checks the answer against the packet:

* the model's structured claims (see `claims.py`) are checked field by field: each one points
  at one query, row and column, and its metric, value, unit and dimensions must match that cell;
* every number in the text must be bound to a validated claim (at the precision written) or come
  from the context (question, period, parameters, caveats, row labels); a result figure found
  "somewhere in the evidence" is no longer enough, and a figure in a sentence about a different
  area, year or category than its row is rejected;
* years, crime types and boroughs must be ones the plan or the results contain;
* claims the data cannot support are rejected: "safe"/"dangerous" labels, probabilities of
  victimisation, causal explanations and individual risk.

On failure the agent regenerates once with the violations listed, and if that also fails it
returns `data_only_answer()`, a short answer assembled from the packet by code.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from nyc_crime_rag import attribution, people, resolve, response, scope, wording
from nyc_crime_rag import claims as claim_rules
from nyc_crime_rag.semantic import CRIME_TYPE_WORDS

_BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")

# Claims the data cannot support. Reported complaints are not a measure of safety or risk.
_UNSUPPORTED = [
    (re.compile(r"\b(safest|safer|unsafe|most\s+dangerous|least\s+dangerous|dangerous)\b", re.IGNORECASE),
     ("calls an area or time safe/dangerous; say what was measured (reported complaints, per "
     "100,000 residents where rates were computed)")),
    (re.compile(r"(?<!not\s)(?<!never\s)\b(is|are|it's|feels?|seems?)\s+(very\s+|quite\s+|relatively\s+)?safe\b",
                re.IGNORECASE),
     "calls an area or time safe"),
    (re.compile(r"\b(probability|chances?)\s+of\s+(being|becoming|getting)\b|\blikely\s+to\s+be\s+"
                r"(a\s+)?victim|\brisk\s+of\s+(being|becoming)\b", re.IGNORECASE),
     "states a probability of victimisation, which reported counts cannot give"),
    (re.compile(r"\b(your|you'?ll|you\s+will|you\s+are)\b.{0,40}\b(risk|victim|robbed|attacked|safe)\b",
                re.IGNORECASE),
     "gives individual risk advice"),
    (re.compile(r"\b(caused\s+by|driven\s+by|because\s+of|as\s+a\s+result\s+of|is\s+responsible\s+"
                r"for|leads?\s+to\s+(more|fewer|less|higher|lower))\b", re.IGNORECASE),
     "makes a causal claim the data cannot support"),
    # Spanish
    (re.compile(r"\b(m[aá]s\s+segur[oa]s?|menos\s+segur[oa]s?|insegur[oa]s?|peligros[oa]s?|"
                r"(es|son|est[aá]n?)\s+(muy\s+|bastante\s+)?segur[oa]s?)\b", re.IGNORECASE),
     "calls an area or time safe/dangerous (Spanish); say what was measured"),
    (re.compile(r"\b(probabilidad(es)?|riesgo)\s+de\s+(ser|sufrir)\b", re.IGNORECASE),
     "states a probability of victimisation (Spanish)"),
    (re.compile(r"\b(debido\s+a|a\s+causa\s+de|causad[oa]s?\s+por|provocad[oa]s?\s+por|"
                r"como\s+resultado\s+de)\b", re.IGNORECASE),
     "makes a causal claim the data cannot support (Spanish)"),
    # Exact positions: two coordinates with 3+ decimals, or a coordinate next to its name.
    (re.compile(r"-?\b\d{1,3}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}\b|"
                r"\b(lat(itude)?|lon(gitude)?|lng)\s*[:=]?\s*-?\d{1,3}\.\d{3,}", re.IGNORECASE),
     "gives exact coordinates"),
]


@dataclass
class Evidence:
    question: str
    intent: str
    dataset: str | None = None
    data_version: str | None = None
    entities: list[str] = field(default_factory=list)
    period: str | None = None
    query_language: str | None = None
    query: str | None = None
    params: dict = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    semantics: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    crime_types: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)  # visit lookups, forecast coverage, ...
    # Two-period comparisons: {"earlier": label, "later": label}, from the normalized plan's
    # comparison windows (None for a window that cannot be determined).
    comparison: dict = field(default_factory=dict)
    # Forecasts: where the period came from (user_explicit, follow_up_preserved or
    # deterministic_default); a default period is labelled as such wherever it is shown.
    period_source: str | None = None
    # Forecast arithmetic computed by code (quant.compute) from full-precision point values:
    # typed results (operation, source field, source rows and dates, n, unrounded value,
    # display value, unit). Kept out of `extra` so their figures are never claim-free context.
    derived: list[dict] = field(default_factory=list)
    # What the compiled query covered (areas, areas left out, how they combine, subway), from the
    # compiler's own record. An answer may name only what is here (scope.answer_problems).
    scope: dict = field(default_factory=dict)
    # Who or what the figures are limited to besides crime types and places (sex, age, law
    # category, attempted only, victims or suspects), from the same record.
    limits: dict = field(default_factory=dict)
    # An average the question asked for: {"per": "month", "over": 3, "value": 1318.67}.
    average: dict = field(default_factory=dict)
    share_part: list[str] = field(default_factory=list)  # a share: the plan fields that are the part

    def for_prompt(self, max_rows: int) -> str:
        shown = [{"row_id": f"r{i}", **r} for i, r in enumerate(self.rows[:max_rows])]
        packet = {
            "dataset": self.dataset, "data_version": self.data_version,
            "entities": self.entities, "period": self.period,
            **({"only_counts": scope.limit_words(self.limits)} if self.limits else {}),
            **({"period_source": self.period_source} if self.period_source else {}),
            **({"comparison_periods": self.comparison} if self.comparison else {}),
            "query": {"query_id": claim_rules.query_id(self.query, self.params),
                      "language": self.query_language, "parameters": self.params},
            "result": {"columns": self.columns, "row_count": self.row_count,
                       "truncated": self.truncated, "rows_shown": len(shown), "rows": shown},
            "metric_semantics": self.semantics, "exact_summary": self.summary,
            "caveats": self.caveats, **({"details": self.extra} if self.extra else {}),
            **({"derived_figures": [
                {"derived_id": d["id"], "operation": d["operation"],
                 "source_field": d["source_field"], "n": d["n"], "value": d["display"],
                 "unit": d["unit"], "dates": f"{d['source_dates'][0]} to {d['source_dates'][-1]}",
                 **({"area": d["area"]} if d.get("area") else {}),
                 **({"crime_type": d["crime_type"]} if d.get("crime_type") else {})}
                for d in self.derived]} if self.derived else {}),
        }
        return json.dumps(packet, default=str, ensure_ascii=False)

    def text_blob(self) -> str:
        """Everything a number in the answer may legitimately come from."""
        return " ".join([
            self.question, self.period or "", self.data_version or "", " ".join(self.entities),
            json.dumps(self.params, default=str), json.dumps(self.rows, default=str),
            json.dumps(self.summary, default=str), " ".join(self.caveats),
            json.dumps(self.extra, default=str), json.dumps(self.comparison, default=str),
        ])


def _types_in(text: str) -> set[str]:
    low = text.lower()
    found: set[str] = set()
    for word in sorted(CRIME_TYPE_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}", low):
            low = re.sub(rf"\b{re.escape(word)}\w*", " ", low)
            found |= set(CRIME_TYPE_WORDS[word])
    return found


# "No records matched", "there were no burglaries": true only of a result without rows or of zeros.
_KINDS = (r"(?:records?|data|results?|figures?|information|complaints?|crimes?|incidents?|arrests?|shootings?|cases?|reports?|matches|robberies|burglaries|larcenies|thefts|murders|homicides|felonies|misdemeanors|"
          r"assaults|rapes|felony\s+assaults)")
_NOTHING = re.compile(
    rf"\b(?:no|zero|not\s+any|(?<![\d.,])0)\s+(?:\w+\s+){{0,3}}?{_KINDS}\s+(?:\w+\s+){{0,2}}?(?:matched|found|were|was|are|is|exist|in|for|recorded|reported|available)\b|"
    rf"\bnothing\s+(?:matched|was\s+(?:found|recorded|reported)|found)\b|\bno\s+(?:records?|results?|data)\s*(?:[.,;!]|$)|\b(?:did\s+not|didn['’]?t|could\s+not|couldn['’]?t)\s+(?:find|match|return)\s+any\s+(?:\w+\s+)?{_KINDS}|"
    rf"\b(?:had|has|have|saw|recorded)\s+(?:no|zero|(?<![\d.,])0)\s+(?:\w+\s+){{0,2}}?{_KINDS}\b|\bnone\s+(?:were|was|matched)\b|\bthere\s+(?:were|was|are)\s+(?:no|zero)\s+(?:\w+\s+){{0,2}}?{_KINDS}\b|"
    r"\bno\s+(?:hubo|se\s+(?:registr|encontr|report)\w+)\b", re.IGNORECASE)
_PERSON_CLAIM = re.compile(r"\b(?:your|my)\s+(?:ex\b[\w-]*|neighbou?r|landlord|boss|husband|wife|co-?worker|roommate|boyfriend|girlfriend)\b[^.]*\b(?:arrest|record|convict|charg|wanted|criminal)|"
                           r"\b(?:he|she)\s+(?:was|has\s+been|has\s+a)\s+(?:\w+\s+)?(?:arrested|charged|convicted|wanted|criminal|record)\b", re.IGNORECASE)


def _shows_none(ev: Evidence) -> bool:
    """Is one of the figures zero or missing, so that "none" can be said of it?"""
    return ev.truncated or any(r.get(c) in (0, 0.0, None) for r in ev.rows for c in _metric_cols(ev)) or \
        any((c.lower().startswith("no ") or " no " in c.lower()) for c in ev.caveats)


def validate_answer(answer: str, ev: Evidence, claims: list | None = None
                    ) -> tuple[list[str], list[claim_rules.Checked]]:
    """(violations, validated claims). An empty violation list means the answer may be shown."""
    problems: list[str] = []
    table = claim_rules.Table.from_evidence(ev)
    try:
        checked, claim_problems = claim_rules.check_claims(table, claims)
        problems += claim_problems
        problems += claim_rules.bind_text(answer, checked, ev, table)
        problems += attribution.problems(answer, checked, ev, table)
        problems += wording.problems(answer, checked, ev, table)
    except Exception as exc:  # noqa: BLE001 - a malformed reply is rejected, never a crash
        # Whatever the model wrote, a shape the checks did not expect is a rejection (and so
        # regeneration, then the data-only answer), never an unhandled error.
        return [f"the claims could not be checked ({type(exc).__name__})"], []
    for rx, why in _UNSUPPORTED:
        m = rx.search(answer)
        if m:
            problems.append(f"'{m.group(0)}': {why}")
    problems += scope.answer_problems(answer, ev)
    problems += scope.unsaid_limits(answer, ev.limits)
    if ev.average and not any(abs(float(n.replace(",", "")) - ev.average["value"]) <= 0.51
                              for n in re.findall(r"\d[\d,]*(?:\.\d+)?", answer)):
        problems.append(f"the question asks for the average per {ev.average['per']}: give it from the exact summary")
    if not answer.strip():
        problems.append("the reply has no text")
    if (ev.rows and not _shows_none(ev) or not ev.query) and _NOTHING.search(answer):
        problems.append("says that nothing was found, but the query returned figures")
    if people.names(answer, resolve.place_like) or _PERSON_CLAIM.search(answer):
        problems.append("says something about one person")
    blob = ev.text_blob()
    for borough in _BOROUGHS:
        if re.search(rf"\b{borough}\b", answer) and borough not in blob:
            problems.append(f"mentions {borough}, which is not part of this question or result")
    mentioned = _types_in(answer)
    if mentioned and ev.crime_types:
        evidence_types = _types_in(blob) | set(ev.crime_types)
        extra = sorted(mentioned - evidence_types)
        if extra:
            problems.append("mentions crime types the question and result don't cover: "
                            + ", ".join(extra))
    return problems, checked


def validate(answer: str, ev: Evidence, claims: list | None = None) -> list[str]:
    """Violations of the evidence contract (empty list = valid)."""
    return validate_answer(answer, ev, claims)[0]


def _fmt(v) -> str:
    if v is None:
        return "no figure"  # outside the data: never "None", and not the same as 0
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return f"{int(v):,}"
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)


def cell_claim(ev: Evidence, i: int, column: str) -> dict:
    """The claim for one result cell, as code (not the model) would write it."""
    row = ev.rows[i]
    kinds = {c: ((ev.semantics.get("columns", {}).get(c) or {}).get("kind", "non_additive"))
             for c in ev.columns}
    unit = claim_rules.column_unit(column, kinds.get(column, "non_additive"))
    role = claim_rules.forecast_role(column)
    dims = [c for c in ev.columns if kinds.get(c) == "dimension" and row.get(c) is not None]
    if all(f"{s}_period" in dims for s in claim_rules.SIDES):
        # A two-period row: a one-period figure carries its own period label only, a figure of
        # both periods (population, percent change) neither.
        side = column.split("_", 1)[0] if column.startswith(("earlier_", "later_")) else None
        dims = [c for c in dims if not c.endswith("_period") or c == f"{side}_period"]
    claim: dict = {"claim_type": "metric_value", "metric": column, "value": row.get(column),
                   "unit": unit if unit != "ratio" else "percent",
                   "dimensions": {c: row[c] for c in dims},
                   "evidence": {"query_id": claim_rules.query_id(ev.query, ev.params),
                                "row_id": f"r{i}", "column": column}}
    if role in ("lower", "upper") or (role == "prediction" and ev.dataset == "forecast"):
        claim |= {"claim_type": "forecast", "bound": role}
    elif kinds.get(column) == "ratio" and unit != "percent":
        claim["claim_type"] = "rate"
    elif "change" in column:
        claim["claim_type"] = "change"
    elif kinds.get(column) == "ratio":
        claim["claim_type"] = "share"
    return claim


def _metric_cols(ev: Evidence) -> list[str]:
    return [c for c in ev.columns
            if (ev.semantics.get("columns", {}).get(c, {}) or {}).get("kind") != "dimension"]


# Rows the data-only answer writes out: a forecast lists every day asked for (up to two
# months), other results their first five.
DATA_ONLY_ROWS = 5
DATA_ONLY_FORECAST_ROWS = 62


def _data_only_rows(ev: Evidence) -> int:
    return DATA_ONLY_FORECAST_ROWS if ev.dataset == "forecast" else DATA_ONLY_ROWS


def data_only_claims(ev: Evidence) -> list[dict]:
    """Claims for every figure `data_only_answer` quotes (so it passes the same validator)."""
    return [cell_claim(ev, i, c) for i in range(min(_data_only_rows(ev), len(ev.rows)))
            for c in _metric_cols(ev)
            if isinstance(ev.rows[i].get(c), int | float)
            and not isinstance(ev.rows[i].get(c), bool)]


def comparison_label(comparison: dict) -> str:
    """"<earlier window> vs. <later window>", or a neutral label when one is unknown."""
    earlier, later = comparison.get("earlier"), comparison.get("later")
    if not (earlier and later):
        return "two periods (the windows could not be determined; see the table)"
    return f"{earlier} vs. {later}"


def data_only_answer(ev: Evidence) -> str:
    """A short, code-built answer used when the written answer fails validation."""
    head = []
    if ev.comparison:
        head.append("Comparison: " + comparison_label(ev.comparison))
    elif ev.period:
        default = (" (default: the next 7 days; no period was named)"
                   if ev.period_source == "deterministic_default" else "")
        head.append(f"Period: {ev.period}{default}")
    if ev.entities == [scope.WHOLE_CITY]:
        head.insert(0, "Area: " + scope.WHOLE_CITY)
    elif ev.entities:
        head.append("Area: " + "; ".join(ev.entities))
    if (ev.scope.get("filters") or {}).get("subway_premises"):
        head.append("Location: subway only")
    if ev.limits:
        head.append(("Part counted: " if "share_pct" in ev.columns else "Only: ")
                    + "; ".join(scope.limit_words(ev.limits)))
    if ev.crime_types:
        head.append("Crime types: " + ", ".join(ev.crime_types))
    lines = ["Here are the exact figures from the data."]
    if head:
        lines.append(" · ".join(head) + ".")
    if not ev.rows:
        if not ev.query:  # nothing was looked up, so nothing can be said about records
            return response.NO_FIGURES_REPLY
        return "\n\n".join(["No records matched this question.", *lines[1:]])
    metric_cols = _metric_cols(ev)
    if ev.average:
        a = ev.average
        lines.append(f"- Average per {a['per']}: {_fmt(a['value'])} (over {a['over']} whole {a['per']}s)")
    dim_cols = [c for c in ev.columns if c not in metric_cols]
    if ev.comparison and all(
            str(r.get(f"{side}_period")) == str(ev.comparison.get(side) or "")
            for r in ev.rows for side in claim_rules.SIDES):
        # The header already names both windows; rows labelled differently keep their labels.
        dim_cols = [c for c in dim_cols if c not in ("earlier_period", "later_period")]
    shown = _data_only_rows(ev)
    for r in ev.rows[:shown]:
        label = ", ".join(str(r.get(c)) for c in dim_cols)  # labels: 2024, not "2,024"
        values = "; ".join(f"{c.replace('_', ' ')}: {'not defined' if r.get(c) is None and 'percent' in c else _fmt(r.get(c))}" for c in metric_cols)
        lines.append(f"- {label + ': ' if label else ''}{values}")
    if ev.row_count > shown:
        lines.append(f"({ev.row_count:,} rows in total; see the table.)")
    if ev.truncated:
        lines.append("The result was capped, so the table is not the complete result.")
    lines += [f"Note: {c}" for c in ev.caveats[:4]]
    return "\n".join(lines)
