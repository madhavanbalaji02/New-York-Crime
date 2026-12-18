"""Privacy-safe fingerprints of why a written answer failed validation: structure only.

A fingerprint says which rule rejected which claim, how each claim was shaped (its type, the
result column it referenced, that column's kind and period side, the NAMES of its dimension
keys, its unit family) and, for each number in the prose that could not be bound, what kind of
number it was and which evidence cell (row index and column name) it equals, if any. It never
holds the question, the answer, claim or cell values, area or other row labels, SQL,
parameters, URLs or addresses: every string in it comes from a fixed vocabulary or is a known
result column name.

It is computed only when asked for (tests, and production runs with ANSWER_DIAGNOSTICS=true);
it is never sent to the user.
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar
from typing import Any

from nyc_crime_rag import claims as rules

# The contract parse stage of the latest generated reply in this task (set by agent._write
# only when diagnostics are on).
contract_stage_var: ContextVar[str | None] = ContextVar("contract_stage", default=None)

# Rule IDs, by the validator message that raises them. Order matters: first match wins.
_RULES: list[tuple[str, re.Pattern]] = [(rid, re.compile(rx)) for rid, rx in [
    ("claim_not_object", r"^a claim must be an object"),
    ("claim_extra_fields", r"^unexpected claim fields"),
    ("claim_type_unsupported", r"claims cannot be supported by reported-crime data"),
    ("claim_type_unknown", r"^unknown claim type"),
    ("ref_malformed", r"^malformed evidence reference"),
    ("ref_summary_unknown", r"^no summary figure"),
    ("ref_wrong_query", r"names a query that is not part of this answer"),
    ("ref_unknown_row", r"names a row that does not exist"),
    ("ref_unknown_column", r"names a column that does not exist"),
    ("ref_label_column", r"is a label, not a figure"),
    ("metric_mismatch", r"^metric .* is not the referenced column"),
    ("unit_unknown", r"^unknown unit"),
    ("unit_mismatch", r" is measured in "),
    ("unit_not_allowed_for_type", r" claim cannot be in "),
    ("forecast_bound", r"forecast"),
    ("rate_column_not_ratio", r"is not a computed rate or share"),
    ("rate_parts", r"numerator|denominator| does not give "),
    ("period_on_both_period_figure", r"is not one period's figure"),
    ("period_other_side_label", r"is a figure of the \w+ period, not the \w+ period"),
    ("period_side_unknown", r"period of that row is unknown"),
    ("period_wrong_year", r"period's figure \("),
    ("period_outside_side", r"is not inside the \w+ period of"),
    ("dimensions_malformed", r"^malformed dimensions"),
    ("summary_at_mismatch", r"^the (max|min) of .* is at "),
    ("dimension_row_mismatch", r"does not match the referenced row"),
    ("area_not_in_question", r"is not an area of this question"),
    ("crime_type_not_in_question", r"^crime type .* is not part of this question"),
    ("period_outside_evidence", r"outside the evidence period"),
    ("dimension_unknown", r"^unknown dimension"),
    ("value_missing", r"^value is missing or not a number"),
    ("value_truncated_total", r"truncated result is not complete"),
    ("value_null_cell", r"is missing \(null\)"),
    ("value_not_numeric", r" is not numeric$"),
    ("ranking", r"ranking|ranked|is number \d+ by|cannot say which is"),
    ("comparison", r"^comparison|same unit|same row| is not (higher|lower|equal) than "),
    ("period_claim", r"^period "),
    ("value_mismatch", r"^\S+ is \S+, not "),
]]
_PERIOD_KEYS = {"year", "period", "date", "month", "week_end", "earlier_period", "later_period"}
_OTHER_KEYS = {"crime_type", "offense", "category"}


def rule_id(message: str) -> str:
    """The rule ID of a ClaimError message (the message itself is never kept)."""
    return next((rid for rid, rx in _RULES if rx.search(message)), "other")


def contract_stage(raw: str) -> str:
    """Where a raw model reply stops following the answer contract (agent.parse_contract)."""
    from nyc_crime_rag import prompts

    raw = re.sub(r"<think>.*?(</think>|$)", "", raw or "", flags=re.DOTALL | re.IGNORECASE)
    cut = raw.find(prompts.META_MARKER)
    if cut < 0:
        return "marker_missing"
    tail = raw[cut + len(prompts.META_MARKER):].strip()
    if not tail:
        return "json_missing"
    meta = None
    for candidate in (tail, tail.splitlines()[0]):
        try:
            meta = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if meta is None:
        if tail.startswith("```"):
            return "json_fenced"
        try:
            json.JSONDecoder().raw_decode(tail)
            return "json_trailing_text"
        except json.JSONDecodeError:
            return "json_malformed"
    if not isinstance(meta, dict):
        return "json_not_object"
    if "claims" not in meta:
        return "claims_missing"
    if isinstance(meta["claims"], str):
        return "claims_string"
    if not isinstance(meta["claims"], list):
        return "claims_wrong_type"
    return "ok"


def _number_kind(raw: str, value: float) -> str:
    if raw.isalpha():
        return "word"
    if raw.endswith("%") or raw.lower().endswith("percent"):
        return "percent"
    if "." in raw:
        return "decimal"
    if "," not in raw and 1900 <= abs(value) <= 2100:
        return "year"
    return "integer"


def _cell_ref(table: rules.Table, value: float, tol: float) -> str | None:
    """"r<i>.<column>" of the first result cell equal to value (at that precision)."""
    for i, row in enumerate(table.rows):
        for c in table.columns:
            v = row.get(c)
            if table.kinds.get(c) == "dimension" or isinstance(v, bool) \
                    or not isinstance(v, int | float):
                continue
            if rules._close(value, float(v), tol):
                return f"r{i}.{c}"
    return None


def _claim_shape(table: rules.Table, i: int, claim: Any, rule: str) -> dict:
    out: dict = {"i": i, "rule": rule}
    if not isinstance(claim, dict):
        return out | {"type": "not_object"}
    ctype = claim.get("claim_type")
    known = rules.CLAIM_TYPES | set(rules.UNSUPPORTED_TYPES)
    out["type"] = ctype if isinstance(ctype, str) and ctype in known else "other"
    ref = claim.get("evidence")
    col = None
    if ref is None:
        out["ref"] = "missing"
    else:
        try:
            row, rid, c = rules._ref(table, ref)
            out["ref"] = "summary" if row is None else "ok"
            col = rid if row is None else c
            if row is not None:
                out["row"] = rid
        except rules.ClaimError as e:
            out["ref"] = rule_id(str(e)).removeprefix("ref_")
            if isinstance(ref, dict) and ref.get("column") in table.columns:
                col = ref["column"]
    if col in table.columns:
        out["col"] = col
        out["kind"] = table.kinds.get(col, "non_additive")
        out["side"] = table.sides.get(col) or ("both" if table.comparison else "single")
        out["expected_unit"] = rules.column_unit(col, out["kind"])
    dims = claim.get("dimensions")
    if isinstance(dims, dict):
        keys = {str(k).lower() for k in dims}
        allowed = set(table.columns) | rules._AREA_KEYS | _PERIOD_KEYS | _OTHER_KEYS
        out["dims"] = sorted(k if k in allowed else "other" for k in keys)
    elif dims is not None:
        out["dims"] = "not_object"
    fam = rules.unit_family(claim.get("unit"))
    out["unit"] = fam or ("missing" if claim.get("unit") is None else "unknown")
    parsed = rules.parse_value(claim.get("value"))
    if parsed is None:
        out["value"] = "not_a_number"
    else:
        value, tol = parsed
        cell = None
        if out.get("ref") == "ok" and col:
            actual = table.row(out["row"]).get(col)
            if isinstance(actual, int | float) and not isinstance(actual, bool):
                cell = rules._close(value, float(actual), tol)
        if cell:
            out["value"] = "referenced_cell"
        else:
            hit = _cell_ref(table, value, tol)
            out["value"] = f"cell {hit}" if hit else "no_cell"
    return out


def fingerprint(text: str, ev, claims: Any, stage: str | None = None) -> dict:
    """The privacy-safe structure of a validation run (see the module docstring)."""
    from nyc_crime_rag import evidence

    table = rules.Table.from_evidence(ev)
    fp: dict = {"contract": stage or "not_recorded"}
    checked: list[rules.Checked] = []
    if claims is None:
        fp["claims"] = "none"
    elif not isinstance(claims, list):
        fp["claims"] = "not_a_list"
    elif len(claims) > rules.MAX_CLAIMS:
        fp["claims"] = "too_many"
    else:
        shapes = []
        for i, c in enumerate(claims):
            try:
                checked.append(rules.check_claim(table, c))
                shapes.append(_claim_shape(table, i, c, "ok"))
            except rules.ClaimError as e:
                shapes.append(_claim_shape(table, i, c, rule_id(str(e))))
        fp["claims"] = shapes
    notes: list[tuple[str, str, float, float]] = []
    rules.bind_text(text or "", checked, ev, table, notes)
    ctx = rules.context_numbers(ev, table)
    numbers = []
    for problem, raw, value, tol in notes:
        hit = _cell_ref(table, value, tol)
        match = f"cell {hit}" if hit else ("context" if any(
            rules._close(abs(value), a, tol) for a in ctx) else "none")
        numbers.append({"problem": problem, "number": _number_kind(raw, value), "equals": match})
    fp["numbers"] = numbers
    fp["other"] = sorted({_other_kind(p) for p in evidence.validate_answer(text or "", ev,
                                                                            claims)[0]
                          if _other_kind(p)})
    return fp


def _other_kind(problem: str) -> str | None:
    """Problems outside claims and numbers, by kind only."""
    if problem.startswith(("claim ", "claims ", "too many claims", "numbers not bound",
                           "figures attached")):
        return None
    if problem.startswith("'"):
        return "unsupported_wording"
    if problem.startswith("mentions"):
        return "out_of_scope_mention"
    if "truncated" in problem:
        return "truncation_not_disclosed"
    return "other"


def compact(fp: dict) -> str:
    """One log line."""
    return json.dumps(fp, separators=(",", ":"), sort_keys=True)
