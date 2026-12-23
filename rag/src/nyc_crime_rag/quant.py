"""Quantitative forecast requests: arithmetic over point forecasts, model lineage and stored
evaluations, each a typed part of the answer built and checked by code.

What a forecast question may ask besides the forecast rows, read from the user's own words
(never from the planner, never from a previous answer's prose):

- aggregations: total, mean, minimum, maximum and the number of forecast days, over the daily
  POINT forecasts only. The low/high columns are the 10th and 90th percentiles of each day's
  forecast distribution; quantiles do not add up (the sum of seven 10th percentiles is not the
  10th percentile of the weekly total), so they are never summed or averaged, and a weekly
  interval is never built from them.
- lineage: model name and version, issue time, training-data cutoff, horizon and code commit,
  only as stored in the forecast ledger for the exact rows shown ("not recorded" otherwise).
- evaluation: finalized out-of-sample metrics (MAE, WAPE, bias, interval coverage, n) only as
  stored in forecast_evaluation, for an explicitly named slice; fewer than MIN_EVAL_N matched
  forecasts is insufficient evidence; nothing missing is ever turned into zero.

Arithmetic runs here, in Python, on the full-precision values the forecast query returns
(`predicted_exact`), never on the rounded display values and never in the answer model. Each
result is typed evidence (operation, source field, source rows and dates, n, unrounded value,
display value, unit) that the claim validator recomputes before any of it is shown.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

OPERATIONS = ("total", "mean", "min", "max", "count")
# Point-forecast columns of the two forecast sources; the only fields arithmetic may read.
POINT_FIELDS = ("predicted", "predicted_crimes")
# Interval-bound columns: never aggregated.
BOUND_FIELDS = ("low", "high")
MIN_EVAL_N = 30
DISPLAY_DECIMALS = 2
WEEKLY_INTERVAL_TEXT = ("A statistically valid weekly interval is not available. Daily interval "
                        "bounds cannot be added to create one.")
NO_EVALUATION_TEXT = "No finalized matching evaluation is available yet."
NO_FORECAST_TEXT = (
    "There is no forecast in this conversation to calculate from yet. Which forecast should I "
    "use? Name a crime type, an area and, if you like, dates: for example \"forecast robbery "
    "in the 75th Precinct for December 19 to 25\".")
EVALUATION_HEADER = ("Evaluation (finalized issued-forecast outcomes: forecasts compared with "
                     "counts NYPD published later; not a training holdout):")
ONE_METRIC_TEXT = ("No single metric shows whether a model is accurate; read these together, "
                   "and compare with the baselines before relying on them.")
SPLIT_TEXT = ("This question combines forecast values and model evaluation. I can answer it in "
              "two checked parts.")
NOT_RECORDED = "not recorded"

# ── reading the request (the user's words only) ──────────────────────────────────────────

_OPS = [
    ("total", re.compile(r"\b(total|totals|sum|sums|summed|add(?:ing)?\s+(?:them|those|these|"
                         r"up|the\s+point)|combined|altogether|in\s+all|suma|en\s+total)\b",
                         re.IGNORECASE)),
    ("mean", re.compile(r"\b(mean|average|avg|promedio|media)\b", re.IGNORECASE)),
    ("min", re.compile(r"\b(min(?:imum)?|lowest|smallest|least|m[ií]nimo)\b", re.IGNORECASE)),
    ("max", re.compile(r"\b(max(?:imum)?|highest|largest|peak|busiest|m[aá]ximo)\b",
                       re.IGNORECASE)),
    ("count", re.compile(r"\b(how\s+many\s+(?:forecast\s+)?days|number\s+of\s+(?:forecast\s+)?"
                         r"days|count\s+(?:of\s+)?(?:the\s+)?days)\b", re.IGNORECASE)),
]
# "Do not add the lower or upper bounds": an instruction about the bounds, not a total of them.
_BOUND_NEGATION = re.compile(
    r"\b(do\s+not|don'?t|never|without|no)\s+(add|sum|summ?ing|adding|combine|total)\w*\s+(up\s+)?"
    r"(the\s+)?(daily\s+)?(lower|upper|low|high|bounds?|intervals?|ranges?)[^.;]*", re.IGNORECASE)
_WEEKLY_INTERVAL = re.compile(
    r"\b(weekly|week'?s?|7-day|seven-day|total)\s+(likely\s+)?(interval|range|bounds?|"
    r"uncertainty)\b|\b(interval|range|bounds?)\s+(for|of|around|on)\s+(the\s+)?"
    r"(week|weekly|total|7-day|seven-day|sum)\b", re.IGNORECASE)
# Words that point back at the rows already shown. Deliberately narrow: "last", "it" and "that"
# also start ordinary new questions ("the total last month").
_REFERS_BACK = re.compile(
    r"\b(those|these|them|the\s+same|above|previous|esos|esas|estos|estas)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_LINEAGE = re.compile(
    r"\b(model\s+(name|version)|version\s+of\s+the\s+model|issue[ds]?\s+(time|at|date)|"
    r"forecast\s+issue|issued\s+when|training[\s-]+(data\s+)?cut-?off|data\s+cut-?off|"
    r"trained\s+(on|through|up\s+to)|forecast\s+horizon|horizon|lineage|code\s+commit|commit)\b",
    re.IGNORECASE)
_EVALUATION = re.compile(
    r"\b(mae|wape|rmse|mape|bias|coverage|out[\s-]+of[\s-]+sample|backtest\w*|evaluat\w*|"
    r"accuracy|accurate|error\s+metrics?|sample\s+size|how\s+good|how\s+well|track\s+record)\b",
    re.IGNORECASE)


@dataclass
class Request:
    """What a forecast question asks besides the rows. Stored per turn, never across turns."""
    aggregations: list[str] = field(default_factory=list)
    weekly_interval: bool = False
    lineage: bool = False
    evaluation: bool = False
    refers_back: bool = False

    @property
    def any(self) -> bool:
        return bool(self.aggregations or self.weekly_interval or self.lineage or self.evaluation)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Request:
        d = d or {}
        return cls(aggregations=[o for o in d.get("aggregations") or [] if o in OPERATIONS],
                   weekly_interval=bool(d.get("weekly_interval")),
                   lineage=bool(d.get("lineage")), evaluation=bool(d.get("evaluation")),
                   refers_back=bool(d.get("refers_back")))


def read(message: str) -> Request:
    """The quantitative parts a message asks for, from its words (deterministic)."""
    weekly = bool(_WEEKLY_INTERVAL.search(message))
    text = _BOUND_NEGATION.sub(" ", message)  # "do not add the bounds" asks for no total
    text = _WEEKLY_INTERVAL.sub(" ", text)
    ops = [name for name, rx in _OPS if rx.search(text)]
    return Request(aggregations=ops, weekly_interval=weekly,
                   lineage=bool(_LINEAGE.search(message)),
                   evaluation=bool(_EVALUATION.search(message)),
                   refers_back=bool(_REFERS_BACK.search(message)))


def is_arithmetic_follow_up(message: str, req: Request, names_new_request: bool,
                            names_past: bool = False) -> bool:
    """"Using those seven point forecasts, calculate their total and daily mean": arithmetic on
    the forecast already shown, not a new request. A message naming dates, a past period or a
    year is a new question for the planner ("the total of those robberies in 2024")."""
    return bool(req.aggregations) and req.refers_back and not names_new_request \
        and not names_past and not _YEAR.search(message) and len(message.split()) <= 40


# What may surround the operation in "What is the total?" / "Calculate their total and mean".
_ARITHMETIC_FILLER = re.compile(
    r"\b(what['’]?s|what|is|are|and|calculate|compute|give|show|tell|me|us|the|their|its|of|for|a|"
    r"also|now|please|can|could|you|daily|weekly|(?:seven|7)[\s-]day|point|forecasts?|values?|"
    r"complaints?\s+per\s+day)\b|[\s?.!,]", re.IGNORECASE)


def is_bare_arithmetic(message: str, req: Request) -> bool:
    """"What is the total?": only operations, naming no area, crime type or period, so right
    after a forecast it can only mean the rows shown. The single word "total" is left to the
    slot reader."""
    if not req.aggregations or req.weekly_interval or len(message.split()) < 2:
        return False
    text = _BOUND_NEGATION.sub(" ", message)
    for _name, rx in _OPS:
        text = rx.sub(" ", text)
    return not _ARITHMETIC_FILLER.sub("", text)


_BARE_REFERENCE = re.compile(
    r"\b(those|these|them|esos|esas|estos|estas)\b\s*(?:[?.!,;]|$|\b(?:(?:seven|7|daily)\s+)?"
    r"(?:days?|values?|numbers?|figures?|rows?|points?)\b)", re.IGNORECASE)


def refers_to_rows_shown(message: str) -> bool:
    """"those seven point forecasts", "the total of those?", "these values": the rows shown,
    not another subject ("the average of these neighborhoods")."""
    return mentions_forecast(message) or bool(_BARE_REFERENCE.search(message))


def mentions_forecast(message: str) -> bool:
    """The message itself is about forecasts ("those seven point forecasts")."""
    return bool(re.search(r"\b(forecast\w*|predict\w*|projections?|pron[oó]stic\w*)\b",
                          message, re.IGNORECASE))


# ── arithmetic ───────────────────────────────────────────────────────────────────────────


class AggregationError(ValueError):
    pass


def point_field(columns: list[str]) -> str | None:
    return next((c for c in POINT_FIELDS if c in columns), None)


def display(value: float, op: str) -> str:
    if op == "count":
        return str(int(value))
    return f"{value:,.{DISPLAY_DECIMALS}f}"


def _unit(op: str) -> str:
    if op == "count":
        return "days"
    if op == "total":
        return "complaints"
    return "complaints per day"


def apply(op: str, values: list[float]) -> float:
    """One operation over full-precision values (math.fsum: no accumulated rounding)."""
    if op not in OPERATIONS:
        raise AggregationError(f"unsupported operation {op!r}")
    if not values:
        raise AggregationError("no values")
    if any(not isinstance(v, int | float) or isinstance(v, bool) or not math.isfinite(v)
           for v in values):
        raise AggregationError("a source value is missing or not a number")
    if op == "total":
        return math.fsum(values)
    if op == "mean":
        return math.fsum(values) / len(values)
    if op == "min":
        return float(min(values))
    if op == "max":
        return float(max(values))
    return float(len(values))


def compute(columns: list[str], rows: list[dict], exact: list[dict], ops: list[str],
            source_field: str | None = None) -> list[dict]:
    """Derived results per (area, crime type) group, from the full-precision point values.

    `exact[i]` holds row i's unrounded values ({"predicted": 3.14159...}); a row without one
    uses its stored value (recorded as such in `precision`). Bounds are refused."""
    field_ = source_field or point_field(columns)
    if field_ is None:
        raise AggregationError("the result has no point-forecast column")
    if field_ in BOUND_FIELDS or field_ not in POINT_FIELDS:
        raise AggregationError(f"{field_} is not a point forecast: it is never aggregated")
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r.get("area"), r.get("crime_type")), []).append(i)
    out: list[dict] = []
    for g, (key, idx) in enumerate(groups.items()):
        values, precision = [], "full"
        for i in idx:
            v = (exact[i] if i < len(exact) else {}).get(field_)
            if v is None:
                v, precision = rows[i].get(field_), "as_stored"
            values.append(v)
        for op in ops:
            value = apply(op, values)
            out.append({
                "id": f"d{g}_{op}", "operation": op, "source_field": field_,
                "area": key[0], "crime_type": key[1],
                "source_rows": [f"r{i}" for i in idx],
                "source_dates": [str(rows[i].get("date")) for i in idx],
                "source_values": list(values), "n": len(values), "value": value,
                "display": display(value, op), "unit": _unit(op), "precision": precision})
    return out


def verify(entry: dict, rows: list[dict]) -> list[str]:
    """Problems with one derived result: the formula recomputed from its source cells, and the
    source cells checked against the rows shown. Empty when it may be shown."""
    problems = []
    op, field_ = entry.get("operation"), entry.get("source_field")
    if op not in OPERATIONS:
        return [f"unsupported operation {op!r}"]
    if field_ not in POINT_FIELDS:
        return [f"{field_} is not a point forecast; bounds are never aggregated"]
    src, ids = entry.get("source_values") or [], entry.get("source_rows") or []
    if len(src) != len(ids) or entry.get("n") != len(src) or not src:
        return ["source cells and n do not agree"]
    for rid, v in zip(ids, src, strict=True):
        m = re.fullmatch(r"r(\d{1,5})", str(rid))
        row = rows[int(m.group(1))] if m and int(m.group(1)) < len(rows) else None
        if row is None:
            return [f"source row {rid} does not exist"]
        shown = row.get(field_)
        if not isinstance(shown, int | float) or isinstance(shown, bool) \
                or not isinstance(v, int | float) or isinstance(v, bool):
            return [f"source cell {rid}.{field_} is missing; a missing value is not zero"]
        # The full-precision value must be the one the row displays (rounded to 1 decimal by
        # the forecast query, or equal when the stored value is used).
        if not math.isclose(round(v, 1), round(float(shown), 1), abs_tol=1e-9) and \
                not math.isclose(v, float(shown), abs_tol=1e-9):
            return [f"source cell {rid}.{field_} does not match the row shown"]
        if str(row.get("date")) not in (entry.get("source_dates") or []):
            return [f"source row {rid} is not one of the dates named"]
    try:
        recomputed = apply(op, list(src))
    except AggregationError as e:
        return [str(e)]
    if not math.isclose(recomputed, float(entry.get("value", math.nan)), rel_tol=1e-12,
                        abs_tol=1e-12):
        problems.append(f"{op} does not equal its formula over the source cells")
    if entry.get("display") != display(recomputed, op):
        problems.append(f"{op} is displayed as {entry.get('display')!r}, not its rounded value")
    return problems


def derived_lines(derived: list[dict], partial_note: str | None, requested_days: int | None,
                  es: bool = False) -> list[str]:
    """Code-built text for the derived results (shown only after `verify` passed)."""
    if not derived:
        return []
    lines = []
    if partial_note:
        lines.append(partial_note)
    names = {"total": "Total of the daily point forecasts",
             "mean": "Daily mean of the point forecasts",
             "min": "Lowest daily point forecast", "max": "Highest daily point forecast",
             "count": "Number of forecast days"}
    multi = len({(d["area"], d["crime_type"]) for d in derived}) > 1
    for d in derived:
        dates = d["source_dates"]
        span = f"{dates[0]} to {dates[-1]}" if dates else ""
        who = f" ({d['area']}, {d['crime_type']})" if multi and d.get("crime_type") else (
            f" ({d['area']})" if multi else "")
        tail = ("" if d["operation"] == "count"
                else f" expected {'complaints' if d['operation'] == 'total' else 'complaints per day'}")
        lines.append(f"- {names[d['operation']]}{who}: {d['display']}{tail} "
                     f"(over {d['n']} days, {span}; computed from unrounded values)")
    return lines


# ── lineage ──────────────────────────────────────────────────────────────────────────────


def lineage_summary(rows: list[dict], exact: list[dict], ledger: list[dict] | None,
                    period_source: str | None, source_kind: str) -> dict:
    """What the ledger records for the rows shown. A ledger row counts only when its key
    (target date, training cutoff) matches the row and its stored point forecast is the value
    shown; otherwise that date's lineage is not recorded. Nothing is inferred from dates."""
    out: dict = {"status": "not_recorded", "matched": 0, "rows": len(rows),
                 "period_source": period_source or NOT_RECORDED, "source": source_kind}
    if source_kind != "per_area":  # the ledger is not read for these: not a failed read
        out["reason"] = "not_recorded_for_summed_forecasts"
        return out
    if ledger is None:
        out["reason"] = "ledger_unavailable"
        return out
    by_key = {(str(r.get("target_date")), str(r.get("training_data_cutoff"))): r for r in ledger}
    matched = []
    for i, row in enumerate(rows):
        ex = exact[i] if i < len(exact) else {}
        hit = by_key.get((str(row.get("date")), str(ex.get("cutoff"))))
        if hit is None or ex.get("predicted") is None:
            continue
        if not math.isclose(float(hit["predicted_mean"]), float(ex["predicted"]),
                            rel_tol=1e-9, abs_tol=1e-9):
            continue  # a forecast issued earlier from the same cutoff, not the one shown
        matched.append(hit)
    out["matched"] = len(matched)
    if not matched:
        out["reason"] = "no_matching_ledger_rows"
        return out
    out["status"] = "recorded" if len(matched) == len(rows) else "partial"

    def one(key: str):
        vals = sorted({str(m[key]) for m in matched if m.get(key) not in (None, "")})
        return vals or None

    runs = one("model_run_id") or []
    out |= {"model_name": one("model_name"), "model_version": one("model_version"),
            "model_run_id": runs, "code_commit": one("code_commit"),
            "issued_at": one("forecast_created_at"),
            "training_data_cutoff": one("training_data_cutoff"),
            "horizon_days": sorted({int(m["horizon_days"]) for m in matched
                                    if m.get("horizon_days") is not None}) or None,
            "interval_level": one("interval_level")}
    return out


def _val(v) -> str:
    if not v:
        return NOT_RECORDED
    return ", ".join(map(str, v))


def lineage_lines(lin: dict) -> list[str]:
    lines = ["Model lineage (from the forecast ledger):"]
    if lin.get("status") == "not_recorded":
        if lin.get("reason") == "ledger_unavailable":  # a failed read, not a missing record
            lines.append("- Model lineage is temporarily unavailable.")
            return lines
        why = {"not_recorded_for_summed_forecasts": "borough, citywide and daily-total "
               "forecasts are not recorded per row in the ledger",
               "no_matching_ledger_rows": "no exact ledger record matches the forecasts shown"}
        lines.append(f"- Model name, version, issue time, training-data cutoff, horizon and code "
                     f"commit: {NOT_RECORDED} ({why.get(lin.get('reason'), 'no ledger record')}).")
    else:
        if lin["status"] == "partial":
            lines.append(f"- Recorded for {lin['matched']} of the {lin['rows']} rows shown; the "
                         "others are not recorded.")
        horizon = lin.get("horizon_days")
        lines += [f"- Model name: {_val(lin.get('model_name'))}",
                  f"- Model version: {_val(lin.get('model_version'))}",
                  f"- Forecast issued at: {_val(lin.get('issued_at'))}",
                  f"- Training-data cutoff: {_val(lin.get('training_data_cutoff'))}",
                  "- Forecast horizon: " + (
                      NOT_RECORDED if not horizon else
                      f"{horizon[0]} to {horizon[-1]} days" if len(horizon) > 1
                      else f"{horizon[0]} days"),
                  f"- Code commit: {_val(lin.get('code_commit'))}"]
    src = lin.get("period_source")
    lines.append("- Period: " + {
        "user_explicit": "explicitly requested",
        "follow_up_preserved": "explicitly requested earlier in this conversation",
        "deterministic_default": "defaulted to the next 7 days (no period was named)",
    }.get(src, NOT_RECORDED) + ".")
    return lines


# ── evaluation ───────────────────────────────────────────────────────────────────────────

# Closest slice first. Per-area slices are stored for all horizons only (forecast_eval.py).
def slice_preference(target: str, area_id: str, horizon_bucket: str) -> list[tuple[str, str, str]]:
    return [(target, area_id, "all"), (target, "all", horizon_bucket), (target, "all", "all"),
            ("all_series", area_id, "all")]


# forecast_eval.HORIZON_BUCKETS (airflow): the buckets evaluations are stored under.
HORIZON_BUCKETS = {"1-7": (1, 7), "8-28": (8, 28), "29-56": (29, 56), "57-91": (57, 91),
                   "92+": (92, None)}


def horizon_bucket(horizons: list[int] | None) -> str:
    """The stored bucket holding every horizon of the forecast shown; "all" when they span
    more than one bucket or are unknown."""
    if not horizons:
        return "all"
    lo, hi = min(horizons), max(horizons)
    for name, (a, b) in HORIZON_BUCKETS.items():
        if lo >= a and (b is None or hi <= b):
            return name
    return "all"


def _num(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pick_evaluation(rows: list[dict] | None, target: str, area_id: str, area_name: str,
                    area_type: str, horizon: str, forecast_runs: list[str]) -> dict:
    """The closest stored evaluation slice, named explicitly, or why there is none."""
    if rows is None:
        return {"status": "unavailable", "reason": "ledger_unavailable"}
    if not rows:
        return {"status": "unavailable", "reason": "no_finalized_evaluation"}
    prefs = slice_preference(target, area_id, horizon)
    for rank, key in enumerate(prefs):
        cands = [r for r in rows if (str(r.get("crime_target")), str(r.get("geography_id")),
                                     str(r.get("horizon_bucket"))) == key]
        if not cands:
            continue
        best = max(cands, key=lambda r: str(r.get("evaluated_at")))
        n = int(best.get("n") or 0)
        t, a, h = key
        what = "all crime types" if t == "all_series" else t
        where = (f"all {area_type.replace('_', ' ')}s" if a == "all" else area_name)
        horizons = "all horizons" if h == "all" else f"horizons {h} days"
        ev = {"status": "insufficient_evidence" if n < MIN_EVAL_N else "available",
              "slice": f"{what}, {where}, {horizons}", "exact_slice": rank == 0, "n": n,
              "mae": _num(best.get("mae")), "wape": _num(best.get("wape")),
              "bias": _num(best.get("bias")),
              "interval_coverage": _num(best.get("interval_coverage")),
              "interval_n": int(best.get("interval_n") or 0),
              "interval_level": _num(best.get("interval_level")),
              "evaluated_at": str(best.get("evaluated_at")),
              "outcome_data_version": best.get("outcome_data_version"),
              "finalized_through": str(best.get("finalized_through") or "") or None,
              "period": f"{best.get('period_start')} to {best.get('period_end')}",
              "model_run_id": best.get("model_run_id"),
              "model_version": best.get("model_version"),
              "same_model_run": best.get("model_run_id") in (forecast_runs or [])}
        return ev
    return {"status": "unavailable", "reason": "no_matching_slice"}


def _metric(v: float | None, pct: bool = False) -> str:
    if v is None:
        return NOT_RECORDED
    return f"{v * 100:.1f}%" if pct else f"{v:.3f}"


def evaluation_lines(ev: dict) -> list[str]:
    lines = [EVALUATION_HEADER]
    if ev.get("status") == "unavailable":
        lines.append(f"- {NO_EVALUATION_TEXT}")
        return lines
    closest = "" if ev.get("exact_slice") else (
        " This is the closest stored slice; there is no exact match for this area and crime "
        "type.")
    lines.append(f"- Slice: {ev['slice']} (evaluated {ev['evaluated_at']}, outcome data "
                 f"version {ev.get('outcome_data_version') or NOT_RECORDED}, forecast days "
                 f"{ev['period']}).{closest}")
    if not ev.get("same_model_run"):
        lines.append(f"- The evaluated forecasts came from model run "
                     f"{ev.get('model_run_id') or NOT_RECORDED} (version "
                     f"{ev.get('model_version') or NOT_RECORDED}), not necessarily the run "
                     "that issued the forecasts above.")
    if ev["status"] == "insufficient_evidence":
        lines.append(f"- Insufficient evidence: only {ev['n']} matched forecasts (at least "
                     f"{MIN_EVAL_N} are needed), so no accuracy figures are reported.")
        return lines
    cov_ok = ev.get("interval_n", 0) >= MIN_EVAL_N and ev.get("interval_coverage") is not None
    level = ev.get("interval_level")
    pct = f"{round(level * 100)}%" if level else "likely"
    coverage = (f"{_metric(ev.get('interval_coverage'), pct=True)} of {ev['interval_n']} days "
                f"fell inside the {pct} likely range" if cov_ok else
                f"insufficient evidence ({ev.get('interval_n', 0)} days with a range)")
    bias = _metric(ev.get("bias"))
    lines += [f"- n: {ev['n']} matched daily forecasts",
              f"- MAE: {_metric(ev.get('mae'))} complaints per day",
              f"- WAPE: {_metric(ev.get('wape'), pct=True)}",
              f"- Bias (mean of predicted minus actual): {bias} complaints per day",
              f"- Interval coverage: {coverage}",
              f"- {ONE_METRIC_TEXT}"]
    return lines


def parts(req: Request, derived: list[dict], lineage: dict | None,
          evaluation: dict | None, forecast_outcome: str) -> dict:
    """Enumerated outcome per part of the answer (no values): for the done event and logs."""
    out = {"forecast": forecast_outcome}
    if req.aggregations:
        out["aggregations"] = "answered" if derived else "unavailable"
    if req.weekly_interval:
        out["weekly_interval"] = "unavailable_by_design"
    if req.lineage:
        out["lineage"] = (lineage or {}).get("status", "not_recorded")
    if req.evaluation:
        out["evaluation"] = (evaluation or {}).get("status", "unavailable")
    return out
