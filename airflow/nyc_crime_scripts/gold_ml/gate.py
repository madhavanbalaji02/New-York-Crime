"""Champion/challenger decisions, report-only.

`decide` is deterministic: the same evidence and gate always give the same outcome, checks and
reasons. It never changes the MLflow @champion alias or a lifecycle state; it returns (and
`record` stores) a report in forecast_gate_report.

Outcomes, in the order they are decided:

    unavailable          not enough finalized production outcomes to judge: no slice of the
                         champion's forward evaluation reaches the gate's sample size (or,
                         with no gate, MIN_EVIDENCE_SAMPLE). The reason is exactly
                         UNAVAILABLE_REASON.
    no_gate_configured   evidence exists but no thresholds have been agreed. The report
                         still lists every comparison (candidate vs champion vs baselines).
    pass / fail          every check of the configured gate, each with its numbers.

There are no default thresholds. A GateConfig must be written from real evaluations (see
docs/FORECAST_LEDGER.md, "Promotion gate"); nothing here invents one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from nyc_crime_scripts.gold_ml import forecast_eval as fe

UNAVAILABLE_REASON = "promotion gate unavailable — insufficient finalized production outcomes"
NO_GATE_REASON = "no promotion thresholds are configured: comparisons are reported only"
MIN_EVIDENCE_SAMPLE = fe.MIN_SAMPLE
BASELINES = ("seasonal_naive", "historical_average")


@dataclass(frozen=True)
class GateConfig:
    """Every field is required: the gate an operator proposes, from real evaluations."""
    min_sample: int
    max_mae_ratio_vs_champion: float       # candidate MAE <= ratio x champion MAE
    max_mae_ratio_vs_baselines: float      # candidate MAE <= ratio x each baseline's MAE
    max_abs_bias: float                    # |mean(predicted - actual)| per day
    coverage_low: float                    # 80% interval coverage within [low, high]
    coverage_high: float
    max_slice_regression: float            # important slices: candidate MAE <= ratio x champion
    important_slices: tuple[tuple[str, str], ...]   # (crime_target, horizon_bucket)

    def __post_init__(self):
        if self.min_sample < 1 or not 0 <= self.coverage_low <= self.coverage_high <= 1:
            raise ValueError("invalid gate configuration")


# Evidence: {(predictor, crime_target, horizon_bucket): metrics dict with at least n, mae,
# bias, interval_coverage}. "model" is the candidate's own row; the champion's are separate.
Evidence = dict[tuple[str, str, str], dict]
OVERALL = (fe.ALL_SERIES, "all")


@dataclass
class Decision:
    outcome: str
    mode: str
    checks: list[dict]
    reasons: list[str]

    def as_json(self) -> dict:
        return asdict(self)


def _row(e: Evidence | None, predictor: str, key: tuple[str, str]) -> dict | None:
    return (e or {}).get((predictor, *key))


def _enough(row: dict | None, n: int) -> bool:
    return bool(row) and row.get("n", 0) >= n and row.get("mae") is not None


def comparisons(candidate: Evidence, champion: Evidence | None, slices) -> list[dict]:
    """Every number the report shows, no judgement: candidate, champion and baselines per
    slice."""
    out = []
    for key in [OVERALL, *slices]:
        row = {"crime_target": key[0], "horizon_bucket": key[1]}
        for name, ev, pred in (("candidate", candidate, "model"),
                               ("champion", champion, "model"),
                               *[(b, candidate, b) for b in BASELINES]):
            r = _row(ev, pred, key)
            row[name] = ({k: r.get(k) for k in ("n", "mae", "wape", "bias",
                                                 "interval_coverage")} if r else None)
        out.append(row)
    return out


def decide(candidate: Evidence, champion: Evidence | None, champion_forward: Evidence | None,
           gate: GateConfig | None, mode: str = "report_only") -> Decision:
    """candidate/champion: comparable evidence (the same backtest origins, or the same
    finalized days). champion_forward: the champion's finalized production evaluation."""
    if mode != "report_only":
        raise NotImplementedError("only report_only is implemented: no automatic promotion")
    slices = gate.important_slices if gate else ()
    checks = comparisons(candidate, champion, slices)
    need = gate.min_sample if gate else MIN_EVIDENCE_SAMPLE
    if not any(_enough(r, need) for r in (champion_forward or {}).values()):
        return Decision("unavailable", mode, checks, [UNAVAILABLE_REASON])
    if gate is None:
        return Decision("no_gate_configured", mode, checks, [NO_GATE_REASON])

    reasons: list[str] = []
    cand = _row(candidate, "model", OVERALL)
    champ = _row(champion, "model", OVERALL)
    if not _enough(cand, gate.min_sample):
        reasons.append(f"candidate overall sample {cand.get('n', 0) if cand else 0} < "
                       f"{gate.min_sample}")
        return Decision("fail", mode, checks, reasons)
    if _enough(champ, gate.min_sample):
        if cand["mae"] > gate.max_mae_ratio_vs_champion * champ["mae"]:
            reasons.append(f"MAE {cand['mae']:.3f} vs champion {champ['mae']:.3f}: above "
                           f"{gate.max_mae_ratio_vs_champion:g}x")
    else:
        reasons.append("champion has no comparable evidence of sufficient sample")
    for b in BASELINES:
        base = _row(candidate, b, OVERALL)
        if not _enough(base, gate.min_sample):
            reasons.append(f"{b}: no comparable evidence of sufficient sample")
        elif cand["mae"] > gate.max_mae_ratio_vs_baselines * base["mae"]:
            reasons.append(f"MAE {cand['mae']:.3f} vs {b} {base['mae']:.3f}: above "
                           f"{gate.max_mae_ratio_vs_baselines:g}x")
    if cand.get("bias") is None or abs(cand["bias"]) > gate.max_abs_bias:
        reasons.append(f"bias {cand.get('bias')} outside ±{gate.max_abs_bias:g}")
    cov = cand.get("interval_coverage")
    if cov is None or not gate.coverage_low <= cov <= gate.coverage_high:
        reasons.append(f"interval coverage {cov} outside "
                       f"[{gate.coverage_low:g}, {gate.coverage_high:g}]")
    for key in gate.important_slices:
        c, ch = _row(candidate, "model", key), _row(champion, "model", key)
        if not _enough(c, gate.min_sample):
            reasons.append(f"slice {key[0]}/{key[1]}: insufficient candidate sample")
        elif _enough(ch, gate.min_sample) and c["mae"] > gate.max_slice_regression * ch["mae"]:
            reasons.append(f"slice {key[0]}/{key[1]}: MAE {c['mae']:.3f} regresses vs "
                           f"champion {ch['mae']:.3f}")
    return Decision("fail" if reasons else "pass", mode, checks,
                    reasons or ["every configured check passed"])


# ── evidence from the ledger ────────────────────────────────────────────────────────────


def forward_evidence(conn, model_run_id: str) -> Evidence:
    """The latest finalized production evaluation of one model run (model and baselines)."""
    cur = conn.execute(
        "SELECT DISTINCT ON (predictor, crime_target, horizon_bucket) predictor, crime_target, "
        "horizon_bucket, n, mae, wape, bias, interval_coverage FROM forecast_evaluation "
        "WHERE model_run_id = %s AND geography_id = 'all' "
        "ORDER BY predictor, crime_target, horizon_bucket, evaluated_at DESC", (model_run_id,))
    return {(r[0], r[1], r[2]): dict(zip(("n", "mae", "wape", "bias", "interval_coverage"),
                                         r[3:], strict=True)) for r in cur.fetchall()}


def backtest_evidence(conn, backtest_run_id: str) -> Evidence:
    cur = conn.execute(
        "SELECT predictor, crime_target, horizon_bucket, n, mae, wape, bias, interval_coverage "
        "FROM forecast_backtest_metric WHERE backtest_run_id = %s AND period = 'all_origins'",
        (backtest_run_id,))
    return {(r[0], r[1], r[2]): dict(zip(("n", "mae", "wape", "bias", "interval_coverage"),
                                         r[3:], strict=True)) for r in cur.fetchall()}


def current_champion(conn, model_name: str, excluding: str | None = None) -> str | None:
    row = conn.execute(
        "SELECT model_run_id FROM forecast_model_run WHERE model_name = %s AND "
        "lifecycle_state = 'champion' AND model_run_id IS DISTINCT FROM %s "
        "ORDER BY created_at DESC LIMIT 1", (model_name, excluding)).fetchone()
    return row[0] if row else None


def record(conn, area_type: str, model_name: str, candidate: str, champion: str | None,
           evidence_source: str, decision: Decision, gate: GateConfig | None,
           commit: str) -> int:
    """Stores a report with the commit of the code that wrote it (gold_ml.ledger)."""
    from nyc_crime_scripts.gold_ml import ledger

    commit = ledger.valid_commit(commit)
    return conn.execute(
        "INSERT INTO forecast_gate_report (area_type, model_name, candidate, champion, "
        "evidence_source, mode, outcome, gate_config, checks, reasons, code_commit) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING report_id",
        (area_type, model_name, candidate, champion, evidence_source, decision.mode,
         decision.outcome, json.dumps(asdict(gate)) if gate else None,
         json.dumps(decision.checks), json.dumps(decision.reasons), commit)).fetchone()[0]


def report_for_new_run(conn, area_type: str, model_name: str, candidate: str,
                       previous_champion: str | None, commit: str) -> Decision:
    """The nightly report for a newly trained run: report-only, no gate configured. With no
    finalized production outcomes for the champion it says so (UNAVAILABLE_REASON)."""
    champion_forward = forward_evidence(conn, previous_champion) if previous_champion else {}
    decision = decide(forward_evidence(conn, candidate), champion_forward, champion_forward,
                      None)
    record(conn, area_type, model_name, candidate, previous_champion, "production_forward",
           decision, None, commit)
    return decision
