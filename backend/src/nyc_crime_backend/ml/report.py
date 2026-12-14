"""Renders the training run's per-granularity holdout results into
reports/evaluation_report.md — a baseline snapshot to compare future models
(e.g. TimesFM) against, not just raw numbers in an MLflow UI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def _pct_improvement(model_value: float, naive_value: float) -> float:
    if naive_value == 0:
        return 0.0
    return (naive_value - model_value) / naive_value * 100


def write_evaluation_report(results: list[dict]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "# Crime Count Prediction — Evaluation Report",
        "",
        f"Generated: {generated_at}",
        "",
        "Model: LightGBM (`gbm_v1`), one model per granularity, Poisson objective.",
        'Baseline: naive lag-7 forecast ("this weekday looks like it did last week").',
        "This is the reference point for comparing future models (e.g. TimesFM) against.",
        "",
        "## Summary",
        "",
        "| Granularity | MAE | Naive MAE | MAE improvement | RMSE | Naive RMSE "
        "| Train rows | Holdout rows |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        mae_improvement = _pct_improvement(r["mae"], r["naive_mae"])
        lines.append(
            f"| {r['granularity']} | {r['mae']:.2f} | {r['naive_mae']:.2f} | "
            f"{mae_improvement:+.1f}% | {r['rmse']:.2f} | {r['naive_rmse']:.2f} | "
            f"{r['train_rows']:,} | {r['holdout_rows']:,} |"
        )

    lines += ["", "## Per-granularity detail", ""]

    for r in results:
        mae_improvement = _pct_improvement(r["mae"], r["naive_mae"])
        rmse_improvement = _pct_improvement(r["rmse"], r["naive_rmse"])
        lines += [
            f"### {r['granularity']}",
            "",
            f"- Training window: {r['train_start']} to {r['train_end']} "
            f"({r['train_rows']:,} rows)",
            f"- Holdout window: {r['holdout_start']} to {r['holdout_end']} "
            f"({r['holdout_rows']:,} rows)",
            f"- MAE: **{r['mae']:.2f}** vs. naive lag-7 baseline {r['naive_mae']:.2f} "
            f"({mae_improvement:+.1f}% {'better' if mae_improvement > 0 else 'worse'})",
            f"- RMSE: **{r['rmse']:.2f}** vs. naive lag-7 baseline {r['naive_rmse']:.2f} "
            f"({rmse_improvement:+.1f}% {'better' if rmse_improvement > 0 else 'worse'})",
            f"- MLflow run: `{r['run_id']}`, registered as `crime_count_{r['granularity']}` "
            f"version {r['model_version']}, alias `champion`",
            "",
        ]

    lines += [
        "## Notes",
        "",
        "- Holdout is the last 60 days by date, not a random split — see "
        "`ml/train.py::time_based_split` for why a random split would leak "
        "and overstate accuracy for this kind of lag/rolling-feature model.",
        "- Predictions are clipped at 0 (counts can't be negative); the "
        "Poisson objective already biases toward this but doesn't guarantee it "
        "at the individual-prediction level.",
        '- `naive_lag7` — "this weekday looks like it did last week" — is '
        "deliberately simple. Beating it is the bar for the model being "
        "worth its complexity; it's also a fair, cheap baseline for TimesFM "
        "or any future model to be compared against on the same holdout.",
    ]

    report_path = REPORTS_DIR / "evaluation_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path
