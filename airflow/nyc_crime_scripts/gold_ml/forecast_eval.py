"""Forecast versus actual: issued forecasts scored against finalized actual counts.

No training happens here. For one area type:

1. The data version and its last day (`data_through`) are read from gold.daily_area_counts
   (the same table and the same series definitions the studio models are trained on).
2. A day is **finalized** when it is at least FINALIZATION_LAG_DAYS older than
   `data_through`: complaints are often reported days or weeks after they occur, so the most
   recent days of a release are still incomplete and would make every forecast look too high.
3. Outcomes are recorded (append-only, per data version) for every issued forecast whose
   target day is finalized. An area the data knows with no complaint that day is a real zero;
   an area the data does not know is a missing outcome, never a zero.
4. Matching: a forecast is scored only if its target day is after the data it was made from
   (`target_date > training_data_cutoff`, enforced by the schema) and it was issued before the
   outcome was finalized. In-sample days are never scored.
5. Metrics per model run, for the model and two baselines computed from the actual history up
   to each forecast's own data cutoff (never later):
       seasonal_naive      the mean of the same weekday over the four weeks before the cutoff
       historical_average  the mean daily count over the 364 days before the cutoff
   MAE, WAPE (sum |error| / sum actual; undefined when the actual total is 0), RMSE, mean
   Poisson deviance (defined at zero actuals), signed bias (mean predicted - actual: positive
   means over-predicted) and interval coverage (share of actuals inside the 80% interval).
   MAPE is not used: it is undefined at zero and explodes on the small counts most areas have.
6. Slices: every series together ("all_series") and each crime target over all areas, by
   horizon bucket, always; each area (all series, and per crime target) only when it has at
   least MIN_SAMPLE forecasts (a nightly run that added one day would otherwise store
   hundreds of n = 1 rows). Each slice keeps its sample count `n`; the chat assistant calls a
   slice with n < MIN_SAMPLE, or an area with no row, "insufficient".
7. Incremental: each evaluation scores only forecasts whose target day was finalized since
   the previous evaluation of the area type, so a forecast is scored once and rows of
   different evaluations cover disjoint periods (combine them weighted by n). Revised counts
   of days up to REVISION_LOOKBACK_DAYS before that are still recorded as outcomes (to
   measure the finalization lag) but not re-scored.
8. One evaluation per (area type, outcome data version): re-running is a no-op.

    python -m nyc_crime_scripts.gold_ml.forecast_eval [--area-type precinct]
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FINALIZATION_LAG_DAYS = 30
REVISION_LOOKBACK_DAYS = 90
STALE_AFTER_HOURS = 48
MIN_SAMPLE = 30
HORIZON_BUCKETS = {"all": (1, None), "1-7": (1, 7), "8-28": (8, 28), "29-56": (29, 56),
                   "57-91": (57, 91), "92+": (92, None)}
PREDICTORS = ("model", "seasonal_naive", "historical_average")
ALL = "all"
ALL_SERIES = "all_series"
# Crime targets whose actual count is another target's series: the backend's daily totals
# (gold_ml.backend_ledger) count every complaint, the studio's total_count series.
ACTUAL_ALIASES = {"all_complaints": "total_count"}


def with_aliases(daily: pd.DataFrame, targets: Iterable[str]) -> pd.DataFrame:
    """Adds rows for each aliased target present in `targets`, copied from its series."""
    extra = [daily[daily["series"] == ACTUAL_ALIASES[t]].assign(series=t)
             for t in targets if t in ACTUAL_ALIASES]
    return pd.concat([daily, *extra], ignore_index=True) if extra else daily


def finalized_through(data_through: date, lag_days: int = FINALIZATION_LAG_DAYS) -> date:
    return data_through - timedelta(days=lag_days)


# ── metrics ─────────────────────────────────────────────────────────────────────────────


def metrics(y: np.ndarray, mu: np.ndarray, lo: np.ndarray | None = None,
            hi: np.ndarray | None = None) -> dict:
    """Error metrics of predictions `mu` against actual counts `y` (zeros allowed)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if len(y) == 0:
        raise ValueError("no rows to score")
    err = mu - y
    total = float(y.sum())
    m = np.maximum(mu, 1e-9)
    # Unit Poisson deviance: 2 (y log(y/mu) - (y - mu)); the y log y term is 0 at y = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        ylog = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / m), 0.0)
    deviance = 2.0 * (ylog - (y - m))
    out = {"n": int(len(y)), "actual_total": total, "predicted_total": float(mu.sum()),
           "mae": float(np.abs(err).mean()),
           "wape": float(np.abs(err).sum() / total) if total > 0 else None,
           "rmse": float(np.sqrt((err ** 2).mean())),
           "poisson_deviance": float(deviance.mean()),
           "bias": float(err.mean()),
           "interval_coverage": None, "interval_n": 0}
    if lo is not None and hi is not None:
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        has = ~(np.isnan(lo) | np.isnan(hi))
        if has.any():
            inside = (y[has] >= lo[has]) & (y[has] <= hi[has])
            out["interval_coverage"] = float(inside.mean())
            out["interval_n"] = int(has.sum())
    return out


# ── baselines (history up to each forecast's own cutoff only) ──────────────────────────


@dataclass
class History:
    """Actual daily counts per (area, series), dense from `start` (zeros filled)."""
    start: date
    counts: dict[tuple[str, str], np.ndarray]

    def window(self, key: tuple[str, str], end: date, days: int) -> np.ndarray | None:
        arr = self.counts.get(key)
        if arr is None:
            return None
        e = (end - self.start).days
        s = e - days + 1
        if s < 0 or e >= len(arr):
            return None
        return arr[s:e + 1]


def history_from(daily: pd.DataFrame, areas: Iterable[str], series: Iterable[str],
                 start: date, end: date) -> History:
    """(area_id, date, series, count) rows -> dense arrays; a known area with no row that day
    had zero complaints."""
    n = (end - start).days + 1
    areas, series = [str(a) for a in areas], list(series)
    dense = np.zeros((len(areas), len(series), n), dtype=float)
    if not daily.empty and areas and series:
        d = daily[(daily["date"] >= pd.Timestamp(start)) & (daily["date"] <= pd.Timestamp(end))]
        a_index = {a: i for i, a in enumerate(areas)}
        s_index = {s: i for i, s in enumerate(series)}
        ai = d["area_id"].astype(str).map(a_index)
        si = d["series"].map(s_index)
        ok = ai.notna() & si.notna()
        day = (d["date"] - pd.Timestamp(start)).dt.days
        dense[ai[ok].astype(int).to_numpy(), si[ok].astype(int).to_numpy(),
              day[ok].to_numpy()] = d["count"][ok].to_numpy(dtype=float)
    counts = {(a, s): dense[i, j] for i, a in enumerate(areas) for j, s in enumerate(series)}
    return History(start, counts)


def baselines(hist: History, key: tuple[str, str], target: date, cutoff: date
              ) -> tuple[float | None, float | None]:
    """(seasonal_naive, historical_average) for one forecast, from days <= cutoff only."""
    if cutoff >= target:
        raise ValueError("a baseline needs a cutoff before the target day")
    last = hist.window(key, cutoff, 28)
    naive = None
    if last is not None:
        days = [cutoff - timedelta(days=i) for i in range(28)]
        same = [v for v, d in zip(last[::-1], days, strict=True) if d.weekday() == target.weekday()]
        naive = float(np.mean(same)) if same else None
    year = hist.window(key, cutoff, 364)
    return naive, (float(year.mean()) if year is not None else None)


# ── matching and slicing ────────────────────────────────────────────────────────────────


def match(issued: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Issued forecasts joined to the latest finalized outcome of their key. Only forecasts
    issued before the outcome was finalized, for a day after their data cutoff."""
    if issued.empty or outcomes.empty:
        return issued.iloc[0:0].assign(actual=pd.Series(dtype=float))
    latest = (outcomes.sort_values("data_through")
              .drop_duplicates(["geography_id", "crime_target", "observation_date"], keep="last"))
    m = issued.merge(latest, left_on=["geography_id", "crime_target", "target_date"],
                     right_on=["geography_id", "crime_target", "observation_date"])
    ok = (m["target_date"] > m["training_data_cutoff"]) & \
         (m["forecast_created_at"] < m["finalized_at"])
    return m[ok].rename(columns={"actual_count": "actual"})


def horizon_bucket_mask(h: np.ndarray, bucket: str) -> np.ndarray:
    lo, hi = HORIZON_BUCKETS[bucket]
    mask = h >= lo
    return mask & (h <= hi) if hi is not None else mask


def evaluation_rows(matched: pd.DataFrame, hist: History, area_min_sample: int = 0
                    ) -> list[dict]:
    """Metrics per (model run, predictor, slice, horizon bucket). Per-area slices with fewer
    than `area_min_sample` forecasts are not stored."""
    if matched.empty:
        return []
    m = matched.copy()
    base = [baselines(hist, (r.geography_id, r.crime_target), r.target_date,
                      r.training_data_cutoff) for r in m.itertuples(index=False)]
    m["seasonal_naive"] = [b[0] for b in base]
    m["historical_average"] = [b[1] for b in base]
    rows: list[dict] = []
    for run_id, g in m.groupby("model_run_id"):
        slices = [(ALL_SERIES, ALL, g, tuple(HORIZON_BUCKETS))]
        slices += [(t, ALL, gt, tuple(HORIZON_BUCKETS)) for t, gt in g.groupby("crime_target")]
        slices += [(ALL_SERIES, a, ga, ("all",)) for a, ga in g.groupby("geography_id")
                   if len(ga) >= area_min_sample]
        slices += [(t, a, gta, ("all",))
                   for (t, a), gta in g.groupby(["crime_target", "geography_id"])
                   if len(gta) >= area_min_sample]
        for target, area, frame, buckets in slices:
            h = frame["horizon_days"].to_numpy()
            for bucket in buckets:
                sel = frame[horizon_bucket_mask(h, bucket)]
                for predictor in PREDICTORS:
                    col = "predicted_mean" if predictor == "model" else predictor
                    part = sel[sel[col].notna()]
                    if part.empty:
                        continue
                    interval = predictor == "model"
                    met = metrics(part["actual"].to_numpy(), part[col].to_numpy(),
                                  part["predicted_lower"].to_numpy(dtype=float)
                                  if interval else None,
                                  part["predicted_upper"].to_numpy(dtype=float)
                                  if interval else None)
                    rows.append({"model_run_id": run_id, "predictor": predictor,
                                 "crime_target": target, "geography_id": area,
                                 "horizon_bucket": bucket, "time_bucket": "day",
                                 "period_start": part["target_date"].min(),
                                 "period_end": part["target_date"].max(),
                                 "interval_level": (float(part["interval_level"].dropna().iloc[0])
                                                    if interval and met["interval_n"] else None),
                                 **met})
    return rows


def outcome_rows(issued: pd.DataFrame, hist: History, known_areas: set[str],
                 finalized: date) -> tuple[list[dict], int]:
    """Actual counts for issued keys on finalized days. -> (rows, forecasts whose area the
    data does not know: missing outcomes, never zeros)."""
    due = issued[issued["target_date"] <= finalized]
    keys = due[["geography_id", "crime_target", "target_date"]].drop_duplicates()
    rows, missing = [], 0
    for r in keys.itertuples(index=False):
        if r.geography_id not in known_areas:
            missing += 1
            continue
        arr = hist.counts.get((r.geography_id, r.crime_target))
        i = (r.target_date - hist.start).days
        if arr is None or not 0 <= i < len(arr):
            missing += 1
            continue
        rows.append({"geography_id": r.geography_id, "crime_target": r.crime_target,
                     "observation_date": r.target_date, "actual_count": int(arr[i])})
    return rows, missing


def is_stale(latest_issued_at: datetime | None, latest_target: date | None, now: datetime,
             today: date) -> bool:
    """No forecast issued in STALE_AFTER_HOURS, or none reaching tomorrow."""
    if latest_issued_at is None or latest_target is None:
        return True
    return (now - latest_issued_at > timedelta(hours=STALE_AFTER_HOURS)
            or latest_target < today + timedelta(days=1))


# ── I/O ─────────────────────────────────────────────────────────────────────────────────


def _read_issued(conn, area_type: str, finalized: date, since: date) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT model_run_id, forecast_created_at, target_date, horizon_days, geography_id, "
        "crime_target, predicted_mean, predicted_lower, predicted_upper, interval_level, "
        "training_data_cutoff FROM forecast_issued "
        "WHERE geography_type = %s AND time_bucket = 'day' AND target_date > %s "
        "AND target_date <= %s", (area_type, since, finalized))
    cols = [c.name for c in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def _read_outcomes(conn, area_type: str, finalized: date, since: date) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT geography_id, crime_target, observation_date, actual_count, data_through, "
        "finalized_at FROM forecast_outcome WHERE geography_type = %s AND time_bucket = 'day' "
        "AND observation_date > %s AND observation_date <= %s", (area_type, since, finalized))
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def _latest_outcomes(conn, area_type: str, finalized: date, since: date) -> dict[tuple, int]:
    """The most recent recorded count per (area, target, day)."""
    df = _read_outcomes(conn, area_type, finalized, since)
    if df.empty:
        return {}
    df = df.sort_values("data_through").drop_duplicates(
        ["geography_id", "crime_target", "observation_date"], keep="last")
    return {(r.geography_id, r.crime_target, r.observation_date): int(r.actual_count)
            for r in df.itertuples(index=False)}


def evaluate(conn, area_type: str, daily: pd.DataFrame, known_areas: set[str],
             data_version: str, data_through: date, commit: str,
             now: datetime | None = None) -> dict:
    """One evaluation of `area_type` against one data version (idempotent). `commit` is the
    evaluator's own code commit, stored on the evaluation run; each evaluation row keeps the
    model run (and through it the commit) that issued the forecast."""
    from nyc_crime_scripts.gold_ml import ledger

    commit = ledger.valid_commit(commit)
    now = now or datetime.now(UTC)
    today = now.date()
    ledger.upgrade(conn)
    done = conn.execute(
        "SELECT evaluation_run_id FROM forecast_evaluation_run "
        "WHERE geography_type = %s AND outcome_data_version = %s",
        (area_type, data_version)).fetchone()
    if done:
        return {"area_type": area_type, "status": "already_evaluated",
                "evaluation_run_id": done[0]}
    finalized = finalized_through(data_through)
    previous = conn.execute(
        "SELECT max(finalized_through) FROM forecast_evaluation_run WHERE geography_type = %s",
        (area_type,)).fetchone()[0]
    scored_after = previous or date.min  # forecasts of later days are scored now
    since = (previous - timedelta(days=REVISION_LOOKBACK_DAYS)) if previous else date.min
    issued = _read_issued(conn, area_type, finalized, since)
    series = sorted(set(issued["crime_target"])) if not issued.empty else []
    start = (min(issued["training_data_cutoff"]) - timedelta(days=400)) if not issued.empty \
        else finalized
    daily = with_aliases(daily, series)
    # A target the data has no series for at all (not even an alias) has missing outcomes,
    # never zeros: only targets present in the data get a dense, zero-filled history.
    present = set(daily["series"].unique()) if not daily.empty else set()
    hist = history_from(daily, known_areas, [t for t in series if t in present], start,
                        data_through)
    outcomes, _ = outcome_rows(issued, hist, known_areas, finalized)
    # Append only what is new: a day not recorded yet, or a revised count. Re-recording every
    # unchanged day under each new data version would grow the table with every release.
    recorded = _latest_outcomes(conn, area_type, finalized, since)
    outcomes = [o for o in outcomes
                if recorded.get((o["geography_id"], o["crime_target"], o["observation_date"]))
                != o["actual_count"]]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO forecast_outcome (geography_type, geography_id, crime_target, "
            "observation_date, actual_count, source_data_version, data_through, finalized_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            [(area_type, o["geography_id"], o["crime_target"], o["observation_date"],
              o["actual_count"], data_version, data_through, now) for o in outcomes])
    out_df = _read_outcomes(conn, area_type, finalized, since)
    issued = issued[issued["target_date"] > scored_after] if not issued.empty else issued
    # missing outcomes are counted for the forecasts scored now, not the revision look-back
    missing = outcome_rows(issued, hist, known_areas, finalized)[1]
    matched = match(issued, out_df)
    rows = evaluation_rows(matched, hist, area_min_sample=MIN_SAMPLE)
    issued_keys = set(zip(issued["geography_id"], issued["crime_target"], issued["target_date"],
                          strict=True)) if not issued.empty else set()
    unforecast = 0
    if not issued.empty:
        first = min(issued["target_date"])
        for (area, s), arr in hist.counts.items():
            for i in range(max(0, (first - hist.start).days), (finalized - hist.start).days + 1):
                d = hist.start + timedelta(days=i)
                if arr[i] > 0 and (area, s, d) not in issued_keys:
                    unforecast += 1
    latest = conn.execute(
        "SELECT max(forecast_created_at), max(target_date) FROM forecast_issued "
        "WHERE geography_type = %s", (area_type,)).fetchone()
    stale = is_stale(latest[0], latest[1], now, today)
    run_id = conn.execute(
        "INSERT INTO forecast_evaluation_run (geography_type, outcome_data_version, data_through, "
        "finalized_through, matched, unmatched_forecasts, unforecast_outcomes, stale_forecast, "
        "latest_issued_at, code_commit) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "RETURNING evaluation_run_id",
        (area_type, data_version, data_through, finalized, len(matched), missing, unforecast,
         stale, latest[0], commit)).fetchone()[0]
    cols = ["model_run_id", "predictor", "crime_target", "geography_id", "horizon_bucket",
            "time_bucket", "period_start", "period_end", "n", "actual_total", "predicted_total",
            "mae", "wape", "rmse", "poisson_deviance", "bias", "interval_coverage", "interval_n",
            "interval_level"]
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO forecast_evaluation (evaluation_run_id, geography_type, "
            f"{', '.join(cols)}) VALUES (%s, %s, {', '.join(['%s'] * len(cols))}) "
            "ON CONFLICT DO NOTHING",
            [(run_id, area_type, *[r[c] for c in cols]) for r in rows])
    summary = {"area_type": area_type, "status": "evaluated", "evaluation_run_id": run_id,
               "data_through": str(data_through), "finalized_through": str(finalized),
               "scored_after": str(previous) if previous else None,
               "outcomes_recorded": len(outcomes), "matched": len(matched),
               "missing_outcomes": missing, "unforecast_outcomes": unforecast,
               "stale_forecast": stale, "evaluation_rows": len(rows)}
    log.info("forecast evaluation %s", {k: v for k, v in summary.items()})
    return summary


def data_version_of(table) -> str:
    snap = table.current_snapshot()
    return f"gold.daily_area_counts@{snap.snapshot_id}" if snap else "gold.daily_area_counts@none"


def run(area_type: str) -> dict:
    """Airflow entry point: reads the lakehouse and writes the ledger. Never trains."""
    import psycopg

    from nyc_crime_scripts.boundaries import area_rows, load_boundaries
    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.gold_ml import ledger
    from nyc_crime_scripts.gold_ml.studio import load_daily, series_frame
    from nyc_crime_scripts.lakehouse import catalog

    s = settings()
    commit = ledger.deployed_commit()  # before reading anything: no commit, no evaluation
    known = {r["area_id"] for r in area_rows(load_boundaries(full=False))[area_type]}
    version = data_version_of(catalog().load_table("gold.daily_area_counts"))
    raw = load_daily(area_type, date.today() - timedelta(days=900))
    if raw.empty:
        return {"area_type": area_type, "status": "no_data"}
    data_through = raw["date"].max().date()
    daily = series_frame(raw)
    with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
        return evaluate(conn, area_type, daily, known, version, data_through, commit)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--area-type", choices=("precinct", "council_district", "neighborhood"))
    args = p.parse_args()
    for area_type in [args.area_type] if args.area_type else (
            "precinct", "council_district", "neighborhood"):
        print(run(area_type))


if __name__ == "__main__":
    main()
