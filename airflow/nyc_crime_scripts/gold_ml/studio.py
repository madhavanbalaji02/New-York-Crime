"""Per-crime-type forecasts with a likely range, per area: the Forecast page's crime-type
table and the chat assistant's crime-type forecasts.

Output: nyc_crime_analytics.studio_area_snapshot, one row per
(area_type, area_id, crime_type, target_date, process_date):

    crime_type_kind 'specific'      one of taxonomy.FORECAST_CRIME_TYPES ("Robbery", ...)
                    'broad_rollup'  violent_count | property_count | drug_count | weapon_count
                    'total'         total_count (every complaint)
    predicted_count        expected complaints that day (Poisson model)
    predicted_count_low    10th percentile (quantile model)
    predicted_count_high   90th percentile (quantile model)
    safety_score           DEPRECATED, kept for compatibility (not shown on the website): 0-100
                           percentile of predicted complaints across areas of the same type that
                           day; 100 = fewest predicted. It is NOT a safety measure: parks,
                           cemeteries, airports and Rikers Island score near 100 because few
                           complaints are reported there.
    top_crime_1..3         the largest rollups that day; top_specific_crime_1..3 likewise
    count_7d, violent_count_7d   actual complaints in the 7 days up to process_date
    process_date           the last day of real data the features were built from
    target_date            the day predicted; horizon = target_date - process_date

Why a direct model and not the recursive one the totals use (backend ml/predict_daily.py):
NYPD publishes quarterly, so the last real day is 1 to 4 months behind today. Recursing 120
steps on 17 series x 390 areas compounds errors and is slow. Instead one LightGBM model per
area type predicts any day up to MAX_HORIZON days after the last data from features known at
that point (recent means, same-weekday means, the same days a year earlier) plus the horizon
itself, which lets it learn how much recent history is still informative at each distance.

Training rows: every (area, series) at weekly origins over the last two years, each with a few
random horizons. Validation (holdout_rows): weekly origins in the last HOLDOUT_DAYS, each at
every horizon up to the last day of data, all after the training cutoff, so nothing from the
validation period leaks into training. gold_ml.evaluation scores two baselines on the same
rows. Metrics and the mean model go to MLflow (experiment nyc-crime-studio, registered model
studio_count_<area_type>).

    python -m nyc_crime_scripts.gold_ml.studio [--area-type precinct]
"""

from __future__ import annotations

import argparse
import io
import logging
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nyc_crime_scripts.taxonomy import FORECAST_CRIME_TYPES, ROLLUPS

log = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")
AREA_TYPES = ("precinct", "council_district", "neighborhood")
MAX_HORIZON = 150  # days past the last data; NYPD's quarterly lag peaks around 130
HISTORY_DAYS = 365 * 3 + 120  # data loaded: 2 years of origins + a year of lookback + slack
ORIGIN_STEP = 7
ORIGIN_YEARS = 2
HORIZONS_PER_ORIGIN = 4
HOLDOUT_DAYS = 56
KEEP_PROCESS_DATES = 3
EXPERIMENT = "nyc-crime-studio"

SPECIFIC = list(FORECAST_CRIME_TYPES)
SERIES = [*SPECIFIC, *ROLLUPS, "total_count"]
KIND = {**{s: "specific" for s in SPECIFIC}, **{r: "broad_rollup" for r in ROLLUPS},
        "total_count": "total"}

FEATURES = ["area", "series", "horizon", "dow", "month", "is_weekend", "is_holiday",
            "mean_7", "mean_28", "mean_91", "mean_364", "same_dow_mean_4w", "yoy_count",
            "yoy_mean_7"]
CATEGORICAL = ["area", "series"]

PARAMS = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63,
          "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
          "colsample_bytree": 0.9, "random_state": 42, "verbose": -1}

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS studio_area_snapshot (
    area_type            varchar(20)  NOT NULL,
    area_id              varchar(10)  NOT NULL,
    area_name            varchar(100),
    crime_type           varchar(40)  NOT NULL,
    crime_type_kind      varchar(20)  NOT NULL,
    predicted_count      double precision,
    predicted_count_low  double precision,
    predicted_count_high double precision,
    safety_score         double precision,
    top_crime_1          varchar(40),
    top_crime_2          varchar(40),
    top_crime_3          varchar(40),
    top_specific_crime_1 varchar(40),
    top_specific_crime_2 varchar(40),
    top_specific_crime_3 varchar(40),
    count_7d             integer,
    violent_count_7d     integer,
    prediction_date      date,
    target_date          date         NOT NULL,
    process_date         date         NOT NULL,
    model_name           varchar(100),
    model_version        varchar(20),
    run_id               varchar(64),
    source_prediction_ts timestamp
);
CREATE INDEX IF NOT EXISTS idx_studio_area_snapshot_lookup
    ON studio_area_snapshot (area_type, target_date, crime_type, process_date DESC);
CREATE INDEX IF NOT EXISTS idx_studio_area_snapshot_area
    ON studio_area_snapshot (area_type, area_id, target_date);
"""
COLUMNS = ["area_type", "area_id", "area_name", "crime_type", "crime_type_kind",
           "predicted_count", "predicted_count_low", "predicted_count_high", "safety_score",
           "top_crime_1", "top_crime_2", "top_crime_3", "top_specific_crime_1",
           "top_specific_crime_2", "top_specific_crime_3", "count_7d", "violent_count_7d",
           "prediction_date", "target_date", "process_date", "model_name", "model_version",
           "run_id", "source_prediction_ts"]


# ── data ────────────────────────────────────────────────────────────────────────────────


@dataclass
class Cube:
    """Dense daily counts Y[area, series, day] for dates[0] .. dates[-1] (the process date)."""

    y: np.ndarray
    areas: list[str]
    dates: pd.DatetimeIndex

    @property
    def last(self) -> int:
        return len(self.dates) - 1


def series_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """gold rows (area_id, date, crime_type, crime_category, count) -> (area_id, date,
    series, count) for every modelled series, rollups and total included."""
    specific = daily[daily["crime_type"].isin(SPECIFIC)][["area_id", "date", "crime_type",
                                                          "count"]]
    specific = specific.rename(columns={"crime_type": "series"})
    rollups = [
        daily[daily["crime_category"] == category].assign(series=name)
        for name, category in ROLLUPS.items()
    ]
    parts = [specific, *[r[["area_id", "date", "series", "count"]] for r in rollups],
             daily.assign(series="total_count")[["area_id", "date", "series", "count"]]]
    return pd.concat(parts).groupby(["area_id", "date", "series"], as_index=False)["count"].sum()


def build_cube(daily: pd.DataFrame, areas: list[str], end: date, days: int) -> Cube:
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    frame = series_frame(daily)
    frame = frame[(frame["date"] >= dates[0]) & (frame["date"] <= dates[-1])]
    a_index = {a: i for i, a in enumerate(areas)}
    s_index = {s: i for i, s in enumerate(SERIES)}
    frame = frame[frame["area_id"].isin(a_index)]
    y = np.zeros((len(areas), len(SERIES), len(dates)), dtype=np.float32)
    y[frame["area_id"].map(a_index).to_numpy(), frame["series"].map(s_index).to_numpy(),
      (frame["date"] - dates[0]).dt.days.to_numpy()] = frame["count"].to_numpy()
    return Cube(y=y, areas=areas, dates=dates)


# ── features ────────────────────────────────────────────────────────────────────────────


def _holidays(years):
    import holidays

    return holidays.US(subdiv="NY", years=years)


def features(cube: Cube, a: np.ndarray, s: np.ndarray, o: np.ndarray,
             h: np.ndarray) -> pd.DataFrame:
    """Feature rows for (area a, series s, origin day-index o, horizon h); target = o + h.

    Only days <= o are read, except the year-ago window, which ends at t - 361 <= o because
    h <= MAX_HORIZON < 361."""
    y = cube.y
    csum = np.concatenate([np.zeros(y.shape[:2] + (1,), np.float64), y.cumsum(axis=2)], axis=2)

    def window_mean(end, k):  # mean of days end-k+1 .. end
        start = np.maximum(end - k + 1, 0)
        return (csum[a, s, end + 1] - csum[a, s, start]) / (end - start + 1)

    t = o + h
    origin_dates = cube.dates[o]
    target_dates = origin_dates + pd.to_timedelta(h, unit="D")
    target_dow = target_dates.day_of_week.to_numpy()
    # last day <= o on the target's weekday, then the three weeks before it
    back = (origin_dates.day_of_week.to_numpy() - target_dow) % 7
    same = [np.clip(o - back - 7 * k, 0, None) for k in range(4)]
    yoy = t - 364
    hol = np.array(sorted(_holidays(range(cube.dates[0].year, cube.dates[-1].year + 2))),
                   dtype="datetime64[D]")
    return pd.DataFrame({
        "area": a.astype(np.int32),
        "series": s.astype(np.int32),
        "horizon": h.astype(np.int32),
        "dow": target_dow,
        "month": target_dates.month.to_numpy(),
        "is_weekend": (target_dow >= 5).astype(np.int8),
        "is_holiday": np.isin(target_dates.values.astype("datetime64[D]"), hol).astype(np.int8),
        "mean_7": window_mean(o, 7),
        "mean_28": window_mean(o, 28),
        "mean_91": window_mean(o, 91),
        "mean_364": window_mean(o, 364),
        "same_dow_mean_4w": np.mean([y[a, s, d] for d in same], axis=0),
        "yoy_count": np.where(yoy >= 0, y[a, s, np.clip(yoy, 0, None)], np.nan),
        "yoy_mean_7": np.where(yoy - 3 >= 0, window_mean(np.clip(yoy + 3, 0, None), 7), np.nan),
    })


def training_rows(cube: Cube, max_horizon: int, seed: int = 42):
    """(features, target, target_day_index) for weekly origins with random horizons."""
    rng = np.random.default_rng(seed)
    first_origin = max(364 + 7, cube.last - 365 * ORIGIN_YEARS)
    origins = np.arange(first_origin, cube.last, ORIGIN_STEP)
    n_a, n_s = cube.y.shape[:2]
    a, s, o = (g.ravel() for g in np.meshgrid(np.arange(n_a), np.arange(n_s), origins,
                                               indexing="ij"))
    a, s, o = (np.repeat(x, HORIZONS_PER_ORIGIN) for x in (a, s, o))
    h = rng.integers(1, max_horizon + 1, size=len(o))
    keep = o + h <= cube.last
    a, s, o, h = a[keep], s[keep], o[keep], h[keep]
    x = features(cube, a, s, o, h)
    return x, cube.y[a, s, o + h], o + h, o


def holdout_rows(cube: Cube, cutoff: int):
    """Every (area, series) at weekly origins after the training cutoff, each at every horizon
    up to the last day of data: the evaluation set. Origins and targets are both after the
    cutoff, so nothing here was seen in training."""
    origins = np.arange(cube.last - ORIGIN_STEP, cutoff, -ORIGIN_STEP)[::-1]
    n_a, n_s = cube.y.shape[:2]
    parts = []
    for origin in origins:
        a, s, h = (g.ravel() for g in np.meshgrid(np.arange(n_a), np.arange(n_s),
                                                  np.arange(1, cube.last - origin + 1),
                                                  indexing="ij"))
        parts.append((a, s, np.full_like(a, origin), h))
    if not parts:
        return pd.DataFrame(columns=FEATURES), np.zeros(0, np.float32)
    a, s, o, h = (np.concatenate(p) for p in zip(*parts, strict=True))
    return features(cube, a, s, o, h), cube.y[a, s, o + h]


# ── models ──────────────────────────────────────────────────────────────────────────────


def fit(x: pd.DataFrame, y: np.ndarray, objective: str, alpha: float | None = None):
    import lightgbm as lgb

    params = {**PARAMS, "objective": objective}
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(x[FEATURES], y, categorical_feature=CATEGORICAL)
    return model


def fit_models(cube: Cube, max_horizon: int):
    """The served models, fitted exactly as every nightly run fits them: on training rows
    whose target day is at least HOLDOUT_DAYS before the cube's last day. Shared by train()
    and the rolling-origin backtest (gold_ml.backtest), which calls it on a cube cut at each
    origin. -> (models, x, y, train_mask)"""
    x, y, t, _ = training_rows(cube, max_horizon)
    train_mask = t <= cube.last - HOLDOUT_DAYS
    models = {
        "mean": fit(x[train_mask], y[train_mask], "poisson"),
        "low": fit(x[train_mask], y[train_mask], "quantile", 0.1),
        "high": fit(x[train_mask], y[train_mask], "quantile", 0.9),
    }
    return models, x, y, train_mask


def predict_models(models: dict, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, low, high) as served: non-negative, and the range always contains the mean."""
    pred = np.clip(models["mean"].predict(x[FEATURES]), 0, None)
    low = np.clip(np.minimum(models["low"].predict(x[FEATURES]), pred), 0, None)
    high = np.maximum(models["high"].predict(x[FEATURES]), pred)
    return pred, low, high


def train(cube: Cube, max_horizon: int) -> tuple[dict, dict, list[dict]]:
    """The three LightGBM models, MLflow metrics, and the holdout comparison with the
    baselines (gold_ml.evaluation)."""
    from nyc_crime_scripts.gold_ml import evaluation as ev

    models, x, y, train_mask = fit_models(cube, max_horizon)
    cutoff = cube.last - HOLDOUT_DAYS
    xh, yh = holdout_rows(cube, cutoff)
    metrics = {"train_rows": int(train_mask.sum()), "holdout_rows": len(yh)}
    evaluation: list[dict] = []
    if len(yh):
        pred = np.clip(models["mean"].predict(xh[FEATURES]), 0, None)
        low = models["low"].predict(xh[FEATURES])
        high = models["high"].predict(xh[FEATURES])
        glm = ev.fit_glm(x[train_mask], y[train_mask], max_horizon)
        glm_pred = glm.predict(ev.glm_design(xh, max_horizon))
        evaluation = ev.score_table(
            yh, xh["horizon"].to_numpy(), xh["series"].to_numpy() == SERIES.index("total_count"),
            {
                # Baseline: "the same weekday as in the last four weeks".
                "seasonal_naive": ev.Prediction(xh["same_dow_mean_4w"].to_numpy()),
                "poisson_glm": ev.Prediction(glm_pred, *ev.poisson_interval(glm_pred)),
                "lightgbm": ev.Prediction(pred, low, high),
            })
        head = ev.headline(evaluation)
        # The original metric names, kept so MLflow history stays comparable.
        metrics |= {"mae": head["lightgbm_mae"], "naive_mae": head["seasonal_naive_mae"],
                    "interval_coverage": head["lightgbm_coverage"], **head}
        for name, hmask in (("h1_7", xh["horizon"] <= 7), ("h8_28", xh["horizon"].between(8, 28)),
                            ("h29_plus", xh["horizon"] > 28)):
            if hmask.any():
                metrics[f"mae_{name}"] = float(np.mean(np.abs(pred[hmask] - yh[hmask])))
    return models, metrics, evaluation


def score(cube: Cube, models: dict, horizon: int) -> pd.DataFrame:
    n_a, n_s = cube.y.shape[:2]
    a, s, h = (g.ravel() for g in np.meshgrid(np.arange(n_a), np.arange(n_s),
                                              np.arange(1, horizon + 1), indexing="ij"))
    o = np.full_like(a, cube.last)
    x = features(cube, a, s, o, h)
    pred, low, high = predict_models(models, x)
    return pd.DataFrame({
        "area_id": np.asarray(cube.areas, dtype=object)[a],
        "crime_type": np.asarray(SERIES, dtype=object)[s],
        "target_date": (cube.dates[-1] + pd.to_timedelta(h, unit="D")).date,
        "predicted_count": pred, "predicted_count_low": low, "predicted_count_high": high,
    })


def snapshot_rows(scored: pd.DataFrame, cube: Cube, area_type: str, names: dict[str, str],
                  model: dict) -> pd.DataFrame:
    """Adds the per-(area, day) fields: safety score, top crimes, last-7-day actuals."""
    df = scored.copy()
    df["crime_type_kind"] = df["crime_type"].map(KIND)
    totals = df[df["crime_type"] == "total_count"][["area_id", "target_date", "predicted_count"]]
    # Deprecated column (kept so the table and API stay compatible): 100 = fewest predicted
    # complaints among this area type's areas that day. Not a safety measure.
    totals["safety_score"] = 100 * (1 - totals.groupby("target_date")["predicted_count"]
                                    .rank(pct=True, method="average"))
    df = df.merge(totals[["area_id", "target_date", "safety_score"]],
                  on=["area_id", "target_date"], how="left")

    def top3(kind: str, prefix: str) -> pd.DataFrame:
        part = df[df["crime_type_kind"] == kind].sort_values("predicted_count", ascending=False)
        ranked = part.groupby(["area_id", "target_date"])["crime_type"].apply(
            lambda c: list(c)[:3] + [None] * (3 - min(3, len(c))))
        return pd.DataFrame(ranked.tolist(), index=ranked.index,
                            columns=[f"{prefix}_{i}" for i in (1, 2, 3)]).reset_index()

    df = df.merge(top3("broad_rollup", "top_crime"), on=["area_id", "target_date"], how="left")
    df = df.merge(top3("specific", "top_specific_crime"), on=["area_id", "target_date"],
                  how="left")
    total_i, violent_i = SERIES.index("total_count"), SERIES.index("violent_count")
    last7 = cube.y[:, :, -7:].sum(axis=2)
    df["count_7d"] = df["area_id"].map(
        {a: int(last7[i, total_i]) for i, a in enumerate(cube.areas)})
    df["violent_count_7d"] = df["area_id"].map(
        {a: int(last7[i, violent_i]) for i, a in enumerate(cube.areas)})
    df["area_type"] = area_type
    df["area_name"] = df["area_id"].map(names)
    df["process_date"] = cube.dates[-1].date()
    df["prediction_date"] = datetime.now(NY_TZ).date()
    df["model_name"] = model["name"]
    df["model_version"] = model["version"]
    df["run_id"] = model["run_id"]
    df["source_prediction_ts"] = datetime.now(UTC).replace(tzinfo=None)
    for c in ("predicted_count", "predicted_count_low", "predicted_count_high", "safety_score"):
        df[c] = df[c].astype(float).round(3)
    return df[COLUMNS]


# ── I/O ─────────────────────────────────────────────────────────────────────────────────


def load_daily(area_type: str, start: date) -> pd.DataFrame:
    from pyiceberg.expressions import And, EqualTo, GreaterThanOrEqual

    from nyc_crime_scripts.lakehouse import catalog

    table = catalog().load_table("gold.daily_area_counts")
    arrow = table.scan(
        row_filter=And(EqualTo("area_type", area_type),
                       GreaterThanOrEqual("date", start.isoformat())),
        selected_fields=("area_id", "date", "crime_type", "crime_category", "count"),
    ).to_arrow()
    df = arrow.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    return df


def write_snapshot(rows: pd.DataFrame, area_type: str) -> int:
    import psycopg

    from nyc_crime_scripts.config import settings

    s = settings()
    process_date = rows["process_date"].iloc[0]
    buf = io.StringIO()
    rows.to_csv(buf, index=False, header=False, na_rep="\\N")
    with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
        conn.execute(TABLE_DDL)
        # Same process date = same inputs: replace, so re-runs don't pile up duplicates.
        conn.execute("DELETE FROM studio_area_snapshot WHERE area_type = %s AND process_date = %s",
                     (area_type, process_date))
        with conn.cursor().copy(
                f"COPY studio_area_snapshot ({', '.join(COLUMNS)}) "
                "FROM STDIN WITH (FORMAT csv, NULL '\\N')") as copy:
            copy.write(buf.getvalue())
        conn.execute(
            "DELETE FROM studio_area_snapshot WHERE area_type = %s AND process_date NOT IN ("
            "SELECT DISTINCT process_date FROM studio_area_snapshot WHERE area_type = %s "
            "ORDER BY process_date DESC LIMIT %s)", (area_type, area_type, KEEP_PROCESS_DATES))
    return len(rows)


def log_to_mlflow(area_type: str, models: dict, metrics: dict, horizon: int) -> dict:
    import mlflow
    import mlflow.lightgbm

    from nyc_crime_scripts.config import settings

    mlflow.set_tracking_uri(settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    name = f"studio_count_{area_type}"
    with mlflow.start_run(run_name=f"studio_{area_type}") as run:
        mlflow.log_params({**PARAMS, "area_type": area_type, "horizon": horizon,
                           "series": len(SERIES), "holdout_days": HOLDOUT_DAYS})
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(models["mean"], name="model",
                                  registered_model_name=name)
        for q in ("low", "high"):
            mlflow.lightgbm.log_model(models[q], name=f"model_{q}")
    client = mlflow.tracking.MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
    client.set_registered_model_alias(name, "champion", str(version))
    return {"name": name, "version": f"v{version}", "run_id": run.info.run_id}


def record_to_ledger(conn, rows: pd.DataFrame, area_type: str, model: dict, metrics: dict,
                     cube: Cube, data_version: str, commit: str,
                     stats: dict | None = None) -> dict:
    """Lineage and the issued forecasts (gold_ml.ledger). Every studio run is served today, so
    it is recorded as the champion with that decision stated; the previous champion is
    retired. A report-only gate report (gold_ml.gate) is stored for each new run: it never
    changes the champion. Forecasts already issued from the same data cutoff are kept, never
    replaced."""
    from nyc_crime_scripts.gold_ml import gate, ledger

    commit = ledger.valid_commit(commit)  # refuses before anything is written
    ledger.upgrade(conn)
    run_id = f"{model['name']}/{model['version']}"
    holdout_start = cube.dates[cube.last - HOLDOUT_DAYS + 1].date()
    inserted = ledger.record_model_run(conn, ledger.ModelRun(
        model_run_id=run_id, model_name=model["name"], model_version=model["version"],
        mlflow_run_id=model.get("run_id"), area_type=area_type, code_commit=commit,
        feature_version=ledger.feature_version(FEATURES, PARAMS),
        train_start=cube.dates[0].date(), train_end=holdout_start - timedelta(days=1),
        data_through=cube.dates[-1].date(), data_version=data_version,
        params={**PARAMS, "max_horizon": MAX_HORIZON, "holdout_days": HOLDOUT_DAYS},
        evaluation_summary={k: v for k, v in metrics.items() if isinstance(v, int | float)}))
    if inserted:
        previous = gate.current_champion(conn, model["name"], excluding=run_id)
        gate.report_for_new_run(conn, area_type, model["name"], run_id, previous, commit)
        ledger.set_lifecycle(conn, run_id, "champion", "promoted_without_gate",
                             "every studio run is served until champion/challenger gates exist")
    from nyc_crime_scripts.gold_ml import resources

    resources.check_ledger_size(conn, resources.Limits.from_env())
    issued = ledger.record_issued(conn, ledger.issued_rows(rows, run_id, datetime.now(UTC)),
                                  stats=stats)
    return {"model_run_id": run_id, "new_run": inserted, "issued_new": issued}


def data_version() -> str:
    from nyc_crime_scripts.gold_ml.forecast_eval import data_version_of
    from nyc_crime_scripts.lakehouse import catalog

    return data_version_of(catalog().load_table("gold.daily_area_counts"))


def forecast_horizon(process_date: date, today: date, days_ahead: int) -> int:
    """Days to predict: from the day after the data through days_ahead past today (+1 buffer,
    the same staleness buffer as the totals forecast)."""
    return int(min(MAX_HORIZON, max(days_ahead + 1, (today - process_date).days + days_ahead + 1)))


def run(area_type: str, use_mlflow: bool = True) -> dict:
    from nyc_crime_scripts.boundaries import area_rows, load_boundaries
    from nyc_crime_scripts.config import settings

    s = settings()
    # The commit is read before training, so the forecast records the code that produced it.
    # A missing or invalid one does not stop the forecast being served; it refuses only the
    # ledger write, at the end, which fails the task.
    commit, lineage_error = None, None
    if use_mlflow:
        from nyc_crime_scripts.gold_ml import ledger

        try:
            commit = ledger.deployed_commit()
        except ledger.LineageError as e:
            lineage_error = e
    collections = load_boundaries(full=False)
    names = {r["area_id"]: r["name"] for r in area_rows(collections)[area_type]}
    areas = sorted(names)
    probe = load_daily(area_type, date.today() - timedelta(days=HISTORY_DAYS + 200))
    process_date = probe["date"].max().date()
    daily = probe[probe["date"] >= pd.Timestamp(process_date - timedelta(days=HISTORY_DAYS))]
    cube = build_cube(daily, areas, process_date, HISTORY_DAYS)
    horizon = forecast_horizon(process_date, datetime.now(NY_TZ).date(), s.forecast_days_ahead)
    log.info("%s: %d areas x %d series, data through %s, forecasting %d days", area_type,
             len(areas), len(SERIES), process_date, horizon)
    if use_mlflow:  # production: one training or backtest process at a time (gold_ml.resources)
        from nyc_crime_scripts.gold_ml import resources

        limits = resources.Limits.from_env(lock_wait_seconds=float(
            os.environ.get("FORECAST_NIGHTLY_LOCK_WAIT_SECONDS", "3600")))
        with resources.single_training(s.pg_conninfo(s.pg_analytics_db), limits):
            models, metrics, evaluation = train(cube, MAX_HORIZON)
    else:
        models, metrics, evaluation = train(cube, MAX_HORIZON)
    log.info("%s metrics: %s", area_type, {k: round(v, 3) for k, v in metrics.items()})
    model = (log_to_mlflow(area_type, models, metrics, horizon) if use_mlflow
             else {"name": f"studio_count_{area_type}", "version": "local", "run_id": None})
    rows = snapshot_rows(score(cube, models, horizon), cube, area_type, names, model)
    written = write_snapshot(rows, area_type)
    if evaluation:
        from nyc_crime_scripts.gold_ml import evaluation as ev

        ev.write(evaluation, area_type, process_date,
                 cube.dates[cube.last - HOLDOUT_DAYS + 1].date(), process_date)
    # Last, after everything that existed before the ledger: a ledger failure fails the task
    # (forecasts must never go unrecorded silently) but cannot stop the snapshot being served.
    lineage = {}
    if use_mlflow:
        import psycopg

        if lineage_error:
            raise lineage_error
        with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
            lineage = record_to_ledger(conn, rows, area_type, model, metrics, cube,
                                       data_version(), commit)
    log.info("%s: wrote %d rows for %s..%s", area_type, written, rows["target_date"].min(),
             rows["target_date"].max())
    return {"area_type": area_type, "rows": written, "process_date": str(process_date),
            **lineage, **metrics}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--area-type", choices=AREA_TYPES)
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args()
    for area_type in [args.area_type] if args.area_type else AREA_TYPES:
        print(run(area_type, use_mlflow=not args.no_mlflow))


if __name__ == "__main__":
    main()
