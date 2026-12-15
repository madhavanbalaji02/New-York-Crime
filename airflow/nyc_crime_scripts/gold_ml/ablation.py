"""Which features carry the forecast's lift over the seasonal naive baseline?

Retrains the live mean model (LightGBM, Poisson objective, the same parameters and training
rows as studio.train) once per variant, each without one group of features, and scores every
variant on studio.holdout_rows: the same held-out rows as gold_ml.evaluation. Not part of the
nightly run; run it by hand after a model change:

    python -m nyc_crime_scripts.gold_ml.ablation [--area-type precinct]

Prints WAPE per variant for every series and for daily totals, next to the seasonal naive
baseline's on the same rows. With --folds N, repeats the candidate simplifications (FOCUS) on N
held-out windows 91 days apart, each with only the data available at the time, so a change
isn't judged on one season.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from nyc_crime_scripts.gold_ml import studio

GROUPS: dict[str, list[str]] = {
    "recent level (7, 28 days)": ["mean_7", "mean_28"],
    "long level (91, 364 days)": ["mean_91", "mean_364"],
    "same weekday, last 4 weeks": ["same_dow_mean_4w"],
    "same days last year": ["yoy_count", "yoy_mean_7"],
    "calendar (weekday, month, holiday)": ["dow", "month", "is_weekend", "is_holiday"],
    "horizon": ["horizon"],
    "area and series identity": ["area", "series"],
}
# The baseline's own input, given to the model alone: how much does learning add to it?
ONLY_BASELINE = ["same_dow_mean_4w", "series", "horizon"]


# Rolling-origin check of the candidate simplifications, over windows spread across a year.
FOCUS = {
    "all features (live model)": [],
    "without calendar": GROUPS["calendar (weekday, month, holiday)"],
    "without month only": ["month"],
    "without area and series identity": GROUPS["area and series identity"],
    "without calendar and identity": [*GROUPS["calendar (weekday, month, holiday)"],
                                      *GROUPS["area and series identity"]],
}


def focus_variants() -> dict[str, list[str]]:
    return {name: [f for f in studio.FEATURES if f not in drop] for name, drop in FOCUS.items()}


def truncate(cube: studio.Cube, end: int) -> studio.Cube:
    """The cube as it was on day index `end`: the data a forecast made then would have."""
    return studio.Cube(y=cube.y[:, :, :end + 1], areas=cube.areas, dates=cube.dates[:end + 1])


def variants() -> dict[str, list[str]]:
    out = {"all features (live model)": list(studio.FEATURES)}
    for name, drop in GROUPS.items():
        out[f"without {name}"] = [f for f in studio.FEATURES if f not in drop]
    out["only the baseline's input + series + horizon"] = ONLY_BASELINE
    return out


def fit_mean(x: pd.DataFrame, y: np.ndarray, features: list[str]):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(**{**studio.PARAMS, "objective": "poisson"})
    model.fit(x[features], y, categorical_feature=[c for c in studio.CATEGORICAL
                                                   if c in features])
    return model


def wape(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(pred - y).sum() / y.sum())


def ablate(cube: studio.Cube, max_horizon: int,
           variant_features: dict[str, list[str]] | None = None) -> pd.DataFrame:
    x, y, t, _ = studio.training_rows(cube, max_horizon)
    cutoff = cube.last - studio.HOLDOUT_DAYS
    train = t <= cutoff
    xh, yh = studio.holdout_rows(cube, cutoff)
    total = xh["series"].to_numpy() == studio.SERIES.index("total_count")
    naive = xh["same_dow_mean_4w"].to_numpy()
    rows = [{"variant": "seasonal naive baseline (no model)", "wape_all": wape(naive, yh),
             "wape_total": wape(naive[total], yh[total])}]
    for name, features in (variant_features or variants()).items():
        model = fit_mean(x[train], y[train], features)
        pred = np.clip(model.predict(xh[features]), 0, None)
        rows.append({"variant": name, "wape_all": wape(pred, yh),
                     "wape_total": wape(pred[total], yh[total])})
    return pd.DataFrame(rows)


def run(area_type: str, folds: int = 1, fold_step: int = 91) -> pd.DataFrame:
    from nyc_crime_scripts.boundaries import area_rows, load_boundaries

    areas = sorted(r["area_id"] for r in area_rows(load_boundaries(full=False))[area_type])
    probe = studio.load_daily(area_type, date.today() - timedelta(days=studio.HISTORY_DAYS + 200))
    process_date = probe["date"].max().date()
    daily = probe[probe["date"] >= pd.Timestamp(process_date
                                                 - timedelta(days=studio.HISTORY_DAYS))]
    cube = studio.build_cube(daily, areas, process_date, studio.HISTORY_DAYS)
    if folds == 1:
        out = ablate(cube, studio.MAX_HORIZON)
        out.insert(0, "area_type", area_type)
        out.insert(1, "data_through", process_date)
        return out
    parts = []
    for k in range(folds):
        fold = truncate(cube, cube.last - k * fold_step)
        part = ablate(fold, studio.MAX_HORIZON, focus_variants())
        part.insert(0, "area_type", area_type)
        part.insert(1, "data_through", fold.dates[-1].date())
        parts.append(part)
    return pd.concat(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--area-type", choices=studio.AREA_TYPES)
    p.add_argument("--folds", type=int, default=1,
                   help="above 1: the candidate variants on this many windows, 91 days apart")
    args = p.parse_args()
    started = datetime.now()
    tables = [run(a, args.folds)
              for a in ([args.area_type] if args.area_type else studio.AREA_TYPES)]
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(pd.concat(tables).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"took {datetime.now() - started}")


if __name__ == "__main__":
    main()
