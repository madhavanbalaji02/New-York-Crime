# Forecast ledger and forecast-versus-actual evaluation

What the per-crime-type forecasts predicted, which model predicted it, and how close it came
once NYPD published the actual counts. Code: `airflow/nyc_crime_scripts/gold_ml/ledger.py`
(schema, lineage, issued forecasts) and `gold_ml/forecast_eval.py` (scoring). DAG:
`nyc_crime_forecast_evaluation`.

The system forecasts aggregate **reported-complaint volume** per area and day. It does not
predict when or where a crime will happen, it does not measure personal safety, and nothing in
it concerns individuals.

## Why it exists

`studio_area_snapshot` is a serving table. Each nightly run deletes and rewrites its own batch,
and only the last three process dates are kept. NYPD publishes complaint data quarterly, so a
forecast was always gone before its actual count arrived. Forecast accuracy on unseen days
could not be measured. The only numbers were holdout backtests from training
(`model_evaluation`). Model versions were promoted to the MLflow `@champion` alias on every run,
with no record of what each one predicted.

## Flow

```
nyc_crime_gold_ml (after the bronze ETL, daily)
  studio.run(area_type)
    train -> MLflow studio_count_<area_type> vN (@champion, unchanged behaviour)
    write studio_area_snapshot                    (serving, unchanged)
    write model_evaluation                        (holdout backtest, unchanged)
    ledger: forecast_model_run (lineage) + forecast_issued (insert-only)   <- new, last step

nyc_crime_forecast_evaluation (05:00 New York, daily; never trains)
  forecast_eval.run(area_type) for precinct, council_district, neighborhood in turn
    data version = gold.daily_area_counts Iceberg snapshot id
    already evaluated this data version?  -> no-op
    finalized days = up to data_through - 30 days
    forecast_outcome   actual counts of issued keys on finalized days (append-only)
    forecast_evaluation_run + forecast_evaluation  (metrics per slice, model and baselines)
```

## Schema (nyc_crime_analytics, schema version 1)

| Table | One row per | Written | Notes |
|---|---|---|---|
| `forecast_ledger_schema` | applied schema version | upgrade | |
| `forecast_model_run` | trained model version | studio | MLflow name, version and run id; code commit (`GIT_COMMIT`/`SOURCE_COMMIT` if set); feature version (hash of features and parameters); training window; `data_through`; data version; parameters; holdout summary; lifecycle `candidate`/`champion`/`retired`; promotion decision and reason |
| `forecast_issued` | forecast: area type, area, crime target, target day, time bucket, data cutoff | studio | Insert-only: a trigger refuses UPDATE and DELETE. Schema CHECKs: target after cutoff, bounds paired and ordered, interval level present with bounds, non-negative mean |
| `forecast_outcome` | actual count: key, day, data version | evaluation | Insert-only (trigger). A revised count is a new row under a new data version |
| `forecast_evaluation_run` | (area type, outcome data version) | evaluation | matched, unmatched forecasts, unforecast outcomes, stale flag |
| `forecast_evaluation` | slice: model run, predictor, crime target, area, horizon bucket, time bucket | evaluation | n, totals, MAE, WAPE, RMSE, Poisson deviance, bias, interval coverage |

Indexes serve the expected reads: forecasts by area type, crime target and day; forecasts by
model run; outcomes by key; evaluation slices by area type, crime target, area and horizon,
newest first; evaluations by model run and predictor. The tests load about 119,000 issued
forecasts, plus evaluations of eight model runs. Each query must avoid a sequential scan and
average under 50 ms on scratch PostgreSQL.

**Why the issued key is the data cutoff, not the model run.** The studio models retrain every
night on the same quarterly data, which yields about 600,000 near-identical forecasts a night.
Keying by data cutoff keeps the *first* forecast issued from each data release. Later runs
only add days not yet issued. Each row still names the model run that issued it. A forecast is
never overwritten: re-issuing the same key is a no-op (`ON CONFLICT DO NOTHING`), and an
update or delete raises an error.

**Access.** Airflow writes as the database owner. The chat service's `ai_agent` role gets
SELECT through the default privileges in `infra/postgres/init/01-databases-and-roles.sh`, and
nothing else. The role is read-only by default (`default_transaction_read_only`).

**Migration.** The analytics database has no Alembic. The ledger is a versioned module:
`upgrade` is additive and idempotent (`CREATE … IF NOT EXISTS`) and runs before every ledger
write. `downgrade` drops only the ledger's own tables and function. Neither touches
`studio_area_snapshot`, `model_evaluation` or any other table. The tests check this.

```bash
python -m nyc_crime_scripts.gold_ml.ledger status
python -m nyc_crime_scripts.gold_ml.ledger upgrade
python -m nyc_crime_scripts.gold_ml.ledger downgrade --confirm-drop   # deletes the ledger's history
```

## Methodology

**Finalization.** Complaints are often filed days or weeks after they occur, so the last days
of a release are incomplete. Scoring them would make every forecast look too high. A day is
scored only when it is at least `FINALIZATION_LAG_DAYS = 30` days older than the release's last
day. Thirty days is a conservative first choice, not a measured value. Measuring it needs two
consecutive releases: compare a day's count in each (see Limitations).

**Matching.** A forecast is scored only if all of these hold:
- its target day is after the data it was made from (the schema enforces this; in-sample days
  are never scored);
- it was issued before the outcome was finalized;
- an actual count exists for its area.

An area the data knows with no complaints that day is a real zero. An area the data does not
know counts as a missing outcome, never a zero. Each forecast is scored against the latest
data version of its day.

**Targets are never predictions.** Outcomes come only from `gold.daily_area_counts`, the
same series definitions the models train on. The ledger is never a training input.

**Baselines.** Each is computed from actual history up to *that forecast's own data cutoff*,
never later:
- `seasonal_naive`: the mean of the same weekday over the 28 days ending at the cutoff.
- `historical_average`: the mean daily count over the 364 days ending at the cutoff.

When there is not enough history, the baseline is absent, not zero.

**Metrics.**

| Metric | Definition | Note |
|---|---|---|
| MAE | mean \|predicted − actual\| | primary, in complaints per day |
| WAPE | Σ\|error\| / Σ actual | absent when the actual total is 0 |
| RMSE | √mean(error²) | |
| Poisson deviance | mean 2(y log(y/μ) − (y − μ)) | defined at zero actuals; the models' own loss |
| Bias | mean(predicted − actual) | positive = over-predicted |
| Interval coverage | share of actuals inside the 80% interval (10th–90th percentile) | model only; should be near 0.8 |

MAPE is not used: it is undefined at zero and explodes on the small daily counts most areas
have.

**Slices.**
- Model run × predictor × crime target (or all series together) × area (or all areas) ×
  horizon bucket.
- Buckets: all, 1–7, 8–28, 29–56, 57–91 and 92+ days after the cutoff. Horizon buckets are
  computed for the all-areas slices only, to keep the row count proportional.
- Every row carries its sample size `n`. A consumer must treat `n < MIN_SAMPLE` (30) as
  insufficient evidence.

**Idempotence and reporting.** One evaluation runs per (area type, data version). Running the
DAG again on the same release does nothing. Each run records:
- the number of forecasts matched;
- forecasts whose outcome is missing;
- finalized non-zero actual days that no forecast covered;
- `stale_forecast`, set when no forecast was issued in 48 hours or none reaches tomorrow.

## Model card: studio per-crime-type forecasts

| | |
|---|---|
| Output | Expected reported complaints per area per day, per crime target (17 series: specific types, four rollups, total), with an 80% interval |
| Areas | precinct, council district, neighborhood (NTA); one model set per area type |
| Model | LightGBM Poisson (mean) and quantile 0.1/0.9 (interval), direct multi-horizon up to 150 days past the data |
| Features | area, series, horizon, weekday, month, weekend, holiday, recent and same-weekday means, same days a year earlier (`studio.FEATURES`) |
| Training data | `gold.daily_area_counts` (NYPD complaints, NYC Open Data), weekly origins over two years |
| Validation | Time-ordered holdout of the last 56 days, all after the training cutoff (`model_evaluation`); now also forward evaluation of issued forecasts (this ledger) |
| Promotion | Every nightly run becomes `@champion`. The ledger records this as `promoted_without_gate`. Gates are not implemented yet |
| Intended use | Aggregate planning-style context ("how many robbery complaints are typical next week in this precinct") |
| Not for | Predicting when or where an individual crime occurs; judging whether a place or time is safe; anything about individuals; enforcement decisions about people |
| Known biases | Reported complaints, not all crime. Reporting varies by area, crime type and over time. Areas with few residents (parks, airports) have few complaints, which does not mean they are safe |

## Limitations

- **No production numbers yet.** Nothing here reports accuracy. The first forward evaluation
  needs (a) the ledger deployed, (b) forecasts issued after that, and (c) a later NYPD release
  whose days are past the 30-day finalization lag. With quarterly releases, the first metrics
  will arrive months after deployment.
- **The finalization lag is not measured.** Measuring it needs two consecutive releases. The
  outcome table keeps every data version, so the revision size can be computed then.
- **The backend's daily citywide and borough totals** (`nyc_crime.predictions`, written by
  `backend/ml/predict_daily.py`) are not in the ledger yet. That writer replaces its rows per
  date.
- **No promotion gate.** Every studio run still becomes champion. Champion/challenger gates
  need thresholds derived from the evaluations this ledger will produce; none are invented
  here.
- **Time bucket is `day` only.** Hour-of-day forecasts do not exist.
