# Forecast ledger and forecast-versus-actual evaluation

What the per-crime-type forecasts predicted, which model predicted it, and how close it came
once NYPD published the actual counts. Code in `airflow/nyc_crime_scripts/gold_ml/`:

| Module | Does |
|---|---|
| `ledger.py` | schema, lineage, issued forecasts |
| `forecast_eval.py` | scoring against finalized actuals |
| `backend_ledger.py` | the backend's daily forecasts into the ledger |
| `backtest.py` | rolling-origin backtests |
| `gate.py` | report-only champion/challenger decisions |
| `resources.py` | memory, disk, lock and size budgets |

DAGs: `nyc_crime_forecast_evaluation` (daily), `nyc_crime_forecast_backtest` (manual), and a
`record_ledger` task in `nyc_crime_predict_daily`.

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
    ledger: forecast_model_run (lineage) + forecast_issued (insert-only), last step
      + forecast_gate_report for each new model run (report-only; changes nothing)
    training holds the one-training-process lock (waits up to an hour for a backtest)

nyc_crime_predict_daily (23:00 New York)
  ... predict (backend training image) -> record_ledger
    the backend's daily totals per area -> forecast_issued (crime_target all_complaints)

nyc_crime_forecast_backtest (manual only)
  backtest(area_type, origins, max_horizon) -> forecast_backtest_run + _metric + Parquet
  gate_report -> forecast_gate_report (report-only)

nyc_crime_forecast_evaluation (05:00 New York, daily; never trains)
  forecast_eval.run(area_type) for precinct, council_district, neighborhood in turn
    data version = gold.daily_area_counts Iceberg snapshot id
    already evaluated this data version?  -> no-op
    finalized days = up to data_through - 30 days
    forecast_outcome   actual counts of issued keys on finalized days: new days and revised
                       counts only (append-only)
    forecast_evaluation_run + forecast_evaluation  (metrics per slice, model and baselines,
                       for forecasts of days finalized since the previous evaluation)
```

## Schema (nyc_crime_analytics, schema version 3)

| Table | One row per | Written | Notes |
|---|---|---|---|
| `forecast_ledger_schema` | applied schema version | upgrade | |
| `forecast_model_run` | trained model version | studio | MLflow name, version and run id; code commit (see *Code lineage*); feature version (hash of features and parameters); training window; `data_through`; data version; parameters; holdout summary; lifecycle `candidate`/`champion`/`retired`; promotion decision and reason |
| `forecast_issued` | forecast: area type, area, crime target, target day, time bucket, data cutoff | studio | Insert-only: a trigger refuses UPDATE and DELETE. Schema CHECKs: target after cutoff, bounds paired and ordered, interval level present with bounds, non-negative mean |
| `forecast_outcome` | actual count: key, day, data version | evaluation | Insert-only (trigger). A revised count is a new row under a new data version |
| `forecast_evaluation_run` | (area type, outcome data version) | evaluation | matched, unmatched forecasts, unforecast outcomes, stale flag; the evaluator's code commit (v3) |
| `forecast_evaluation` | slice: model run, predictor, crime target, area, horizon bucket, time bucket | evaluation | n, totals, MAE, WAPE, RMSE, Poisson deviance, bias, interval coverage, period |
| `forecast_backtest_run` (v2) | rolling-origin backtest | backtest | configuration, origins, code commit, feature and data version, status (`running`/`completed`/`failed`/`refused`), duration, peak RSS, scratch bytes, artifact URI, size and SHA-256 |
| `forecast_backtest_metric` (v2) | predictor × crime target × horizon bucket × period | backtest | n, expected n, missing-prediction rate, the evaluation metrics |
| `forecast_gate_report` (v2) | champion/challenger report | studio, backtest DAG | candidate, champion, evidence source, mode (`report_only`), outcome, the gate used (none so far), checks, reasons; the writer's code commit (v3) |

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
python -m nyc_crime_scripts.gold_ml.ledger downgrade --to-version 2 --confirm-drop  # drops v3 only
python -m nyc_crime_scripts.gold_ml.ledger downgrade --to-version 1 --confirm-drop  # v3 and v2
python -m nyc_crime_scripts.gold_ml.ledger downgrade --confirm-drop   # deletes the ledger's history
```

`--to-version 2` drops only the evaluation-run and gate-report commit columns and the four
commit checks. `--to-version 1` also drops the backtest and gate-report tables. In both
cases the forecasts, outcomes and evaluations stay.

## Read by the chat assistant

The chat assistant reads the ledger read-only (role `ai_agent`, parameterised queries in
`rag/src/nyc_crime_rag/tools/forecast.py`) when a forecast question asks for lineage or
evaluation (`rag/src/nyc_crime_rag/quant.py`, `rag/DESIGN.md` "Quantitative forecast
follow-ups"):

- **Lineage:** `forecast_issued` joined with `forecast_model_run` on the exact key of each row
  shown (area type, area, crime target, target date, training cutoff = the snapshot batch's
  `process_date`), and only where `predicted_mean` equals the served value. Model name,
  version, issue time (`forecast_created_at`), cutoff, horizon and code commit are quoted as
  stored, or "not recorded".
- **Evaluation:** `forecast_evaluation` rows with predictor `model`, joined with their
  evaluation run, the closest slice named explicitly; fewer than 30 matched forecasts is
  insufficient evidence; baselines are not quoted as the model. With the evaluation DAG paused
  there are no rows and the answer says so.

No migration: the default privileges in `infra/postgres/init` already grant `ai_agent` SELECT
on these tables.

## Code lineage

Every model run, backtest run, evaluation run and gate report records the full commit of
the code that wrote it. The commit comes from the deployed checkout itself. The deployment
writes it next to the Airflow code:

```bash
git rev-parse HEAD > airflow/DEPLOYED_COMMIT    # deploy/RUNBOOK.md, step 2 and rollback
```

`airflow/` is bind-mounted into every Airflow container, so each task process reads the file
at `/opt/airflow/project/DEPLOYED_COMMIT` (`ledger.deployed_commit()`). Writing it needs no
image rebuild and no container restart. It changes in the same step as the code it
describes. The file is git-ignored, so it never dirties the checkout.

- **Strict.** The value must be exactly 40 lowercase hexadecimal characters. A missing,
  empty, short, upper-case or placeholder value (`unknown`) raises `LineageError`, and
  nothing is written. There is no fallback: no `git` call (which could read a developer's
  checkout), no environment default, no image label. Schema v3 enforces the same rule with
  a CHECK on all four tables, so even a writer that bypassed the Python check cannot store
  NULL. Production had no ledger before v3, so the checks validate no old rows.
- **Read once, at the start.** Each entry point reads the commit before reading data or
  training: `backend_ledger.run`, `forecast_eval.run`, `backtest.run`, `studio.run` and the
  backtest DAG's gate report. A forecast therefore records the commit that produced it,
  even if a deployment lands while it trains. If the studio's commit is missing, its
  forecasts are still served. Only the ledger write is refused, which fails the task.
- **Evaluations keep the forecast's lineage.** `forecast_evaluation_run.code_commit` is the
  evaluator's commit. Each `forecast_evaluation` row still names the model run, and through
  it the commit, that issued the forecast. A forecast issued under commit A and evaluated
  under commit B shows both; the tests check this.
- **Backtests.** The commit is part of the backtest run id, so the same backtest under new
  code is a new run.

## The backend's daily forecasts

`nyc_crime_predict_daily` serves the website's daily totals from `nyc_crime.predictions`.
That table is rewritten every night and also holds backtest replays of past days. Its
`record_ledger` task runs right after `predict` and records the issued forecast:
- **Which rows:** only predictions for days after the data cutoff, which is the last day with
  complaints in `crime_incidents` for that area type.
- **Which model:** the one label on those rows, the champion that `predict` loaded.
- **When nothing is recorded:** if the rows carry more than one label, have a gap, or do not
  start the day after the cutoff, they are not one forecast. Nothing is recorded and the
  task fails.
- **Crime target:** `all_complaints`, every complaint in the area. That is the same count as
  the studio's `total_count`, so it is scored against the same actuals. The separate name
  keeps the two models' forecasts apart under the ledger's key.
- **Interval:** the API's 80% area range. It is used only when `forecast_intervals` was
  measured for the same model; otherwise there is no interval, never another model's.
- **Citywide:** not recorded. The city total is a sum the API computes at request time, and
  quantile bounds are never added up.
- **Lifecycle:** recorded honestly as `promoted_without_gate`. `train.py` moves `@champion`
  on every retrain. A champion is retired only by a newer run of the *same* model name, so
  the backend and studio champions of an area type are independent.

## Rolling-origin backtests

`gold_ml/backtest.py` is run manually from the `nyc_crime_forecast_backtest` DAG or the
command line. It reuses the studio's own code (`studio.fit_models`, `features`,
`predict_models`), so it tests the served model, not a copy.

**Origins.** The last `origins` origins, `spacing_days` apart (default 3 origins, 28 days).
The latest origin ends `max_horizon` days (default 91) before the data's last day, so every
origin is scored at every horizon. Origins are in time order, with no random split.

**For each origin B:**
1. The cube is cut at B.
2. The models are fitted exactly as a nightly run with data through B would fit them:
   training targets at least 56 days before B.
3. Every area and series is forecast at horizons 1..`max_horizon`.
4. Only then are the actuals after B read.

A test multiplies every day after B by seven and checks that B's forecasts and baselines
are unchanged. A second test removes the cut and checks that the first test then fails.

**Compared:** the model; seasonal naive; the 364-day average; and, optionally, the Poisson
GLM that `gold_ml/evaluation.py` already fits.

**Metrics:** MAE, WAPE, RMSE, Poisson deviance, bias, 80% coverage, sample size and
missing-prediction rate. They are reported per predictor × crime target (and all) × horizon
bucket × period (each origin, and all origins).

**Storage:**
- Aggregates go to PostgreSQL: about 1,080 rows per run.
- Per-prediction detail is one zstd Parquet file in MinIO
  (`s3://<bucket>/forecast-backtests/`, or `FORECAST_ARTIFACT_ROOT`), referenced with its
  size and SHA-256. It is never stored as rows.
- The run id hashes the area type, data version, configuration, feature version and code
  commit, so repeating the same backtest is a no-op.

**Interrupted runs are never left `running`.** A run is `running` only while its process
holds the training lock. `run()` takes the lock before marking the run and keeps it to the
end. The lock is a PostgreSQL session lock, which the server releases when the process's
connection closes, also on SIGKILL or a container stop.
- **SIGTERM** (`timeout`, `docker stop`, Airflow's task kill and timeout) raises
  `Terminated`. The run is marked `failed` with the reason, and scratch is removed.
- **Anything harder** (SIGKILL, the OOM killer) leaves the row `running` but releases the
  lock. The next backtest marks such rows `failed` with the reason "abandoned: …". So does
  `python -m nyc_crime_scripts.gold_ml.backtest --mark-abandoned`, which refuses while any
  training or backtest process holds the lock.

Rows are never deleted. A test SIGKILLs a real process holding the lock and checks every
step.

## Promotion gate (report-only)

`gold_ml/gate.py` decides deterministically. It never moves `@champion` and never changes a
lifecycle state; `enforced` mode raises. Outcomes:

| Outcome | When |
|---|---|
| `unavailable` | The champion has no finalized production evaluation slice with enough samples. The reason given is exactly "promotion gate unavailable — insufficient finalized production outcomes". |
| `no_gate_configured` | Evidence exists but no thresholds have been agreed. Every comparison is still listed: candidate, champion and both baselines, with n, MAE, WAPE, bias and coverage. |
| `pass` / `fail` | Every check of a `GateConfig`: MAE vs the champion and vs each baseline, absolute bias, coverage range, important-slice regressions and minimum sample. Each check gives a reason with its numbers. |

`GateConfig` has no defaults, and **no thresholds are set**. They must be chosen from real
evaluations, which do not exist yet. Every nightly studio run writes a report; today each one
says `unavailable`. The backtest DAG writes one for each backtest.

## Resource budgets

The VM has no GPU and shares 4 vCPUs and 16 GB with PostgreSQL, Neo4j, Airflow, the chat
service, the API and the website. Limits are environment variables.

| Guard | Default | Variable |
|---|---|---|
| One training or backtest process (advisory lock in `nyc_crime_analytics`) | backtest: refuse at once; nightly studio: wait ≤ 1 h | `FORECAST_LOCK_WAIT_SECONDS`, `FORECAST_NIGHTLY_LOCK_WAIT_SECONDS` |
| Peak RSS, checked between origins | 5000 MB | `FORECAST_MAX_RSS_MB` |
| Backtest scratch disk | 2048 MB | `FORECAST_MAX_SCRATCH_MB` |
| Free disk left at start | 10 GB | `FORECAST_MIN_FREE_DISK_GB` |
| Statement timeout on ledger connections | 300 s | `FORECAST_STATEMENT_TIMEOUT_MS` |
| Rows per staged insert | 50,000 | `FORECAST_LEDGER_BATCH_ROWS` |
| Ledger size (tables + indexes) before writes are refused | 10 GB | `FORECAST_MAX_LEDGER_GB` |

The backend's own `train` task (DockerOperator, training image) does not take the lock. It
runs only when new data arrives or on request, and it was already scheduled independently of
the studio before this change.

**Backtest measurements.** Synthetic data shaped like production (17 series), default
configuration (3 origins, horizons 1–91), full model parameters, run in the project's Airflow
image limited to 4 CPUs and 5 GB:

| Areas | Duration | Peak RSS | Predictions | Parquet (= scratch) |
|---|---|---|---|---|
| 78 (precinct) | 28 s | 487 MB | 362,000 | 6.5 MB |
| 262 (neighborhood) | 103 s | 1,015 MB | 1,216,000 | 19.5 MB |

Synthetic series are simpler than real ones, and the VM is slower than this laptop. The
nightly DAG notes about 65 minutes of training per area type in production, so a backtest
on the VM could take up to *origins* × that. Duration on the VM is **not measured**; the DAG
allows 6 hours.

**Recording at production volume.** These measurements use the real recording code
(`studio.record_to_ledger`, `backend_ledger.record`), one transaction per area type as the
nightly tasks run it. The volume matches production on 2026-12-18:
- 571,642 studio forecasts: 17 series × 86 days × (78 + 51 + 262) areas;
- 33,196 backend forecasts: 86 days × (78 + 51 + 257) areas, with intervals.

The setup was the production PostgreSQL image and settings (`shared_buffers=512MB`,
`work_mem=32MB`), capped at 2 GiB and 4 CPUs, and the Airflow image capped at 4 CPUs and
6 GB. The values were synthetic.

| Pass | Inserted | Time | Longest transaction | DB growth | WAL |
|---|---|---|---|---|---|
| first release | 604,838 | 10.9 s | 7.1 s (neighborhood, 8 batches) | 191 MB | 396 MB |
| identical rerun | 0 | 5.3 s | 3.3 s | 0 | 3.8 MB |
| nightly retrain, same data cutoff | 0 (3 new model runs, 3 gate reports) | 5.3 s | 3.3 s | 0 | 3.8 MB |
| next data release (+1 day cutoff) | 604,838 | 12.9 s | 8.0 s | 182 MB | 422 MB |

- **Batches.** 16 batches of at most 50,000 rows each pass.
- **Memory.** Peak Python RSS was 238 MB; the recording added under 5 MB to the forecast
  frame already in memory. Rows are generated one at a time and staged a batch at a time,
  so no list holds the full set. Peak PostgreSQL memory was 571–699 MiB of 2 GiB.
- **Temporary files.** The recording itself wrote none. With `log_temp_files=0`, every temp
  file came from the test's own duplicate-count query.
- **Integrity.** No duplicate keys. Every issued row has its interval. `forecast_issued` had
  0 updates and 0 deletes. No model run lacks a commit.
- **Size.** `forecast_issued` was 190.8 MB per release (104 MB heap and 87 MB indexes; the
  unique key is 62 MB), which is 331 bytes/row.
- **Reads.** Chat-shaped reads use the indexes:
  - one area's next days: an index scan, 0.02 ms;
  - the lowest five areas on a day: a bitmap scan, 0.6 ms;
  - the latest cutoff for an area: index-only, 0.02 ms.
- **Size guard.** With the budget set just below the current size, the next pass was
  refused before writing anything: 0 rows and 0 model runs, because the transaction rolled
  back. The guard is checked before each area type's write, so it can overshoot by at most
  one area type (about 120 MB, the neighborhood forecasts).

**Measured storage** (PostgreSQL, synthetic rows, including indexes): `forecast_issued` 331
bytes/row at production volume (344 in the small test), `forecast_outcome` 362, `forecast_evaluation` 467, `forecast_backtest_metric` 228,
`forecast_gate_report` 717.

**Annual growth estimate.** These are upper bounds, assuming quarterly NYPD releases (as
observed) and 391 areas across the three area types:

| Table | Rows a year | Size |
|---|---|---|
| studio forecasts: 391 × 17 × (365 + 4 releases × ~60 days of lag) | ≤ 4.0 M | ≤ 1.3 GB |
| backend forecasts: 391 × (365 + 240) | ≤ 0.24 M | ≤ 0.1 GB |
| outcomes: one per forecast day, plus revisions | ≤ 2.6–5.1 M | ≤ 0.9–1.9 GB |
| evaluations: incremental; per-area slices only at n ≥ 30 | ≈ 0.44 M | ≈ 0.2 GB |
| backtests (50 a year) and gate reports | ≈ 0.06 M | < 0.02 GB |
| **PostgreSQL total** | | **≈ 2.5–3.5 GB/year** (budget: < 10 GB) |
| Parquet in MinIO (50 backtests) | | ≈ 0.3–1.0 GB/year |

The estimate depends on the data cutoff changing about quarterly. Each change of cutoff
re-issues the full horizon: 604,838 rows, about 190 MB (measured above). Weekly cutoffs
would add about 9.9 GB a year, and daily cutoffs about 69 GB. In either case the ledger-size
guard stops recording at the budget and fails the task; it never grows past it silently.
WAL is about twice the stored bytes (396 MB for 191 MB). Checkpoints recycle it; it matters
only if WAL archiving is enabled.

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

**Incremental.** Each evaluation scores only forecasts whose day was finalized since the
previous evaluation of that area type. So each forecast is scored once, and rows from
different evaluations cover disjoint periods (`period_start`..`period_end`). Combine them by
weighting with `n`:
- MAE and bias: weight by `n`.
- RMSE: weight the squared values by `n`.
- WAPE: from MAE × `n` and the actual totals.
- Coverage: weight by `interval_n`.

Outcomes are appended only for new days or revised counts. Revisions up to 90 days before the
previous evaluation are kept, so the finalization lag can be measured, but forecasts are not
re-scored. Per-area slices are stored only when they have at least 30 forecasts. A nightly
run that added a single day would otherwise store hundreds of n = 1 rows; such forecasts
still count in the all-areas slices. A crime target the data has no series for is a missing
outcome, never a zero.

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
| Validation | Time-ordered holdout of the last 56 days, all after the training cutoff (`model_evaluation`); its weekly origins reach horizons 1–49, so longer horizons are not validated there; the 2026-12-23 backtest found precinct and council-district crime-type ranges held 84–86% at 85–91 days, neighborhood ones 92%, wider than intended; rolling-origin backtests (manual); forward evaluation of issued forecasts (this ledger) |
| Promotion | Every nightly run becomes `@champion`. The ledger records this as `promoted_without_gate`, and a report-only gate report says `unavailable` until finalized production outcomes exist |
| Intended use | Aggregate planning-style context ("how many robbery complaints are typical next week in this precinct") |
| Not for | Predicting when or where an individual crime occurs; judging whether a place or time is safe; anything about individuals; enforcement decisions about people |
| Known biases | Reported complaints, not all crime. Reporting varies by area, crime type and over time. Areas with few residents (parks, airports) have few complaints, which does not mean they are safe |

## Model card: backend daily totals

| | |
|---|---|
| Output | Expected reported complaints per area per day (all types), with the API's 80% area range |
| Areas | precinct, council district, neighborhood; one model per area type (`crime_count_<area_type>`) |
| Model | LightGBM Poisson, one step ahead, applied recursively (each predicted day feeds the next day's lags) |
| Features | weekday, weekend, month, year, holiday, lags 1/7/14/364, rolling means 7/28/364 (`backend/ml/features.py`) |
| Training data | `nyc_crime.crime_incidents` by `INCIDENT_DATE`, the last 60 days held out |
| Intervals | Split-conformal: errors of the recursive forecast replayed over the 60 held-out days (`backend/ml/intervals.py`). The recorded coverage is measured on the same days that set the range, so it is about 80% by construction; longer horizons reuse the same spread |
| Horizon check | A one-time backtest on 2026-12-23 (16 quarter-end cutoffs, inputs as reported by each) found area ranges held 78–79% of days at 85–91 days past the cutoff, and the citywide range 68% (95% interval 57–79%), short at every distance tested. The website no longer shows the citywide range; the API and stored intervals are unchanged |
| Ledger | crime target `all_complaints`, scored against the same actuals as the studio's `total_count` |
| Promotion | `train.py` moves `@champion` on every retrain. Recorded as `promoted_without_gate` |
| Not for | As for the studio model above |

## Limitations

- **No production numbers yet.** Nothing here reports accuracy. The first forward evaluation
  needs (a) the ledger deployed, (b) forecasts issued after that, and (c) a later NYPD release
  whose days are past the 30-day finalization lag. With quarterly releases, the first metrics
  will arrive months after deployment.
- **The finalization lag is not measured.** Measuring it needs two consecutive releases. The
  outcome table keeps every data version, so the revision size can be computed then.
- **The backend's citywide total** is not recorded: it is a sum computed by the API. The
  backend's area forecasts are recorded.
- **No promotion gate.** Every studio and backend run still becomes champion. The gate is
  report-only and has no thresholds. They need to come from finalized production
  evaluations, and none exist yet.
- **Revisions are not re-scored.** A forecast is scored once, against the count known when its
  day was finalized. Later revisions are recorded but do not change past evaluations.
- **Backtest duration on the VM is unmeasured** (see Resource budgets).
- **Time bucket is `day` only.** Hour-of-day forecasts do not exist.
