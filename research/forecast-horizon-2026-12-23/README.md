# How far ahead the forecasts hold up: the backtest of December 23, 2026

NYPD data arrives quarterly, so the site shows forecasts for days that can be months past the last
data. This backtest asked whether those forecasts, and their 80% ranges, can be defended 85–91 days
past the data cutoff. The website's [case study](https://nyccrime.fyi/case-study#horizon-evaluation)
quotes its results. This directory holds the original specification, code and results.

## Results, 85–91 days past the cutoff

| Forecast | Method | Days inside the 80% range | Bias | Shown on the site |
|---|---|---|---|---|
| **Citywide daily total** | Recursive | **68%** (95% interval 57–79%) | +4.0% | Point forecast only, experimental |
| Daily total for one area | Recursive | 78–79% | +3.2% to +4.0% | With a range |
| Crime types, precincts and council districts | Direct | 84–86% | +2.3% to +2.7% | With a range |
| Crime types, neighborhoods | Direct | 92% | +3.2% | With a range, comparatively wide and experimental |

- **The citywide range is not defensible.** It was meant to hold 80% of days and fell short in every
  horizon range tested: 18% at 1–7 days, 53% at 29–56 days. The site no longer shows it.
- **December 24–30** forecasts from the four September 30 cutoffs were all too high: by 14.7%
  (2022), 3.1% (2023), 11.8% (2024) and 18.6% (2025). The citywide range held 15 of those 28 days.
  Four years are few.
- **Direct against recursive, citywide, 57–100 days:** the sum of direct area forecasts had 20%
  more error than the served recursive sum, and a new direct citywide model 24% more. The served
  model stayed.

Every horizon and metric: [original/results/TABLES.md](original/results/TABLES.md). The full
report: [original/REPORT.md](original/REPORT.md).

## Two levels: verified, and not yet rerun

| | What it shows | Status |
|---|---|---|
| **Archived results verified** | The files are the originals, and the published figures follow from them | Done; repeated in CI on every pull request |
| **Scoring rerun** | The original `analyze.py`, run again on the original raw forecasts | Done on December 23, 2026: all eight result files came out byte-identical |
| **Independent rerun** | New downloads, newly fitted models, the same conclusions | **Not done.** The commands are below |

**This is not a fully reproducible experiment.** The method can be repeated from this repository, but
the exact numbers cannot: the complaint table the models were fitted on is not published here, and
we know of no public archive of past NYPD releases to rebuild it from. See [What is not here](#what-is-not-here).

## Verify the archive (seconds, no data or model)

```bash
cd airflow && uv sync --locked --dev
uv run python ../research/forecast-horizon-2026-12-23/tools/verify.py
uv run pytest -q ../research/forecast-horizon-2026-12-23/tests
```

`verify.py` checks every file against the original hashes, recalculates 2,760 archived metrics
without the original scoring code, and recalculates each published figure.

The tests run the **unmodified original scripts** on synthetic complaints with a stand-in model, so
nothing is trained:

- **Leakage:** removing every complaint not yet reported at the cutoff must leave each forecast and
  training target identical. The same check must fail for the sensitivity run, which uses final data
  on purpose. Training targets must stop before the days that set the ranges.
- **Metrics:** the original scoring must equal the specification's definitions written as loops.
- **Archive:** an edited, missing or added file, or an edited result, must be reported.

## Method

The specification, [original/SPEC.md](original/SPEC.md), was fixed before any scored run.

| | |
|---|---|
| Cutoffs | 16 quarter ends, June 30, 2022 to March 31, 2026 |
| Horizons | 1–150 days, reported for 1–7, 8–28, 29–56, 57–70, 71–84, 85–100, 101–120 and 121–150, with 85–91 declared separately |
| Areas | 78 precincts, 51 council districts, 262 neighborhoods, 5 boroughs, the city |
| Series | 12 crime types and 4 groups (violent, property, drug, weapon), scored apart from the daily total |
| Publication lag | At each cutoff only complaints **reported** by that date exist. Outcomes come from the September 30, 2026 release, at least 30 days after every target |
| Models | Production code and parameters at commit `ad1b2dd`, seed 42, LightGBM 4.7.0. All model code is unchanged since |

**Direct** models predict any day up to 150 days ahead in one step (three models: mean, 10th and
90th percentile). The **recursive** model predicts one day and feeds each forecast into the next;
the citywide total is the sum of its neighborhoods.

**Coverage** is the share of days whose actual count is on or between the two bounds, pooled over
cutoffs. For the city, the bounds are the forecast times the 10th and 90th percentiles of
actual ÷ forecast in one 60-day replay before the cutoff.

**The 95% interval** resamples whole cutoffs, because days within one cutoff share a model and are
not independent. Draw 16 cutoffs with replacement 2,000 times (NumPy `default_rng(20261223)`),
divide pooled days inside by pooled days, and take the 2.5th and 97.5th percentiles. The days inside
the range, of 7, at the 16 cutoffs in order were 6, 5, 5, 5, 4, 5, 7, 4, 7, 4, 3, 5, 7, 1, 4 and 4.

**Labels** (supported, experimental, not defensible) follow thresholds fixed in the specification.
"Not defensible" for a range means pooled coverage below 70%.

[config.json](config.json) has the cutoffs, features, parameters, seeds and input hashes in
machine-readable form.

## Hashes

| File | SHA-256 |
|---|---|
| `original/SPEC.md` | `6b0c23120f1635d07c7ab1fa15eee55dc003d3d53f71288b5ca05ed035c4a20f` |
| `original/LOCK.sha256` (specification, code and input) | `f0ecdd305c1a1573b35af43ce08063c94f1076e26844c811a23d421b81398af7` |

The lock was written at 17:24:53 UTC and the first scored cutoff finished at 17:25:36. One deviation
is recorded in [original/DEVIATIONS.md](original/DEVIATIONS.md): the launcher failed to start any
job and was replaced by `run_all_v2.sh`.

## Files

| Path | Contents |
|---|---|
| `original/` | The original files, byte for byte |
| `data/citywide_daily.csv` | Citywide forecast, range and actual count for each cutoff and day |
| `data/sums_by_cutoff.csv` | What the original scoring added up per forecast, horizon range and cutoff |
| `tools/` | `verify.py`; `extract.py`, which made `data/` from the raw forecasts; the original download script; `exploratory/`, portable copies of three helper scripts |
| `environment/` | Package versions installed when it ran |

### What is not here

| Left out | Why | Does it prevent a rerun? |
|---|---|---|
| Complaint table, `counts.parquet` (45 MB) | Size | **It prevents an exact one.** A new download gives a similar table, not the same one. Its hash is in `original/evidence/input.sha256` |
| Raw forecasts (260 MB) | Size | No, a rerun writes new ones. Without the originals, `extract.py` and `analyze.py` cannot be repeated on the archived run |
| `per_origin_vintage.csv`, `per_origin_final.csv` (2.8 MB) | Size; `sums_by_cutoff.csv` covers the published figures | No, `analyze.py` writes new ones |
| `diag.py`, `lag.py`, `sens.py` | Contained folder paths from the author's computer | No. No other script uses them, and portable copies are in `tools/exploratory/` |
| `common.cpython-312.pyc` | Compiled copy of `common.py` | No |

`RESULTS.sha256` still lists the files in the last three rows; `verify.py` expects them to be missing.

### Exploratory scripts

`tools/exploratory/` holds copies of `diag.py`, `lag.py` and `sens.py` in which only the folder paths
were changed. They are **not** the hashed originals. On December 23, 2026 each copy printed exactly
what its original printed, on the original data. They print breakdowns used while writing the report
and decide no result. After a rerun, from `original/code`:

```bash
$AP ../../tools/exploratory/diag.py $WORK/results
$AP ../../tools/exploratory/sens.py $WORK/results
$AP ../../tools/exploratory/lag.py                   # reads $WORK/counts.parquet
```

## Rerun the whole experiment

It took about 19 minutes on an Apple M3 Pro with 11 cores and 18 GB of memory, with three processes
of four threads each. Allow 5 GB of disk. The complaint downloads can take longer than the models. It
needs no account and no production access. Nothing is registered, deployed or written outside `WORK`.

```bash
export REPO=$PWD WORK=$HOME/horizon-rerun           # start in the repository root
(cd airflow && uv sync --locked --dev) && (cd backend && uv sync --locked --dev --extra ml)
export AP=$REPO/airflow/.venv/bin/python BP=$REPO/backend/.venv/bin/python
RESEARCH=$REPO/research/forecast-horizon-2026-12-23
mkdir -p $WORK/out $WORK/dl $WORK/results && cd $WORK/dl

for y in $(seq 2006 2026); do bash $RESEARCH/tools/download_complaints.sh $y; done
for l in precinct:y76i-bdw7 council_district:872g-cjhh neighborhood:9nt8-h7nd; do
  curl -fsS "https://data.cityofnewyork.us/resource/${l#*:}.geojson?\$limit=5000" -o ${l%%:*}.geojson
done

cd $RESEARCH/original/code
$AP build.py $WORK/dl $REPO $WORK                    # complaints -> counts.parquet
shasum -a 256 $WORK/counts.parquet                   # compare with ../evidence/input.sha256
bash run_all_v2.sh                                   # fits the models at every cutoff
$AP analyze.py vintage $WORK/results && $AP analyze.py final $WORK/results
```

**Expect different numbers.** NYPD revises past records, so a later download will not match the
input hash, and the numbers will move. The original run used the releases of April 28, 2026 (through
2025) and November 5, 2026 (2026 to date). After the next release, the 2026 file is a different one.

## Limitations

- **Sixteen cutoffs are few**, and neighboring ones share training data, so the intervals are
  approximate.
- **The specification was fixed privately**, not with a public registry. The timestamps and hashes
  support the order of events but cannot prove it to an outsider.
- **The exact input is not public**, so nobody outside the project can recompute the forecasts
  bit for bit.
- **Past cutoffs are close to what was published, not exact.** Later corrections to a record
  cannot be undone.
- **Part of the small long-range bias is two errors cancelling:** late reporting pulls forecasts
  down and the recursion drifts up. Correcting only one would make them worse.
- The holiday finding was descriptive. It was not a preregistered test.
- These are results on past data, not measured accuracy of forecasts as issued. Counts are reported
  complaints, not all crime, and say nothing about anyone's personal risk.
