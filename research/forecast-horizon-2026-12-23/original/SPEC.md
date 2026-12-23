# Extended-horizon evaluation of the daily forecasts: specification

Fixed on 2026-12-23, before any extended-horizon result was calculated. Changes after the hash go in a separate DEVIATIONS.md.
Known beforehand (not results of this study): the stored 56-day area evaluation (README), and production's interval log of 2026-12-14
(neighborhood city: q10 0.806, q90 1.029, coverage 0.80 over 60 days from 2026-08-01).

## Question
Are the served daily point forecasts and "80%" ranges defensible 85-91 days past the data cutoff?

## Data
NYC Open Data qgea-i56i (updated 2026-04-28) and 5uac-w243 (updated 2026-11-05, 427,038 rows): the release production holds.
Rules as in silver/gold: first copy per complaint number (year-to-date wins), occurrence date (report date if missing), from 2006-01-01,
offense key to type by taxonomy.py, areas by precinct number or point-in-polygon on the full-resolution boundaries.

## Origins, vintage and finalization
- 16 quarter-end origins B: 2022-06-30 to 2026-03-31. Horizons 1-150. Every target is on or before 2026-08-31 (30-day finalization, the ledger's rule).
- PRIMARY input is the vintage: only complaints with report date <= B exist at B, as in a real quarterly release. Later revisions of a record are not recoverable.
- Outcomes are the current release. They are joined after forecasting. A target without data is an error, not a zero; days without complaints are zeros.
- Sensitivity S1: final data instead of the vintage for inputs up to B (precinct, and the recursive neighborhood model). S2: without the first four origins.

## Models (production code at ad1b2dd, parameters and seeds unchanged)
1. AREA-DIRECT: studio.fit_models / predict_models. 1,215 days of history, targets to B-56, seed 42, LightGBM 4.7.0. 17 series; precinct, council district, neighborhood.
2. AREA-RECURSIVE (served daily totals): ml.train parameters, all history from 2006, trained to B-60, not refitted, recursed 150 days from B.
   Ranges as ml.intervals: one 60-day replay from B-60 scored on the vintage; ratio quantiles for the city, z quantiles pooled over areas.
3. CITY and BOROUGH served: sums of AREA-RECURSIVE neighborhoods. Precinct and council-district city sums are reported too.
4. Baselines: seasonal naive (same weekday, last 4 weeks), 364-day average, the repository's Poisson GLM (evaluation.fit_glm).
5. Comparison candidates (citywide and boroughs, six units):
   DIRECT-SUM: sum of AREA-DIRECT neighborhood totals.
   DIRECT-CITY: LightGBM on y / mean_364 with levels divided by mean_364, studio PARAMS, objective regression, quantile 0.1/0.9 for its range;
   daily origins over two years, 8 random horizons each (seed 42), targets to B-60.
   DIRECT-GLM: the repository GLM on the same rows.
   Candidates without a range, and the baselines, get the served recipe: ratio quantiles from their own replay from B-60 (DIRECT-SUM: B-56).
6. Secondary, cannot qualify anything: ROLLING-RECAL for served city and borough forecasts. Ratio q10/q90 per horizon bin, from earlier
   origins whose targets are at least 30 days before B (at least 6 such origins). Judged only on later origins.
No hyperparameter is tuned on results.

## Metrics
MAE; WAPE; signed bias (forecast - actual) and bias / mean count; coverage of the 80% range; mean width; width / mean count;
share of origins with lower MAE than the strongest baseline (the baseline with the lowest pooled MAE in that cell, chosen in hindsight, which favours the baseline).
Bins: 1-7, 8-28, 29-56, 57-70, 71-84, 85-100, 101-120, 121-150, and 85-91 as a declared sub-bin.
Totals and per-crime forecasts are always separate. Per-crime = the 12 specific types and 4 rollups pooled, and each one alone.
95% intervals: bootstrap over whole origins, 2,000 resamples, seed 20261223, percentile method.

## Labels, per forecast type and bin
Point: SUPPORTED if |bias| <= 5% of mean count AND pooled MAE below the strongest baseline AND better in >= 60% of origins.
       NOT DEFENSIBLE if |bias| > 10% OR pooled MAE more than 5% above the strongest baseline.
Range: SUPPORTED if pooled coverage is 0.75-0.85 (city, borough) or 0.75-0.90 (areas: counts are discrete) AND the 95% interval's lower end >= 0.70
       AND >= 75% of origins have coverage >= 0.70. NOT DEFENSIBLE if pooled coverage < 0.70.
Otherwise EXPERIMENTAL. NOT VALIDATED if fewer than 8 origins score the bin. A type with a range takes the worse of the two labels.
Labels use the primary (vintage) run. A label that S1 or S2 would change is reported as sensitive.

## Citywide comparison
A candidate is "materially better" at 57-100 days only if its MAE is >= 5% lower than served, it wins in >= 60% of origins, and its |bias| is not larger.
This cannot promote anything: the same data would both choose and judge the winner. A later release has to confirm it.

## Interval asymmetry
For each origin: replay q10, median and q90; position of the point in the range, (point-low)/(high-low); replay bias on vintage and on final outcomes;
quantile crossings and clipped bounds in AREA-DIRECT; the position a Poisson count with the same mean would give.
December 24-30, 2026 is reproduced from the 2026-09-30 release. No outcomes exist for it. No range is recentered, widened or recalibrated.
Descriptive only: h 85-91 from the four September 30 origins (December 24-30 of 2022-2025).
