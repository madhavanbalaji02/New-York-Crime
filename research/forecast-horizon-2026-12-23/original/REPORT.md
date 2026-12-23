# Are the forecasts defensible 85–91 days past the data cutoff?

Reviewed 2026-12-23 against `origin/main` (ad1b2dd) and the September 30, 2026 data release.

**Answer: the citywide range is not. Most area forecasts are.**

- **Citywide range:** meant to hold 80% of days, it held 68% at 85–91 days (95% interval 57–79%). It misses its target at every distance tested, worst in the first week (18%).
- **Area ranges:** daily totals held 76–81% at 85–91 days, and precinct and district crime types 84–86%.
- **This week:** forecasts made from the last four September 30 cutoffs were all too high for December 24–30, by 3–19% (12% on average).

## 1. Code path of every served forecast

| Forecast | Where shown | Model | Range |
|---|---|---|---|
| Area daily total | Forecast page day cards, trend chart, map; chat | **Recursive**: `ml/predict_daily.py` `forecast` → `predictions` → `trend_service.get_trend` | `ml/intervals.area_spread`, `forecast_range.area_range`. None in chat |
| Area total, crime-type table | Forecast page table; chat, when asked by type | **Direct**: `gold_ml/studio.py` `score` → `studio_area_snapshot` | Quantile models (10th, 90th) |
| Area forecast by crime type | Forecast page table; chat | **Direct**: same | Same |
| Citywide total | Overview (sum of neighborhoods), forecast page (sum of the chosen area type), chat | **Recursive**, summed over areas | `ml/intervals.city_spread`, `city_range`. None in chat |
| Borough total | Chat only: `tools/forecast.total_forecast` | **Recursive**, summed over neighborhoods | None |
| Citywide or borough by crime type | Chat only: `crime_type_forecast` | **Direct**, summed over neighborhoods | None |

The forecast page therefore shows two different totals for the same area and day.

## 2. Direct or recursive

| | Direct (crime types) | Recursive (daily totals) |
|---|---|---|
| Target | Complaints per area, day and series, 1–150 days ahead | Complaints per area, next day |
| Training targets end | 56 days before the cutoff | 60 days before the cutoff |
| History | About 3 years | From 2006 |
| Maximum horizon | 150 days | No cap: today + 7 days + 1 |
| Range | Quantile models | Error quantiles from one 60-day replay |
| Stored evaluation | Weekly forecasts in a 56-day window | The same 60-day replay that sets the range |
| Farthest day evaluated | **49** | **60** |

**The contradiction:** the code is right and deliberate, and its comments and `FORECAST_LEDGER.md` describe both models. The case study was incomplete: it said forecasts are made directly, which is false for daily totals.

**The horizon claims:** 60 days is right for citywide. 56 is wrong for areas: the window is 56 days, but its earliest forecast date is 49 days before the end (`studio.holdout_rows`).

**The citywide 80%** is measured on the 60 days that set the range, so it is about 80% by construction. Production recorded 0.80 for all six ranges on 2026-12-14.

## 3. Validated and served horizons

The site shows days 85–91 today. With quarterly releases it shows anything from about 5 weeks to over 4 months past the cutoff. Before this review nothing past 60 days had been evaluated.

## 4. Pre-registered specification

- `SPEC.md`: SHA-256 `6b0c23120f1635d07c7ab1fa15eee55dc003d3d53f71288b5ca05ed035c4a20f`
- `LOCK.sha256` (specification, code and input): SHA-256 `f0ecdd305c1a1573b35af43ce08063c94f1076e26844c811a23d421b81398af7`, written before any scored run
- One deviation, in `DEVIATIONS.md`: the launcher was replaced after it failed to start any job

**Method:** 16 quarterly cutoffs from June 2022 to March 2026, horizons 1–150, production's code and parameters. Each cutoff sees only complaints reported by that date.

**Fidelity to production:** same 10,498,545 rows and 1,106 duplicates; same 456,350 precinct training rows; zero difference from production's `forecast()`; the citywide range came out at 0.809–1.030, against 0.806–1.029 recorded.

## 5. Results at 85–91 days

Error is WAPE: total error as a share of actual complaints. "Against baseline" compares error with the strongest simple baseline.

| Forecast | Error | Bias | Range held | Range width / mean | Against baseline | Cutoffs won |
|---|---|---|---|---|---|---|
| **Citywide total** (overview) | 6.8% | +4.0% | **68%** | 0.17 | equal | 56% |
| Area total, recursive: precinct | 22.1% | +3.3% | 78% | 0.66 | 4% better | 81% |
| … council district | 18.4% | +3.2% | 78% | 0.56 | 5% better | 75% |
| … neighborhood | 33.9% | +4.0% | 79% | 0.95 | 2% better | 56% |
| Area total, direct: precinct | 22.0% | −0.6% | 77% | 0.66 | 5% better | 69% |
| … council district | 18.2% | −0.4% | 76% | 0.55 | 6% better | 75% |
| … neighborhood | 33.8% | 0.0% | 81% | 1.03 | 2% better | 56% |
| By crime type: precinct | 54.9% | +2.7% | 86% | 1.63 | 1% better | 75% |
| … council district | 45.5% | +2.3% | 84% | 1.37 | 2% better | 81% |
| … neighborhood | 81.9% | +3.2% | 92% | 2.28 | equal | 38% |
| Borough total (chat, no range) | 8.7% | +4.0% | – | – | 3% better | 62% |

Every horizon, MAE, width and confidence interval: `results/TABLES.md`. Per crime type and per cutoff: the CSV files.

- **Crime types one by one** mostly match, rather than beat, a plain 364-day average. The pooled gain comes from the property, violent and drug groups. Robbery and burglary run 5–8% high at 85–100 days.
- **Neighborhood crime-type ranges** hold 92%. That is safe but wider than an 80% range should be.

## 6. Citywide comparison (57–100 days, same cutoffs)

| Method | Error against served | Cutoffs won | Bias | Range held | Spread of error across cutoffs |
|---|---|---|---|---|---|
| **Served (recursive sum)** | – | – | +0.6% | 62% | 1.5 points |
| Sum of direct area forecasts | 20% worse | 25% | −3.7% | 47% | 1.5 |
| New direct citywide model | 24% worse | 19% | 0.0% | 55% | 2.3 |
| Direct Poisson regression | 16% worse | 38% | −1.4% | 47% | 2.0 |
| 364-day average | 53% worse | 0% | −2.9% | 54% | 1.8 |
| Seasonal naive | 125% worse | 6% | −8.8% | 34% | 4.4 |

A direct method does not materially improve long-horizon error, coverage or stability. The direct citywide model has slightly less average bias, but larger errors. At 85–91 days alone, the sum of direct area forecasts was about 10% better than served; that window is mostly the holiday week and was not the pre-registered test. **There is no case for replacing the served model.**

## 7. Bias and coverage by horizon

| Days | City bias | City range held | Precinct total bias | Precinct total range held | Precinct crime types held |
|---|---|---|---|---|---|
| 1–7 | −7.2% | 18% | −8.4% | 74% | 85% |
| 8–28 | −3.9% | 33% | −5.4% | 76% | 86% |
| 29–56 | −1.4% | 53% | −2.8% | 78% | 86% |
| 57–70 | −0.7% | 59% | −1.6% | 79% | 86% |
| 71–84 | +0.6% | 66% | −0.2% | 79% | 86% |
| 85–100 | +1.7% | 62% | +1.1% | 78% | 86% |
| 101–120 | +1.2% | 68% | +0.8% | 79% | 86% |
| 121–150 | +0.8% | 63% | +0.5% | 79% | 86% |

Precinct totals here are the recursive ones.

**The small long-range bias is two errors cancelling.** Late reporting pulls the start down, and the recursion drifts up. Given complete data, the same model runs 5–11% too high beyond 57 days for precinct totals, and 3–8% too high citywide. Fixing only the late-reporting problem would make the long-range forecast worse.

**December 24–30** (days 85–91 from September 30 cutoffs): too high by 14.7% (2022), 3.1% (2023), 11.8% (2024) and 18.6% (2025). The range held 54% of those 28 days, and 1 of 7 in 2025. Four cutoffs are few, but the direction never changed.

## 8. Why the point sits near the top of its range

The displayed range runs from 0.81 to 1.03 times the forecast, so the point sits 86% of the way up. It averaged 88% over the 16 cutoffs, and in four of them the point was above its own range.

**Main cause: recent data is incomplete when the range is set.** Only 92% of complaints are reported within 7 days, and 96% within 30. At each cutoff the last week shows about 85–87% of its eventual count. The replay compares forecasts with those incomplete counts, so it looks 6.3% too high on average. Against final counts it was 0.5% too high.

The range is then shifted down for an error that mostly isn't there, while the point isn't moved. Most citywide misses land above the range, not below it: 29% and 9% of days at 85–100 days.

| Possible cause | Finding |
|---|---|
| Point and range from different models | No for citywide: both use the recursive model. Yes for crime types: three separately fitted models |
| Quantiles crossing | 0.1–0.3% of direct forecasts |
| Clipping | Not citywide. In neighborhoods, the upper bound falls below the point in 32% of direct forecasts and is raised to it, so the point is the upper bound |
| Horizon-specific errors | Not modelled: one spread for every horizon |
| Expected from count data | No. A Poisson count would put the point near 48–49%; direct area totals sit at 48–52% |

**December 24, 2026, reproduced locally:** 1,464, range 1,184–1,508. These are my local figures; I did not read the live site.

**A holiday weakness:** the model looks back 364 days to match weekdays, so December 24 is matched with last year's Christmas Day, and Christmas with last year's December 26. Its Christmas forecast is 1,217; Christmas 2025 had 993 complaints. This may explain part of the holiday bias, but I did not test it.

## 9. Decision matrix

Point / range, by the pre-registered rules. S = SUPPORTED, E = EXPERIMENTAL, **ND = NOT DEFENSIBLE**, – = no range served. No bin was NOT VALIDATED after this run.

| Forecast | 1–7 | 8–28 | 29–56 | 57–70 | 71–84 | 85–91 | 85–100 | 101–120 | 121–150 |
|---|---|---|---|---|---|---|---|---|---|
| Citywide total (overview) | **ND** / **ND** | E / **ND** | S / **ND** | S / **ND** | E / **ND** | E / **ND** | E / **ND** | S / **ND** | S / **ND** |
| Citywide, sum of precincts | **ND** / **ND** | E / **ND** | E / **ND** | S / **ND** | S / **ND** | S / **ND** | S / **ND** | S / **ND** | S / **ND** |
| Citywide, sum of districts | **ND** / **ND** | E / **ND** | E / **ND** | S / **ND** | S / **ND** | S / **ND** | S / **ND** | S / E | S / **ND** |
| Borough total | E / – | S / – | S / – | S / – | S / – | S / – | E / – | S / – | S / – |
| Area total, recursive: precinct | E / E | E / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S |
| Area total, recursive: district | E / E | E / E | S / S | S / S | S / S | S / S | S / S | S / S | S / S |
| Area total, recursive: neighborhood | E / S | S / S | S / S | S / S | S / S | E / S | S / S | S / S | S / S |
| Area total, direct: precinct | E / S | S / S | S / S | E / S | S / S | S / S | S / S | S / S | S / S |
| Area total, direct: district | E / E | S / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S |
| Area total, direct: neighborhood | E / S | S / S | S / S | E / S | S / S | E / S | S / S | E / S | E / S |
| Crime types: precinct | S / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S |
| Crime types: district | S / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S | S / S |
| Crime types: neighborhood | E / E | E / E | E / E | E / E | E / E | E / E | E / E | E / E | E / E |
| Citywide by crime type | S / – | S / – | S / – | S / – | S / – | S / – | S / – | S / – | S / – |
| Borough by crime type | S / – | S / – | S / – | S / – | S / – | S / – | S / – | S / – | S / – |

**Sensitive labels:** the recursive precinct and borough point labels at longer distances depend on the cancelling errors in section 7. With complete data they become E or ND. The overview's citywide range stays ND in every check except 8–28 days with complete data, which production never has.

## 10. Copy correction

[PR #45](https://github.com/madhavanbalaji02/New-York-Crime/pull/45), wording only, stacked on #43. It was written before these results, using your wording. "Coverage has not yet been established" is now too mild for the citywide range, which was tested and failed.

## 11. Recommended action

1. **Remove the citywide range** from the overview and forecast page, and keep the point forecast with its cutoff and horizon. Limiting the horizon would not help, because no horizon passes.
2. **Keep the area forecasts and ranges** for precincts and council districts, and neighborhood totals. Describe neighborhood crime-type ranges as wide.
3. **Add a holiday note** for December 24–30: past forecasts for these days ran high.
4. **Recalibrate later, under a new pre-registration.** A range built from earlier cutoffs' errors held 78% at 85–100 days in a secondary test, but 68% at 85–91, on only 9 cutoffs. It needs data released after today. Any fix must handle late reporting and the upward drift together.
5. **Keep the served citywide model.**

## 12. Small denominators in weekly CompStat figures

`OverviewPage.ChangeText` and `CompstatCard.Change` show a percentage for any earlier count above zero. The earlier count is only in a hover title in the table, and missing from the "Largest increase" card. "1 → 5" shows as "5, up 400%". `AreaPage` has the same pattern.

**Proposed rule, on the earlier count:**

| Earlier count | Show first | Percentage |
|---|---|---|
| Missing | Current count | "no comparison" |
| 0–19 | "1 → 5 complaints" (+4) | Not shown; labelled "small numbers" |
| 20–49 | "30 → 42 complaints" (+12) | Muted, after the counts, labelled "small numbers" |
| 50 or more | "210 → 252 complaints" (+42) | Shown after the counts |

By chance alone, a change between two counts near 20 varies by about ±32%, and near 50 by about ±20%. Arrows and color should follow the same tiers. Not implemented.

## 13. Documentation audit

| Document | Finding |
|---|---|
| README | Range and horizon wording fixed in #45. The 243 cases are already in #43 |
| Case study | Direct-only explanation, "live forecast" and "29+ days" fixed in #45 |
| `PRODUCTION_READINESS.md` | Still says 196 offline cases in three places, and `rag/DESIGN.md` in two; #43 touches neither. Its forecast statements are accurate |
| `FORECAST_LEDGER.md` | Both models described correctly. #45 adds the 49-day limit and the circular 80% |
| `ml/intervals.py` comment | Says the website discloses that longer horizons reuse the spread. It didn't. Left alone: backend code |
| Chat (`forecast_answer.py`) | Still says "(an 80% range)". Fair for crime types; needs a chat release to change |

## 14. Limits

- 16 cutoffs, and neighboring ones share training data, so intervals between cutoffs are approximate.
- Later NYPD corrections to a record can't be undone, so past cutoffs are close to, not exactly, what was published.
- Counts are reported complaints, not all crime, and say nothing about personal risk.
