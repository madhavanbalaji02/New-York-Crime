"""Check the archived backtest: hashes, metrics and every published figure.

    python tools/verify.py            # needs numpy and pandas; no network, database or model

1. Hashes. Every archived original file must match RESULTS.sha256; the specification and code must
   match LOCK.sha256, and both must match the two digests written here.
2. Metrics. Each figure is recalculated here, without the original scoring code, from
   data/sums_by_cutoff.csv, and must equal original/results/summary_vintage.csv.
3. Published figures. The numbers on the website and in the README are recalculated from the daily
   table (citywide) or the sums (areas).

This verifies archived results. It is not a rerun of the experiment: README.md, "Two levels".
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SPEC_SHA = "6b0c23120f1635d07c7ab1fa15eee55dc003d3d53f71288b5ca05ed035c4a20f"
LOCK_SHA = "f0ecdd305c1a1573b35af43ce08063c94f1076e26844c811a23d421b81398af7"
# In RESULTS.sha256 but not in the repository: README.md, "What is not here".
OMITTED = {"results/per_origin_vintage.csv", "results/per_origin_final.csv", "evidence/diag.py",
           "evidence/lag.py", "evidence/sens.py", "code/__pycache__/common.cpython-312.pyc"}
SEED, RESAMPLES = 20261223, 2000
BINS = {"1-7": (1, 7), "8-28": (8, 28), "29-56": (29, 56), "57-70": (57, 70), "71-84": (71, 84),
        "85-91": (85, 91), "85-100": (85, 100), "101-120": (101, 120), "121-150": (121, 150)}
CITY = "city served|neighborhood"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def listed(path: Path) -> dict[str, str]:
    """`hash  name` lines of a shasum file (LOCK.sha256 starts with a date line)."""
    pairs = (line.split(None, 1) for line in path.read_text().splitlines())
    return {name.strip().removeprefix("./"): digest for digest, name in pairs if len(digest) == 64}


def check_hashes(root: Path) -> list[str]:
    original, problems = root / "original", []
    for name, want in (("SPEC.md", SPEC_SHA), ("LOCK.sha256", LOCK_SHA)):
        if sha256(original / name) != want:
            problems.append(f"{name} does not have the recorded digest")
    results = listed(original / "RESULTS.sha256")
    for source in (listed(original / "LOCK.sha256"), results):
        for name, want in source.items():
            path = original / name
            if not path.exists():
                if name not in OMITTED:
                    problems.append(f"{name} is missing")
            elif sha256(path) != want:
                problems.append(f"{name} differs from the original")
    extra = {p.relative_to(original).as_posix() for p in original.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts} - set(results) - {"RESULTS.sha256"}
    return problems + [f"{name} is not an original file" for name in sorted(extra)]


def resamples(n: int) -> np.ndarray:
    """The cutoffs drawn in each bootstrap resample. The original drew the index tables for 1, 2,
    ... 16 cutoffs from one generator, so they are drawn in that order here too."""
    rng = np.random.default_rng(SEED)
    for k in range(1, n + 1):
        drawn = rng.integers(0, k, (RESAMPLES, k))
    return drawn


def ratio_interval(numerator, denominator, index=None) -> tuple[float, float]:
    """95% percentile bootstrap of sum(numerator) / sum(denominator), resampling whole cutoffs."""
    a, b = np.asarray(numerator, float), np.asarray(denominator, float)
    index = resamples(len(a)) if index is None else index
    low, high = np.quantile(a[index].sum(1) / b[index].sum(1), [0.025, 0.975])
    return float(low), float(high)


def metrics(g: pd.DataFrame) -> dict[str, float]:
    """SPEC.md "Metrics" for one forecast and horizon range; one row per cutoff, oldest first."""
    n, y = g["n"].sum(), g["y"].sum()
    out = {"mae": g["ae"].sum() / n, "wape": g["ae"].sum() / y, "bias_rel": g["e"].sum() / y,
           "mean_count": y / n}
    out["bias_rel_low"], out["bias_rel_high"] = ratio_interval(g["e"], g["y"])
    best = min(("naive", "hist", "glm"), key=lambda k: g[f"b_{k}"].sum())
    out["mae_ratio"] = g["ae"].sum() / g[f"b_{best}"].sum()
    out["beats"] = float((g["ae"] < g[f"b_{best}"]).mean())
    if g["in"].notna().all():
        out |= {"coverage": g["in"].sum() / n, "below": g["lo"].sum() / n,
                "above": g["hi"].sum() / n, "width_rel": g["w"].sum() / y}
        out["coverage_low"], out["coverage_high"] = ratio_interval(g["in"], g["n"])
    return out


def check_summary(sums: pd.DataFrame, summary: pd.DataFrame) -> tuple[int, list[str]]:
    archived, problems, compared = summary.set_index(["forecast", "bin"]), [], 0
    for key, g in sums.groupby(["forecast", "bin"], sort=False):
        row = archived.loc[key]
        want = {k: row[k] for k in ("mae", "wape", "bias_rel", "mean_count", "mae_ratio", "beats",
                                    "coverage", "below", "above", "width_rel")}
        for name in ("bias_rel", "coverage"):
            if isinstance(row[f"{name}_ci"], str):
                want[f"{name}_low"], want[f"{name}_high"] = map(
                    float, row[f"{name}_ci"].strip("[]").split(","))
        for name, value in metrics(g.sort_values("origin")).items():
            compared += 1
            if not np.isclose(value, want[name], rtol=1e-9, atol=1e-12):
                problems.append(f"{key} {name}: {value} is not the archived {want[name]}")
    return compared, problems


def from_daily(daily: pd.DataFrame, low: int, high: int) -> pd.DataFrame:
    """Citywide sums per cutoff, from the daily table alone."""
    d = daily[daily["horizon"].between(low, high)]
    inside = (d["actual"] >= d["low"]) & (d["actual"] <= d["high"])
    return pd.DataFrame({"n": 1, "in": inside.astype(int), "e": d["forecast"] - d["actual"],
                         "y": d["actual"]}).groupby(d["origin"]).sum()


def published(daily: pd.DataFrame, sums: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(figure, as published, recalculated now)."""
    city = {b: from_daily(daily, *BINS[b]) for b in BINS}
    held = {b: c["in"].sum() / c["n"].sum() for b, c in city.items()}
    main = city["85-91"]
    interval = ratio_interval(main["in"], main["n"])
    area = {k[0]: metrics(g.sort_values("origin")) for k, g in sums.groupby(["forecast", "bin"])
            if k[1] == "85-91"}
    cover = lambda *names: [round(100 * area[f]["coverage"]) for f in names]  # noqa: E731
    span = lambda v: f"{min(v)}–{max(v)}%"  # noqa: E731
    areas = ("precinct", "council_district", "neighborhood")
    december = daily[daily["origin"].str.endswith("09-30") & daily["horizon"].between(85, 91)]
    by_year = december.groupby("origin")[["forecast", "actual"]].sum()
    high = 100 * (by_year["forecast"] / by_year["actual"] - 1)
    ok = (december["actual"] >= december["low"]) & (december["actual"] <= december["high"])
    long = {k[0]: metrics(g.sort_values("origin")) for k, g in sums.groupby(["forecast", "bin"])
            if k[1] == "57-100"}
    served = long["cmp served|city"]["mae"]
    worse = lambda name: f"{100 * (long[f'cmp {name}|city']['mae'] / served - 1):.0f}%"  # noqa: E731
    return [
        ("Citywide range held, days 85–91", "68%", f"{held['85-91']:.0%}"),
        ("95% interval of that share", "57–79%", f"{interval[0]:.0%}".rstrip("%")
         + f"–{interval[1]:.0%}"),
        ("Citywide bias, days 85–91", "+4.0%", f"{main['e'].sum() / main['y'].sum():+.1%}"),
        ("Citywide range held, days 1–7", "18%", f"{held['1-7']:.0%}"),
        ("Citywide range held, days 29–56", "53%", f"{held['29-56']:.0%}"),
        ("Horizon ranges reaching the 80% target, citywide", "0 of 9",
         f"{sum(h >= 0.8 for h in held.values())} of {len(held)}"),
        ("Area daily totals, recursive, held", "78–79%",
         span(cover(*(f"recursive total|{a}" for a in areas)))),
        ("Crime types, precincts and districts, direct, held", "84–86%",
         span(cover("direct per-crime|precinct", "direct per-crime|council_district"))),
        ("Crime types, neighborhoods, direct, held", "92%",
         f"{cover('direct per-crime|neighborhood')[0]}%"),
        ("December 24–30 too high, 2022 / 2023 / 2024 / 2025", "14.7 / 3.1 / 11.8 / 18.6%",
         " / ".join(f"{v:.1f}" for v in high) + "%"),
        ("December 24–30 days inside the citywide range", "15 of 28", f"{ok.sum()} of {len(ok)}"),
        ("Direct area forecasts summed, error against served, days 57–100", "20%",
         worse("direct_sum")),
        ("New direct citywide model, error against served, days 57–100", "24%",
         worse("direct_city")),
    ]


def main(root: Path = HERE) -> int:
    daily = pd.read_csv(root / "data" / "citywide_daily.csv")
    sums = pd.read_csv(root / "data" / "sums_by_cutoff.csv")
    summary = pd.read_csv(root / "original" / "results" / "summary_vintage.csv")
    problems = check_hashes(root)
    print("original files:", "all hashes match" if not problems else "HASH PROBLEMS")
    compared, wrong = check_summary(sums, summary)
    print(f"archived metrics: {compared - len(wrong)} of {compared} recalculated values match")
    problems += wrong
    for figure, want, got in published(daily, sums):
        print(f"{'ok ' if want == got else 'BAD'} {figure}: {got}")
        if want != got:
            problems.append(f"{figure}: published {want}, recalculated {got}")
    for p in problems:
        print("PROBLEM:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
