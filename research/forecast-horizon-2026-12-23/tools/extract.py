"""Raw outputs of the original run -> the two small tables in data/ that verify.py checks.

    REPO=<checkout> WORK=<folder with counts.parquet, areas.json and out/> python tools/extract.py

Runs the ORIGINAL scoring script (original/code/analyze.py) unchanged and keeps what it added up:
no metric is redefined here. Needs the airflow environment and the raw outputs, which are not in
the repository (260 MB); a full rerun recreates them.
"""

import os
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CODE = HERE / "original" / "code"
SERVED = ("direct total|", "direct per-crime|", "recursive total|", "city served|",
          "borough served|", "city per-crime|", "borough per-crime|")
SUMS = ["n", "y", "ae", "e", "in", "lo", "hi", "w", "b_naive", "b_hist", "b_glm"]


def main() -> None:
    sys.path.insert(0, str(CODE))
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["analyze.py", "vintage", tmp]
        ran = runpy.run_path(str(CODE / "analyze.py"))
    rows = [{"forecast": name, "bin": b, "origin": ran["O"][i], **{k: s.get(k) for k in SUMS}}
            for (name, b), by_origin in ran["S"].items()
            if name.startswith(SERVED) or (name.startswith("cmp ") and name.endswith("|city"))
            for i, s in by_origin.items()]
    pd.DataFrame(rows).to_csv(HERE / "data" / "sums_by_cutoff.csv", index=False)

    daily = []
    for origin in ran["O"]:
        z = np.load(f"{os.environ['WORK']}/out/recursive_neighborhood_{origin}_vintage.npz")
        point, actual, q = z["pred"].sum(0), z["actual"].sum(0), z["city_q"]
        dates = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=len(point))
        daily.append(pd.DataFrame({
            "origin": origin, "date": dates.strftime("%Y-%m-%d"), "horizon": range(1, 151),
            "forecast": point, "low": point * q[0], "high": point * q[2],
            "actual": actual.astype(int)}))
    pd.concat(daily).round(4).to_csv(HERE / "data" / "citywide_daily.csv", index=False)


if __name__ == "__main__":
    main()
