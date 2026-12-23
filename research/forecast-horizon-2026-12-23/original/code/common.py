import json, os, sys
import numpy as np, pandas as pd
REPO = os.environ["REPO"]; W = os.environ["WORK"]
E = pd.Timestamp("2006-01-01"); H = 150
ORIGINS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2022-06-30", "2026-03-31", freq="QE")]
def di(d): return (pd.Timestamp(d) - E).days
def frame(cols): return pd.read_parquet(W + "/counts.parquet", columns=["day", "rpt", *cols])
def areas(t): return json.load(open(W + "/areas.json"))[t]
def counts(f, col, n, lo, hi, asof=None):
    """[area, day lo..hi] totals from complaints reported by `asof` (None: current release)."""
    m = (f[col].to_numpy() >= 0) & (f.day.to_numpy() >= lo) & (f.day.to_numpy() <= hi)
    if asof is not None: m &= f.rpt.to_numpy() <= asof
    k = f[col].to_numpy()[m].astype(np.int64) * (hi - lo + 1) + (f.day.to_numpy()[m] - lo)
    return np.bincount(k, minlength=n * (hi - lo + 1)).reshape(n, hi - lo + 1).astype(np.float32)
