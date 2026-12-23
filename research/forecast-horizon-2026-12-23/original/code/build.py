"""Public exports -> compact counts frame (no complaint numbers, no coordinates)."""
import sys, json, glob, numpy as np, pandas as pd
D, REPO, OUT = sys.argv[1:4]
sys.path.insert(0, REPO + "/airflow")
from nyc_crime_scripts.boundaries import AreaIndex, normalise
from nyc_crime_scripts.taxonomy import OFFENSE_TYPES, ROLLUPS
from nyc_crime_scripts.gold_ml.studio import SPECIFIC
E = pd.Timestamp("2006-01-01")
cols = {t: normalise(t, json.load(open(f"{D}/{t}.geojson"))) for t in ("precinct", "council_district", "neighborhood")}
areas = {t: sorted(f["properties"]["area_id"] for f in c["features"]) for t, c in cols.items()}
idx = {t: AreaIndex(cols[t]) for t in ("council_district", "neighborhood")}
typ = {k: SPECIFIC.index(v[0]) if v[0] in SPECIFIC else -1 for k, v in OFFENSE_TYPES.items()}
cats = list(ROLLUPS.values()); cat = {k: cats.index(v[1]) if v[1] in cats else -1 for k, v in OFFENSE_TYPES.items()}
def one(p):
    y = p[-8:-4]
    d = pd.read_csv(p, dtype={"cmplnt_num": str}); d["ytd"] = y == "2026"
    fr = pd.to_datetime(d.cmplnt_fr_dt.astype(str).str[:10], errors="coerce", format="%Y-%m-%d")
    rp = pd.to_datetime(d.rpt_dt.astype(str).str[:10], errors="coerce", format="%Y-%m-%d")
    o = pd.DataFrame({"id": d.cmplnt_num, "ytd": d.ytd, "day": (fr.fillna(rp) - E).dt.days, "rpt": (rp - E).dt.days})
    ky = pd.to_numeric(d.ky_cd, errors="coerce")
    o["typ"] = ky.map(typ).fillna(-1).astype("int8"); o["cat"] = ky.map(cat).fillna(-1).astype("int8")
    pc = pd.to_numeric(d.addr_pct_cd, errors="coerce")
    o["precinct"] = pc.map({int(a): i for i, a in enumerate(areas["precinct"])}).fillna(-1).astype("int16")
    for t in idx:
        m = {a: i for i, a in enumerate(areas[t])}
        o[t] = np.array([m.get(x, -1) for x in idx[t].lookup(d.latitude, d.longitude)], dtype="int16")
    o["unknown_pct"] = pc.notna() & (o.precinct < 0)
    return o
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(6) as p: f = pd.concat(p.map(one, sorted(glob.glob(D + "/20*.csv")), chunksize=1))
    n = len(f); f = f.sort_values("ytd", ascending=False, kind="stable").drop_duplicates("id")
    dd = n - len(f); f = f[(f.day >= 0) & (f.day <= f.rpt.max())]
    info = {"rows": n, "duplicates": dd, "kept": len(f), "unlisted_precinct": int(f.unknown_pct.sum()),
            "no_neighborhood": int((f.neighborhood < 0).sum()), "last_day": str((E + pd.Timedelta(days=int(f.day.max()))).date()),
            "last_report": str((E + pd.Timedelta(days=int(f.rpt.max()))).date())}
    f = f.drop(columns=["id", "ytd", "unknown_pct"]).astype({"day": "int16", "rpt": "int16"})
    f.to_parquet(OUT + "/counts.parquet", index=False); json.dump(areas, open(OUT + "/areas.json", "w")); json.dump(info, open(OUT + "/build.json", "w"), indent=1); print(info)
