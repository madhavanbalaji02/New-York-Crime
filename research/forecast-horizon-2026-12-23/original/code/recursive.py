"""AREA-RECURSIVE for one area type and origin: production's features and parameters; a fast recursion checked against production's."""
import sys; from common import *
sys.path.insert(0, REPO + "/backend/src")
import lightgbm as lgb
from nyc_crime_backend.ml import features as ft
P = {"objective": "poisson", "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "random_state": 42, "verbose": -1, "num_threads": 4}
HOL = ft._US_HOLIDAYS
def recurse(model, hist, ids, start, steps):
    """hist [g, days] real counts ending the day before `start`."""
    h = hist[:, -400:].astype(float); out = []
    for i in range(steps):
        d = start + pd.Timedelta(days=i)
        X = pd.DataFrame({"day_of_week": d.dayofweek, "is_weekend": int(d.dayofweek >= 5), "month": d.month, "year": d.year, "is_holiday": int(d.date() in HOL),
             **{f"lag_{k}": h[:, -k] for k in ft.LAGS}, **{f"rolling_mean_{w}": h[:, -w:].mean(1) for w in ft.ROLLING_WINDOWS}}, index=range(len(ids)))[ft.FEATURE_COLUMNS]
        X["geography_id"] = pd.Categorical(ids)
        p = np.clip(model.predict(X), 0, None); out.append(p); h = np.hstack([h[:, 1:], p[:, None]])
    return np.stack(out, 1)
if __name__ == "__main__":
    t, org, mode = sys.argv[1:4]; B = di(org); A = areas(t); f = frame([t])
    y = counts(f, t, len(A), 0, B, B if mode == "vintage" else None)
    keep = np.flatnonzero(y.sum(1) > 0); y = y[keep]; ids = [A[i] for i in keep]; first = (y > 0).argmax(1)
    dates = pd.date_range(E, periods=B + 1)
    daily = pd.concat([pd.DataFrame({"geography_id": g, "date": dates[s:], "count": y[i, s:].astype(int)}) for i, (g, s) in enumerate(zip(ids, first))], ignore_index=True)
    fe = ft.build_features(daily); tr = fe[fe.date <= dates[-1] - pd.Timedelta(days=60)].copy(); tr["geography_id"] = tr.geography_id.astype("category")
    m = lgb.LGBMRegressor(**P); m.fit(tr[[*ft.FEATURE_COLUMNS, "geography_id"]], tr["count"], categorical_feature=["geography_id"])
    st = pd.Timestamp(org) + pd.Timedelta(days=1); long = y[:, -365:].shape[1] == 365
    rep = recurse(m, y[:, :-60], ids, st - pd.Timedelta(days=60), 60); act = y[:, -60:]
    r = act.sum(0) / rep.sum(0); z = (act - rep) / np.sqrt(np.maximum(rep, .5))
    out = {"pred": recurse(m, y, ids, st, H), "keep": keep, "replay": rep, "replay_actual": act, "replay_final": counts(f, t, len(A), B - 59, B)[keep],
           "city_q": np.quantile(r, [.1, .5, .9]), "area_q": np.quantile(z, [.1, .5, .9])}
    if "--check" in sys.argv:
        from nyc_crime_backend.ml import predict_daily as pdm
        ref = pdm.forecast(daily, m, 20).pivot(index="geography_id", columns="date", values="count").loc[ids].to_numpy()
        print("max difference from production's forecast():", float(np.abs(ref - out["pred"][:, :20]).max()))
    if org != "2026-09-30": out["actual"] = counts(f, t, len(A), B + 1, B + H)[keep]
    np.savez_compressed(f"{W}/out/recursive_{t}_{org}_{mode}.npz", **out)
    print("recursive", t, org, mode, len(ids), "city q", out["city_q"].round(3), "area q", out["area_q"].round(3), flush=True)
