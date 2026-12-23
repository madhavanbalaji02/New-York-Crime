"""Direct citywide and borough candidates: six units, total complaints located in a neighborhood."""
import sys; from common import *
sys.path.insert(0, REPO + "/airflow")
from nyc_crime_scripts.gold_ml import studio, evaluation as ev
import lightgbm as lgb
BORO = ["BK", "BX", "MN", "QN", "SI"]; LV = ["mean_7", "mean_28", "mean_91", "same_dow_mean_4w", "yoy_count", "yoy_mean_7"]
def units(y, A): return np.stack([y[[i for i, a in enumerate(A) if a.startswith(b)]].sum(0) for b in BORO] + [y.sum(0)])
if __name__ == "__main__":
    org, mode = sys.argv[1:3]; B = di(org); A = areas("neighborhood"); f = frame(["neighborhood"]); N = studio.HISTORY_DAYS
    u = units(counts(f, "neighborhood", len(A), B - N + 1, B, B if mode == "vintage" else None), A)
    cube = studio.Cube(y=u[:, None, :].astype(np.float32), areas=BORO + ["CITY"], dates=pd.date_range(end=pd.Timestamp(org), periods=N)); L = cube.last
    rng = np.random.default_rng(42); a, o = (g.ravel() for g in np.meshgrid(np.arange(6), np.arange(max(371, L - 730), L), indexing="ij"))
    a, o = np.repeat(a, 8), np.repeat(o, 8); h = rng.integers(1, H + 1, len(o)); k = o + h <= L - 60; a, o, h = a[k], o[k], h[k]
    X = studio.features(cube, a, np.zeros_like(a), o, h); y = cube.y[a, 0, o + h]
    def rel(X):
        Z = X[["area", "horizon", "dow", "month", "is_weekend", "is_holiday"]].copy()
        for c in LV: Z[c] = X[c] / X.mean_364
        return Z
    par = {**studio.PARAMS, "num_threads": 4}
    ms = {q: lgb.LGBMRegressor(**{**par, **kw}).fit(rel(X), y / X.mean_364.to_numpy(), categorical_feature=["area"]) for q, kw in
          dict(pred=dict(objective="regression"), low=dict(objective="quantile", alpha=.1), high=dict(objective="quantile", alpha=.9)).items()}
    glm = ev.fit_glm(X, y, H)
    def go(o, n):
        a, h = (g.ravel() for g in np.meshgrid(np.arange(6), np.arange(1, n + 1), indexing="ij"))
        X = studio.features(cube, a, np.zeros_like(a), np.full_like(a, o), h); sc = X.mean_364.to_numpy()
        d = {q: m.predict(rel(X)) * sc for q, m in ms.items()}; d["low"] = np.minimum(d["low"], d["pred"]); d["high"] = np.maximum(d["high"], d["pred"])
        d |= dict(glm=glm.predict(ev.glm_design(X, H)), naive=X.same_dow_mean_4w.to_numpy(), hist=sc)
        return {q: np.asarray(v, float).reshape(6, n) for q, v in d.items()}
    out = go(L, H) | {"replay_" + q: v for q, v in go(L - 60, 60).items()} | {"replay_actual": u[:, -60:]}
    if org != "2026-09-30": out["actual"] = units(counts(f, "neighborhood", len(A), B + 1, B + H), A)
    np.savez_compressed(f"{W}/out/city_{org}_{mode}.npz", **out); print("city", org, mode, flush=True)
