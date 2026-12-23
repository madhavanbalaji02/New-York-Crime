"""AREA-DIRECT for one area type and origin: production's studio code, unchanged. direct.py <type> <origin> <vintage|final>"""
import sys; from common import *
sys.path.insert(0, REPO + "/airflow")
from nyc_crime_scripts.gold_ml import studio, evaluation as ev
studio.PARAMS["num_threads"] = 4
def cube_at(f, t, n, B, days, asof):
    lo = B - days + 1; parts = []
    for i in range(12): parts.append(counts(f[f.typ.to_numpy() == i], t, n, lo, B, asof))
    for i in range(4): parts.append(counts(f[f.cat.to_numpy() == i], t, n, lo, B, asof))
    parts.append(counts(f, t, n, lo, B, asof))
    return np.stack(parts, 1)
if __name__ == "__main__":
    t, org, mode = sys.argv[1:4]; B = di(org); A = areas(t); n = len(A)
    f = frame([t, "typ", "cat"]); f = f[(f.day >= B - 1300) & (f.day <= B + H)]
    y = cube_at(f, t, n, B, studio.HISTORY_DAYS, B if mode == "vintage" else None)
    cube = studio.Cube(y=y, areas=A, dates=pd.date_range(end=pd.Timestamp(org), periods=studio.HISTORY_DAYS))
    models, x, yy, mask = studio.fit_models(cube, studio.MAX_HORIZON)
    glm = ev.fit_glm(x[mask], yy[mask], studio.MAX_HORIZON)
    def go(o, hmax):
        a, s, h = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(17), np.arange(1, hmax + 1), indexing="ij"))
        X = studio.features(cube, a, s, np.full_like(a, o), h); sh = (n, 17, hmax)
        p, lo, hi = studio.predict_models(models, X)
        return X, {k: np.asarray(v, np.float32).reshape(sh) for k, v in dict(pred=p, low=lo, high=hi, rlow=models["low"].predict(X[studio.FEATURES]),
            rhigh=models["high"].predict(X[studio.FEATURES]), glm=glm.predict(ev.glm_design(X, studio.MAX_HORIZON)),
            naive=X.same_dow_mean_4w, hist=X.mean_364).items()}
    _, out = go(cube.last, H)
    _, rep = go(cube.last - studio.HOLDOUT_DAYS, studio.HOLDOUT_DAYS)
    out["replay_total"] = rep["pred"][:, 16]; out["replay_total_actual"] = cube.y[:, 16, -studio.HOLDOUT_DAYS:]
    if org != "2026-09-30": out["actual"] = cube_at(f, t, n, B + H, H, None)
    np.savez_compressed(f"{W}/out/direct_{t}_{org}_{mode}.npz", **out); print("direct", t, org, mode, "rows", int(mask.sum()), flush=True)
