"""Scores the locked runs (SPEC.md). analyze.py <vintage|final> <out dir>"""
import sys; from common import *
sys.path.insert(0, REPO + "/airflow")
from nyc_crime_scripts.gold_ml.studio import SERIES
mode, OUT = sys.argv[1:3]; O = ORIGINS; BO = ["BK", "BX", "MN", "QN", "SI"]
BINS = {"1-7": (1, 7), "8-28": (8, 28), "29-56": (29, 56), "57-70": (57, 70), "71-84": (71, 84), "85-100": (85, 100), "101-120": (101, 120), "121-150": (121, 150), "85-91": (85, 91), "57-100": (57, 100)}
AT = ["precinct", "council_district", "neighborhood"] if mode == "vintage" else ["precinct"]
RT = AT if mode == "vintage" else ["precinct", "neighborhood"]
ld = lambda k: dict(np.load(f"{W}/out/{k}_{mode}.npz"))
S, per = {}, []
def add(name, i, act, pred, base, low=None, high=None):
    """arrays [units, 150]"""
    act = act.astype(float); d = {"ae": abs(pred - act), "e": pred - act, "y": act, **{"b_" + k: abs(v - act) for k, v in base.items()}, **{"be_" + k: v - act for k, v in base.items()}}
    if low is not None: d |= {"in": (act >= low) & (act <= high), "w": high - low, "lo": act < low, "hi": act > high}
    c = {k: np.asarray(v, float).reshape(-1, H).sum(0) for k, v in d.items()}; c["n"] = np.full(H, act.size / H)
    for b, (l, h) in BINS.items(): S.setdefault((name, b), {})[i] = {k: v[l - 1:h].sum() for k, v in c.items()}
cr = {q: [] for q in ("cross_low", "cross_high", "pos_total", "pos_type", "poisson_pos_total")}; diag = []
nb = areas("neighborhood"); bix = [[i for i, a in enumerate(nb) if a.startswith(b)] for b in BO]
from scipy.stats import poisson
for i, o in enumerate(O):
    D = {t: ld(f"direct_{t}_{o}") for t in AT}; Rr = {t: ld(f"recursive_{t}_{o}") for t in RT}
    C = ld(f"city_{o}")
    for t in AT:
        d = D[t]; bs = lambda s: {k: d[k][:, s] for k in ("naive", "hist", "glm")}
        add(f"direct total|{t}", i, d["actual"][:, 16], d["pred"][:, 16], bs(16), d["low"][:, 16], d["high"][:, 16])
        add(f"direct per-crime|{t}", i, d["actual"][:, :16], d["pred"][:, :16], bs(slice(0, 16)), d["low"][:, :16], d["high"][:, :16])
        for s in range(16): add(f"type {SERIES[s]}|{t}", i, d["actual"][:, s], d["pred"][:, s], bs(s), d["low"][:, s], d["high"][:, s])
        sl = slice(84, 100); w = d["high"] - d["low"]; ps = np.where(w > 0, (d["pred"] - d["low"]) / np.where(w > 0, w, 1), np.nan)
        m = d["pred"][:, 16, sl]; pl, ph = poisson.ppf(.1, m), poisson.ppf(.9, m); ok = ph > pl
        diag.append(dict(origin=o, kind="direct", area=t, low_clipped=float((d["rlow"] > d["pred"])[..., sl].mean()), high_clipped=float((d["rhigh"] < d["pred"])[..., sl].mean()),
             crossed=float((d["rlow"] > d["rhigh"])[..., sl].mean()), pos_total=float(np.nanmedian(ps[:, 16, sl])), pos_type=float(np.nanmedian(ps[:, :16, sl])), poisson_pos_total=float(np.median(((m - pl) / np.where(ok, ph - pl, 1))[ok]))))
    for t in RT:
        r = Rr[t]; k = r["keep"]; p = r["pred"]; sc = np.sqrt(np.maximum(p, .5)); a = r["actual"]; q = r["area_q"]
        if t in AT:
            b = {z: D[t][z][k, 16] for z in ("naive", "hist", "glm")}
            add(f"recursive total|{t}", i, a, p, b, np.maximum(p + q[0] * sc, 0), p + q[2] * sc); cb = {z: v.sum(0)[None] for z, v in b.items()}
        else: cb = {z: C[z][5:6] for z in ("naive", "hist", "glm")}
        cp = p.sum(0)[None]; cq = r["city_q"]; ca = a.sum(0)[None]
        add(f"city served|{t}", i, ca, cp, {z: C[z][5:6] for z in cb} if t == "neighborhood" else cb, cp * cq[0], cp * cq[2])
        rp = r["replay"].sum(); diag.append(dict(origin=o, kind="city", area=t, q10=cq[0], q50=cq[1], q90=cq[2], pos=(1 - cq[0]) / (cq[2] - cq[0]), replay_bias_vintage=rp / r["replay_actual"].sum() - 1, replay_bias_final=rp / r["replay_final"].sum() - 1,
             **{f"bias_{x}_{y}": cp[0, x - 1:y].sum() / ca[0, x - 1:y].sum() - 1 for x, y in ((1, 28), (29, 56), (85, 100))}))
    r = Rr["neighborhood"]; full = np.zeros((len(nb), H)); full[r["keep"]] = r["pred"]; fr = np.zeros((len(nb), 60)); fr[r["keep"]] = r["replay"]; ra = np.zeros((len(nb), 60)); ra[r["keep"]] = r["replay_actual"]
    U = lambda y: np.stack([y[j].sum(0) for j in bix] + [y.sum(0)]); act = C["actual"].astype(float); base = {z: C[z] for z in ("naive", "hist", "glm")}
    cand = {"served": (U(full), U(fr), U(ra)), "direct_glm": (C["glm"], C["replay_glm"], C["replay_actual"]), "naive": (C["naive"], C["replay_naive"], C["replay_actual"]), "hist": (C["hist"], C["replay_hist"], C["replay_actual"])}
    if "neighborhood" in AT: d = D["neighborhood"]; cand["direct_sum"] = (U(d["pred"][:, 16]), U(d["replay_total"]), U(d["replay_total_actual"]))
    for n, (p, rp, ract) in cand.items():
        q = np.quantile(ract / np.maximum(rp, 1e-9), [.1, .9], axis=1)
        add(f"cmp {n}|city", i, act[5:], p[5:], {z: v[5:6] for z, v in base.items()}, p[5:] * q[0, 5], p[5:] * q[1, 5])
        add(f"cmp {n}|borough", i, act[:5], p[:5], {z: v[:5] for z, v in base.items()}, p[:5] * q[0, :5, None], p[:5] * q[1, :5, None])
        np.save(f"{W}/out/cmp_{n}_{o}_{mode}.npy", np.stack([p, act]))
    add("cmp direct_city|city", i, act[5:], C["pred"][5:], {z: v[5:6] for z, v in base.items()}, C["low"][5:], C["high"][5:]); add("cmp direct_city|borough", i, act[:5], C["pred"][:5], {z: v[:5] for z, v in base.items()}, C["low"][:5], C["high"][:5])
    add("borough served|neighborhood", i, act[:5], U(full)[:5], {z: v[:5] for z, v in base.items()})
    if "neighborhood" in AT:
        V = lambda y: np.stack([U(y[:, s]) for s in range(16)], 1)
        a, p = V(d["actual"].astype(float)), V(d["pred"].astype(float)); bb = {z: V(d[z].astype(float)) for z in ("naive", "hist", "glm")}
        add("city per-crime|neighborhood", i, a[5], p[5], {z: v[5] for z, v in bb.items()}); add("borough per-crime|neighborhood", i, a[:5], p[:5], {z: v[:5] for z, v in bb.items()})
# secondary: rolling recalibration of the served city and borough forecasts
P = np.stack([np.load(f"{W}/out/cmp_served_{o}_{mode}.npy") for o in O]); od = [di(o) for o in O]
for b, (l, h) in BINS.items():
    for i in range(len(O)):
        pr = [j for j in range(i) if od[j] + h <= od[i] - 30]
        if len(pr) < 6: continue
        for nm, us in (("city", [5]), ("borough", range(5))):
            t = dict(ae=0., e=0., y=0., n=0., w=0.); t["in"] = t["lo"] = t["hi"] = 0.
            for u in us:
                q = np.quantile((P[pr, 1, u, l - 1:h] / P[pr, 0, u, l - 1:h]).ravel(), [.1, .9]); p, a = P[i, 0, u, l - 1:h], P[i, 1, u, l - 1:h]
                t["ae"] += abs(p - a).sum(); t["e"] += (p - a).sum(); t["y"] += a.sum(); t["n"] += len(a); t["w"] += (p * (q[1] - q[0])).sum(); t["in"] += ((a >= p * q[0]) & (a <= p * q[1])).sum(); t["lo"] += (a < p * q[0]).sum(); t["hi"] += (a > p * q[1]).sum()
            S.setdefault((f"rolling_recal|{nm}", b), {})[i] = t
rng = np.random.default_rng(20261223); IDX = {n: rng.integers(0, n, (2000, n)) for n in range(1, 17)}
def summ(st, skip=0):
    ks = [i for i in sorted(st) if i >= skip]
    if not ks: return None
    A = {k: np.array([st[i][k] for i in ks]) for k in st[ks[0]]}; n = len(ks); J = IDX[n]; ci = lambda num, den: [float(v) for v in np.quantile(num[J].sum(1) / den[J].sum(1), [.025, .975])]
    r = dict(origins=n, n=int(A["n"].sum()), mean_count=A["y"].sum() / A["n"].sum(), mae=A["ae"].sum() / A["n"].sum(), wape=A["ae"].sum() / A["y"].sum(), wape_ci=ci(A["ae"], A["y"]), bias=A["e"].sum() / A["n"].sum(), bias_rel=A["e"].sum() / A["y"].sum(), bias_rel_ci=ci(A["e"], A["y"]))
    bs = [k[2:] for k in A if k.startswith("b_")]
    if bs:
        best = min(bs, key=lambda k: A["b_" + k].sum()); r |= dict(best_baseline=best, baseline_wape=A["b_" + best].sum() / A["y"].sum(), baseline_bias_rel=A["be_" + best].sum() / A["y"].sum(), mae_ratio=A["ae"].sum() / A["b_" + best].sum(), mae_ratio_ci=ci(A["ae"], A["b_" + best]), beats=float((A["ae"] < A["b_" + best]).mean()))
    if "in" in A:
        c = A["in"] / A["n"]; r |= dict(coverage=A["in"].sum() / A["n"].sum(), coverage_ci=ci(A["in"], A["n"]), below=A["lo"].sum() / A["n"].sum(), above=A["hi"].sum() / A["n"].sum(), width=A["w"].sum() / A["n"].sum(), width_rel=A["w"].sum() / A["y"].sum(), origins_cov70=float((c >= .7).mean()), cov_min=float(c.min()), cov_max=float(c.max()))
    return r
def label(name, r):
    if r["origins"] < 8: return ["NOT VALIDATED"] * 3
    b = abs(r["bias_rel"]); pt = "NOT DEFENSIBLE" if b > .10 or r.get("mae_ratio", 0) > 1.05 else "SUPPORTED" if b <= .05 and r["mae_ratio"] < 1 and r["beats"] >= .6 else "EXPERIMENTAL"
    if "coverage" not in r: return [pt, "no range", pt]
    hi = .85 if ("city" in name or "borough" in name) else .90; c = r["coverage"]
    rg = "NOT DEFENSIBLE" if c < .70 else "SUPPORTED" if .75 <= c <= hi and r["coverage_ci"][0] >= .70 and r["origins_cov70"] >= .75 else "EXPERIMENTAL"
    o = ["SUPPORTED", "EXPERIMENTAL", "NOT DEFENSIBLE"]; return [pt, rg, max(pt, rg, key=o.index)]
rows, late = [], []
for (n, b), st in S.items():
    r = summ(st); l = label(n, r) if "best_baseline" in r else ["", "", ""]; rows.append(dict(forecast=n, bin=b, **r, point=l[0], range=l[1], overall=l[2]))
    if not n.startswith("rolling"):
        r = summ(st, 4); l = label(n, r); late.append(dict(forecast=n, bin=b, **r, point=l[0], range=l[1], overall=l[2]))
    for i, v in st.items(): per.append(dict(forecast=n, bin=b, origin=O[i], wape=v["ae"] / v["y"] if v["y"] else None, bias_rel=v["e"] / v["y"] if v["y"] else None, coverage=v.get("in", np.nan) / v["n"], **{k: v[k] / v["y"] for k in v if k.startswith("b_") and v["y"]}))
pd.DataFrame(rows).to_csv(f"{OUT}/summary_{mode}.csv", index=False); pd.DataFrame(late).to_csv(f"{OUT}/summary_{mode}_S2.csv", index=False); pd.DataFrame(per).to_csv(f"{OUT}/per_origin_{mode}.csv", index=False); pd.DataFrame(diag).to_csv(f"{OUT}/diagnostics_{mode}.csv", index=False)
print("cells", len(rows))
