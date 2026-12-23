# Portable copy of the archived sens.py: only the folder paths were changed. README.md, "Exploratory scripts".
import pandas as pd,sys
R=sys.argv[1]+"/"; a,b,c=[pd.read_csv(R+f).set_index(["forecast","bin"]) for f in ("summary_vintage.csv","summary_final.csv","summary_vintage_S2.csv")]
B=["1-7","8-28","29-56","57-70","71-84","85-100","101-120","121-150","85-91"]
for n in ("city served|neighborhood","city served|precinct","recursive total|precinct","recursive total|neighborhood","direct total|precinct","direct per-crime|precinct","borough served|neighborhood"):
    print("##",n)
    for x in B:
        k=(n,x); f=lambda t:(f"{t.loc[k].bias_rel:+.3f} cov {t.loc[k].coverage:.3f} {t.loc[k].point}/{t.loc[k]['range']}" if k in t.index else "-"); print(x,"| V",f(a),a.loc[k].coverage_ci if pd.notna(a.loc[k].coverage) else "","| S1",f(b),"| S2",f(c))
ch=[]
for k,r in a.iterrows():
    if k[0].startswith(("type","cmp","rolling")): continue
    for nm,t in (("S1",b),("S2",c)):
        if k in t.index and t.loc[k].overall!=r.overall: ch.append((nm,*k,r.overall,"->",t.loc[k].overall))
print("sensitive labels",len(ch)); [print(*x) for x in ch]
p=pd.read_csv(R+"per_origin_vintage.csv")
def g(n): return p[(p.forecast==n)&(p.bin=="57-100")].set_index("origin")
for u in ("city","borough"):
    s=a.loc[(f"cmp served|{u}","57-100")]
    for n in ("direct_sum","direct_city","direct_glm","naive","hist"):
        r=a.loc[(f"cmp {n}|{u}","57-100")]; print(u,n,"MAE vs served",round(r.mae/s.mae,3),"wins",(g(f"cmp {n}|{u}").wape<g(f"cmp served|{u}").wape).mean(),"bias",round(r.bias_rel,3),"served bias",round(s.bias_rel,3),"cov",round(r.coverage,3),"served",round(s.coverage,3),"origin WAPE sd",round(g(f"cmp {n}|{u}").wape.std(),3),round(g(f"cmp served|{u}").wape.std(),3))
