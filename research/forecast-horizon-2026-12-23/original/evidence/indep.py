# independent recalculation: raw frame -> outcomes, no shared scoring code
import numpy as np,pandas as pd,json
W="work/"; f=pd.read_parquet(W+"counts.parquet",columns=["day","neighborhood"]); f=f[f.neighborhood>=0]; s=f.groupby("day").size(); s.index=pd.Timestamp("2006-01-01")+pd.to_timedelta(s.index,unit="D")
O=pd.date_range("2022-06-30","2026-03-31",freq="QE"); r={}
for o in O:
    z=np.load(f"{W}out/recursive_neighborhood_{o.date()}_vintage.npz"); p=z["pred"].sum(0); q=z["city_q"]; a=s.reindex(pd.date_range(o+pd.Timedelta(days=1),periods=150)).to_numpy()
    for l,h in ((1,7),(85,91),(85,100)):
        P,A=p[l-1:h],a[l-1:h]; r.setdefault((l,h),[]).append([((A>=P*q[0])&(A<=P*q[2])).sum(),len(A),(P-A).sum(),A.sum(),(A<P*q[0]).sum()])
for k,v in r.items(): v=np.array(v); print(k,"coverage",v[:,0].sum()/v[:,1].sum(),"bias",v[:,2].sum()/v[:,3].sum(),"below",v[:,4].sum()/v[:,1].sum())
v=np.array(r[(85,91)]); print("Sep-30 origins bias",dict(zip(["2022","2023","2024","2025"],(v[:,2]/v[:,3])[[1,5,9,13]].round(3))),"coverage",(v[[1,5,9,13],0].sum()/28))
z=np.load(W+"out/recursive_neighborhood_2026-09-30_vintage.npz"); d=np.load(W+"out/direct_neighborhood_2026-09-30_vintage.npz"); c=np.load(W+"out/city_2026-09-30_vintage.npz"); q=z["city_q"]
ly=s.reindex(pd.date_range("2025-12-24",periods=7)).to_numpy()
for i in range(7): p=z["pred"].sum(0)[84+i]; print((pd.Timestamp("2026-12-24")+pd.Timedelta(days=i)).strftime("%a %b %d"),"served",round(p),"range",round(p*q[0]),round(p*q[2]),"direct_sum",round(d["pred"][:,16].sum(0)[84+i]),"direct_city",round(c["pred"][5,84+i]),"glm",round(c["glm"][5,84+i]),"364d earlier",s[pd.Timestamp("2026-12-24")+pd.Timedelta(days=i-364)])
print("position",(1-q[0])/(q[2]-q[0]),"replay vintage/final",z["replay"].sum()/z["replay_actual"].sum(),z["replay"].sum()/z["replay_final"].sum())
for t in ("precinct","neighborhood"):
    d=np.load(f"{W}out/direct_{t}_2026-09-30_vintage.npz"); x=(d["pred"]-d["low"])/np.maximum(d["high"]-d["low"],1e-9); print(t,"direct Dec24 median position total",np.median(x[:,16,84]),"types",np.median(x[:,:16,84]),"point at top",(d["rhigh"]<d["pred"])[...,84].mean())
