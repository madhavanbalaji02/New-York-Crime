# Portable copy of the archived lag.py: only the folder paths were changed. README.md, "Exploratory scripts".
import os,sys; os.environ.setdefault("REPO","."); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../original/code"))
from common import *
f=frame(["neighborhood"]); f=f[f.neighborhood>=0]
print("share of an occurrence day's complaints reported by day k (occurrences 2024-01..2025-12):")
g=f[(f.day>=di("2024-01-01"))&(f.day<=di("2025-12-31"))]; l=(g.rpt-g.day).to_numpy(); print({k:round(float((l<=k).mean()),3) for k in (0,1,2,7,14,30,60,90,180)})
for o in ORIGINS[-6:]+["2026-06-30"]:
    B=di(o); v=counts(f,"neighborhood",262,B-27,B,B).sum(0); a=counts(f,"neighborhood",262,B-27,B).sum(0); print(o,"last 7 days visible at cutoff:",round(v[-7:].sum()/a[-7:].sum(),3),"28 days:",round(v.sum()/a.sum(),3))
y=counts(f,"neighborhood",262,di("2019-01-01"),di("2026-09-30")).sum(0); d=pd.date_range("2019-01-01","2026-09-30"); s=pd.Series(y,d); print(s.resample("YS").mean().round(0)); print("Dec 24-30 mean / prior Sep mean:",{Y:round(s[f"{Y}-12-24":f"{Y}-12-30"].mean()/s[f"{Y}-09-01":f"{Y}-09-30"].mean(),3) for Y in range(2019,2026)})
