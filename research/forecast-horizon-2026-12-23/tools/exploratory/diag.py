# Portable copy of the archived diag.py: only the folder paths were changed. README.md, "Exploratory scripts".
import pandas as pd,sys
pd.set_option("display.width",220); R=sys.argv[1]+"/"
d=pd.read_csv(R+"diagnostics_vintage.csv"); c=d[(d.kind=="city")&(d.area=="neighborhood")].dropna(axis=1,how="all"); print(c.round(3).drop(columns=["kind","area"]).to_string(index=False)); print(c.select_dtypes("number").mean().round(3).to_dict())
print(d[d.kind=="direct"].dropna(axis=1,how="all").groupby("area").mean(numeric_only=True).round(3).to_string())
p=pd.read_csv(R+"per_origin_vintage.csv")
for f in ("city served|neighborhood","cmp direct_sum|city","cmp direct_city|city","cmp hist|city"):
    q=p[(p.forecast==f)&(p.bin.isin(["57-100","85-91"]))].pivot(index="origin",columns="bin",values=["wape","bias_rel","coverage"]); print(f); print(q.round(3).to_string())
s=pd.read_csv(R+"summary_vintage.csv"); t=s[s.forecast.str.startswith("type ")&(s.bin=="85-100")]; print(t[["forecast","mean_count","wape","bias_rel","best_baseline","mae_ratio","beats","coverage","width_rel","point","range"]].round(3).to_string(index=False))
