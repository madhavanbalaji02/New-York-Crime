#!/bin/bash
# one public Socrata export per year; retries; no token, no identifying headers
y=$1; ds=qgea-i56i; [ $y = 2026 ] && ds=5uac-w243
n=$((y+1))
sel='cmplnt_num,cmplnt_fr_dt,rpt_dt,ky_cd,addr_pct_cd,latitude,longitude'
w="rpt_dt >= '${y}-01-01T00:00:00' AND rpt_dt < '${n}-01-01T00:00:00'"
[ $y = 2026 ] && w="1=1"
for t in 1 2 3 4; do
curl -sf --compressed --max-time 1500 -G "https://data.cityofnewyork.us/resource/$ds.csv" --data-urlencode "\$select=$sel" --data-urlencode "\$where=$w" --data-urlencode '$limit=2000000' -o $y.csv && echo "$y ok $(wc -l < $y.csv)" >> done.txt && exit 0; sleep 10; done; echo "$y FAILED" >> done.txt
