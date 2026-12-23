#!/bin/bash
# REPO, WORK, AP (airflow python), BP (backend python) in the environment; three processes of four threads
cd "$(dirname "$0")"; O="2022-06-30 2022-09-30 2022-12-31 2023-03-31 2023-06-30 2023-09-30 2023-12-31 2024-03-31 2024-06-30 2024-09-30 2024-12-31 2025-03-31 2025-06-30 2025-09-30 2025-12-31 2026-03-31"
{ for o in $O; do for t in neighborhood precinct council_district; do echo "$AP direct.py $t $o vintage"; echo "$BP recursive.py $t $o vintage"; done; echo "$AP city.py $o vintage"; done
for o in $O; do echo "$AP direct.py precinct $o final"; echo "$BP recursive.py precinct $o final"; echo "$BP recursive.py neighborhood $o final"; echo "$AP city.py $o final"; done; } | nice xargs -P 3 -I{} sh -c '{} || echo "FAILED {}"'
