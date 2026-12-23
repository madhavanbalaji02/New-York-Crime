#!/bin/bash
# Same jobs, order and parallelism as run_all.sh. macOS xargs -I refuses lines over 255 bytes, so each job is passed as arguments.
cd "$(dirname "$0")"; export J="$(pwd)"
job() { case $1 in recursive.py) p=$BP;; *) p=$AP;; esac; "$p" "$@" || echo "FAILED $*"; }; export -f job
O=$(sed -n 's/.*O="\([^"]*\)".*/\1/p' run_all.sh)
{ for o in $O; do for t in neighborhood precinct council_district; do echo "direct.py $t $o vintage"; echo "recursive.py $t $o vintage"; done; echo "city.py $o vintage"; done
for o in $O; do echo "direct.py precinct $o final"; echo "recursive.py precinct $o final"; echo "recursive.py neighborhood $o final"; echo "city.py $o final"; done; } | nice xargs -P 3 -L 1 bash -c 'job "$@"' _
