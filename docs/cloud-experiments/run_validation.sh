#!/bin/sh
# The whole local validation in one command, from an unpacked bundle (fetch_bundle.sh).
#
#   sh run_validation.sh PROD_CONFIG.json CONCTEST2.py [PLAN.json] [validate_local options]
#
#   --check      the checks only (the drivers' arguments are run against the mock engine; no model is loaded)
#   --baseline   the first arm (A1, the unmodified build) only; look at it, then run again with --resume
#   --resume     keep the arms that finished cleanly, run the rest; --arms A1,A6 runs those only
#
# PROD_CONFIG.json is production's run config (only read). CONCTEST2.py is the benchmark driver, run unchanged; edit the
# "drivers" line of the plan if its options differ from "--url URL --out PREFIX" (the checks stop when they do). Results go to $OUT (default
# ~/strata-validation/results-DATE). Stop production first (`strata launch --stop`) and plug the charger in.
set -eu
[ $# -ge 2 ] || { sed -n '2,13p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
export BUNDLE=$(dirname "$HERE")
export CFG2=$(realpath "$1")
export CONC=$(realpath "$2")
shift 2
PLAN="$HERE/validate-plan.example.json"
case "${1:-}" in *.json) PLAN=$(realpath "$1"); shift ;; esac
export PY=${PY:-$(dirname "$BUNDLE")/venv/bin/python}
export OUT=${OUT:-$(dirname "$BUNDLE")/results-$(date +%Y%m%d)}   # one folder a day, so --resume finds the baseline
[ -x "$PY" ] || { echo "run_validation: no Python at $PY (run fetch_bundle.sh, or set PY)" >&2; exit 2; }
sudo -v || echo "run_validation: no sudo: the page cache will not be dropped before each arm (recorded)"
echo "run_validation: results in $OUT (to continue another day: OUT=$OUT sh $0 ... --resume)"
"$PY" "$HERE/validate_local.py" --plan "$PLAN" --python "$PY" "$@"
