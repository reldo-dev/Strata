#!/bin/sh
# The whole local validation in one command, from an unpacked bundle (fetch_bundle.sh).
#
#   sh run_validation.sh PROD_CONFIG.json CONCTEST2.py [PLAN.json] [validate_local options, e.g. --check or --resume]
#
# PROD_CONFIG.json is production's run config (only read). CONCTEST2.py is the benchmark driver, run unchanged; edit the
# "drivers" line of the plan if its options differ from "--url URL --out PREFIX". Results go to $OUT (default
# ~/strata-validation/results-DATE). Stop production first (`strata launch --stop`) and plug the charger in.
set -eu
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
export BUNDLE=$(dirname "$HERE")
export CFG2=$(realpath "$1")
export CONC=$(realpath "$2")
shift 2
PLAN="$HERE/validate-plan.example.json"
case "${1:-}" in *.json) PLAN=$(realpath "$1"); shift ;; esac
export PY=${PY:-$(dirname "$BUNDLE")/venv/bin/python}
export OUT=${OUT:-$(dirname "$BUNDLE")/results-$(date +%Y%m%d-%H%M)}
[ -x "$PY" ] || { echo "run_validation: no Python at $PY (run fetch_bundle.sh, or set PY)" >&2; exit 2; }
sudo -v || echo "run_validation: no sudo: the page cache will not be dropped before each arm (recorded)"
"$PY" "$HERE/validate_local.py" --plan "$PLAN" --python "$PY" "$@"
