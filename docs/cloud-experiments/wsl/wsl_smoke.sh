#!/bin/sh
# GPU smoke tests of the validation bundle inside WSL2 Ubuntu 24.04: correctness, not speed.
#
#   sh wsl_smoke.sh WINDOWS_RUN_CONFIG [CONCTEST2.py] [--gpu] [--no-kv-resident]
#
# Without --gpu nothing loads a model:
#   1. wsl_config.py writes a Linux copy of the Windows run config (paths -> /mnt/c/..., no API key); the original is only read;
#   2. wsl_probe.py checks WSL2, the Windows driver's libcuda, CUDA 8.9, the virtual memory API (the K/V pool), page-locked
#      RAM, the WSL VM's memory, the model files, the bundle's six engines and conctest2.py's imports.  DEFER stops here;
#   3. with CONCTEST2.py: run_validation.sh --check, i.e. tomorrow's whole check, conctest2.py run against the mock engine.
# With --gpu (stop production on Windows first: windows_prepare.ps1 -StopProduction), after a GO from the probe:
#   4. arms A1 (unmodified) and A6 (corrected K/V pool) with the plumbing driver and isolation_driver.py (each request must
#      get its own code back; a cancel; no cross-talk).  A6 is void (exit 10) if the pool cannot start under WSL.
#
# Everything is written under $OUT (default ~/strata-validation/wsl-smoke-DATE).  Undo: delete that folder (and
# ~/strata-validation, if fetch_bundle.sh made it for this).  Nothing on Windows is changed by this script.
set -eu
[ $# -ge 1 ] || { sed -n '2,19p' "$0"; exit 2; }
WSLDIR=$(cd "$(dirname "$0")" && pwd)
WINCFG=$1; shift
CONC=""
case "${1:-}" in *.py) CONC=$(realpath "$1"); shift ;; esac
GPU=0; NOKV=""
for a in "$@"; do
  case "$a" in
    --gpu) GPU=1 ;;
    --no-kv-resident) NOKV="--no-kv-resident" ;;
    *) echo "wsl_smoke: unknown option $a" >&2; exit 2 ;;
  esac
done
[ -d /usr/lib/wsl/lib ] && PATH="/usr/lib/wsl/lib:$PATH"     # nvidia-smi under WSL
export PATH
VAL=${VAL:-$HOME/strata-validation}
export BUNDLE=${BUNDLE:-$(ls -d "$VAL"/strata-validation-*/ 2>/dev/null | head -n 1 | sed 's:/$::')}
export PY=${PY:-$VAL/venv/bin/python}
export OUT=${OUT:-$VAL/wsl-smoke-$(date +%Y%m%d)}
export WSLDIR
[ -n "$BUNDLE" ] && [ -d "$BUNDLE" ] || { echo "wsl_smoke: no bundle under $VAL: run fetch_bundle.sh first (see docs/wsl-smoke-and-migration.md)" >&2; exit 2; }
[ -x "$PY" ] || { echo "wsl_smoke: no Python at $PY (fetch_bundle.sh makes it)" >&2; exit 2; }
mkdir -p "$OUT"
echo "wsl_smoke: bundle $BUNDLE; results in $OUT"

# 1. the Linux copy of the run config
export CFG2="$OUT/wsl-config.json"
python3 "$WSLDIR/wsl_config.py" "$WINCFG" "$CFG2" $NOKV || { echo "wsl_smoke: the model files named in the config are not reachable from WSL" >&2; exit 2; }

# 2. the probe (read-only)
set +e
if [ -n "$CONC" ]; then
  python3 "$WSLDIR/wsl_probe.py" --bundle "$BUNDLE" --config "$CFG2" --conc "$CONC" --python "$PY" --out "$OUT/probe.json"
else
  python3 "$WSLDIR/wsl_probe.py" --bundle "$BUNDLE" --config "$CFG2" --out "$OUT/probe.json"
fi
PROBE=$?
set -e

# 3. tomorrow's check, conctest2.py against the mock engine (no model)
CHECK=skipped
if [ -n "$CONC" ]; then
  set +e
  OUT="$OUT/check" sh "$BUNDLE/tools/run_validation.sh" "$CFG2" "$CONC" --check
  CHECK=$?
  set -e
fi
echo "wsl_smoke: probe exit $PROBE (0 GO, 3 DEFER); run_validation --check: $CHECK"
[ "$GPU" = 1 ] || { echo "wsl_smoke: no model was loaded (add --gpu for the GPU smoke test after a GO)"; exit "$PROBE"; }
[ "$PROBE" = 0 ] || { echo "wsl_smoke: the probe said DEFER: no GPU test here; run it on native Ubuntu" >&2; exit 3; }

# 4. the GPU smoke test: A1 and A6, correctness drivers only
set +e
OUT="$OUT/gpu" "$PY" "$BUNDLE/tools/validate_local.py" --plan "$WSLDIR/wsl-smoke-plan.json" --python "$PY" --allow-battery
RC=$?
set -e
echo "wsl_smoke: GPU smoke test exit $RC; summary in $OUT/gpu/summary.md; isolation results in $OUT/gpu/arms/*/A*-isolation.json"
exit "$RC"
