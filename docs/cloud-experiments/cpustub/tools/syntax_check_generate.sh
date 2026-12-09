#!/bin/sh
# Host-only syntax check of engine/src/program/generate.cpp: g++ -fsyntax-only against the stub CUDA headers, with the
# defines a CUDA q4_lite build sets.  It catches typos, wrong names and wrong types in host code; it does NOT compile
# device code, link, or run anything.  usage: syntax_check_generate.sh ENGINE_DIR
set -eu
ENGINE=$(cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")/.." && pwd)
GEO=$(mktemp -d)
mkdir -p "$GEO/strata/core"
printf '#pragma once\n#include "%s/include/strata/core/geometries/q4_lite.hpp"\n' "$ENGINE" > "$GEO/strata/core/geometry_selected.hpp"
g++ -std=c++20 -fsyntax-only -w -fmax-errors=50 \
  -DSTRATA_VERSION='"syntax-check"' -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_WITH_LOOP=1 -DSTRATA_KV_FP8=1 -DSTRATA_Q4_OPT=1 -DSTRATA_PREFILL_FUSED=1 \
  -I "$GEO" -I "$HERE/stub" -I "$ENGINE/include" -I "$ENGINE/src" "$ENGINE/src/program/generate.cpp"
rm -rf "$GEO"
echo "generate.cpp: host syntax check passed (not nvcc, not linked, not run)"
