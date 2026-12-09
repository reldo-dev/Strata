#!/bin/sh
# Get the validation bundle from the fork, check every checksum, add the CUDA runtime, make the server's venv.
#
#   sh fetch_bundle.sh [DEST]          default DEST ~/strata-validation
#
# The engines are on the fork's branch exp/validation-bundle (public, no login needed). The CUDA runtime libraries are
# not in git (715 MiB of cuBLAS): they are installed from conda-forge with the exact packages and MD5s in
# runtime-lock.txt, then each library is checked against the bundle's SHA256SUMS, so they are the bytes the engines were
# built and checked with. Nothing is installed system-wide and no root is needed.
#
# Needs: git, curl, tar, xz, bzip2, sha256sum, python3 and python3-venv (`sudo apt install python3-venv` on Ubuntu 24.04).
set -eu
REPO=${STRATA_BUNDLE_REPO:-https://github.com/reldo-dev/Strata.git}
BRANCH=exp/validation-bundle
DEST=${1:-$HOME/strata-validation}
MM_URL=https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2
MM_SHA=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
mkdir -p "$DEST"
cd "$DEST"
if [ -d dist/.git ]; then git -C dist pull --ff-only -q; else git clone -q --depth 1 --single-branch --branch "$BRANCH" "$REPO" dist; fi
cd dist
# the parts and the lockfiles; the joined archive's line is checked after the join
grep -v -- '-engines.tar.xz$' SHA256SUMS | sha256sum -c --quiet && echo "fetch_bundle: parts and lockfiles match SHA256SUMS"
ARCH=$(sed -n 's/^[0-9a-f]*  \(.*-engines\.tar\.xz\)$/\1/p' SHA256SUMS)
if ls "$ARCH".part* >/dev/null 2>&1; then cat "$ARCH".part* > "$ARCH"; fi
grep -- "  $ARCH\$" SHA256SUMS | sha256sum -c
tar -xJf "$ARCH" -C "$DEST"
B=$(ls -d "$DEST"/strata-validation-*/ | head -n 1)
B=${B%/}
# the CUDA runtime, from the lockfile
if ! command -v micromamba >/dev/null 2>&1; then
  mkdir -p "$DEST/mm"
  curl -fsSL --retry 3 -o "$DEST/mm/mm.tar.bz2" "$MM_URL"
  echo "$MM_SHA  $DEST/mm/mm.tar.bz2" | sha256sum -c --quiet
  tar -xjf "$DEST/mm/mm.tar.bz2" -C "$DEST/mm" bin/micromamba
  MM="$DEST/mm/bin/micromamba"
else
  MM=micromamba
fi
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$DEST/mmroot}" "$MM" create -y -q -p "$DEST/cuda-rt" --file "$B/runtime-lock.txt"
mkdir -p "$B/lib"
for l in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do cp -L "$DEST/cuda-rt/lib/$l" "$B/lib/$l"; done
(cd "$B" && sha256sum -c --quiet SHA256SUMS) && echo "fetch_bundle: every file in $B, the CUDA libraries included, matches SHA256SUMS"
python3 -m venv "$DEST/venv"
"$DEST/venv/bin/pip" install --quiet -r "$B/src/base/terminal/requirements.txt"
for e in "$B"/*/strata; do printf '%s: ' "$e"; "$e" --geometry 2>&1 | tail -n 1; done
echo "fetch_bundle: done. Next: sh $B/tools/run_validation.sh PROD_CONFIG.json CONCTEST2.py --check"
