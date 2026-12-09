#!/usr/bin/env bash
# Compile-only CUDA check in a container with no GPU and no NVIDIA driver (cloud results, E11).
#
#   bash cloud_cuda_compile.sh REPO OUT BASE NAME=REF [NAME=REF ...]
#
# 1. Installs CUDA 12.9 (nvcc, cudart, cuBLAS, CCCL, driver and NVML headers and stubs) from conda-forge into OUT/cuda,
#    with a micromamba binary fetched from conda-forge. Nothing is installed system-wide. NVIDIA's own download host is
#    not needed (it was blocked in the cloud container; conda-forge was reachable).
# 2. Runs build_pair.py: the unmodified BASE and every NAME=REF, the `strata` target, the release build's arguments with
#    the q4_lite shape and only SM 8.9 (89-real), with this nvcc. It writes OUT/pair/manifest.json.
#
# What it proves: the sources compile and link for SM 8.9 with CUDA 12.9 and the host g++. Nothing about GPU behaviour,
# correctness or speed: the programs are never run on a GPU. The binaries take libstdc++ from OUT/cuda through their RPATH;
# do not ship them. Needs about 1.5 GB for the toolkit and about 1 GB per build folder. On 4 idle cores, one `strata`
# build took about 5 minutes (cloud results, E12).
set -euo pipefail
REPO=$(cd "$1" && pwd); OUT=$(mkdir -p "$2" && cd "$2" && pwd); BASE=$3; shift 3
HERE=$(cd "$(dirname "$0")/.." && pwd)
MM_PKG=micromamba-2.10.0-0.tar.bz2
if [ ! -x "$OUT/cuda/bin/nvcc" ]; then
  mkdir -p "$OUT/mm"
  curl -fsSL --max-time 300 -o "$OUT/mm/$MM_PKG" "https://conda.anaconda.org/conda-forge/linux-64/$MM_PKG"
  tar -xjf "$OUT/mm/$MM_PKG" -C "$OUT/mm" bin/micromamba
  MAMBA_ROOT_PREFIX="$OUT/mm/root" "$OUT/mm/bin/micromamba" create -y -q -p "$OUT/cuda" -c conda-forge --override-channels \
    "cuda-version=12.9" cuda-nvcc-impl cuda-nvcc-tools cuda-cudart-dev cuda-cudart-static libcublas-dev cuda-cccl \
    cuda-driver-dev cuda-nvml-dev cuda-crt-dev_linux-64 cuda-cudart-dev_linux-64
fi
"$OUT/cuda/bin/nvcc" --version | tail -1
EXPS=(); for e in "$@"; do EXPS+=(--exp "$e"); done
python3 "$HERE/build_pair.py" --repo "$REPO" --out "$OUT/pair" --base "$BASE" "${EXPS[@]}" --target strata \
  --cmake-arg=-GNinja --cmake-arg=-DCMAKE_BUILD_TYPE=Release --cmake-arg=-DSTRATA_ENABLE_CUDA=ON \
  --cmake-arg=-DSTRATA_BUILD_TESTS=OFF --cmake-arg=-DSTRATA_NATIVE_EXPERTS=ON --cmake-arg=-DSTRATA_PORTABLE=ON \
  --cmake-arg=-DSTRATA_GEOMETRY=q4_lite --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=89-real \
  --cmake-arg=-DCMAKE_CUDA_COMPILER="$OUT/cuda/bin/nvcc" --cmake-arg=-DCUDAToolkit_ROOT="$OUT/cuda"
for b in "$OUT"/pair/build-*/strata; do echo "$b: $("$b" --geometry)"; done
