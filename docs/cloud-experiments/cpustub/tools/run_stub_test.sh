#!/bin/sh
# Build and run one of the engine's wrapped-CUDA policy tests (split_lend_complement_test's pattern) on a machine
# with no CUDA toolkit: the real expert_source.cpp and its dependencies are compiled against host-only stub
# headers, and the test's own __wrap_ functions replace the device calls at the link.
# usage: run_stub_test.sh ENGINE_DIR TEST_CPP OUT_DIR
set -eu
ENGINE=$1; TEST=$2; OUT=$3
STUB=$(cd "$(dirname "$0")/.." && pwd)/stub
mkdir -p "$OUT"
CXX="g++ -std=c++20 -O1 -g -I $STUB -I $ENGINE/include"
for s in core/expert_source.cpp core/expert_cache.cpp core/remote_experts.cpp core/conversation_memory.cpp \
         platform/memory.cpp kernels/cpu/expert_layout.cpp; do
  $CXX -c "$ENGINE/src/$s" -o "$OUT/$(basename "$s" .cpp).o"
done
$CXX -x c++ -fpermissive -w -c "$ENGINE/src/core/pinned.cu" -o "$OUT/pinned.o"
$CXX -mavx2 -mfma -mf16c -c "$ENGINE/src/kernels/cpu/pool.cpp" -o "$OUT/pool.o"
$CXX -c "$STUB/cuda_stub.cpp" -o "$OUT/cuda_stub.o"
$CXX -c "$TEST" -o "$OUT/test.o"
W=""
for f in cudaMalloc cudaFree cudaMemset cudaMemcpy cudaMemcpyAsync cudaStreamSynchronize cudaDeviceSynchronize \
         cudaGetLastError cudaGetDevice cudaSetDevice cudaMemGetInfo cudaHostAlloc cudaFreeHost; do
  W="$W -Wl,--wrap=$f"
done
g++ "$OUT"/test.o "$OUT"/expert_source.o "$OUT"/expert_cache.o "$OUT"/remote_experts.o "$OUT"/conversation_memory.o \
    "$OUT"/memory.o "$OUT"/expert_layout.o "$OUT"/pinned.o "$OUT"/pool.o "$OUT"/cuda_stub.o $W \
    -Wl,--unresolved-symbols=ignore-all -lpthread -o "$OUT/test"
CUDA_VISIBLE_DEVICES=-1 "$OUT/test"
