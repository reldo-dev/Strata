// --kv-pool (#8908): the real KvPoolManager (src/core/kv_pool.cpp) and the real VMM ranges (src/core/vmm.cpp) on a
// CPU-only PC.  Who frees each slab bundle, VMM chunk and VA range; the token and chunk budgets; rollback when an
// allocation fails at the first, a middle or the last step; zero-copy ownership transfer; the preemption victim
// choice; and a seeded random sequence of ensure / grow / release / transfer / reset / preempt calls with the
// invariants checked after every step.
//
// How it runs without a GPU (split_lend_complement_test's pattern):
//   - the CUDA runtime calls are wrapped at the link (-Wl,--wrap=cuda..., see the CMake registration or the shell
//     command in the header of the `main` below).  No libcudart is linked, so a call this file does not wrap fails
//     to link instead of reaching a real runtime.
//   - the driver's VMM entry points (cuMemCreate, cuMemMap, ...) are not linked symbols: vmm.cpp resolves them through
//     cudaGetDriverEntryPointByVersion.  That call is wrapped, and it hands back the fake driver functions below.
//   - the kernel launchers kv_pool.cpp calls (kv_stream_shared_*, in kv_stream.cu) and qsa_kv_resident_min()
//     (layer.cpp) are defined here, because those translation units are not part of this binary.
// The fake memory: pinned host memory is malloc'd (never touched unless a test writes it); its "device" alias is the
// same address plus a non-canonical offset, so host code that dereferences a device pointer faults.  cudaMalloc'd
// memory is malloc'd and bounds-checked.  A VMM VA range is a non-canonical number: nothing is behind it, and every
// memset into it is checked against the fake driver's map table (a write to an unmapped chunk is reported).
//
// Every allocation and every driver call can be made to fail: fk::arm(op, n) fails the n-th next call of `op`.
//
// `kv_pool_manager_test` with no argument runs the suites that must pass.  `kv_pool_manager_test known <name>` runs
// one check of a defect found in review: it exits 1 while the defect is there (registered with WILL_FAIL), and 0 once
// the code is fixed, which turns that ctest entry red so the registration gets updated.
#include "strata/core/kv_pool.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

// ================================================================================================================
// The fake device: registries, failure injection, driver-contract checks
// ================================================================================================================
namespace fk {

enum Op : int {
    HostAlloc, HostDevPtr, FreeHost, Malloc, Free, Memset, MemsetAsync, MemcpyAsync, StreamSync, DeviceSync,
    AddrReserve, AddrFree, MemCreate, MemRelease, MemMap, MemUnmap, MemSetAccess, kOps
};
const char* const kName[kOps] = {"cudaHostAlloc", "cudaHostGetDevicePointer", "cudaFreeHost", "cudaMalloc", "cudaFree",
                                 "cudaMemset", "cudaMemsetAsync", "cudaMemcpyAsync", "cudaStreamSynchronize",
                                 "cudaDeviceSynchronize", "cuMemAddressReserve", "cuMemAddressFree", "cuMemCreate",
                                 "cuMemRelease", "cuMemMap", "cuMemUnmap", "cuMemSetAccess"};

struct Inject {
    int64_t calls = 0;     // every call so far
    int64_t fail_at = 0;   // the call number that fails (0: none)
    bool sticky = false;   // and every call after it
    int64_t failed = 0;    // calls failed so far
};
Inject inj[kOps];

bool fail(Op o) {
    Inject& i = inj[o];
    ++i.calls;
    const bool f = i.fail_at > 0 && (i.calls == i.fail_at || (i.sticky && i.calls > i.fail_at));
    if (f) ++i.failed;
    return f;
}
/// Fail the n-th next call of `o` (n = 1: the very next one), and with `sticky` every call after it.
void arm(Op o, int64_t n = 1, bool sticky = false) {
    inj[o].fail_at = inj[o].calls + n;
    inj[o].sticky = sticky;
}
void disarm() {
    for (Inject& i : inj) { i.fail_at = 0; i.sticky = false; }
}
int64_t failed_total() {
    int64_t n = 0;
    for (const Inject& i : inj) n += i.failed;
    return n;
}

std::vector<std::string> bad;   // broken driver / runtime contracts (double free, write to unmapped VA, ...)
void violation(const std::string& s) {
    if (bad.size() < 64) bad.push_back(s);
}

constexpr uintptr_t kAlias = 0x4000000000000000ull;   // device alias of pinned host memory (non-canonical)
std::map<uintptr_t, size_t> host;                     // live cudaHostAlloc blocks
uint64_t host_allocs = 0, host_frees = 0;
std::map<uintptr_t, size_t> dev;                      // live cudaMalloc blocks
uint64_t dev_allocs = 0, dev_frees = 0;

uint64_t gran = 2ull << 20;
uintptr_t next_va = 0x2000000000000000ull;            // VMM address space (non-canonical: nothing behind it)
std::map<uintptr_t, size_t> va;                       // live reservations
struct Handle { size_t size = 0; bool released = false; int maps = 0; };
std::map<uint64_t, Handle> handles;
uint64_t next_handle = 0x1000;
struct Mapping { size_t size = 0; uint64_t handle = 0; bool access = false; };
std::map<uintptr_t, Mapping> maps;                    // VA start -> mapping
uint64_t creates = 0, releases = 0, n_maps = 0, n_unmaps = 0;

// the kernel launchers' calls (kv_stream.cu is not in this binary)
int64_t resets = 0, transfers = 0;
int64_t invalidates[strata::kernels::kKvSharedMaxOwners] = {};

const std::pair<const uintptr_t, size_t>* block_of(const std::map<uintptr_t, size_t>& m, uintptr_t p) {
    auto it = m.upper_bound(p);
    if (it == m.begin()) return nullptr;
    --it;
    return p < it->first + std::max<size_t>(it->second, 1) ? &*it : nullptr;
}
int64_t live_handles() {
    int64_t n = 0;
    for (const auto& [h, d] : handles) n += !d.released;
    return n;
}
uint64_t live_handle_bytes() {
    uint64_t n = 0;
    for (const auto& [h, d] : handles)
        if (!d.released) n += d.size;
    return n;
}
/// [p, p + n) is covered by mappings of live handles with access set.
bool covered(uintptr_t p, size_t n) {
    uintptr_t cur = p;
    const uintptr_t end = p + n;
    while (cur < end) {
        auto it = maps.upper_bound(cur);
        if (it == maps.begin()) return false;
        --it;
        if (cur >= it->first + it->second.size || !it->second.access) return false;
        auto h = handles.find(it->second.handle);
        if (h == handles.end() || h->second.released) return false;
        cur = it->first + it->second.size;
    }
    return true;
}
/// A device write of [p, p + n): a cudaMalloc block (done, bounds-checked) or VMM VA (checked, not done).
void device_write(void* p, const void* src, int v, size_t n, const char* what) {
    const uintptr_t a = (uintptr_t) p;
    if (const auto* b = block_of(dev, a)) {
        if (a + n > b->first + b->second) { violation(std::string(what) + ": past the end of a cudaMalloc block"); return; }
        if (src) std::memcpy(p, src, n);
        else std::memset(p, v, n);
        return;
    }
    if (const auto* r = block_of(va, a)) {
        if (a + n > r->first + r->second) { violation(std::string(what) + ": past the end of a VMM reservation"); return; }
        if (!covered(a, n)) violation(std::string(what) + ": write to an unmapped (or released) VMM chunk");
        return;
    }
    violation(std::string(what) + ": unknown device pointer");
}
bool clean(std::string& why) {
    if (!host.empty()) why += " host blocks live=" + std::to_string(host.size());
    if (!dev.empty()) why += " device blocks live=" + std::to_string(dev.size());
    if (!va.empty()) why += " VA ranges live=" + std::to_string(va.size());
    if (!maps.empty()) why += " mappings live=" + std::to_string(maps.size());
    if (live_handles() != 0) why += " VMM handles live=" + std::to_string(live_handles());
    if (host_allocs != host_frees) why += " cudaHostAlloc/cudaFreeHost " + std::to_string(host_allocs) + "/" + std::to_string(host_frees);
    if (dev_allocs != dev_frees) why += " cudaMalloc/cudaFree " + std::to_string(dev_allocs) + "/" + std::to_string(dev_frees);
    if (creates != releases) why += " cuMemCreate/cuMemRelease " + std::to_string(creates) + "/" + std::to_string(releases);
    if (n_maps != n_unmaps) why += " cuMemMap/cuMemUnmap " + std::to_string(n_maps) + "/" + std::to_string(n_unmaps);
    return why.empty();
}

// ---- the fake driver (handed out by the wrapped cudaGetDriverEntryPointByVersion)
CUresult f_cuDeviceGetAttribute(int* pi, CUdevice_attribute a, CUdevice) {
    *pi = a == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED ? 1 : 0;
    return CUDA_SUCCESS;
}
CUresult f_cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
    *g = (size_t) gran;
    return CUDA_SUCCESS;
}
CUresult f_cuMemAddressReserve(CUdeviceptr* p, size_t size, size_t, CUdeviceptr, unsigned long long) {
    if (fail(AddrReserve)) return CUDA_ERROR_OUT_OF_MEMORY;
    if (size == 0 || size % gran) violation("cuMemAddressReserve: size not a multiple of the granularity");
    *p = (CUdeviceptr) next_va;
    va[next_va] = size;
    next_va += size + 64 * gran;
    return CUDA_SUCCESS;
}
CUresult f_cuMemAddressFree(CUdeviceptr p, size_t size) {
    (void) fail(AddrFree);
    auto it = va.find((uintptr_t) p);
    if (it == va.end() || it->second != size) { violation("cuMemAddressFree: not a reservation"); return CUDA_ERROR_INVALID_VALUE; }
    auto m = maps.lower_bound((uintptr_t) p);
    if (m != maps.end() && m->first < (uintptr_t) p + size) violation("cuMemAddressFree: range still mapped");
    va.erase(it);
    return CUDA_SUCCESS;
}
CUresult f_cuMemCreate(CUmemGenericAllocationHandle* h, size_t size, const CUmemAllocationProp*, unsigned long long) {
    if (fail(MemCreate)) return CUDA_ERROR_OUT_OF_MEMORY;
    if (size == 0 || size % gran) violation("cuMemCreate: size not a multiple of the granularity");
    *h = next_handle++;
    handles[*h] = Handle{size, false, 0};
    ++creates;
    return CUDA_SUCCESS;
}
CUresult f_cuMemRelease(CUmemGenericAllocationHandle h) {
    (void) fail(MemRelease);
    auto it = handles.find(h);
    if (it == handles.end()) { violation("cuMemRelease: unknown handle"); return CUDA_ERROR_INVALID_VALUE; }
    if (it->second.released) { violation("cuMemRelease: handle released twice"); return CUDA_ERROR_INVALID_VALUE; }
    it->second.released = true;   // a mapped handle is legal to release (freed at its unmap); the checks catch it
    ++releases;
    return CUDA_SUCCESS;
}
CUresult f_cuMemMap(CUdeviceptr p, size_t size, size_t off, CUmemGenericAllocationHandle h, unsigned long long) {
    if (fail(MemMap)) return CUDA_ERROR_OUT_OF_MEMORY;
    auto hd = handles.find(h);
    if (hd == handles.end() || hd->second.released) { violation("cuMemMap: dead handle"); return CUDA_ERROR_INVALID_VALUE; }
    if (off != 0 || size != hd->second.size) { violation("cuMemMap: size differs from the handle's"); return CUDA_ERROR_INVALID_VALUE; }
    const auto* r = block_of(va, (uintptr_t) p);
    if (!r || (uintptr_t) p + size > r->first + r->second) { violation("cuMemMap: outside a reservation"); return CUDA_ERROR_INVALID_VALUE; }
    auto m = maps.upper_bound((uintptr_t) p);
    if (m != maps.begin()) {
        auto prev = std::prev(m);
        if (prev->first + prev->second.size > (uintptr_t) p) { violation("cuMemMap: range already mapped"); return CUDA_ERROR_INVALID_VALUE; }
    }
    if (m != maps.end() && m->first < (uintptr_t) p + size) { violation("cuMemMap: range already mapped"); return CUDA_ERROR_INVALID_VALUE; }
    maps[(uintptr_t) p] = Mapping{size, h, false};
    ++hd->second.maps;
    ++n_maps;
    return CUDA_SUCCESS;
}
CUresult f_cuMemUnmap(CUdeviceptr p, size_t size) {
    if (fail(MemUnmap)) return CUDA_ERROR_UNKNOWN;
    auto it = maps.find((uintptr_t) p);
    if (it == maps.end() || it->second.size != size) { violation("cuMemUnmap: not a mapping"); return CUDA_ERROR_INVALID_VALUE; }
    auto hd = handles.find(it->second.handle);
    if (hd != handles.end()) --hd->second.maps;
    maps.erase(it);
    ++n_unmaps;
    return CUDA_SUCCESS;
}
CUresult f_cuMemSetAccess(CUdeviceptr p, size_t size, const CUmemAccessDesc*, size_t) {
    if (fail(MemSetAccess)) return CUDA_ERROR_OUT_OF_MEMORY;
    uintptr_t cur = (uintptr_t) p;
    const uintptr_t end = cur + size;
    while (cur < end) {
        auto it = maps.upper_bound(cur);
        if (it == maps.begin()) { violation("cuMemSetAccess: unmapped range"); return CUDA_ERROR_INVALID_VALUE; }
        --it;
        if (cur >= it->first + it->second.size) { violation("cuMemSetAccess: unmapped range"); return CUDA_ERROR_INVALID_VALUE; }
        it->second.access = true;
        cur = it->first + it->second.size;
    }
    return CUDA_SUCCESS;
}

void* entry_point(const char* sym) {
    static const std::map<std::string, void*> table = {
        {"cuDeviceGetAttribute", (void*) &f_cuDeviceGetAttribute},
        {"cuMemGetAllocationGranularity", (void*) &f_cuMemGetAllocationGranularity},
        {"cuMemAddressReserve", (void*) &f_cuMemAddressReserve},
        {"cuMemAddressFree", (void*) &f_cuMemAddressFree},
        {"cuMemCreate", (void*) &f_cuMemCreate},
        {"cuMemRelease", (void*) &f_cuMemRelease},
        {"cuMemMap", (void*) &f_cuMemMap},
        {"cuMemUnmap", (void*) &f_cuMemUnmap},
        {"cuMemSetAccess", (void*) &f_cuMemSetAccess},
    };
    auto it = table.find(sym);
    return it == table.end() ? nullptr : it->second;
}

}  // namespace fk

// ---- the wrapped runtime calls
extern "C" {
cudaError_t __wrap_cudaGetDriverEntryPointByVersion(const char* sym, void** fp, unsigned int, unsigned long long,
                                                    cudaDriverEntryPointQueryResult* q) {
    *fp = fk::entry_point(sym);
    if (q) *q = *fp ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
    return *fp ? cudaSuccess : cudaErrorSymbolNotFound;
}
cudaError_t __wrap_cudaGetDriverEntryPoint(const char* sym, void** fp, unsigned long long,
                                           cudaDriverEntryPointQueryResult* q) {
    return __wrap_cudaGetDriverEntryPointByVersion(sym, fp, 12000, 0, q);
}
cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t __wrap_cudaGetLastError(void) { return cudaSuccess; }
cudaError_t __wrap_cudaDeviceSynchronize(void) { return fk::fail(fk::DeviceSync) ? cudaErrorUnknown : cudaSuccess; }
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return fk::fail(fk::StreamSync) ? cudaErrorUnknown : cudaSuccess; }
cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned) {
    *p = nullptr;   // (a failed cudaHostAlloc leaves no pointer)
    if (fk::fail(fk::HostAlloc)) return cudaErrorMemoryAllocation;
    *p = std::malloc(n);
    if (!*p) return cudaErrorMemoryAllocation;
    fk::host[(uintptr_t) *p] = n;
    ++fk::host_allocs;
    return cudaSuccess;
}
cudaError_t __wrap_cudaHostGetDevicePointer(void** d, void* h, unsigned) {
    if (fk::fail(fk::HostDevPtr)) return cudaErrorInvalidValue;
    if (!fk::block_of(fk::host, (uintptr_t) h)) { fk::violation("cudaHostGetDevicePointer: not pinned memory"); return cudaErrorInvalidValue; }
    *d = (void*) ((uintptr_t) h + fk::kAlias);
    return cudaSuccess;
}
cudaError_t __wrap_cudaFreeHost(void* p) {
    (void) fk::fail(fk::FreeHost);
    auto it = fk::host.find((uintptr_t) p);
    if (it == fk::host.end()) { fk::violation("cudaFreeHost: not a live pinned block (double free?)"); return cudaErrorInvalidValue; }
    fk::host.erase(it);
    ++fk::host_frees;
    std::free(p);
    return cudaSuccess;
}
cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
    *p = nullptr;
    if (fk::fail(fk::Malloc)) return cudaErrorMemoryAllocation;
    *p = std::malloc(std::max<size_t>(n, 1));
    if (!*p) return cudaErrorMemoryAllocation;
    fk::dev[(uintptr_t) *p] = n;
    ++fk::dev_allocs;
    return cudaSuccess;
}
cudaError_t __wrap_cudaFree(void* p) {
    (void) fk::fail(fk::Free);
    if (p == nullptr) return cudaSuccess;
    auto it = fk::dev.find((uintptr_t) p);
    if (it == fk::dev.end()) { fk::violation("cudaFree: not a live device block (double free?)"); return cudaErrorInvalidValue; }
    fk::dev.erase(it);
    ++fk::dev_frees;
    std::free(p);
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) {
    if (fk::fail(fk::Memset)) return cudaErrorUnknown;
    fk::device_write(d, nullptr, v, n, "cudaMemset");
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) {
    if (fk::fail(fk::MemsetAsync)) return cudaErrorUnknown;
    fk::device_write(d, nullptr, v, n, "cudaMemsetAsync");
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
    if (fk::fail(fk::MemcpyAsync)) return cudaErrorUnknown;
    fk::device_write(d, s, 0, n, "cudaMemcpyAsync");
    return cudaSuccess;
}
}  // extern "C"

// ---- what kv_pool.cpp calls in translation units this binary leaves out
namespace strata::kernels {
void kv_stream_shared_reset(const SharedKvStreamMap&, void*) { ++fk::resets; }
void kv_stream_shared_invalidate_owner(const SharedKvStreamMap&, int owner, void*) {
    if (owner >= 0 && owner < kKvSharedMaxOwners) ++fk::invalidates[owner];
}
void kv_stream_shared_transfer_owner(const SharedKvStreamMap&, int, int, int64_t, void*) { ++fk::transfers; }
KvStreamCounters kv_stream_shared_counters(const SharedKvStreamMap&) { return {}; }
}  // namespace strata::kernels
namespace strata::core {
int64_t qsa_kv_resident_min() { return 4096; }   // layer.cpp's CUDA value (STRATA_KV_RESIDENT_MIN unset)
}  // namespace strata::core

// ================================================================================================================
// The harness
// ================================================================================================================
namespace {

using strata::core::KvPoolConfig;
using strata::core::KvPoolManager;
using strata::core::ModelGeometry;
using strata::kernels::KvHostSlab;

int g_fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fails; } } while (0)
#define CHECKM(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); ++g_fails; } } while (0)

/// Qwen3.6-35B-A3B (include/strata/core/geometries/q4_lite.hpp): 40 layers, 10 QSA + 30 GDN, 2 K/V heads of 256.
ModelGeometry ref_geometry() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    return g;
}
/// A small shape for the random sequences: 2 QSA layers with one K/V head of 64 (slab bundles of tens of KiB), an
/// indexer key of 4096 floats (one 2 MiB VMM chunk per 512 tokens, so the VMM ranges grow chunk by chunk), 6 GDN layers.
ModelGeometry small_geometry() {
    ModelGeometry g;
    g.n_embd = 256;
    g.n_layers = 8;
    g.n_head = 4;
    g.n_head_kv = 1;
    g.head_dim = 64;
    g.n_rot = 32;
    g.idx_q_heads = 1;
    g.idx_key_dim = 4096;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    return g;
}

struct OwnerSnap {
    int64_t slabs = 0, idx = 0;
    bool gdn = false;
    bool operator==(const OwnerSnap& o) const { return slabs == o.slabs && idx == o.idx && gdn == o.gdn; }
};

struct Harness {
    KvPoolManager mgr;
    ModelGeometry g;
    KvPoolConfig cfg;
    int owners = 0;
    int64_t nq = 0;
    std::vector<std::vector<strata::core::QsaState>> qs;            // [owner][qsa layer], attached
    std::vector<std::unique_ptr<strata::core::SessionState>> ss;    // [owner], attached
    std::vector<int32_t> page_tables;                               // dummy fixed page-table addresses
    // derived from the public interface
    int n_runs = 0;
    uint64_t bsz[4] = {};
    uint64_t bundle_bytes = 0;
    int64_t slab_tokens = 0, slab_blocks = 0, max_slabs = 0;
    std::string err;

    bool init(const ModelGeometry& geo, const KvPoolConfig& c) {
        g = geo;
        cfg = c;
        err.clear();
        if (!mgr.init(g, cfg, err)) return false;
        owners = cfg.max_owners;
        nq = mgr.n_qsa();
        slab_tokens = mgr.stats().slab_tokens;
        slab_blocks = mgr.slab_blocks();
        max_slabs = mgr.max_slabs_per_owner();
        bundle_bytes = mgr.stats().budget_host_bytes / (uint64_t) mgr.stats().budget_slabs;
        page_tables.assign((size_t) owners, 0);
        qs.assign((size_t) owners, std::vector<strata::core::QsaState>((size_t) nq));
        ss.clear();
        for (int ow = 0; ow < owners; ++ow) {
            ss.push_back(std::make_unique<strata::core::SessionState>());
            for (int64_t qi = 0; qi < nq; ++qi) {
                auto& st = qs[(size_t) ow][(size_t) qi];
                st.page_table = &page_tables[(size_t) ow];
                std::string e;
                if (!mgr.attach_qsa(ow, (int) qi, st, e)) { err = e; return false; }
            }
            std::string e;
            if (!mgr.attach_gdn(ow, *ss.back(), e)) { err = e; return false; }
        }
        // the per-block run sizes, probed: one slab on owner 0, then the largest byte count a 1-block span accepts
        std::string e;
        if (!mgr.ensure_owner(0, 1, e)) { err = "probe ensure: " + e; return false; }
        n_runs = 0;
        for (int r = 0; r < 4; ++r) {
            std::vector<KvPoolManager::HostKvSpan> sp;
            if (!mgr.owner_host_kv_spans(0, 0, 1, r, 1, sp)) break;
            uint64_t lo = 1, hi = 1ull << 30;
            while (lo < hi) {
                const uint64_t mid = (lo + hi + 1) / 2;
                sp.clear();
                if (mgr.owner_host_kv_spans(0, 0, 1, r, (size_t) mid, sp)) lo = mid; else hi = mid - 1;
            }
            bsz[r] = lo;
            ++n_runs;
        }
        mgr.release_owner(0);
        return true;
    }
    OwnerSnap snap(int ow) const { return {mgr.host_slabs_mapped(ow), mgr.idx_chunks_mapped(ow), mgr.gdn_mapped(ow)}; }
    bool empty(int ow) const { return snap(ow) == OwnerSnap{}; }
    int64_t vmm_of(int ow) const {
        return (mgr.gdn_mapped(ow) ? mgr.gdn_vmm_chunks() : 0) + mgr.idx_chunks_mapped(ow) * nq;
    }
    /// The host address of slab `si`'s run `r` on layer `qi` of owner `ow` (nullptr: not mapped).
    uint8_t* slab_ptr(int ow, int64_t qi, int r, int64_t si) const {
        std::vector<KvPoolManager::HostKvSpan> sp;
        const int64_t nb = (si + 1) * slab_blocks;
        if (!mgr.owner_host_kv_spans(ow, (int) qi, nb, r, (size_t) ((uint64_t) nb * bsz[r]), sp)) return nullptr;
        return (size_t) si < sp.size() ? sp[(size_t) si].ptr : nullptr;
    }
    const KvHostSlab* device_table(int ow, int64_t qi) const {
        const auto* m = mgr.shared_map((int) qi);
        return m ? m->owner_slabs[ow] : nullptr;
    }

    /// Every invariant the manager must keep, recomputed from the public interface and the fake device.
    /// `strict_table`: also require the device slab table to hold nothing past the owner's slabs (finding F1).
    int check(const char* where, bool strict_table = false) const {
        int n = 0;
        auto bad = [&](const std::string& s) {
            if (n < 8) std::fprintf(stderr, "  invariant (%s): %s\n", where, s.c_str());
            ++n;
        };
        const auto st = mgr.stats();
        int64_t sum_slabs = 0, sum_vmm = 0;
        std::set<uintptr_t> bundles;
        for (int ow = 0; ow < owners; ++ow) {
            const int64_t s = mgr.host_slabs_mapped(ow);
            sum_slabs += s;
            sum_vmm += vmm_of(ow);
            if (s < 0 || s > max_slabs) bad("owner " + std::to_string(ow) + " slab count out of range");
            for (int64_t qi = 0; qi < nq && s > 0; ++qi) {
                const KvHostSlab* t = device_table(ow, qi);
                for (int r = 0; r < n_runs; ++r) {
                    std::vector<KvPoolManager::HostKvSpan> sp;
                    const int64_t nb = s * slab_blocks;
                    if (!mgr.owner_host_kv_spans(ow, (int) qi, nb, r, (size_t) ((uint64_t) nb * bsz[r]), sp) ||
                        (int64_t) sp.size() != s) {
                        bad("owner " + std::to_string(ow) + " spans do not cover its slabs");
                        continue;
                    }
                    for (int64_t si = 0; si < s; ++si) {
                        if (sp[(size_t) si].len != (size_t) ((uint64_t) slab_blocks * bsz[r])) bad("span length");
                        if (qi == 0 && r == 0) {
                            const uintptr_t b = (uintptr_t) sp[(size_t) si].ptr;
                            auto h = fk::host.find(b);
                            if (h == fk::host.end()) bad("owner " + std::to_string(ow) + " slab " + std::to_string(si) + " is not live pinned memory");
                            else if (h->second != bundle_bytes) bad("slab bundle size");
                            if (!bundles.insert(b).second) bad("a slab bundle is held twice (owner " + std::to_string(ow) + ")");
                        }
                        // the device table entry the kernels read: the device alias of the same bytes
                        if (!fk::block_of(fk::dev, (uintptr_t) t)) { bad("device slab table is not device memory"); break; }
                        if ((uintptr_t) t[si].p[r] != (uintptr_t) sp[(size_t) si].ptr + fk::kAlias)
                            bad("owner " + std::to_string(ow) + " device slab table entry " + std::to_string(si) + " differs from its host bundle");
                    }
                }
            }
            if (s < max_slabs) {   // nothing past the last slab
                std::vector<KvPoolManager::HostKvSpan> sp;
                const int64_t nb = (s + 1) * slab_blocks;
                if (mgr.owner_host_kv_spans(ow, 0, nb, 0, (size_t) ((uint64_t) nb * bsz[0]), sp)) bad("a span past the owner's slabs");
            }
            if (strict_table) {
                for (int64_t qi = 0; qi < nq; ++qi) {
                    const KvHostSlab* t = device_table(ow, qi);
                    for (int64_t si = s; si < max_slabs; ++si)
                        for (int r = 0; r < 4; ++r)
                            if (t[si].p[r] != nullptr) {
                                const uintptr_t h = (uintptr_t) t[si].p[r] - fk::kAlias;
                                bad("owner " + std::to_string(ow) + " device slab table entry " + std::to_string(si) +
                                    " still points at " + (fk::block_of(fk::host, h) ? "another owner's live bundle" : "freed pinned memory"));
                                si = max_slabs;
                                qi = nq;
                                break;
                            }
                }
            }
            // VMM: the GDN block and each layer's idx_pooled chunks [0, idx) are mapped, readable, writable; nothing else
            const uintptr_t gb = (uintptr_t) ss[(size_t) ow]->gdn_state;
            if (mgr.gdn_vmm_bytes() > 0) {
                auto m = fk::maps.find(gb);
                if (mgr.gdn_mapped(ow) != (m != fk::maps.end())) bad("owner " + std::to_string(ow) + " GDN mapping differs from gdn_mapped()");
                if (m != fk::maps.end() && (m->second.size != mgr.gdn_vmm_bytes() || !m->second.access)) bad("GDN mapping size / access");
            }
            for (int64_t qi = 0; qi < nq; ++qi) {
                const uintptr_t base = (uintptr_t) qs[(size_t) ow][(size_t) qi].idx_pooled;
                auto r = fk::va.find(base);
                if (r == fk::va.end()) { bad("idx_pooled VA is not a reservation"); continue; }
                const int64_t chunks = (int64_t) (r->second / fk::gran);
                const int64_t want = mgr.idx_chunks_mapped(ow);
                for (int64_t c = 0; c < chunks; ++c) {
                    auto m = fk::maps.find(base + (uintptr_t) c * fk::gran);
                    const bool mapped = m != fk::maps.end();
                    if (mapped != (c < want)) {
                        bad("owner " + std::to_string(ow) + " layer " + std::to_string(qi) + " idx chunk " + std::to_string(c) +
                            (mapped ? " mapped past idx_chunks_mapped()" : " not mapped"));
                        break;
                    }
                    if (mapped && !m->second.access) bad("idx chunk without access");
                }
            }
        }
        if (st.used_slabs != sum_slabs) bad("stats().used_slabs " + std::to_string(st.used_slabs) + " != recomputed " + std::to_string(sum_slabs));
        if (sum_slabs > st.budget_slabs) bad("slabs held over the budget");
        if (st.used_vmm_chunks != sum_vmm) bad("stats().used_vmm_chunks " + std::to_string(st.used_vmm_chunks) + " != recomputed " + std::to_string(sum_vmm));
        if (sum_vmm > st.budget_vmm_chunks) bad("VMM chunks held over the budget");
        if ((int64_t) fk::host.size() != sum_slabs + 1) bad("live pinned blocks " + std::to_string(fk::host.size()) + " != slabs + overflow flag " + std::to_string(sum_slabs + 1));
        if ((int64_t) (fk::live_handle_bytes() / fk::gran) != sum_vmm) bad("live VMM handle chunks " + std::to_string(fk::live_handle_bytes() / fk::gran) + " != recomputed " + std::to_string(sum_vmm));
        for (const auto& [h, d] : fk::handles) {
            if (!d.released && d.maps != 1) { bad("a live VMM handle is mapped " + std::to_string(d.maps) + " times (leak)"); break; }
            if (d.released && d.maps != 0) { bad("a released VMM handle is still mapped"); break; }
        }
        for (const std::string& s : fk::bad) bad("driver contract: " + s);
        return n;
    }
};

bool clean_after(const char* where) {
    std::string why;
    const bool ok = fk::clean(why) && fk::bad.empty();
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: not clean after shutdown:%s\n", where, why.c_str());
        for (const auto& s : fk::bad) std::fprintf(stderr, "  driver contract: %s\n", s.c_str());
        ++g_fails;
    }
    fk::bad.clear();
    return ok;
}

KvPoolConfig ref_config(int64_t budget_tokens, int owners = 3) {
    KvPoolConfig c;
    c.enabled = true;
    c.max_cells = 65536;
    c.budget_tokens = budget_tokens;
    c.kv_resident_cells = 16384;
    c.max_owners = owners;
    c.kv_format = strata::kernels::kKvHybrid;   // --kv k8v4
    return c;
}
KvPoolConfig small_config(int64_t budget_tokens, int owners, int fmt = strata::kernels::kKvHybrid) {
    KvPoolConfig c;
    c.enabled = true;
    c.max_cells = 8192;
    c.budget_tokens = budget_tokens;
    c.kv_resident_cells = 4096;
    c.max_owners = owners;
    c.kv_format = fmt;
    c.slab_tokens = 256;
    return c;
}

/// A tag per slab (layer 0, run 0, first 8 bytes), written straight through the host span as the snapshot code does.
void write_tag(const Harness& h, int ow, int64_t si, uint64_t tag) {
    uint8_t* p = h.slab_ptr(ow, 0, 0, si);
    if (p) std::memcpy(p, &tag, sizeof tag);
}
uint64_t read_tag(const Harness& h, int ow, int64_t si) {
    // through copy_owner_host_kv_out, the snapshot's other path
    const int64_t nb = si * h.slab_blocks + 1;
    std::vector<uint8_t> buf((size_t) ((uint64_t) nb * h.bsz[0]));
    if (!h.mgr.copy_owner_host_kv_out(ow, 0, nb, 0, buf.data(), buf.size())) return ~0ull;
    uint64_t t = 0;
    std::memcpy(&t, buf.data() + (size_t) ((uint64_t) si * h.slab_blocks * h.bsz[0]), sizeof t);
    return t;
}

// ================================================================================================================
// The suites that must pass
// ================================================================================================================

/// The reference configuration: one 8 GB card, --batch 2 (3 owners), --max-context 65536, --kv k8v4,
/// --kv-resident 16384; conversations of 16K, 19K and 42K admitted with `n + 16` tokens (generate.cpp's base_need).
void suite_reference() {
    std::printf("== reference configuration (q4_lite, 3 owners, max 65536, resident 16384, k8v4)\n");
    for (const int64_t budget : {65536ll, 131072ll}) {
        Harness h;
        CHECKM(h.init(ref_geometry(), ref_config(budget)), "%s", h.err.c_str());
        const auto st = h.mgr.stats();
        std::printf("   --kv-pool-tokens %lld: %lld slabs of %lld tokens, bundle %.2f MiB (%.3f GiB max pinned), VMM budget %lld chunks "
                    "(%.0f MiB), GDN %lld chunks per owner, shared resident %.1f MiB\n",
                    (long long) budget, (long long) st.budget_slabs, (long long) st.slab_tokens, h.bundle_bytes / 1048576.0,
                    st.budget_host_bytes / 1073741824.0, (long long) st.budget_vmm_chunks, st.budget_vram_vmm_bytes / 1048576.0,
                    (long long) h.mgr.gdn_vmm_chunks(), st.shared_resident_vram_bytes / 1048576.0);
        CHECK(h.mgr.gdn_vmm_chunks() == 32);
        CHECK(h.bundle_bytes == 16711680ull);   // 2,048 tokens x 10 layers x 816 B
        CHECK(h.n_runs == 3);
        CHECK(h.check("reference init") == 0);
        // per-conversation need at admission (n + 16), through compute_need on an empty owner
        for (const int64_t n : {16384ll, 19456ll, 42000ll, 65520ll}) {
            const auto need = h.mgr.compute_need(1, n + 16);
            std::printf("     conversation %6lld: %2lld slabs, %3lld VMM chunks (GDN %lld + idx %lld x %lld layers)\n",
                        (long long) n, (long long) need.extra_slabs, (long long) need.extra_vmm_chunks,
                        (long long) h.mgr.gdn_vmm_chunks(), (long long) need.target_idx_chunks_per_layer, (long long) h.nq);
        }
        // admission as generate.cpp does it: owner 0 takes the prompt, then hands it to the slot without a copy
        std::string e;
        auto admit = [&](int slot_owner, int64_t n) -> bool {
            if (!h.mgr.can_fit(0, n + 16)) return false;
            if (!h.mgr.ensure_owner(0, n + 16, e)) return false;
            return h.mgr.transfer_owner(0, slot_owner, n, e);
        };
        if (budget == 65536) {
            CHECK(st.budget_slabs == 32 && st.budget_vmm_chunks == 114);
            CHECK(admit(1, 42000));
            CHECK(admit(2, 19456));
            const auto s2 = h.mgr.stats();
            std::printf("     42K + 19K held: %lld / %lld slabs, %lld / %lld VMM chunks\n", (long long) s2.used_slabs,
                        (long long) s2.budget_slabs, (long long) s2.used_vmm_chunks, (long long) s2.budget_vmm_chunks);
            CHECK(h.check("42K+19K") == 0);
            // the 42K conversation's reply: how far it can grow before the 19K one must go
            int64_t lo = 42000, hi = 65536;
            while (lo < hi) { const int64_t mid = (lo + hi + 1) / 2; if (h.mgr.can_fit(1, mid)) lo = mid; else hi = mid - 1; }
            std::printf("     the 42K conversation can grow to %lld tokens (%lld more) beside the 19K one\n", (long long) lo,
                        (long long) (lo - 42000));
            CHECK(lo == 45056);
            // owner 0 cannot take a third prompt while both slots hold theirs (needs the idle reclaim)
            CHECK(!h.mgr.can_fit(0, 16));
            // 42K + 42K never fits
            h.mgr.release_owner(2);
            CHECK(!h.mgr.can_fit(2, 42016));
            CHECK(h.check("after release") == 0);
            // 16K + 19K.  The admission maps n + 16 tokens on owner 0 and the transfer keeps n: for a prompt of a whole
            // number of slabs (16,384) the 9th slab is freed by the transfer and allocated again at the first decode step
            h.mgr.release_owner(1);
            const uint64_t a0 = fk::host_allocs, f0 = fk::host_frees;
            CHECK(admit(1, 16384));
            CHECK(h.mgr.host_slabs_mapped(1) == 8);
            CHECK(h.mgr.ensure_owner(1, 16384 + 2, e));   // generate.cpp's decode need: p + 2
            std::printf("     16K admission + first decode step: %llu slab allocations, %llu frees (9 slabs mapped, 1 of them twice)\n",
                        (unsigned long long) (fk::host_allocs - a0), (unsigned long long) (fk::host_frees - f0));
            CHECK(fk::host_allocs - a0 == 10 && fk::host_frees - f0 == 1);
            CHECK(admit(2, 19456));
            CHECK(h.check("16K+19K") == 0);
        } else {
            CHECK(st.budget_slabs == 64 && st.budget_vmm_chunks == 97);
            CHECK(admit(1, 16384));
            const bool second = admit(2, 19456);
            std::printf("     16K held, 19K admitted beside it: %s (VMM %lld + 52 > %lld)\n", second ? "yes" : "NO",
                        (long long) h.mgr.stats().used_vmm_chunks, (long long) h.mgr.stats().budget_vmm_chunks);
            CHECK(!second);   // finding F2: the larger token budget gives a smaller VMM budget (known-failure vmm-budget-shrinks)
            CHECK(h.check("131072 16K") == 0);
        }
        h.mgr.shutdown();
        clean_after("reference");
    }
}

/// init: budgets, rounding, refusals; and nothing leaks after a refusal.
void suite_init_edges() {
    std::printf("== init edges\n");
    auto tokens_of = [](const Harness& h) { return h.mgr.stats().budget_slabs * h.mgr.stats().slab_tokens; };
    {
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(0)));   // 0: the default, --max-context
        CHECK(tokens_of(h) == 65536);
    }
    clean_after("budget 0");
    for (const int64_t b : {1ll, 2047ll}) {
        Harness h;
        CHECK(!h.init(ref_geometry(), ref_config(b)));
        CHECK(h.err.find("at least one slab") != std::string::npos);
        CHECK(!h.mgr.initialized());
        clean_after("budget below one slab");
    }
    {
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(2048)));
        CHECK(h.mgr.stats().budget_slabs == 1);
        std::string e;
        CHECK(h.mgr.ensure_owner(0, 2048, e));
        CHECK(!h.mgr.ensure_owner(1, 1, e) && e == "kvpool full");
        CHECK(!h.mgr.can_ever_fit(2049));
        CHECK(h.check("budget 2048") == 0);
    }
    clean_after("budget 2048");
    {
        // a budget that is not a multiple of 2,048 tokens is rounded UP to whole slabs (finding F3: budget-rounds-up)
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(3000)));
        std::printf("   --kv-pool-tokens 3000 -> %lld slabs = %lld tokens\n", (long long) h.mgr.stats().budget_slabs, (long long) tokens_of(h));
        CHECK(h.mgr.stats().budget_slabs == 2);
    }
    clean_after("budget 3000");
    {
        KvPoolConfig c = ref_config(65536);
        c.kv_resident_cells = 65536;   // must be smaller than --max-context
        Harness h;
        CHECK(!h.init(ref_geometry(), c));
        c.kv_resident_cells = 0;
        CHECK(!h.init(ref_geometry(), c));
        c.kv_resident_cells = 1024;     // raised to the 4,096-cell floor: 1,024 pages, accepted
        CHECK(h.init(ref_geometry(), c));
        c.kv_resident_cells = 16384;
        c.max_owners = 0;
        CHECK(!h.init(ref_geometry(), c));
        c.max_owners = strata::kernels::kKvSharedMaxOwners + 1;
        CHECK(!h.init(ref_geometry(), c));
        c.max_owners = 3;
        c.kv_format = 7;
        CHECK(!h.init(ref_geometry(), c));
        CHECK(!h.mgr.initialized());
    }
    clean_after("refusals");
    {
        // STRATA_KV_POOL_VRAM_MIB (register: "cap the VMM VRAM budget"): it is a floor-limited setting, not a cap
        // below one full-context owner (GDN 32 + idx 50 = 82 chunks)
        setenv("STRATA_KV_POOL_VRAM_MIB", "100", 1);
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(65536)));
        std::printf("   STRATA_KV_POOL_VRAM_MIB=100 -> VMM budget %lld chunks (%.0f MiB)\n",
                    (long long) h.mgr.stats().budget_vmm_chunks, h.mgr.stats().budget_vram_vmm_bytes / 1048576.0);
        CHECK(h.mgr.stats().budget_vmm_chunks == 82);
        setenv("STRATA_KV_POOL_VRAM_MIB", "228", 1);
        CHECK(h.init(ref_geometry(), ref_config(131072)));
        CHECK(h.mgr.stats().budget_vmm_chunks == 114);   // the way back to 42K + 19K at --kv-pool-tokens 131072
        unsetenv("STRATA_KV_POOL_VRAM_MIB");
    }
    clean_after("STRATA_KV_POOL_VRAM_MIB");
    {
        // init twice, shutdown twice, and the destructor after a shutdown
        Harness h;
        CHECK(h.init(small_geometry(), small_config(2048, 3)));
        std::string e;
        CHECK(h.mgr.ensure_owner(1, 1000, e));
        CHECK(h.init(small_geometry(), small_config(4096, 2)));   // re-init frees the first pool
        CHECK(h.check("re-init") == 0);
        h.mgr.shutdown();
        h.mgr.shutdown();
    }
    clean_after("re-init");
    {
        // the destructor alone frees an owner's slabs, chunks and VA
        Harness h;
        CHECK(h.init(small_geometry(), small_config(4096, 4)));
        std::string e;
        // (owners 1..3: the auto VMM budget holds min(owners - 1, 4) GDN blocks, so owner 0 and every slot together
        // never fit; owner 0 hands its memory to a slot instead)
        for (int ow = 1; ow < 4; ++ow) CHECK(h.mgr.ensure_owner(ow, 900, e));
        CHECK(!h.mgr.can_fit(0, 900));
    }
    clean_after("destructor");
}

/// Owner ids out of range, need past the per-owner maximum.
void suite_bounds() {
    std::printf("== bounds\n");
    Harness h;
    CHECK(h.init(small_geometry(), small_config(20000, 3)));
    std::string e;
    for (const int bad : {-1, 3, 15, 16, 1000}) {
        CHECK(!h.mgr.ensure_owner(bad, 100, e));
        CHECK(h.mgr.release_owner(bad) == 0);
        CHECK(!h.mgr.transfer_owner(0, bad, 10, e));
        CHECK(!h.mgr.transfer_owner(bad, 0, 10, e));
        CHECK(h.mgr.host_slabs_mapped(bad) == 0 && !h.mgr.gdn_mapped(bad));
        CHECK(!h.mgr.consume_overflow_owner(bad));
        h.mgr.reset_owner_for_reuse(bad, 10);
        std::vector<KvPoolManager::HostKvSpan> sp;
        CHECK(!h.mgr.owner_host_kv_spans(bad, 0, 1, 0, 1, sp));
    }
    // more than --max-context: clamped to the per-owner maximum, and reported as done
    CHECK(h.mgr.ensure_owner(1, h.cfg.max_cells * 4, e));
    CHECK(h.mgr.host_slabs_mapped(1) == h.max_slabs);
    CHECK(h.mgr.ensure_owner(1, -5, e));   // clamped to 1: already held
    CHECK(h.mgr.transfer_owner(1, 1, 100, e));   // to itself: nothing moves
    CHECK(h.mgr.host_slabs_mapped(1) == h.max_slabs);
    CHECK(h.check("bounds") == 0);
    h.mgr.shutdown();
    clean_after("bounds");
}

/// Count the calls of each op a lambda makes.
template <class F> std::vector<int64_t> count_calls(F f) {
    std::vector<int64_t> before(fk::kOps), d(fk::kOps);
    for (int o = 0; o < fk::kOps; ++o) before[(size_t) o] = fk::inj[o].calls;
    f();
    for (int o = 0; o < fk::kOps; ++o) d[(size_t) o] = fk::inj[o].calls - before[(size_t) o];
    return d;
}

/// init fails at every allocation step: nothing leaks, and a second init works.
void suite_init_failures() {
    std::printf("== init failure sweep\n");
    const KvPoolConfig c = small_config(4096, 4);
    const auto d = count_calls([&] { KvPoolManager m; std::string e; CHECK(m.init(small_geometry(), c, e)); });
    clean_after("init count");
    int cases = 0;
    for (const fk::Op op : {fk::HostAlloc, fk::HostDevPtr, fk::Malloc, fk::AddrReserve}) {
        for (int64_t k = 1; k <= d[(size_t) op]; ++k) {
            {
                KvPoolManager m;
                std::string e;
                fk::arm(op, k);
                const bool ok = m.init(small_geometry(), c, e);
                fk::disarm();
                CHECKM(!ok, "%s call %lld failing did not fail init", fk::kName[op], (long long) k);
                CHECK(!m.initialized());
                std::string why;
                CHECKM(fk::clean(why), "%s call %lld: leak after a failed init:%s", fk::kName[op], (long long) k, why.c_str());
                CHECK(m.init(small_geometry(), c, e));
            }
            clean_after("init failure");
            ++cases;
        }
    }
    std::printf("   %d failure points (cudaHostAlloc %lld, cudaHostGetDevicePointer %lld, cudaMalloc %lld, cuMemAddressReserve %lld)\n",
                cases, (long long) d[fk::HostAlloc], (long long) d[fk::HostDevPtr], (long long) d[fk::Malloc], (long long) d[fk::AddrReserve]);
}

/// ensure_owner fails at every allocation step, from an empty owner and from a half-grown one: the owner is left as
/// it was, the accounting matches, and the same call then succeeds.
void suite_ensure_failures() {
    std::printf("== ensure_owner failure sweep\n");
    int cases = 0;
    for (const int fmt : {(int) strata::kernels::kKvHybrid, (int) strata::kernels::kKvInt8, (int) strata::kernels::kKvF16, (int) strata::kernels::kKvQ4}) {
        for (const int64_t start : {0ll, 700ll}) {
            const int64_t target = 2900;   // 12 slabs of 256 tokens, 6 idx chunks per layer
            auto setup = [&](Harness& h) {
                CHECK(h.init(small_geometry(), small_config(8192, 3, fmt)));
                std::string e;
                CHECK(h.mgr.ensure_owner(2, 1000, e));   // a bystander
                if (start > 0) CHECK(h.mgr.ensure_owner(1, start, e));
                write_tag(h, 2, 0, 0xB1B1);
            };
            std::vector<int64_t> d;
            {
                Harness h;
                setup(h);
                d = count_calls([&] { std::string e; CHECK(h.mgr.ensure_owner(1, target, e)); });
                CHECK(h.check("ensure count") == 0);
            }
            clean_after("ensure count");
            for (const fk::Op op : {fk::HostAlloc, fk::HostDevPtr, fk::MemCreate, fk::MemMap, fk::MemSetAccess, fk::MemcpyAsync, fk::StreamSync}) {
                for (int64_t k = 1; k <= d[(size_t) op]; ++k) {
                    {
                        Harness h;
                        setup(h);
                        const OwnerSnap before = h.snap(1), other = h.snap(2);
                        std::string e;
                        fk::arm(op, k);
                        const bool ok = h.mgr.ensure_owner(1, target, e);
                        fk::disarm();
                        CHECKM(!ok, "fmt %d start %lld: %s call %lld failing did not fail ensure_owner", fmt, (long long) start, fk::kName[op], (long long) k);
                        CHECKM(h.snap(1) == before, "fmt %d start %lld: %s call %lld: owner changed by a failed ensure", fmt, (long long) start, fk::kName[op], (long long) k);
                        CHECK(h.snap(2) == other && read_tag(h, 2, 0) == 0xB1B1);
                        CHECKM(h.check("after failed ensure") == 0, "fmt %d start %lld: %s call %lld", fmt, (long long) start, fk::kName[op], (long long) k);
                        CHECK(h.mgr.ensure_owner(1, target, e));
                        CHECK(h.check("retry") == 0);
                    }
                    clean_after("ensure failure");
                    ++cases;
                }
            }
        }
    }
    std::printf("   %d failure points, every one rolled back\n", cases);
}

/// transfer_owner fails at every step: both owners end empty (the documented fail_cleanup), the others are untouched,
/// nothing leaks.  A single failing cuMemUnmap is left to the known-failure checks (F6).
void suite_transfer_failures() {
    std::printf("== transfer_owner failure sweep\n");
    int cases = 0;
    auto setup = [](Harness& h) {
        CHECK(h.init(small_geometry(), small_config(8192, 4)));
        std::string e;
        CHECK(h.mgr.ensure_owner(0, 2600, e));   // the prompt on owner 0
        CHECK(h.mgr.ensure_owner(1, 900, e));    // the slot's old conversation (released by the transfer)
        CHECK(h.mgr.ensure_owner(3, 500, e));    // a bystander
        for (int64_t si = 0; si < h.mgr.host_slabs_mapped(0); ++si) write_tag(h, 0, si, 0xA000 + (uint64_t) si);
        write_tag(h, 3, 0, 0xC3C3);
    };
    for (const int64_t keep : {2600ll, 1000ll, 1ll}) {
        std::vector<int64_t> d;
        {
            Harness h;
            setup(h);
            const int64_t f_slabs = h.mgr.host_slabs_mapped(0);
            d = count_calls([&] { std::string e; CHECK(h.mgr.transfer_owner(0, 1, keep, e)); });
            const int64_t want = std::min<int64_t>(f_slabs, (keep + h.slab_tokens - 1) / h.slab_tokens);
            CHECK(h.mgr.host_slabs_mapped(1) == want && h.empty(0));
            for (int64_t si = 0; si < want; ++si) CHECK(read_tag(h, 1, si) == 0xA000 + (uint64_t) si);   // zero copy: the same bytes
            CHECK(h.check("transfer") == 0);
        }
        clean_after("transfer count");
        for (const fk::Op op : {fk::MemMap, fk::MemSetAccess, fk::MemcpyAsync, fk::StreamSync}) {
            for (int64_t k = 1; k <= d[(size_t) op]; ++k) {
                {
                    Harness h;
                    setup(h);
                    const OwnerSnap other = h.snap(3);
                    std::string e;
                    fk::arm(op, k);
                    const bool ok = h.mgr.transfer_owner(0, 1, keep, e);
                    fk::disarm();
                    CHECKM(!ok, "keep %lld: %s call %lld failing did not fail transfer_owner", (long long) keep, fk::kName[op], (long long) k);
                    CHECK(h.empty(0) && h.empty(1));
                    CHECK(h.snap(3) == other && read_tag(h, 3, 0) == 0xC3C3);
                    CHECKM(h.check("after failed transfer") == 0, "keep %lld: %s call %lld", (long long) keep, fk::kName[op], (long long) k);
                    CHECK(h.mgr.ensure_owner(0, 2600, e) && h.mgr.transfer_owner(0, 1, keep, e));
                    CHECK(h.check("transfer retry") == 0);
                }
                clean_after("transfer failure");
                ++cases;
            }
        }
    }
    std::printf("   %d failure points, both owners emptied, bystander intact, no leak\n", cases);
}

/// release_owner, reset_owner_for_reuse, overflow flags.
void suite_release_reuse() {
    std::printf("== release / reuse\n");
    Harness h;
    CHECK(h.init(small_geometry(), small_config(8192, 3)));
    std::string e;
    CHECK(h.mgr.ensure_owner(0, 3000, e));
    const int64_t s0 = h.mgr.host_slabs_mapped(0);
    for (int64_t si = 0; si < s0; ++si) write_tag(h, 0, si, 0x5000 + (uint64_t) si);
    // reuse for a shorter request: the excess goes, the rest stays, GDN stays, and growing back allocates only the excess
    const int64_t inv0 = fk::invalidates[0];
    h.mgr.reset_owner_for_reuse(0, 1000);
    CHECK(fk::invalidates[0] - inv0 == h.nq);   // the old conversation's resident blocks are dropped
    CHECK(h.mgr.host_slabs_mapped(0) == 4 && h.mgr.gdn_mapped(0));
    for (int64_t si = 0; si < 4; ++si) CHECK(read_tag(h, 0, si) == 0x5000 + (uint64_t) si);
    CHECK(h.check("reset") == 0);
    uint64_t a0 = fk::host_allocs;
    CHECK(h.mgr.ensure_owner(0, 1000, e));
    CHECK(fk::host_allocs == a0);   // nothing allocated: the kept slabs are reused
    CHECK(h.mgr.ensure_owner(0, 3000, e));
    CHECK(fk::host_allocs - a0 == (uint64_t) (s0 - 4));
    // keep more than held: nothing changes
    h.mgr.reset_owner_for_reuse(0, 8192);
    CHECK(h.mgr.host_slabs_mapped(0) == s0);
    // release: frees everything, returns the slab count, clears the overflow flag
    const int64_t freed = h.mgr.release_owner(0);
    CHECK(freed == s0 && h.empty(0));
    CHECK(h.mgr.release_owner(0) == 0);
    CHECK(h.check("release") == 0);
    // overflow flags: none set by the fake device
    CHECK(h.mgr.consume_overflow_mask() == 0u);
    const int64_t r0 = fk::resets;
    h.mgr.reset_all_resident();
    CHECK(fk::resets - r0 == h.nq);
    h.mgr.shutdown();
    clean_after("release/reuse");
}

/// Snapshot helpers: the K/V bytes in and out across slab boundaries, every format and run; refusal past the slabs;
/// a restore whose owner does not fit leaves it as it was.
void suite_snapshot_copy() {
    std::printf("== snapshot copy helpers\n");
    for (const int fmt : {(int) strata::kernels::kKvHybrid, (int) strata::kernels::kKvInt8, (int) strata::kernels::kKvF16, (int) strata::kernels::kKvQ4}) {
        Harness h;
        CHECK(h.init(small_geometry(), small_config(4096, 3, fmt)));
        std::string e;
        const int64_t tokens = 1500;   // 6 slabs, the last one partial
        CHECK(h.mgr.ensure_owner(1, tokens, e));
        const int64_t nb = tokens / 4;
        std::mt19937_64 rng(fmt);
        for (int64_t qi = 0; qi < h.nq; ++qi) {
            for (int r = 0; r < h.n_runs; ++r) {
                const size_t bytes = (size_t) ((uint64_t) nb * h.bsz[r]) - 7;   // not a whole block either
                std::vector<uint8_t> in(bytes), out(bytes, 0);
                for (auto& b : in) b = (uint8_t) rng();
                CHECK(h.mgr.copy_owner_host_kv_in(1, (int) qi, nb, r, in.data(), bytes));
                CHECK(h.mgr.copy_owner_host_kv_out(1, (int) qi, nb, r, out.data(), bytes));
                CHECK(in == out);
                // the spans the snapshot code copies through cover exactly the same bytes
                std::vector<KvPoolManager::HostKvSpan> sp;
                CHECK(h.mgr.owner_host_kv_spans(1, (int) qi, nb, r, bytes, sp));
                size_t total = 0, off = 0;
                bool same = true;
                for (const auto& s : sp) { same = same && std::memcmp(s.ptr, in.data() + off, s.len) == 0; off += s.len; total += s.len; }
                CHECK(total == bytes && same);
                // more bytes than the blocks hold, or blocks past the owner's slabs: refused
                CHECK(!h.mgr.copy_owner_host_kv_out(1, (int) qi, nb, r, out.data(), (size_t) ((uint64_t) nb * h.bsz[r]) + 1));
                const int64_t past = (h.mgr.host_slabs_mapped(1) + 1) * h.slab_blocks;
                std::vector<uint8_t> big((size_t) ((uint64_t) past * h.bsz[r]));
                CHECK(!h.mgr.copy_owner_host_kv_in(1, (int) qi, past, r, big.data(), big.size()));
            }
        }
        CHECK(!h.mgr.copy_owner_host_kv_out(1, 0, nb, 4, nullptr, 0));   // run index out of range
        // zero copy: the bytes move with the slabs
        std::vector<uint8_t> a((size_t) ((uint64_t) nb * h.bsz[0])), b(a.size());
        CHECK(h.mgr.copy_owner_host_kv_out(1, 1, nb, 0, a.data(), a.size()));
        CHECK(h.mgr.transfer_owner(1, 2, tokens, e));
        CHECK(h.mgr.copy_owner_host_kv_out(2, 1, nb, 0, b.data(), b.size()) && a == b);
        CHECK(!h.mgr.copy_owner_host_kv_out(1, 1, nb, 0, b.data(), b.size()));
        // a restore into an owner the budget no longer fits (conversation_kv_restore's ensure_owner first): refused,
        // the owner keeps what it had
        CHECK(h.mgr.ensure_owner(0, 1000, e));
        const OwnerSnap before = h.snap(0);
        CHECK(!h.mgr.ensure_owner(0, 4096, e) && e == "kvpool full");
        CHECK(h.snap(0) == before);
        CHECK(h.check("snapshot") == 0);
        h.mgr.shutdown();
        clean_after("snapshot");
    }
    {
        // copy_owner_host_kv_in is not all-or-nothing: the slabs before the first missing one are written before it
        // returns false (the snapshot restore collects spans first, so it does not use this path)
        Harness h;
        CHECK(h.init(small_geometry(), small_config(4096, 2)));
        std::string e;
        CHECK(h.mgr.ensure_owner(1, 256, e));   // one slab
        write_tag(h, 1, 0, 0x1111);
        const int64_t nb = 2 * h.slab_blocks;
        std::vector<uint8_t> src((size_t) ((uint64_t) nb * h.bsz[0]), 0xEE);
        CHECK(!h.mgr.copy_owner_host_kv_in(1, 0, nb, 0, src.data(), src.size()));
        CHECK(read_tag(h, 1, 0) == 0xEEEEEEEEEEEEEEEEull);   // current behaviour: the first slab was overwritten
        h.mgr.shutdown();
        clean_after("partial copy in");
    }
}

/// The victim choice (kv_pool_pick_victim) and a preemption run against the real pool.
void suite_preempt() {
    std::printf("== preemption\n");
    using strata::core::KvPoolPreemptCandidate;
    using strata::core::KvPoolPreemptPolicy;
    using strata::core::kv_pool_pick_victim;
    auto cand = [](int slot, uint64_t seq, int64_t cost, int64_t slabs, int64_t vmm, int pc, int64_t produced, bool grower) {
        KvPoolPreemptCandidate c;
        c.slot = slot; c.admit_seq = seq; c.recompute_cost = cost; c.slabs = slabs; c.vmm_chunks = vmm;
        c.preempt_count = pc; c.produced = produced; c.is_grower = grower;
        return c;
    };
    // the grower is the cheapest: it preempts itself
    auto d = kv_pool_pick_victim({cand(0, 1, 40000, 21, 62, 0, 10, false), cand(1, 2, 100, 10, 52, 0, 10, true)}, 1, 0,
                                 KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 1 && std::string(d.reason) == "cheapest");
    // the reference case: the 42K grower needs a slab, the 19K slot is cheaper (cached prefix): the 19K slot goes
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 500, true), cand(1, 2, 300, 10, 52, 0, 500, false)}, 1, 0,
                            KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 1);
    // aging: a request preempted max_preempts times is skipped while another can go
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 500, true), cand(1, 2, 300, 10, 52, 2, 500, false)}, 1, 0,
                            KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 0);
    // ... but when every candidate is guarded, newest-first picks a guarded one anyway: STRATA_KVPOOL_MAX_PREEMPTS is
    // not a bound on the preemptions of one request (header comment: "Fallback when every candidate is guarded")
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 2, 500, true), cand(1, 9, 300, 10, 52, 5, 500, false)}, 1, 0,
                            KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 1 && std::string(d.reason) == "fallback_lifo");
    {
        // repeated preemption of the same request: the 19K request is re-queued (new, higher admit_seq, count + 1)
        // while the 42K one keeps growing; count how often it is chosen in a row
        int64_t times = 0;
        for (int round = 0; round < 6; ++round) {
            const auto r = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 2000, true), cand(1, 2 + (uint64_t) round, 300, 10, 52, round, 100, false)},
                                               1, 0, KvPoolPreemptPolicy::cheapest, 64, 2);
            times += r.victim == 1;
        }
        std::printf("   the cheap request is preempted %lld times in 6 rounds with STRATA_KVPOOL_MAX_PREEMPTS=2 (resume guard 64)\n", (long long) times);
        CHECK(times == 2);   // then the grower goes itself
    }
    // MAX_PREEMPTS=0 turns aging off
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 500, true), cand(1, 2, 300, 10, 52, 9, 500, false)}, 1, 0,
                            KvPoolPreemptPolicy::cheapest, 0, 0);
    CHECK(d.victim == 1);
    // the resume guard: a just-resumed request (produced < guard) is skipped
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 500, true), cand(1, 2, 300, 10, 52, 1, 10, false)}, 1, 0,
                            KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 0);
    // lifo
    d = kv_pool_pick_victim({cand(0, 5, 1, 1, 1, 0, 0, false), cand(1, 3, 1, 1, 1, 0, 0, true)}, 1, 0, KvPoolPreemptPolicy::lifo, 64, 2);
    CHECK(d.victim == 0);
    // multi-victim: two cheap slots together cost less than the grower
    d = kv_pool_pick_victim({cand(0, 1, 30000, 4, 0, 0, 500, true), cand(1, 2, 100, 2, 0, 0, 500, false), cand(2, 3, 200, 2, 0, 0, 500, false)},
                            3, 0, KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 1 && std::string(d.reason) == "cheapest_multi");
    // a shortfall of 0 (ensure_owner failed for want of host RAM, not budget): the cheapest slot goes, even one that is
    // not the grower (finding F5; generate.cpp now passes kv_pool_preempt_shortfall, see suite_exhaustion)
    d = kv_pool_pick_victim({cand(0, 1, 42000, 22, 62, 0, 500, true), cand(1, 2, 300, 10, 52, 0, 500, false)}, 0, 0,
                            KvPoolPreemptPolicy::cheapest, 64, 2);
    CHECK(d.victim == 1);
    CHECK(kv_pool_pick_victim({}, 1, 0, KvPoolPreemptPolicy::cheapest, 64, 2).victim == -1);

    // on the pool: the reference pair, the 42K reply grows past 45,056 tokens and the 19K slot is preempted
    Harness h;
    CHECK(h.init(ref_geometry(), ref_config(65536)));
    std::string e;
    CHECK(h.mgr.ensure_owner(0, 42016, e) && h.mgr.transfer_owner(0, 1, 42000, e));
    CHECK(h.mgr.ensure_owner(0, 19472, e) && h.mgr.transfer_owner(0, 2, 19456, e));
    const int64_t grow_to = 45057;
    int preempted = 0;
    while (!h.mgr.ensure_owner(1, grow_to, e)) {
        CHECK(e == "kvpool full");
        const auto st = h.mgr.stats();
        const auto need = h.mgr.compute_need(1, grow_to);
        const int64_t short_slabs = std::max<int64_t>(0, need.extra_slabs - (st.budget_slabs - st.used_slabs));
        const int64_t short_vmm = std::max<int64_t>(0, need.extra_vmm_chunks - (st.budget_vmm_chunks - st.used_vmm_chunks));
        const auto r = kv_pool_pick_victim({cand(0, 1, 42000, h.mgr.host_slabs_mapped(1), h.vmm_of(1), 0, 3000, true),
                                            cand(1, 2, 300, h.mgr.host_slabs_mapped(2), h.vmm_of(2), 0, 3000, false)},
                                           short_slabs, short_vmm, KvPoolPreemptPolicy::cheapest, 64, 2);
        CHECK(r.victim == 1);
        CHECK(h.mgr.release_owner(r.victim + 1) == 10);
        h.mgr.record_preemption();
        if (++preempted > 2) break;
    }
    CHECK(preempted == 1 && h.mgr.host_slabs_mapped(1) == 23 && h.mgr.stats().preemptions == 1);
    CHECK(h.check("preempt") == 0);
    // under host-RAM pressure (every cudaHostAlloc fails) the pool reports the same "full" path to its caller
    fk::arm(fk::HostAlloc, 1, true);
    CHECK(!h.mgr.ensure_owner(1, 60000, e));
    fk::disarm();
    CHECK(h.mgr.host_slabs_mapped(1) == 23);
    CHECK(h.check("ram pressure") == 0);
    h.mgr.shutdown();
    clean_after("preempt");
}

/// Exhaustion must end a request, never the engine.  generate.cpp cannot run here; these check the two properties its
/// fixes rely on (exp/kv-pool-fix-engine):
/// - RESTORE <path> now calls ensure_owner(0, file tokens) before any device write and refuses (SERR memory) when
///   it fails.  That is safe only if a failed ensure_owner leaves the live owner 0 exactly as it was.
/// - Decode-time preemption takes its shortfall from kv_pool_preempt_shortfall: inside the budget (an allocation
///   failed) the shortfall is the whole remaining need, not 0.
void suite_exhaustion() {
    std::printf("== exhaustion (RESTORE pre-check, preemption shortfall)\n");
    using strata::core::KvPoolPreemptCandidate;
    using strata::core::KvPoolPreemptPolicy;
    using strata::core::kv_pool_pick_victim;
    using strata::core::kv_pool_preempt_shortfall;
    {
        // --batch 0 (one owner), --max-context 65536, --kv-pool-tokens 49152: the live session holds 12,000 tokens
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(49152, 1)));
        std::string e;
        CHECK(h.mgr.ensure_owner(0, 12016, e));
        const int64_t slabs0 = h.mgr.host_slabs_mapped(0);
        const int64_t idx0 = h.mgr.idx_chunks_mapped(0);
        CHECK(slabs0 == 6 && h.mgr.gdn_mapped(0));
        for (int64_t si = 0; si < slabs0; ++si) write_tag(h, 0, si, 0xC0DE0000ull + (uint64_t) si);
        auto live_intact = [&](const char* where) {
            bool ok = h.mgr.host_slabs_mapped(0) == slabs0 && h.mgr.idx_chunks_mapped(0) == idx0 && h.mgr.gdn_mapped(0);
            for (int64_t si = 0; ok && si < slabs0; ++si) ok = read_tag(h, 0, si) == 0xC0DE0000ull + (uint64_t) si;
            if (!ok) std::printf("   live session changed after %s\n", where);
            return ok && h.check(where) == 0;
        };
        // a session file of 60,000 tokens: longer than the pool (validation passes: it is inside --max-context)
        CHECK(!h.mgr.can_ever_fit(60000));
        CHECK(!h.mgr.ensure_owner(0, 60000, e) && e == "kvpool full");
        CHECK(live_intact("file longer than the pool"));
        // pinned RAM runs out at the second new slab of a 42,000-token file
        fk::arm(fk::HostAlloc, 2);
        CHECK(!h.mgr.ensure_owner(0, 42000, e) && e != "kvpool full");
        fk::disarm();
        CHECK(live_intact("cudaHostAlloc failure"));
        // VRAM for the index runs out (the first new cuMemCreate of the file's index rows)
        CHECK(h.mgr.compute_need(0, 42000).extra_vmm_chunks > 0);
        fk::arm(fk::MemCreate, 1);
        CHECK(!h.mgr.ensure_owner(0, 42000, e));
        fk::disarm();
        CHECK(live_intact("cuMemCreate failure"));
        // and a file that fits still goes in afterwards, the live cells kept
        CHECK(h.mgr.ensure_owner(0, 42000, e) && h.mgr.host_slabs_mapped(0) == 21);
        for (int64_t si = 0; si < slabs0; ++si) CHECK(read_tag(h, 0, si) == 0xC0DE0000ull + (uint64_t) si);
        CHECK(h.check("restore fits") == 0);
        h.mgr.shutdown();
        clean_after("restore pre-check");
    }
    {
        // the shortfall over the budget is what the old inline formula gave (the reference pair at 45,057 tokens)
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(65536)));
        std::string e;
        CHECK(h.mgr.ensure_owner(0, 42016, e) && h.mgr.transfer_owner(0, 1, 42000, e));
        CHECK(h.mgr.ensure_owner(0, 19472, e) && h.mgr.transfer_owner(0, 2, 19456, e));
        CHECK(!h.mgr.ensure_owner(1, 45057, e) && e == "kvpool full");
        auto st = h.mgr.stats();
        auto need = h.mgr.compute_need(1, 45057);
        auto s = kv_pool_preempt_shortfall(st, need);
        CHECK(!s.alloc_failed);
        CHECK(s.slabs == std::max<int64_t>(0, need.extra_slabs - (st.budget_slabs - st.used_slabs)));
        CHECK(s.vmm_chunks == std::max<int64_t>(0, need.extra_vmm_chunks - (st.budget_vmm_chunks - st.used_vmm_chunks)));
        CHECK(s.slabs + s.vmm_chunks > 0);
        // inside the budget, pinned RAM gone: the shortfall used to be 0 and is now the whole need
        CHECK(h.mgr.release_owner(2) == 10);
        CHECK(h.mgr.can_fit(1, 45057));
        fk::arm(fk::HostAlloc, 1, true);
        CHECK(!h.mgr.ensure_owner(1, 45057, e) && e != "kvpool full");
        fk::disarm();
        st = h.mgr.stats();
        need = h.mgr.compute_need(1, 45057);
        s = kv_pool_preempt_shortfall(st, need);
        CHECK(s.alloc_failed && s.slabs == need.extra_slabs && s.vmm_chunks == need.extra_vmm_chunks && s.slabs > 0);
        CHECK(h.check("shortfall") == 0);
        h.mgr.shutdown();
        clean_after("shortfall");
    }
    {
        // what the true shortfall changes in the choice: a cheap candidate that would give back nothing is no
        // longer taken for a grower that still needs a slab (synthetic: an active slot holds a slab in practice)
        auto cand = [](int slot, uint64_t seq, int64_t cost, int64_t slabs, int64_t vmm, bool grower) {
            KvPoolPreemptCandidate c;
            c.slot = slot; c.admit_seq = seq; c.recompute_cost = cost; c.slabs = slabs; c.vmm_chunks = vmm;
            c.produced = 500; c.is_grower = grower;
            return c;
        };
        const std::vector<KvPoolPreemptCandidate> cs = {cand(0, 1, 42000, 22, 62, true), cand(1, 2, 100, 0, 0, false),
                                                        cand(2, 3, 300, 10, 52, false)};
        CHECK(kv_pool_pick_victim(cs, 0, 0, KvPoolPreemptPolicy::cheapest, 64, 2).victim == 1);   // the old zero
        strata::core::KvPoolStats st;
        st.budget_slabs = 32; st.used_slabs = 31; st.budget_vmm_chunks = 114; st.used_vmm_chunks = 100;
        strata::core::KvPoolNeed need;
        need.extra_slabs = 1;
        const auto s = kv_pool_preempt_shortfall(st, need);
        CHECK(s.alloc_failed && s.slabs == 1 && s.vmm_chunks == 0);
        CHECK(kv_pool_pick_victim(cs, s.slabs, s.vmm_chunks, KvPoolPreemptPolicy::cheapest, 64, 2).victim == 2);
        need.extra_slabs = 2;   // over the budget by one: unchanged
        const auto s2 = kv_pool_preempt_shortfall(st, need);
        CHECK(!s2.alloc_failed && s2.slabs == 1 && s2.vmm_chunks == 0);
    }
}

/// The seeded random sequence.
int random_one(uint64_t seed, int steps, bool verbose) {
    std::mt19937_64 rng(seed);
    auto rnd = [&](int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); };
    const int owners = (int) std::vector<int>{1, 2, 3, 4, 6, 16}[(size_t) rnd(0, 5)];
    const int64_t budget = std::vector<int64_t>{256, 300, 1024, 3000, 4096, 8192, 20000, 65536}[(size_t) rnd(0, 7)];
    const int fmt = (int) rnd(0, 3);
    KvPoolConfig c = small_config(budget, owners, fmt);
    // a tight VMM budget now and then (at least one owner's GDN block + one idx chunk per layer: 7 + 2)
    if (rnd(0, 3) == 0) c.vmm_budget_chunks = rnd(9, 60);
    Harness h;
    if (!h.init(small_geometry(), c)) {
        std::fprintf(stderr, "seed %llu: init failed: %s\n", (unsigned long long) seed, h.err.c_str());
        return 1;
    }
    // the model of the bytes: a tag per slab per owner, moved by transfers
    std::vector<std::vector<uint64_t>> tags((size_t) owners);
    uint64_t next_tag = (seed << 20) | 1;
    auto retag = [&](int ow) {   // tag slabs the model does not know yet
        auto& t = tags[(size_t) ow];
        const int64_t s = h.mgr.host_slabs_mapped(ow);
        t.resize((size_t) s, 0);
        for (int64_t si = 0; si < s; ++si)
            if (t[(size_t) si] == 0) { t[(size_t) si] = next_tag++; write_tag(h, ow, si, t[(size_t) si]); }
    };
    int failures = 0;
    const fk::Op injectable[] = {fk::HostAlloc, fk::HostDevPtr, fk::MemCreate, fk::MemMap, fk::MemSetAccess, fk::MemcpyAsync, fk::StreamSync};
    int64_t injected = 0, op_count[8] = {};
    for (int step = 0; step < steps && failures == 0; ++step) {
        std::vector<OwnerSnap> before((size_t) owners);
        for (int ow = 0; ow < owners; ++ow) before[(size_t) ow] = h.snap(ow);
        const bool inject = rnd(0, 6) == 0;
        if (inject) fk::arm(injectable[rnd(0, 6)], rnd(1, 4));
        const int64_t fails0 = fk::failed_total();
        const int op = (int) rnd(0, 7);
        ++op_count[op];
        const int a = (int) rnd(0, owners - 1), b = (int) rnd(0, owners - 1);
        std::string e, what;
        std::vector<int> touched;
        auto expect = [&](bool ok, const std::string& m) {
            if (!ok) { std::fprintf(stderr, "seed %llu step %d (%s): %s\n", (unsigned long long) seed, step, what.c_str(), m.c_str()); ++failures; }
        };
        switch (op) {
        case 0:
        case 1: {   // ensure (any size) / grow (a little past what is held)
            const int64_t tok = op == 0 ? rnd(-10, c.max_cells + 3000) : h.mgr.mapped_tokens(a) + rnd(1, 3 * h.slab_tokens);
            what = "ensure " + std::to_string(a) + " " + std::to_string(tok);
            touched = {a};
            const bool fits = h.mgr.can_fit(a, tok);
            const bool ok = h.mgr.ensure_owner(a, tok, e, rnd(0, 1) == 1);
            const bool fired = fk::failed_total() != fails0;
            if (ok) {
                const int64_t toks = std::clamp<int64_t>(tok, 1, c.max_cells);
                expect(h.mgr.host_slabs_mapped(a) >= std::min<int64_t>(h.max_slabs, (toks + h.slab_tokens - 1) / h.slab_tokens), "too few slabs after ensure");
                expect(h.mgr.gdn_vmm_bytes() == 0 || h.mgr.gdn_mapped(a), "GDN not mapped after ensure");
                expect(fits, "ensure succeeded where can_fit said no");
                retag(a);
            } else {
                expect(h.snap(a) == before[(size_t) a], "a failed ensure changed the owner");
                expect(fired || (e == "kvpool full" && !fits), "ensure failed without a cause: " + e);
            }
            break;
        }
        case 2: {
            what = "release " + std::to_string(a);
            touched = {a};
            const int64_t freed = h.mgr.release_owner(a);
            expect(freed == before[(size_t) a].slabs && h.empty(a), "release");
            tags[(size_t) a].clear();
            break;
        }
        case 3: {
            const int64_t keep = rnd(1, h.mgr.mapped_tokens(a) + h.slab_tokens);
            what = "transfer " + std::to_string(a) + "->" + std::to_string(b) + " keep " + std::to_string(keep);
            touched = {a, b};
            const bool ok = h.mgr.transfer_owner(a, b, keep, e);
            if (a == b) { expect(ok && h.snap(a) == before[(size_t) a], "transfer to itself"); break; }
            if (ok) {
                const int64_t want = std::min<int64_t>(before[(size_t) a].slabs, (keep + h.slab_tokens - 1) / h.slab_tokens);
                expect(h.empty(a), "the source keeps something after a transfer");
                expect(h.mgr.host_slabs_mapped(b) == want, "transfer slab count");
                expect(h.mgr.gdn_mapped(b) == before[(size_t) a].gdn, "transfer GDN");
                expect(h.mgr.idx_chunks_mapped(b) <= before[(size_t) a].idx && (before[(size_t) a].idx == 0) == (h.mgr.idx_chunks_mapped(b) == 0), "transfer idx");
                tags[(size_t) b].assign(tags[(size_t) a].begin(), tags[(size_t) a].begin() + std::min<size_t>(tags[(size_t) a].size(), (size_t) want));
                tags[(size_t) a].clear();
            } else {
                expect(fk::failed_total() != fails0, "transfer failed without an injected failure: " + e);
                expect(h.empty(a) && h.empty(b), "a failed transfer leaves an owner holding memory");
                tags[(size_t) a].clear();
                tags[(size_t) b].clear();
            }
            break;
        }
        case 4: {
            const int64_t keep = rnd(-5, c.max_cells);
            what = "reset_for_reuse " + std::to_string(a) + " " + std::to_string(keep);
            touched = {a};
            const uint64_t allocs = fk::host_allocs;
            h.mgr.reset_owner_for_reuse(a, keep);
            const int64_t toks = std::clamp<int64_t>(keep, 1, c.max_cells);
            const int64_t want = std::min<int64_t>(before[(size_t) a].slabs, (toks + h.slab_tokens - 1) / h.slab_tokens);
            expect(h.mgr.host_slabs_mapped(a) == want && h.mgr.gdn_mapped(a) == before[(size_t) a].gdn && fk::host_allocs == allocs, "reset_owner_for_reuse");
            tags[(size_t) a].resize((size_t) want);
            break;
        }
        case 5: {   // decode-time growth with preemption, as generate.cpp's loop does it
            const int grower = owners > 1 ? (int) rnd(1, owners - 1) : 0;
            const int64_t need_pos = std::min<int64_t>(c.max_cells, h.mgr.mapped_tokens(grower) + rnd(1, 2 * h.slab_tokens));
            what = "grow+preempt " + std::to_string(grower) + " " + std::to_string(need_pos);
            for (int ow = 0; ow < owners; ++ow) touched.push_back(ow);
            const auto policy = rnd(0, 1) ? strata::core::KvPoolPreemptPolicy::cheapest : strata::core::KvPoolPreemptPolicy::lifo;
            for (int round = 0; round <= owners; ++round) {
                if (h.mgr.ensure_owner(grower, need_pos, e)) { retag(grower); break; }
                const auto st = h.mgr.stats();
                const auto need = h.mgr.compute_need(grower, need_pos);
                std::vector<strata::core::KvPoolPreemptCandidate> cands;
                for (int ow = owners > 1 ? 1 : 0; ow < owners; ++ow) {
                    if (ow != grower && h.empty(ow)) continue;
                    strata::core::KvPoolPreemptCandidate cd;
                    cd.slot = ow; cd.admit_seq = (uint64_t) rnd(1, 100); cd.recompute_cost = rnd(1, 50000);
                    cd.slabs = h.mgr.host_slabs_mapped(ow); cd.vmm_chunks = h.vmm_of(ow); cd.produced = rnd(0, 200);
                    cd.preempt_count = (int) rnd(0, 3); cd.is_grower = ow == grower;
                    cands.push_back(cd);
                }
                const auto dcs = strata::core::kv_pool_pick_victim(
                    cands, std::max<int64_t>(0, need.extra_slabs - (st.budget_slabs - st.used_slabs)),
                    std::max<int64_t>(0, need.extra_vmm_chunks - (st.budget_vmm_chunks - st.used_vmm_chunks)), policy, 64, 2);
                expect(dcs.victim >= 0, "no victim");
                if (dcs.victim < 0) break;
                h.mgr.release_owner(dcs.victim);
                h.mgr.record_preemption();
                tags[(size_t) dcs.victim].clear();
                if (dcs.victim == grower) break;
            }
            // an owner the injected failure hit may still have been left as it was: re-sync the model
            for (int ow = 0; ow < owners; ++ow) tags[(size_t) ow].resize((size_t) h.mgr.host_slabs_mapped(ow));
            break;
        }
        case 6: {   // snapshot-style round trip on an owner's mapped tokens
            what = "copy " + std::to_string(a);
            const int64_t s = h.mgr.host_slabs_mapped(a);
            if (s == 0) break;
            const int64_t nb = rnd(1, s * h.slab_blocks);
            const int r = (int) rnd(0, h.n_runs - 1);
            const int64_t qi = rnd(0, h.nq - 1);
            std::vector<uint8_t> in((size_t) ((uint64_t) nb * h.bsz[r])), out(in.size());
            for (auto& x : in) x = (uint8_t) rng();
            if (qi == 0 && r == 0) {   // keep the tags where they are
                for (int64_t si = 0; si * h.slab_blocks < nb && si < (int64_t) tags[(size_t) a].size(); ++si)
                    std::memcpy(in.data() + (size_t) ((uint64_t) si * h.slab_blocks * h.bsz[0]), &tags[(size_t) a][(size_t) si], 8);
            }
            expect(h.mgr.copy_owner_host_kv_in(a, (int) qi, nb, r, in.data(), in.size()) &&
                   h.mgr.copy_owner_host_kv_out(a, (int) qi, nb, r, out.data(), out.size()) && in == out, "copy round trip");
            break;
        }
        default: {
            what = "flags";
            (void) h.mgr.consume_overflow_mask();
            h.mgr.reset_all_resident();
            break;
        }
        }
        injected += fk::failed_total() != fails0;
        fk::disarm();
        // owners the operation did not name are untouched (preemption names them all)
        for (int ow = 0; ow < owners; ++ow)
            if (std::find(touched.begin(), touched.end(), ow) == touched.end() && !(h.snap(ow) == before[(size_t) ow]))
                expect(false, "owner " + std::to_string(ow) + " changed by an operation on another owner");
        const int bad = h.check(what.c_str());
        expect(bad == 0, "invariants");
        for (int ow = 0; ow < owners && failures == 0; ++ow)
            for (int64_t si = 0; si < (int64_t) tags[(size_t) ow].size(); ++si)
                if (tags[(size_t) ow][(size_t) si] != 0 && read_tag(h, ow, si) != tags[(size_t) ow][(size_t) si]) {
                    expect(false, "owner " + std::to_string(ow) + " slab " + std::to_string(si) + " lost its bytes");
                    break;
                }
    }
    if (rnd(0, 1)) h.mgr.shutdown();   // else the destructor does it
    if (verbose)
        std::printf("   seed %llu: owners %d, budget %lld, fmt %d, vmm budget %lld, %d steps, %lld injected failures, preemptions %llu\n",
                    (unsigned long long) seed, owners, (long long) budget, fmt, (long long) h.mgr.stats().budget_vmm_chunks, steps,
                    (long long) injected, (unsigned long long) h.mgr.stats().preemptions);
    return failures;
}

void suite_random(int seeds, int steps) {
    std::printf("== random sequences (%d seeds x %d steps)\n", seeds, steps);
    int bad_seeds = 0;
    for (int s = 1; s <= seeds; ++s) {
        const int f = random_one((uint64_t) s, steps, s <= 3);
        std::string why;
        const bool cl = fk::clean(why) && fk::bad.empty();
        if (!cl) std::fprintf(stderr, "seed %d: not clean at the end:%s\n", s, why.c_str());
        fk::bad.clear();
        if (f || !cl) ++bad_seeds;
    }
    CHECKM(bad_seeds == 0, "%d of %d seeds failed", bad_seeds, seeds);
    std::printf("   %d seeds, %d failed\n", seeds, bad_seeds);
}

// ================================================================================================================
// Known failures (review findings): exit 1 while the defect is there
// ================================================================================================================
int known(const std::string& name) {
    std::string e;
    // the verdict line: "KNOWN FAILURE <name>" while the defect is there (exit 1), "FIXED <name>" once it is gone (exit 0)
    auto verdict = [&](bool present) { std::printf("%s %s\n", present ? "KNOWN FAILURE" : "FIXED", name.c_str()); return present ? 1 : 0; };
    if (name == "stale-device-table") {
        // F1: release_owner and transfer_owner (source side) clear the host mirror of the owner's slab table but do not
        // upload it: the device table the kernels read keeps pointers to bundles that were freed (and may be handed to
        // another owner by the next cudaHostAlloc) or that now belong to another owner, until the owner's next
        // ensure_owner uploads the table again.
        auto stale = [](const Harness& h, int ow, int* to_live) {
            int n = 0;
            *to_live = 0;
            for (int64_t qi = 0; qi < h.nq; ++qi) {
                const KvHostSlab* t = h.device_table(ow, qi);
                for (int64_t si = h.mgr.host_slabs_mapped(ow); si < h.max_slabs; ++si)
                    if (t[si].p[0] != nullptr) {
                        ++n;
                        *to_live += fk::block_of(fk::host, (uintptr_t) t[si].p[0] - fk::kAlias) != nullptr;
                    }
            }
            return n;
        };
        int live_a = 0, live_b = 0;
        int a = 0, b = 0;
        {
            Harness h;
            CHECK(h.init(small_geometry(), small_config(4096, 3)));
            CHECK(h.mgr.ensure_owner(1, 1000, e));   // 4 slabs
            h.mgr.release_owner(1);
            a = stale(h, 1, &live_a);
        }
        {
            Harness h;
            CHECK(h.init(small_geometry(), small_config(4096, 3)));
            CHECK(h.mgr.ensure_owner(1, 1000, e) && h.mgr.transfer_owner(1, 2, 1000, e));
            b = stale(h, 1, &live_b);
        }
        std::printf("stale-device-table: after release_owner(1) of 4 slabs x %d layers, %d device table entries of "
                    "owner 1 still point at pinned memory (%d of them at live memory); after transfer_owner(1 -> 2), %d "
                    "(%d at owner 2's live bundles)\n", 2, a, live_a, b, live_b);
        return verdict(a + b > 0);
    }
    if (name == "vmm-budget-shrinks") {
        // F2: with --max-context 65536 and 3 owners, --kv-pool-tokens 131072 gives a VMM budget of 97 chunks, smaller than
        // the 114 of the default 65536, so two conversations over 16,360 tokens no longer fit side by side.
        int64_t b[2];
        int i = 0;
        for (const int64_t t : {65536ll, 131072ll}) {
            Harness h;
            CHECK(h.init(ref_geometry(), ref_config(t)));
            b[i++] = h.mgr.stats().budget_vmm_chunks;
        }
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(131072)));
        const bool both = h.mgr.ensure_owner(1, 16400, e) && h.mgr.ensure_owner(2, 19472, e);
        std::printf("vmm-budget-shrinks: VMM budget %lld chunks at 65536 tokens, %lld at 131072; 16K + 19K at 131072: %s\n",
                    (long long) b[0], (long long) b[1], both ? "fit" : "do not fit");
        return verdict(b[1] < b[0] || !both);
    }
    if (name == "budget-rounds-up") {
        // F3: --kv-pool-tokens is rounded up to whole 2,048-token slabs: the pinned host K/V may exceed it by one slab
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(3000)));
        const int64_t t = h.mgr.stats().budget_slabs * h.mgr.stats().slab_tokens;
        std::printf("budget-rounds-up: --kv-pool-tokens 3000 holds up to %lld tokens (%.1f MiB pinned)\n",
                    (long long) t, h.mgr.stats().budget_host_bytes / 1048576.0);
        return verdict(t > 3000);
    }
    if (name == "unmap-failure-drift") {
        // F6: release_owner (and reset_owner_for_reuse, transfer_owner's excess) subtract a chunk from used_vmm_chunks_ even
        // when cuMemUnmap failed and the chunk is still mapped: the handle leaks until shutdown and the count drifts.
        Harness h;
        CHECK(h.init(small_geometry(), small_config(4096, 2)));
        CHECK(h.mgr.ensure_owner(1, 1500, e));
        fk::arm(fk::MemUnmap, 2);   // the second chunk of the first idx layer
        h.mgr.release_owner(1);
        fk::disarm();
        const int r = h.check("release with a failed unmap");
        std::printf("unmap-failure-drift: %d invariant failures after one failed cuMemUnmap in release_owner\n", r);
        fk::bad.clear();
        return verdict(r > 0);
    }
    if (name == "transfer-double-release") {
        // F10: transfer_owner remaps idx chunks with map_existing_run; when cuMemMap fails there AND the unmap of an
        // already-moved chunk fails, transfer_owner releases the moved handle while it is still mapped in the target,
        // and fail_cleanup unmaps and releases it a second time.
        Harness h;
        CHECK(h.init(small_geometry(), small_config(8192, 2)));
        CHECK(h.mgr.ensure_owner(0, 2600, e));   // 6 idx chunks per layer
        // calls in transfer: GDN unmap (1) + map (1); layer 0: 6 unmaps, then map_existing_run maps chunk 0..; fail map #3
        // (GDN map is #1, chunk 0 #2, chunk 1 #3) and the rollback's first unmap (GDN 1 + 6 + 1 = the 8th unmap)
        fk::arm(fk::MemMap, 3);
        fk::arm(fk::MemUnmap, 8);
        const bool ok = h.mgr.transfer_owner(0, 1, 2600, e);
        fk::disarm();
        int dbl = 0;
        for (const auto& s : fk::bad) dbl += s.find("released twice") != std::string::npos;
        std::printf("transfer-double-release: transfer %s, %d double cuMemRelease\n", ok ? "succeeded" : "failed", dbl);
        fk::bad.clear();
        return verdict(dbl > 0);
    }
    if (name == "pin-sim-ratchet") {
        // F11: alloc_bundle allocates through host_alloc_guarded (charged to STRATA_TEST_PIN_BUDGET_MIB's simulated
        // ceiling) but free_bundle frees with plain cudaFreeHost (never uncharged): with the test knob on, slab churn
        // exhausts the simulated budget and every later slab allocation fails although nothing is held.
        setenv("STRATA_TEST_PIN_BUDGET_MIB", "64", 1);   // read once, at the first pinned allocation of this process
        Harness h;
        CHECK(h.init(ref_geometry(), ref_config(65536)));   // init's probe allocates and frees one slab
        int ok = 0;
        for (int i = 0; i < 10; ++i) {
            if (!h.mgr.ensure_owner(1, 2048, e)) break;
            ++ok;
            h.mgr.release_owner(1);
        }
        std::printf("pin-sim-ratchet: %d of 10 allocate/release cycles of one 16 MiB slab under a 64 MiB test ceiling\n", ok);
        return verdict(ok < 10);
    }
    // exit 0: under WILL_FAIL a misspelt name shows as a failing test instead of passing
    std::fprintf(stderr, "unknown known-failure check %s\n", name.c_str());
    return 0;
}

}  // namespace

// Build and run without CMake (Linux, GNU ld), from engine/ (T = the CUDA toolkit root; only its headers are used):
//   W=""; for f in cudaHostAlloc cudaHostGetDevicePointer cudaFreeHost cudaMalloc cudaFree cudaMemset cudaMemsetAsync
//     cudaMemcpyAsync cudaStreamSynchronize cudaDeviceSynchronize cudaGetLastError cudaGetDevice
//     cudaGetDriverEntryPointByVersion cudaGetDriverEntryPoint; do W="$W -Wl,--wrap=$f"; done
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude -I$T/targets/x86_64-linux/include
//     tests/core/kv_pool_manager_test.cpp src/core/kv_pool.cpp src/core/vmm.cpp $W -o kv_pool_manager_test
//   ./kv_pool_manager_test
//   ./kv_pool_manager_test known <stale-device-table | vmm-budget-shrinks | budget-rounds-up | unmap-failure-drift
//                                 | transfer-double-release | pin-sim-ratchet>     (each exits 1 while its defect is there)
int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "known") return known(argv[2]);
    const char* se = std::getenv("KVPOOL_TEST_SEEDS");
    const int seeds = se && *se ? std::atoi(se) : 150;
    const char* te = std::getenv("KVPOOL_TEST_STEPS");
    const int steps = te && *te ? std::atoi(te) : 300;
    suite_reference();
    suite_init_edges();
    suite_bounds();
    suite_init_failures();
    suite_ensure_failures();
    suite_transfer_failures();
    suite_release_reuse();
    suite_snapshot_copy();
    suite_preempt();
    suite_exhaustion();
    suite_random(seeds, steps);
    std::printf("kv_pool_manager_test: %s (%d failures)\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
