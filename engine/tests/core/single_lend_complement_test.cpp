// EXPERIMENTAL (STRATA_SINGLE_LEND_RESERVE): the #6583 lend reservation on ONE GPU.  Under a RAM budget the
// ranked complement fills first and the prompt path's lend region gets what is left; the opt-in reserves the lend
// region first, out of the complement's coldest tail (which decode reads).  Off by default: the copy is the
// release's.  Runs on a CPU-only PC with the device calls wrapped at the link, as split_lend_complement_test.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// ---- the wrapped device calls: memory is ordinary memory and every operation completes at once.
extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t st) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize(void) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError(void) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaSetDevice(int d) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = 64ull << 30;
    *total_b = 128ull << 30;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaHostAlloc(void** p, size_t n, unsigned f) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t __wrap_cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }

namespace fs = std::filesystem;

namespace {

constexpr int64_t kLayers = 2;
constexpr int64_t kExperts = 4;
constexpr int64_t kSlots = 4;        // the one GPU cache: (0,0) (0,1) (1,0) (1,1), slots 0..3 in that order
constexpr int64_t kLendFrom = 2;     // the prompt path borrows slots 2 and 3: (1,0) and (1,1)

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void set_env(const char* name, const char* value) {
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-single-lend-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

uint8_t truth_byte(int64_t l, int64_t e, size_t i) {
    return (uint8_t) ((i * 131u + (size_t) (l * kExperts + e) * 37u) ^ (i >> 8));
}

// One GPU: its cache holds experts 0 and 1 of both layers; the complement - what the cache does not hold - is
// experts 2 and 3 of both layers, 4 blobs.  The profile ranks (0,2) (1,2) (0,3) (1,3), hottest first.
struct Rig {
    std::vector<std::vector<uint8_t>> truth;
    TempDirectory dir;
    strata::core::FileExpertSource src;
    strata::core::ExpertCache cache;
    size_t blob = 0;
    std::vector<std::pair<int32_t, int32_t>> rank{{0, 2}, {1, 2}, {0, 3}, {1, 3}};

    Rig() {
        std::string err;
        require(strata::kernels::cpu::expert_layout_load(dir.path.string(), kLayers, kExperts, err), err);
        blob = (size_t) strata::kernels::cpu::BLOB;
        truth.resize((size_t) kLayers * kExperts);
        {
            std::ofstream out(dir.path / "experts.bin", std::ios::binary);
            for (int64_t l = 0; l < kLayers; ++l)
                for (int64_t e = 0; e < kExperts; ++e) {
                    std::vector<uint8_t>& t = truth[(size_t) l * kExperts + e];
                    t.resize(blob);
                    for (size_t i = 0; i < blob; ++i) t[i] = truth_byte(l, e, i);
                    out.write((const char*) t.data(), (std::streamsize) blob);
                }
            require((bool) out, "fixture write failed");
        }
        require(src.open(dir.path.string(), kLayers, kExperts, err), err);
        require(cache.open(kSlots, kLayers, kExperts, blob, err), err);
        for (int64_t l = 0; l < kLayers; ++l)
            for (int64_t e = 0; e < 2; ++e) {
                const int32_t s = cache.admit(l, e);
                require(s >= 0 && cache.fill_slot_blocking(s, truth[(size_t) l * kExperts + e].data(), err), err);
            }
        require(cache.slot_of(1, 0) == 2 && cache.slot_of(1, 1) == 3, "the fixture expects the cache to fill from slot 0 up");
    }

    // pin_cache_complement on the one-GPU path (no additional pairs, no stage regions), the setting as given
    bool pin(const char* setting, uint64_t budget_blobs, bool ranked, std::string& err) {
        set_env("STRATA_SINGLE_LEND_RESERVE", setting);
        const bool ok = src.pin_cache_complement(cache, err, false, {}, kLendFrom, 0, budget_blobs * (uint64_t) blob,
                                                 ranked ? &rank : nullptr);
        set_env("STRATA_SINGLE_LEND_RESERVE", nullptr);
        return ok;
    }

    std::string held() const {   // which experts the copy holds, "1" per pair, layer-major
        std::string s;
        for (int64_t l = 0; l < kLayers; ++l)
            for (int64_t e = 0; e < kExperts; ++e) s += src.has_resident(l, e) ? '1' : '0';
        return s;
    }
};

// The released behaviour, unchanged: the ranked complement fills the 4-blob budget and the lend region gets nothing.
// "0", "off" and a word the rule does not know are the same as unset.
void test_off_is_the_release() {
    std::string ref;
    for (const char* setting : {(const char*) nullptr, "", "0", "off", "yes", "-5", "101"}) {
        Rig rig;
        std::string err;
        require(rig.pin(setting, 4, true, err), err);
        const std::string tag = std::string("setting '") + (setting ? setting : "(unset)") + "': ";
        require(rig.src.resident_bytes() == 4 * (uint64_t) rig.blob, tag + "the copy did not fill the budget");
        require(rig.src.resident_lent_slots() == 0, tag + "the lend region should get nothing after the complement");
        require(rig.src.single_lend_reserved_bytes() == 0 && rig.src.single_lend_displaced() == 0, tag + "reserved with the opt-in off");
        require(rig.held() == "00110011", tag + "held " + rig.held());
        if (ref.empty()) ref = rig.held();
        require(rig.held() == ref, tag + "differs from unset");
    }
}

// full: the whole 2-slot lend region first, then the hottest two complement experts.  The coldest two are displaced:
// decode reads them from the files.
void test_full_reserves_the_region() {
    Rig rig;
    std::string err;
    require(rig.pin("full", 4, true, err), err);
    require(rig.src.resident_bytes() == 4 * (uint64_t) rig.blob, "the copy did not fill the budget");
    require(rig.src.resident_lent_slots() == 2, "full should keep both lent slots");
    require(rig.src.single_lend_reserved_bytes() == 2 * (uint64_t) rig.blob, "full should reserve two blobs");
    require(rig.src.single_lend_displaced() == 2, "two ranked experts should be displaced");
    require(rig.held() == "00101110", "held " + rig.held());   // (0,2) (1,0) (1,1) (1,2)

    // the lent experts come from the copy, the displaced ones from the file, both with the right bytes
    std::vector<uint8_t> dst(rig.blob);
    for (int64_t e : {0, 1}) {
        require(rig.src.blob(1, e) == rig.src.resident_blob(1, e), "a lent expert is not served from the copy");
        require(rig.src.copy_blob(1, e, dst.data()) && dst == rig.truth[(size_t) kExperts + e], "wrong bytes for a lent expert");
    }
    require(rig.src.file_reads() == 0, "a lent expert was read from the file");
    require(rig.src.copy_blob(1, 3, dst.data()) && dst == rig.truth[(size_t) kExperts + 3], "the displaced expert lost its file fallback");
    require(rig.src.file_read_bytes() == (uint64_t) rig.blob, "the displaced expert should be one blob read from the file");
}

// 50: one of the two lend slots (the highest, slot 3 = (1,1)), then the three hottest complement experts.
void test_partial() {
    Rig rig;
    std::string err;
    require(rig.pin("50", 4, true, err), err);
    require(rig.src.resident_bytes() == 4 * (uint64_t) rig.blob, "the copy did not fill the budget");
    require(rig.src.resident_lent_slots() == 1, "50 should keep one lent slot");
    require(rig.src.single_lend_reserved_bytes() == (uint64_t) rig.blob, "50 should reserve one blob");
    require(rig.src.single_lend_displaced() == 1, "one ranked expert should be displaced");
    require(rig.held() == "00110110", "held " + rig.held());   // (0,2) (0,3) (1,1) (1,2)
}

// With room for everything the reservation costs nothing: every setting keeps the same copy.
void test_no_cost_when_it_fits() {
    for (const char* setting : {(const char*) nullptr, "full", "50"}) {
        Rig rig;
        std::string err;
        require(rig.pin(setting, 6, true, err), err);
        require(rig.src.resident_lent_slots() == 2 && rig.held() == "00111111", std::string("6 blobs hold all: ") + rig.held());
        require(rig.src.single_lend_displaced() == 0, "nothing should be displaced when the budget holds both");
    }
}

// A reservation larger than the budget is capped by it, as the lend loop is: no ranked expert, the region's tail.
void test_reserve_capped_by_budget() {
    Rig rig;
    std::string err;
    require(rig.pin("full", 1, true, err), err);
    require(rig.src.resident_bytes() == (uint64_t) rig.blob, "the copy should hold one blob");
    require(rig.src.resident_lent_slots() == 1 && rig.src.has_resident(1, 1), "the highest lent slot should be kept");
    require(rig.src.single_lend_displaced() == 1, "the one ranked expert that fitted is displaced");
}

// No expert profile: the ranked complement keeps nothing either way, so the opt-in changes nothing.
void test_unranked_unchanged() {
    std::string off, full;
    for (const char* setting : {(const char*) nullptr, "full"}) {
        Rig rig;
        std::string err;
        require(rig.pin(setting, 4, false, err), err);
        (setting ? full : off) = rig.held();
    }
    require(off == full, "without a profile the opt-in should change nothing: " + off + " vs " + full);
}

// The setting does not reach a layer split: with stage regions the split's own rule (STRATA_SPLIT_LEND_RESERVE) decides.
void test_split_ignores_it() {
    std::string off, full;
    for (const char* setting : {(const char*) nullptr, "full"}) {
        Rig rig;
        std::string err;
        rig.src.stage_lend_regions({{{1, 1}, {1, 0}}});
        set_env("STRATA_SPLIT_LEND_RESERVE", "0");
        const bool ok = rig.pin(setting, 4, true, err);
        set_env("STRATA_SPLIT_LEND_RESERVE", nullptr);
        require(ok, err);
        require(rig.src.single_lend_reserved_bytes() == 0, "the one-GPU reservation ran on a split");
        (setting ? full : off) = rig.held();
    }
    require(off == full, "the one-GPU setting changed a split's copy: " + off + " vs " + full);
}

void test_percent_rule() {
    using strata::core::detail::single_lend_reserve_percent;
    std::string why;
    require(single_lend_reserve_percent(nullptr, &why) == 0 && !why.empty(), "unset is off");
    require(single_lend_reserve_percent("") == 0, "empty is off");
    require(single_lend_reserve_percent("0") == 0, "0 is off");
    require(single_lend_reserve_percent("off") == 0, "off is off");
    require(single_lend_reserve_percent("auto") == 0, "auto is not a value here: off");
    require(single_lend_reserve_percent("full") == 100, "full is all");
    require(single_lend_reserve_percent("100") == 100, "100 is all");
    require(single_lend_reserve_percent("25") == 25, "a percent is taken as given");
    require(single_lend_reserve_percent("101") == 0, "out of range is off");
    require(single_lend_reserve_percent("-5") == 0, "negative is off");
    require(single_lend_reserve_percent("12x") == 0, "trailing text is off");
}

}  // namespace

int main() {
    try {
        test_percent_rule();
        test_off_is_the_release();
        test_full_reserves_the_region();
        test_partial();
        test_no_cost_when_it_fits();
        test_reserve_capped_by_budget();
        test_unranked_unchanged();
        test_split_ignores_it();
        std::cout << "single_lend_complement_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "single_lend_complement_test: " << error.what() << '\n';
        return 1;
    }
}
