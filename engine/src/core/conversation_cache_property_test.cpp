// Randomized model-based check of ConversationCache (header-only, CPU): fixed seeds, so a failure reproduces.
// Every step applies a random operation - park (put), make_room, guard/unguard, evict_oldest, take of the best match, clear -
// and checks the cache against what it must hold:
//   accounting  bytes() is the sum of the parked images' bytes()
//   bounds      after a successful put: at most `slots` entries and at most the budget less the held bytes
//   retention   make_room / evict_oldest never remove a pinned entry or the guarded donor
//   refusal     a refused make_room or put leaves the cache as it was: same entries, same order, same bytes (#5697)
//   pre-check   room_after_superseded() answers what drop_superseded() then make_room() would, on a copy of the same state
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::core;

namespace {
int failures = 0;
long checks = 0;
void check(bool ok, const char* what, uint64_t seed, int step) {
    ++checks;
    if (!ok && ++failures <= 10) std::fprintf(stderr, "FAIL (seed %llu, step %d): %s\n", (unsigned long long) seed, step, what);
}

std::vector<int32_t> conv_ids(int conv, int len) {
    std::vector<int32_t> v((size_t) len);
    for (int i = 0; i < len; ++i) v[(size_t) i] = i == 0 ? 1000 + conv : conv * 7919 + i;
    return v;
}

// conversation `conv` after `turn` turns of `step` tokens each, with one checkpoint per earlier turn; capacity == size
// everywhere so that a copy of the cache measures the same bytes() (bytes() counts capacity)
SavedConversation image(int conv, int turn, int step, size_t payload, bool pin) {
    SavedConversation s;
    s.live.ids = conv_ids(conv, (turn + 1) * step);
    s.live.gdn.resize(payload);
    for (int k = 1; k <= turn; ++k) {
        ConversationCheckpoint c;
        c.ids = conv_ids(conv, k * step);
        c.gdn.resize(64);
        c.pinned = pin && k == 1;
        s.checkpoints.push_back(std::move(c));
    }
    s.checkpoints.shrink_to_fit();
    return s;
}

// (serial, bytes) of every parked entry, in cache order
std::vector<std::pair<uint64_t, size_t>> state(const ConversationCache& c, uint64_t max_serial) {
    std::vector<std::pair<uint64_t, size_t>> out;
    for (uint64_t k = 1; k <= max_serial; ++k)
        if (const auto* e = c.find(k)) out.emplace_back(k, e->bytes());
    std::sort(out.begin(), out.end(), [&](const auto& a, const auto& b) { return c.index_of(a.first) < c.index_of(b.first); });
    return out;
}
}  // namespace

int main() {
    const int kSteps = 40000;
    long refused_puts = 0, prechecks = 0;
    for (uint64_t seed : {1ull, 2ull, 3ull, 4ull, 5ull, 6ull}) {
        std::mt19937_64 rng(seed);
        int step = 0;
        while (step < kSteps) {
            const size_t budget = 4096 + rng() % 16384, slots = 1 + rng() % 6;
            ConversationCache cache(budget, slots);
            uint64_t max_serial = 0, guarded = 0;
            int turn[5] = {0, 0, 0, 0, 0};
            for (int op = 0; op < 200 && step < kSteps; ++op, ++step) {
                const auto before = state(cache, max_serial);
                const size_t bytes_before = cache.bytes();
                const int kind = (int) (rng() % 100);
                const bool pinned_before_guard = false;
                (void) pinned_before_guard;
                std::vector<uint64_t> pinned;
                for (const auto& [k, b] : before) { (void) b; if (cache.find(k)->pinned()) pinned.push_back(k); }
                if (kind < 60) {
                    const int c = (int) (rng() % 5);
                    SavedConversation img = image(c, turn[c], 16, 256 + rng() % (budget / 2 + 1), rng() % 10 == 0);
                    const size_t held = rng() % 8 == 0 ? rng() % (budget / 3 + 1) : 0;
                    {
                        const size_t incoming = rng() % 3 == 0 ? budget + 1 + rng() % 64 : img.bytes();
                        ConversationCache a = cache, b = cache;
                        const bool pre = a.room_after_superseded(incoming, held, img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
                        b.drop_superseded(img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
                        const bool post = b.make_room(incoming, held);
                        ++prechecks;
                        check(pre == post && a.guard_blocked() == b.guard_blocked(), "pre-check agrees with drop_superseded + make_room", seed, step);
                        check(state(a, max_serial) == before, "pre-check changes nothing", seed, step);
                    }
                    if (cache.put(std::move(img), held)) {
                        ++max_serial; ++turn[c];
                        check(cache.size() <= slots && cache.bytes() <= budget - std::min(budget, held), "bounds after put", seed, step);
                    } else {
                        ++refused_puts;
                        check(state(cache, max_serial) == before && cache.bytes() == bytes_before, "a refused put leaves the cache as it was", seed, step);
                    }
                } else if (kind < 75) {
                    const size_t incoming = rng() % (budget + 1), held = rng() % 4 == 0 ? rng() % (budget / 2 + 1) : 0;
                    if (!cache.make_room(incoming, held))
                        check(state(cache, max_serial) == before && cache.bytes() == bytes_before, "a refused make_room leaves the cache as it was", seed, step);
                    for (uint64_t k : pinned) check(cache.find(k) != nullptr, "make_room keeps pinned entries", seed, step);
                    if (guarded && cache.find(guarded) == nullptr)
                        check(std::none_of(before.begin(), before.end(), [&](const auto& p) { return p.first == guarded; }), "make_room keeps the guarded donor", seed, step);
                } else if (kind < 82) {
                    if (guarded) { cache.unguard(); guarded = 0; }
                    else if (max_serial) { guarded = 1 + rng() % max_serial; if (cache.find(guarded)) cache.guard(guarded); else guarded = 0; }
                } else if (kind < 90) {
                    cache.evict_oldest();
                    for (uint64_t k : pinned) check(cache.find(k) != nullptr, "evict_oldest keeps pinned entries", seed, step);
                    if (guarded && std::any_of(before.begin(), before.end(), [&](const auto& p) { return p.first == guarded; }))
                        check(cache.find(guarded) != nullptr, "evict_oldest keeps the guarded donor", seed, step);
                } else if (kind < 97) {
                    const auto m = cache.best(conv_ids((int) (rng() % 5), 16 * (1 + (int) (rng() % 6))), {}, true);
                    if (m.tokens > 0 && !cache.borrows(m) && m.serial != guarded) (void) cache.take(m.index);
                } else {
                    cache.clear(); guarded = 0;
                }
                size_t sum = 0;
                for (const auto& [k, b] : state(cache, max_serial)) { (void) k; sum += b; }
                check(sum == cache.bytes(), "bytes() is the sum of the parked images", seed, step);
            }
        }
    }
    if (failures) { std::fprintf(stderr, "conversation_cache_property_test: %d of %ld checks FAILED\n", failures, checks); return 1; }
    std::printf("conversation_cache_property_test: %ld checks passed (%ld refused puts, %ld pre-checks)\n", checks, refused_puts, prechecks);
    return 0;
}
