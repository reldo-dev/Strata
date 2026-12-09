// E1: randomized, model-based check of the PRODUCTION strata::core::ConversationCache (header-only, unchanged).
// Synthetic operation sequences; no GPU, no model.  Build:
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -I engine/include conv_cache_fuzz.cpp -o conv_cache_fuzz
// Invariants checked after every operation:
//   I1  bytes_ accounting: cache.bytes() == sum of bytes() of the entries reachable by serial (+ retained, 0 here)
//   I2  after a successful put()/make_room(): size() <= slots and bytes() <= budget - held
//   I3  a pinned entry never leaves except by clear() / take() / drop_superseded (counted separately)
//   I4  the guarded entry never leaves through make_room()/put()
//   I5  make_room() == false leaves the cache unchanged (#5697: "the park is refused with the cache as it was")
//   I6  put() == false leaves the cache unchanged (the same contract, one level up)  <- the question under test
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
struct Stats { long ops = 0, puts = 0, put_ok = 0, put_refused = 0, refused_changed = 0, refused_lost_entries = 0,
               mr = 0, mr_refused = 0, mr_refused_changed = 0, i5 = 0, eq_checks = 0, eq_fail = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0; };

// conversation c, turn t: ids = c's prefix of length (t+1)*step  (each conversation only appends)
std::vector<int32_t> conv_ids(int c, int turns, int step) {
    std::vector<int32_t> v;
    v.push_back(1000 + c);                       // distinct first token per conversation
    for (int i = 1; i < turns * step; ++i) v.push_back(c * 7919 + i);
    return v;
}

SavedConversation make_image(int conv, int turn, int step, size_t payload, bool pin, std::mt19937_64& rng) {
    SavedConversation s;
    s.live.ids = conv_ids(conv, turn + 1, step);
    s.live.gdn.resize(payload);
    // a checkpoint chain: a root at `step` tokens and one per earlier turn
    for (int k = 1; k <= turn; ++k) {
        ConversationCheckpoint c;
        c.ids = conv_ids(conv, k, step);
        c.gdn.resize(64);
        c.pinned = pin && k == 1;
        s.checkpoints.push_back(std::move(c));
    }
    (void) rng;
    // capacity == size everywhere, so a copy of the cache (the equivalence oracle) measures the same bytes()
    s.live.ids.shrink_to_fit();
    for (auto& c : s.checkpoints) c.ids.shrink_to_fit();
    s.checkpoints.shrink_to_fit();
    return s;
}

struct Shadow { std::map<uint64_t, size_t> bytes; std::set<uint64_t> pinned; };

Shadow snapshot(const ConversationCache& cache, uint64_t max_serial) {
    Shadow s;
    for (uint64_t k = 1; k <= max_serial; ++k)
        if (const auto* e = cache.find(k)) { s.bytes[k] = e->bytes(); if (e->pinned()) s.pinned.insert(k); }
    return s;
}
}  // namespace

int main(int argc, char** argv) {
    const long iterations = argc > 1 ? std::atol(argv[1]) : 200000;
    const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 12345;
    std::mt19937_64 rng(seed);
    Stats st;
    long seq = 0;
    for (long run = 0; st.ops < iterations; ++run) {
        const size_t budget = 4096 + rng() % 16384, slots = 1 + rng() % 6;
        ConversationCache cache(budget, slots);
        uint64_t max_serial = 0;   // serials are handed out 1, 2, ... per put
        std::map<int, int> turn;   // conversation -> turns parked so far
        uint64_t guarded = 0;
        for (int op = 0; op < 200 && st.ops < iterations; ++op, ++st.ops) {
            const Shadow before = snapshot(cache, max_serial);
            const size_t size_before = cache.size(), bytes_before = cache.bytes();
            const int kind = (int) (rng() % 100);
            if (kind < 60) {                                   // park a conversation's next turn
                const int c = (int) (rng() % 5);
                const int t = turn[c];
                const size_t payload = 256 + rng() % (budget / 2 + 1);
                const bool pin = (rng() % 10) == 0;
                const size_t held = (rng() % 8 == 0) ? rng() % (budget / 3 + 1) : 0;
                SavedConversation img = make_image(c, t, 16, payload, pin, rng);
#ifdef HAVE_ROOM_AFTER_SUPERSEDED
                {   // E: the read-only pre-check agrees with "drop_superseded, then make_room" on a copy of the same state
                    const size_t incoming = (rng() % 3 == 0) ? budget + 1 + rng() % 64 : img.bytes();
                    ConversationCache a = cache, b = cache;
                    const bool pre = a.room_after_superseded(incoming, held, img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
                    b.drop_superseded(img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
                    const bool post = b.make_room(incoming, held);
                    ++st.eq_checks;
                    if (pre != post || a.guard_blocked() != b.guard_blocked() || a.bytes() != cache.bytes() || a.size() != cache.size()) {
                        ++st.eq_fail;
                        if (st.eq_fail <= 3) {
                            std::fprintf(stderr, "E mismatch pre=%d post=%d gbA=%d gbB=%d incoming=%zu held=%zu budget=%zu slots=%zu guarded=%llu\n", pre, post, a.guard_blocked(), b.guard_blocked(), incoming, held, budget, slots, (unsigned long long) guarded);
                            ConversationCache c2 = cache; c2.drop_superseded(img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
                            for (uint64_t k = 1; k <= max_serial; ++k) {
                                if (const auto* e = cache.find(k)) std::fprintf(stderr, "  before serial %llu idx %zu bytes %zu pinned %d live %zu\n", (unsigned long long) k, cache.index_of(k), e->bytes(), e->pinned(), e->live.ids.size());
                                if (const auto* e = c2.find(k)) std::fprintf(stderr, "  afterdrop serial %llu bytes %zu pinned %d\n", (unsigned long long) k, e->bytes(), e->pinned());
                            }
                            std::fprintf(stderr, "  sizes before %zu after drop %zu bytes %zu/%zu\n", cache.size(), c2.size(), cache.bytes(), c2.bytes());
                        }
                    }
                }
#endif
                ++st.puts;
                const bool ok = cache.put(std::move(img), held);
                if (ok) {
                    ++st.put_ok; ++max_serial; turn[c] = t + 1;
                    if (cache.size() > slots || cache.bytes() > budget - std::min(budget, held)) {
                        ++st.i2; if (st.i2 <= 3) std::fprintf(stderr, "I2 put ok but size=%zu/%zu bytes=%zu/%zu held=%zu\n",
                                                             cache.size(), slots, cache.bytes(), budget, held);
                    }
                } else {
                    ++st.put_refused;
                    bool order_changed = false;
                    for (const auto& [k, b] : before.bytes) {
                        (void) b;
                        size_t rank = 0; for (const auto& [k2, b2] : before.bytes) { (void) b2; if (cache.index_of(k2) < cache.index_of(k)) ++rank; }
                        if (cache.index_of(k) == SIZE_MAX) { order_changed = true; break; }
                        (void) rank;
                    }
                    std::vector<uint64_t> ob, oa;
                    for (const auto& [k, b] : before.bytes) { (void) b; ob.push_back(k); }
                    std::sort(ob.begin(), ob.end(), [&](uint64_t a, uint64_t b) { return cache.index_of(a) < cache.index_of(b); });
                    for (size_t q = 0; q < ob.size(); ++q) if (cache.index_of(ob[q]) != SIZE_MAX && cache.index_of(ob[q]) != q) order_changed = true;
                    if (order_changed && cache.size() == size_before) ++st.i5;
                    if (cache.size() != size_before || cache.bytes() != bytes_before) {
                        ++st.refused_changed;
                        st.refused_lost_entries += (long) (size_before - cache.size());
                        if (st.refused_changed <= 3)
                            std::fprintf(stderr, "I6 put() refused but the cache changed: %zu -> %zu entries, %zu -> %zu bytes "
                                         "(conv %d turn %d, payload %zu, held %zu, budget %zu, slots %zu)\n",
                                         size_before, cache.size(), bytes_before, cache.bytes(), c, t, payload, held, budget, slots);
                    }
                }
            } else if (kind < 75) {                            // make_room for an outgoing image
                const size_t incoming = rng() % (budget + 1);
                const size_t held = (rng() % 4 == 0) ? rng() % (budget / 2 + 1) : 0;
                ++st.mr;
                const bool ok = cache.make_room(incoming, held);
                if (!ok) {
                    ++st.mr_refused;
                    if (cache.size() != size_before || cache.bytes() != bytes_before) ++st.mr_refused_changed;
                } else if (cache.size() >= slots && incoming > 0 && false) {
                    // (make_room leaves room for one more: size < slots is checked by its loop; not an invariant we assert)
                }
            } else if (kind < 82) {                            // guard / unguard a random parked entry
                if (guarded) { cache.unguard(); guarded = 0; }
                else if (max_serial) { guarded = 1 + rng() % max_serial; if (cache.find(guarded)) cache.guard(guarded); else guarded = 0; }
            } else if (kind < 90) {                            // evict_oldest (the RAM gate)
                cache.evict_oldest();
            } else if (kind < 96) {                            // take the best match for some conversation (a restore)
                const int c = (int) (rng() % 5);
                auto ids = conv_ids(c, 1 + (int) (rng() % 6), 16);
                const auto m = cache.best(ids, {}, true);
                if (m.tokens > 0 && !cache.borrows(m) && m.serial != guarded) (void) cache.take(m.index);
            } else if (kind < 97) {
                cache.clear(); guarded = 0;
            } else {
                // nothing
            }
            // I1
            size_t sum = 0;
            const Shadow after = snapshot(cache, max_serial);
            for (const auto& [k, b] : after.bytes) sum += b;
            if (sum != cache.bytes()) { ++st.i1; if (st.i1 <= 3) std::fprintf(stderr, "I1 bytes %zu != sum %zu\n", cache.bytes(), sum); }
            // I3 / I4: what left without clear/take/drop_superseded?  Only through make_room/evict paths, which must keep them.
            if (kind < 90 && kind >= 60) {
                for (uint64_t k : before.pinned)
                    if (!after.bytes.count(k)) { ++st.i3; }
                if (guarded && before.bytes.count(guarded) && !after.bytes.count(guarded)) ++st.i4;
            }
            ++seq;
        }
        (void) run;
    }
    std::printf("seed=%llu ops=%ld puts=%ld ok=%ld refused=%ld | I6 refused-but-changed=%ld (entries lost %ld) | "
                "make_room=%ld refused=%ld refused-but-changed(I5)=%ld | I1=%ld I2=%ld I3=%ld I4=%ld order-changed=%ld | precheck-equivalence checks=%ld mismatches=%ld\n",
                (unsigned long long) seed, st.ops, st.puts, st.put_ok, st.put_refused, st.refused_changed,
                st.refused_lost_entries, st.mr, st.mr_refused, st.mr_refused_changed, st.i1, st.i2, st.i3, st.i4, st.i5, st.eq_checks, st.eq_fail);
    return (st.eq_fail || st.i1 || st.i2 || st.i3 || st.i4 || st.mr_refused_changed) ? 1 : 0;
}
