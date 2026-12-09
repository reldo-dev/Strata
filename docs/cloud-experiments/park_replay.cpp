// E2: replay an interleaved agent workload through the PRODUCTION ConversationCache and count the tokens the main
// conversation has to read again, under the two park orders:
//   current  (generate.cpp park_source today):  drop_superseded -> make_room(estimate) -> put
//   proposed (patch):                           room_after_superseded(estimate) -> drop_superseded -> make_room -> put
// SYNTHETIC workload; byte sizes from one measurement (docs/RESEARCH_RUNS.md, Tesla P100, Qwen3.8-Flash-Next IQ2_XS,
// --kv int8: K/V of 258,655 tokens = 3.06 GiB -> 12,703 B/token; recurrent checkpoints ~118 MiB each, 6 at 262K).
// Scale: 1 byte in this program = 64 KiB; 1 token id = 1024 tokens (ids overstate bytes by ~2%).
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
constexpr double kUnit = 64.0 * 1024;           // bytes per program byte
constexpr int kBlock = 1024;                     // tokens per id
constexpr double kKvPerToken = 3.06 * 1073741824.0 / 258655.0;   // measured, see header
constexpr double kCkptBytes = 118.0 * 1048576;  // measured order of magnitude (RESEARCH_RUNS: "about 118 MiB each")

std::vector<int32_t> ids_of(int conv, int blocks) {
    std::vector<int32_t> v((size_t) blocks);
    for (int i = 0; i < blocks; ++i) v[(size_t) i] = conv * 100000 + i;
    v.shrink_to_fit();
    return v;
}
SavedConversation image(int conv, int blocks, const std::vector<int>& turn_ends) {
    SavedConversation s;
    s.live.ids = ids_of(conv, blocks);
    const int ckpts = std::min(6, 1 + blocks * kBlock / 49152);   // live + periodic, as RESEARCH_RUNS saw ~6 at 262K
    const double bytes = blocks * (double) kBlock * kKvPerToken + ckpts * kCkptBytes;
    const size_t units = (size_t) (bytes / kUnit) - s.live.ids.capacity() * sizeof(int32_t);
    s.live.gdn.resize(units);
    s.live.gdn.shrink_to_fit();
    // only the last turn-boundary checkpoint carries ids here (what drop_superseded matches on); at this program's scale
    // (1 id = 1024 tokens = 4 program bytes = 256 KiB) a full chain of id vectors would inflate bytes() ~64x over production
    std::vector<int> last(turn_ends.empty() ? std::vector<int>{} : std::vector<int>{turn_ends.back()});
    for (int end : last) {
        ConversationCheckpoint c;
        c.ids = ids_of(conv, end);
        s.checkpoints.push_back(std::move(c));
    }
    s.checkpoints.shrink_to_fit();
    return s;
}

struct Result { long reread_blocks = 0, parks_refused = 0, superseded_lost_on_refusal = 0, turns = 0; };

// park as generate.cpp does (proposed = false) or with the pre-check first (proposed = true)
bool park(ConversationCache& cache, SavedConversation&& img, bool proposed, Result& r) {
    if (!cache.wants((int64_t) img.live.ids.size() * kBlock)) return false;
    const size_t est = img.bytes();
    if (proposed && !cache.room_after_superseded(est, 0, img.live.ids, img.live.imgs, img.checkpoints, img.cvec)) {
        ++r.parks_refused;
        return false;
    }
    const size_t before = cache.size();
    const size_t dropped = cache.drop_superseded(img.live.ids, img.live.imgs, img.checkpoints, img.cvec);
    if (!cache.make_room(est, 0)) {
        ++r.parks_refused;
        r.superseded_lost_on_refusal += (long) dropped;
        (void) before;
        return false;
    }
    return cache.put(std::move(img));
}

Result run(bool proposed, double budget_mib, int sys_blocks, int delta_blocks, int max_blocks, int side_blocks, int sides_per_turn,
           long min_tokens) {
    Result r;
    ConversationCache cache((size_t) (budget_mib * 1048576 / kUnit), 8, min_tokens);
    int a_blocks = sys_blocks;           // the main agent conversation
    std::vector<int> a_turns;
    int side_id = 1;
    bool first = true;
    while (a_blocks <= max_blocks) {
        // A's turn: resume from the cache (or the session if it never left)
        const auto prompt = ids_of(0, a_blocks);
        long reuse = 0;
        if (!first) {
            const auto m = cache.best(prompt, {}, true);
            reuse = m.tokens;
            if (m.tokens > 0) (void) cache.take(m.index);
        }
        r.reread_blocks += first ? 0 : (a_blocks - reuse);   // the first read is cold for both orders: not counted
        first = false;
        ++r.turns;
        a_turns.push_back(a_blocks);
        // side requests take the session: A is parked first, then each side conversation in turn
        if (sides_per_turn > 0) {
            park(cache, image(0, a_blocks, a_turns), proposed, r);
            for (int k = 0; k < sides_per_turn; ++k) {
                const int sid = side_id++;
                if (k + 1 < sides_per_turn) park(cache, image(sid, side_blocks, {side_blocks}), proposed, r);
                else park(cache, image(sid, side_blocks, {side_blocks}), proposed, r);   // the last one parks when A returns
            }
        }
        a_blocks += delta_blocks;
    }
    return r;
}
}  // namespace

int main() {
    std::printf("budget_MiB,side_tokens,sides_per_turn,order,turns,reread_tokens,refused_parks,superseded_lost,reread_s_at_286tps\n");
    for (double budget : {2048.0, 4096.0, 8192.0}) {
        for (int side : {0, 8}) {                       // 0: only tiny side requests (below 1024: never parked); 8: 8K-token subagents
            for (bool proposed : {false, true}) {
                const int sides = side == 0 ? 1 : 1;
                const Result r = side == 0 ? run(proposed, budget, 16, 4, 256, 0, sides, 1024)      // side < min tokens: never parked
                                           : run(proposed, budget, 16, 4, 256, side, sides, 1024);
                const long tokens = r.reread_blocks * kBlock;
                std::printf("%.0f,%d,%d,%s,%ld,%ld,%ld,%ld,%.0f\n", budget, side == 0 ? 512 : side * kBlock, sides,
                            proposed ? "proposed" : "current", r.turns, tokens, r.parks_refused, r.superseded_lost_on_refusal,
                            tokens / 286.0);
            }
        }
    }
}
// threshold helper: the A length whose image first exceeds a budget
int threshold_tokens(double budget_mib) {
    for (int b = 1; b < 1100; ++b) if (image(0, b, {b}).bytes() * kUnit > budget_mib * 1048576) return b * kBlock;
    return -1;
}
struct PrintThresholds { PrintThresholds() {
    for (double m : {2048.0, 4096.0, 8192.0}) std::fprintf(stderr, "image exceeds %.0f MiB from %d tokens\n", m, threshold_tokens(m));
} } print_thresholds;
