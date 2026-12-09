# Cloud experiment results (CPU only, no model)

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5` (2026-12-08), engine 0.1.74.

Every experiment here ran in a cloud container with no GPU and no model weights. The container had 4 CPU cores and 15 GiB of RAM,
and ran Ubuntu 24.04 with g++ 13.3.0, CMake 3.28.3 and Python 3.13.

**Read this first.** These are synthetic results. The code under test is Strata's own production code, unchanged unless a
section says otherwise. The workloads, though, are generated: random operation sequences, Poisson arrivals, a modelled agent
session. Where a number comes from real hardware, the section names the doc and the machine it was measured on. None of these
results is a speed measurement of Strata on a GPU. The [local validation plan](local-validation-plan.md) lists the GPU runs that
would confirm or refute them.

The sources and raw outputs are in [cloud-experiments/](cloud-experiments/). Each section gives the command that reproduces it.

## Summary

| # | Experiment | Code under test | Result | Kind |
|---|---|---|---|---|
| E0 | The CPU test preset, as shipped | `ctest --preset cpu-check` | 209 tests, 0 failed, 3 skipped (with patch 1 applied) | Real run, CPU |
| E1 | Random operation sequences against the conversation cache | `engine/include/strata/core/conversation_cache.hpp` | A refused `put()` drops entries in 535-622 of about 58,000 refusals per seed (about 0.95%). The patched header: 0. | Synthetic |
| E2 | One long agent session replayed through the cache | the same header, plus the park order in `generate.cpp` | The ordering fix changes nothing on this path. A 2048 MiB budget makes every turn past about 136K tokens re-read the whole history. | Synthetic, sizes from a P100 measurement |
| E3 | Thread and address sanitizers on the parking code | segment pool, buffer pool, conversation cache tests | Clean | Real run, CPU |
| E4 | Admission order under load | `StrataEngine._admit_next` in `terminal/serve/server.py` | Short-first with 30 s aging gives FIFO results at 95% load. HRRN keeps short p99 at 17.4 s. | Synthetic, read time fitted to an RTX 3090 measurement |
| E5 | Expert cache trace replay | `terminal/tools/bench_eviction.py`, `replay_cache_policy.py` | **Blocked.** No routing trace exists in the repository. | Not run |

## E0. The CPU test preset

What it checks: whether the tests that need no GPU and no model all pass, and which CPU-capable tests the preset misses.

```sh
cd engine
cmake --preset cpu-check
cmake --build --preset cpu-check -j3
ctest --preset cpu-check
```

Results:
- 209 tests, 0 failed, 3 skipped (`io_priority_test`, `expert_parity`, `pool_test`). The build has 483 steps. This run had patch 1
  ([below](#patch-1-a-refused-park-keeps-the-older-copy)) applied, so the count includes the new
  `conversation_cache_property_test`.
- Five tests build and pass on the CPU, but they are registered only inside the CUDA/HIP macro
  (`engine/cmake/strata_gpu_engine.cmake`; the whole macro sits under `if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)`). So
  `cpu-check` never builds them:
  - `ple_residency_test`: 924 checks
  - `auto_cache_test`: 11 checks
  - `qwen35_sampling_test`
  - `exchange_storage_test`
  - `memory_guard_test`

  Patch 2 registers them in CPU-only builds. With it, all five pass in 1.35 s.

## E1. Random operation sequences against the conversation cache

Question: does `ConversationCache` keep its own contracts under any order of operations? #5697 states one of them for
`make_room()`: "the park is refused with the cache as it was". Does the same hold for `put()`?

Method: [conv_cache_fuzz.cpp](cloud-experiments/conv_cache_fuzz.cpp) includes the production header unchanged. It runs random
sequences of `put`, `make_room`, `take`, `best`, `pin`, `guard`, `drop_superseded` and `evict_oldest` on small synthetic images,
and checks these invariants after each step:

| | Invariant |
|---|---|
| I1 | `bytes()` equals the sum of the entries' bytes |
| I2 | After a successful `put()` or `make_room()`, the count and the bytes are within bounds |
| I3 | A pinned entry never leaves except through `clear()`, `take()` or `drop_superseded()` |
| I4 | The guarded borrow donor never leaves through `make_room()` or `put()` |
| I5 | A refused `make_room()` leaves the cache unchanged |
| I6 | A refused `put()` leaves the cache unchanged |

```sh
g++ -std=c++20 -O1 -g -fsanitize=address,undefined -I engine/include \
    docs/cloud-experiments/conv_cache_fuzz.cpp -o /tmp/conv_cache_fuzz
for s in 1 2 3 4 5 6 7 8; do /tmp/conv_cache_fuzz 200000 $s; done
# the patched header, with the pre-check equivalence oracle turned on:
g++ -std=c++20 -O1 -g -fsanitize=address,undefined -DHAVE_ROOM_AFTER_SUPERSEDED -I <patched-tree>/engine/include \
    docs/cloud-experiments/conv_cache_fuzz.cpp -o /tmp/conv_cache_fuzz_p
```

Results ([e1-results.txt](cloud-experiments/e1-results.txt); 8 seeds of 200,000 operations each):

| | Original header | Patched header |
|---|---|---|
| Refused `put()` calls that changed the cache (I6) | 535-622 per seed (about 0.95% of refusals) | 0 |
| I1-I5 violations | 0 | 0 |
| Order changes | 0 | 0 |
| Pre-check checks / mismatches | not applicable | about 120,000 per seed / 0 |

Cause: `put()` calls `drop_superseded()` (the older copies of this conversation) before `make_room()`. When `make_room()` then
refuses, the older copies are already gone. A refusal is possible because pinned prefixes and the guarded borrow donor cannot be
evicted. ASan and UBSan reported nothing.

How much this matters in production: less than the 0.95% suggests. See E2 and the [patch notes](#patch-1-a-refused-park-keeps-the-older-copy).

## E2. One long agent session through the cache

Question: in a realistic session, how many tokens are read again because a park was refused? Does the ordering fix change that?

Method: [park_replay.cpp](cloud-experiments/park_replay.cpp) drives the production header with the call order that
`generate.cpp`'s `park_source` uses today:
1. `drop_superseded` (`generate.cpp:15207`)
2. `make_room(estimate)` (`generate.cpp:15314`)
3. `put` (`generate.cpp:15451`)

It compares that order with the patched order: `room_after_superseded`, then the same three calls.

The workload:
- Conversation A starts at 16K tokens and grows by 4K per turn, up to 256K tokens (61 turns).
- Each turn, one side request (a subagent) runs between A's turns. It is 512 tokens (never parked: under the 1024-token minimum
  the server sends) or 8K tokens.

The sizes come from one measurement. `docs/RESEARCH_RUNS.md` reports the K/V of 258,655 tokens at `--kv int8` as 3.06 GiB, on a
Tesla P100 with Qwen3.8-Flash-Next IQ2_XS. That is 12,703 bytes per token. Recurrent checkpoints are "about 118 MiB each", and the
model keeps up to 6.

The budgets are 2048, 4096 and 8192 MiB. 2048 is what several published benchmark configs pass with `--conversation-cache-mib`
(for example `docs/bench-results/2026-12-03-qwen4-35b-a3b-2x-v100/README.md` and `2026-10-10-community-2x-p40-iq3_s`). Those
runs use other models, so their cliff sits at a different token count. 8192 is the engine's automatic cap
(`conversation_memory.hpp`, `auto_conversation_cache_mib`).

```sh
g++ -std=c++20 -O2 -I <patched-tree>/engine/include docs/cloud-experiments/park_replay.cpp -o /tmp/park_replay
/tmp/park_replay
```

Results ([e2-results.csv](cloud-experiments/e2-results.csv)). Re-read time assumes 286 tok/s, the P100 prompt rate in
RESEARCH_RUNS.md.

| Budget | Side request | Re-read tokens over 61 turns | Refused parks | Superseded copies lost | Re-read time at 286 tok/s |
|---|---|---|---|---|---|
| 2048 MiB | 512 | 6,205,440 | 31 | 0 | about 6.0 h |
| 2048 MiB | 8K | 6,840,320 | 31 | 0 | about 6.6 h |
| 4096 MiB | 512 | 245,760 | 0 | 0 | about 14 min |
| 4096 MiB | 8K | 757,760 | 0 | 0 | about 44 min |
| 8192 MiB | 512 or 8K | 245,760 | 0 | 0 | about 14 min |

Both orders gave identical numbers in every row.

Findings:
1. **The ordering fix does nothing on this path.** When A resumes, it `take()`s its parked copy out of the cache. When A parks
   again, no older copy of A is left to lose. The loss in E1 needs a copy that stays parked while a newer copy is parked:
   - a slot park beside the main session's copy,
   - a borrow donor,
   - a pinned or guarded refusal.
2. **The budget cliff is the real effect.** In this byte model, one image (K/V plus checkpoints) passes:
   - 2048 MiB at about 136K tokens
   - 4096 MiB at about 273K tokens
   - 8192 MiB at about 605K tokens

   Past that point every park is refused, and every turn reads the whole history again. With 512-token side requests, 2048 MiB
   re-reads 25 times as many tokens as 4096 MiB (9 times with 8K side requests).
3. The engine's automatic size (up to 8192 MiB) and Control's sizing (up to 128 GiB) avoid the cliff for this session. The cliff
   hits configs that set a small budget explicitly.

Unresolved assumptions:
- The bytes per token come from one model at int8 K/V. Another pack or K/V type moves the cliff.
- Checkpoint count and size are taken as fixed.
- The model ignores the RAM floor check (`generate.cpp:15324-15381`) and the SSD spill tier. Both could refuse more parks, or
  rescue some.

## E3. Sanitizers on the parking code

Each test was built as a single file with g++ 13.3 and run unchanged:
- `-fsanitize=thread`: `conversation_segment_pool_test`, `conversation_buffer_pool_test`
- `-fsanitize=address,undefined`: the same two tests, plus `conversation_cache_test`

Results:
- Segment pool: 3,778 checks.
- Buffer pool: 21 checks.
- Conversation cache: 14,408 checks.
- No report from any sanitizer.

These tests are mostly single-threaded. A clean TSan run shows only that the existing tests have no race, not that the GPU copy
threads have none.

## E4. Admission order under load

Question: Strata reads one new prompt at a time (the `ctl` lock in `server.py`). The opt-in `STRATA_ADMIT_SHORT_FIRST` picks short
prompts first, with an aging rule (`STRATA_ADMIT_MAX_WAIT_S`, default 30 s). Does it keep chat questions quick when agents send
long prompts, and does it starve the long ones?

Method: [admit_sim.py](cloud-experiments/admit_sim.py) imports the production `StrataEngine` and calls its real `_admit_next()`.
The module's clock is replaced by a virtual one, and the engine is never started. One prompt is read at a time. The read time
follows `0.15 + tokens / 4400` seconds. That line fits the prompt reads measured on an RTX 3090 with Qwen4-35B-A3B
(`docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md`: 546 tokens in 0.287 s, 4,020 in 1.00 s,
16,058 in 3.66 s).

The load is synthetic:
- Poisson arrivals.
- 30% long prompts (16K-64K tokens), 70% short ones (200-1,500).
- Load 0.5, 0.8 and 0.95.
- 3 seeds, 2 hours of virtual time each.

The policies:
- `fifo` (the default; `ADMIT_SHORT_FIRST=0`)
- short-first with 30 s aging (the shipped opt-in)
- short-first with 120 s aging
- short-first with no aging
- `hrrn`: highest response ratio next, (wait + read) / read. It is not in Strata; I added it to the script for comparison.

```sh
python -I docs/cloud-experiments/admit_sim.py terminal     # needs terminal/requirements.txt; runs in about 1 s
```

Results ([e4-results.csv](cloud-experiments/e4-results.csv); wait before the read starts, in seconds; the median of 3 seeds for each
statistic):

| Load | Policy | Short p95 | Short p99 | Short max | Long p99 | Long max |
|---|---|---|---|---|---|---|
| 0.8 | fifo | 56.0 | 75.8 | 85.5 | 71.1 | 83.5 |
| 0.8 | short-first, aging 30 s | 53.0 | 75.8 | 85.5 | 71.1 | 83.5 |
| 0.8 | short-first, aging 120 s | 11.4 | 13.4 | 14.8 | 74.0 | 89.6 |
| 0.8 | hrrn | 12.1 | 14.4 | 16.1 | 80.4 | 99.1 |
| 0.95 | fifo | 166.1 | 192.8 | 222.4 | 188.5 | 211.4 |
| 0.95 | short-first, aging 30 s | 166.1 | 192.8 | 222.4 | 188.5 | 211.4 |
| 0.95 | short-first, aging 120 s | 164.4 | 192.8 | 222.4 | 188.5 | 211.4 |
| 0.95 | short-first, no aging | 11.7 | 13.6 | 15.0 | 203.0 | 226.1 |
| 0.95 | hrrn | 14.9 | 17.4 | 20.6 | 230.0 | 251.6 |

Findings:
1. **Short-first with aging turns into FIFO exactly when it is needed.** `_admit_next()` ranks a request as "short" when its prompt
   is short **or** it has waited `ADMIT_MAX_WAIT_S`. Inside that class it orders by arrival. Once the queue is backed up past the
   aging window, every waiter counts as short, and the order is arrival order again. At load 0.95 the 30 s and 120 s settings give
   the FIFO numbers. This is read from the code (`server.py:2185-2195`) and shown by the simulation.
2. Short-first with no aging keeps short prompts under 15 s even at 0.95. Long prompts' p99 rises from 188 s to 203 s. Nothing
   starved here, but there is no bound.
3. HRRN keeps short p99 at 17.4 s at 0.95 and cannot starve: every waiter's ratio grows. The cost is long p99 230 s instead of 188 s.
4. At load 0.5 all policies are close (short p99 13-35 s).

Unresolved assumptions:
- Arrivals and the prompt-length mix are invented.
- The read-time line comes from one RTX 3090 and one model.
- The simulation leaves out:
  - prefix-cache hits that shorten reads,
  - BYIELD,
  - decode slowing the read,
  - CPython's lock not being strictly FIFO.
- A GPU run with `terminal/tools/serve_load.py` is needed before any default changes ([plan](local-validation-plan.md)).

## E5. Expert cache trace replay (blocked)

Strata has two replay tools:
- `terminal/tools/bench_eviction.py` replays a routing trace against fill-only, LRU, LFU-decay and the Belady oracle.
- `terminal/tools/replay_cache_policy.py` is a Python copy of `generate.cpp`'s `adapt()` lambda.

Both need an ordered `--dump-routing` trace. None is in the repository. The saved `STRP` expert profiles
(`terminal/serve/expert_heat.py`) hold ranks only: no counts and no order. A trace cannot be rebuilt from them.

The brief says not to invent routing traces, so E5 was not run. The tools' own tests pass
(`terminal/tools/test_bench_eviction.py`: 14 passed). One trace capture is the first item in the local plan.

## Patch 1: a refused park keeps the older copy

The file is [experimental-patches/0001-…](experimental-patches/0001-Engine-conversation-cache-a-refused-park-keeps-the-o.patch). It is on
branch `exp/park-refusal-keeps-superseded` (commit `516000a8f62649d0d0e502957cfafdf45cb0949f`), based on `3c18849`.
That branch was not pushed.

What it changes:
- A new read-only `room_after_superseded()` asks: would `make_room()` succeed once the superseded entries are gone? It counts
  only the entries `make_room()` can never evict (pinned, guarded).
- `put()` calls it first, and refuses with the cache unchanged.
- It allocates nothing, so the existing guarantee that a refusal allocates nothing still holds.
- The superseded rule moves into one `const` predicate, shared by `drop_superseded()` and the new check.

Tests:
- `conversation_cache_test`: the "ordinary refusal" case now expects the older copy to stay, and its prefix to still match.
  14,410 checks.
- New `conversation_cache_property_test`: 6 seeds × 40,000 steps, 693,839 checks in 0.56 s. It checks accounting, bounds,
  retention, unchanged state on refusal, and that the pre-check agrees with a real drop plus `make_room()` on a copy.
- A mutation check: putting the old order back fails 578 checks.
- The full `cpu-check` suite passes: 209 tests, 0 failed, 3 skipped.

**Limits.** Read these before merging.
- In production, `park_source` (`generate.cpp:15207`) calls `drop_superseded()` itself, before `make_room()` (15314) and
  `put()` (15451). The slot park goes through `park_source` too. So today the patch reaches only the restore-skip retry
  (`generate.cpp:21112`). `put_exchanged()` already checks `can_fit()` before it drops anything.
- Covering `park_source` needs a matching change in `generate.cpp`: call `room_after_superseded()` before the #342 drop block.
  That means moving the drop after the estimate and after the layer-split checkpoint move. It cannot be compiled here (no CUDA
  or HIP), so it was not written.
- E2 suggests the common single-conversation path loses nothing today either way. This is a correctness fix for a contract
  (#5697 extended to `put()`), not a speedup.

## Patch 2: the CPU preset runs five more tests

The file is [experimental-patches/0002-…](experimental-patches/0002-Engine-cpu-check-register-five-host-only-policy-test.patch). It is on
branch `exp/cpu-check-registers-host-policy-tests` (commit `10aa9ce0c4fe24b1f860a04308f2756e46ee7129`). That branch was not
pushed.

What it changes: it registers the five tests from E0 in `engine/CMakeLists.txt`, only when neither CUDA nor HIP is enabled.
5/5 pass in 1.35 s.

Not checked: a CUDA or HIP configure, to confirm there are no duplicate target names. There is no nvcc here. The guard is written
so a GPU configure skips the block.

## Failed and negative experiments

These are kept on purpose.

1. **The first design of patch 1 broke an existing test.** It set superseded entries aside and put them back on refusal. That
   allocated memory on the refusal path. `conversation_cache_test` injects `bad_alloc` and requires that a refusal allocates
   nothing, so it failed. The design was dropped for the read-only pre-check.
2. **The first equivalence oracle was wrong.** It compared the pre-check with a copy of the cache, and disagreed in about 0.4% of
   cases. The cause: copying a `ConversationCache` copies its vectors without their spare capacity, while `bytes()` counts
   capacity, so the copy's total no longer matches its entries. With `shrink_to_fit()` on the synthetic images there were 0
   mismatches in about 960,000 checks. A side note for maintainers: a copied `ConversationCache` has inconsistent accounting.
   Production never copies one.
3. **The first E2 byte model overstated sizes.** It kept token ids for every checkpoint of every turn, at 64 times scale. Fixed by
   keeping ids only on the last turn's checkpoint. The cliff numbers above are from the fixed model.
4. **The ordering fix has no effect in E2** (finding 1 there). This is a negative result for patch 1's impact.
5. **llama.cpp's `test-backend-ops` on a CPU-only build tests nothing by default**: it skips the CPU backend, which is its
   reference. With `-b CPU` it compares the CPU with itself (98/98 GDN cases "OK"). That is a smoke test, not a check.

## Blockers recorded

| Blocker | Effect |
|---|---|
| The "attached benchmark reports and system handoff" were not attached | All evidence comes from the repository's docs and code comments |
| No `--dump-routing` trace anywhere | E5 not run |
| No GPU, no nvcc, no hipcc | `generate.cpp` cannot be compiled; no GPU configure check of patch 2 |
| `download.pytorch.org` refused by the network policy (HTTP 403) | No CPU torch, so vLLM's CPU-friendly scheduler and BlockPool tests were not run |
| SGLang's CPU unit tests | The attempt to run them was denied by this session's permission check, and not retried. Not run. |
