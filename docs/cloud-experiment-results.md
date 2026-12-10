# Cloud experiment results (CPU only, no model)

Date: 2026-12-09, revised the same day (E6-E9, patches 3 and 4; E10 for revision 3; E11-E12 for revision 4; E13-E15 for revision 5). Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`
(2026-12-08), engine 0.1.74 in the docs (CMake says 0.1.78); production on the reference computer is 0.1.76.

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
| E6 | Wrapped-CUDA policy tests on a CPU (revision 2) | `expert_source.cpp` and friends, through stub CUDA headers | `split_lend_complement_test` PASS at `3c18849` and with patch 3; `single_lend_complement_test` PASS | Real run, CPU |
| E7 | Patches 3 and 4 against the CPU preset (revision 2) | each branch, and all four patches together | 208/208 per branch; 214/214 for the four together; 3 skipped each time | Real run, CPU |
| E8 | Host syntax check of `generate.cpp` (revision 2) | `generate.cpp` at `3c18849` and with patches 1-4 | Passes with stub CUDA headers and the q4_lite defines. Not a compile. | Real run, CPU |
| E9 | Patch application from the base commit (revision 2) | the commands in the validation plan, R1 | All four apply to `3c18849` in a fresh clone; `git am` and cherry-pick give the same tree | Real run, fresh clone |
| E11 | CUDA compile for SM 8.9 without a GPU (revision 4) | `strata` of `3c18849` and of the stack, CUDA 12.9; the two wrapped lend tests | Both compile and link with no error and no new warning; both lend tests build against the real toolkit and pass on the CPU | Real run, compile only |
| E12 | CUDA compile of the three upstream branches (revision 4) | `strata` of `exp/batch-itl-target`, `exp/kv-host-lazy`, `exp/kv-pool` | All three compile and link beside a fresh unmodified build, settings match, no new warning | Real run, compile only |
| E13 | The orchestration against the mock engine (revision 5) | `validate_local.py`, `run_arm.py`, `mem_guard.py`, the server with `--engine mock` | A clean arm, a hung driver, a guard stop, a void arm, a server never ready and an escaped daemon each end with the expected exit code and nothing left running. A guard stop used to leave the server and engine running; fixed. | Real run, CPU, mock engine |
| E14 | The engines kept as a bundle for Ubuntu 24.04 (revision 5) | five engines from one `build_pair.py` run; `make_bundle.py`; `fetch_bundle.sh` | Settings match; engines need at most GLIBC_2.38 and GLIBCXX_3.4.32; the runtime from a 9-package lockfile is byte-identical; fetched from the fork's branch into an empty folder, every checksum matched | Real run, CPU |
| E15 | #8908 under failure injection, random sequences and sanitizers (revision 5) | `KvPoolManager` with a fake CUDA driver; the branch's `server.py` with a fake engine | 428 injected failures all roll back; ASan and UBSan clean; 10 server findings shown by tests. A larger pool gives a smaller VMM budget; a restart during a pool wait desynchronises the server. | Real run, CPU |
| E16 | #8908's request isolation, fixed on a separate branch (revision 6) | `exp/kv-pool-fix`'s `server.py` against the fake pooled engine | The pull request's server gave one request's tokens to another after a restart during a pool wait, and inside a reply under random restarts. Fixed, then four findings of a second review and one of an outside audit (a restart between the check and the write) fixed: 48 tests pass (3 known non-isolation findings stay marked), 200 random restart sequences and 300 random load sequences clean, the 14 batch-server test files 186/186 | Real run, CPU, fake engine |
| E17 | Pool exhaustion without ending the engine (revision 6) | every `--kv-pool` failure path in `generate.cpp`; `KvPoolManager` tests | One path ended the engine (a session restore the pool cannot hold, `--batch 0` only); fixed to refuse. Preemption's shortfall after an allocation failure fixed. Tests 150 seeds, ASan and UBSan clean; the engine compiles, not run on a GPU | Real run, CPU; compile only |
| E18 | The runner checks the driver's arguments, and a baseline-only mode (revision 6) | `validate_local.py` with the mock engine; the bundle rebuilt with six engines | A wrong option and a usage error stop the run before any model loads; `--baseline` then `--resume` runs A1 alone, then the rest; the six-engine bundle fetched from GitHub passes every check this container can pass | Real run, CPU, mock engine |
| E19 | An adversarial review of the runner, proven by runs (revision 6) | `validate_local.py`, `run_arm.py` with the mock engine and the reviewer's fake drivers | 12 findings (a helper left running, lost rows, a stale `--resume`, no stop on SIGTERM, a killed `tail -f`, false option failures, a path with a space, the wrong `from:` budget, an unchecked server path, braces, a leaked `--help` helper, `--baseline --arms`). All 12 fixed; each reproduction rerun behaves as intended | Real run, CPU, mock engine |
| E10 | An unmodified and an experimental build from one commit (revision 3) | `build_pair.py` on `3c18849` and `exp/stack-3c18849` | Same settings, both build; the conversation cache test passes 14,408 checks unmodified and 14,422 with the patches | Real run, CPU |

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
It is pushed to the authorized fork, `reldo-dev/Strata`, and not merged.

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
branch `exp/cpu-check-registers-host-policy-tests` (commit `10aa9ce0c4fe24b1f860a04308f2756e46ee7129`). It is pushed to the
authorized fork, `reldo-dev/Strata`, and not merged.

What it changes: it registers the five tests from E0 in `engine/CMakeLists.txt`, only when neither CUDA nor HIP is enabled.
5/5 pass in 1.35 s.

Not checked: a CUDA or HIP configure, to confirm there are no duplicate target names. There is no nvcc here. The guard is written
so a GPU configure skips the block.

## E6. Wrapped-CUDA policy tests on a CPU (revision 2)

What it checks: whether the engine's own `split_lend_complement_test`, which is registered only in GPU builds, can run with no
CUDA toolkit, so that a one-GPU version of its rule can be tested here.

How: [cloud-experiments/cpustub/](cloud-experiments/cpustub/) has host-only `cuda_runtime.h`, `cuda.h` and `cuda_fp16.h`, a
plain-memory `cuda_stub.cpp`, and `tools/run_stub_test.sh`. The script compiles the real `expert_source.cpp`,
`expert_cache.cpp`, `remote_experts.cpp`, `conversation_memory.cpp`, `platform/memory.cpp`, `expert_layout.cpp`, `pinned.cu`
(as C++) and `kernels/cpu/pool.cpp`, then links the test with the 13 `--wrap` flags CMake uses.

```sh
docs/cloud-experiments/cpustub/tools/run_stub_test.sh engine engine/tests/core/split_lend_complement_test.cpp /tmp/slt
```

Results:
- `split_lend_complement_test` at `3c18849`: PASS.
- With patch 3 applied: `single_lend_complement_test` PASS, `split_lend_complement_test` PASS.
- With all four patches applied: both PASS.

Limits: the stubs only stand in for the calls these tests reach. The link ignores unresolved symbols, so a path that reaches an
unstubbed call would crash, not fail to link.

## E7. Patches 3 and 4 against the CPU preset (revision 2)

`cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check`, in a separate worktree per branch,
and once with all four patches applied in order to `3c18849`:

| Tree | Tests | Failed | Skipped |
|---|---|---|---|
| `exp/single-gpu-lend-reserve` (patch 3) | 208 | 0 | 3 (`io_priority_test`, `expert_parity`, `pool_test`) |
| `exp/recurrent-state-accounting` (patch 4) | 208 | 0 | 3 |
| Patches 1-4 together | 214 | 0 | 3 |

Patch 3's own test is not in this preset: like the split test it is registered only in GPU builds (it needs the `--wrap` link),
so E6 is where it ran. Patch 4's checks are in `conversation_cache_test`: 14,420 checks with patch 4 alone, 14,422 with patches 1
and 4.

## E8. Host syntax check of `generate.cpp` (revision 2)

What it checks: that the uncompiled `generate.cpp` hunks of patches 3 and 4 at least name real variables and types.

```sh
docs/cloud-experiments/cpustub/tools/syntax_check_generate.sh engine
```

It runs `g++ -std=c++20 -fsyntax-only` with the stub headers and `STRATA_HAVE_DFLASH2`, `STRATA_WITH_LOOP`, `STRATA_KV_FP8`,
`STRATA_Q4_OPT` and `STRATA_PREFILL_FUSED`, and the q4_lite geometry header. The stubs needed four rounds of additions (graph
types, `cudaStreamQuery`, `cudaLaunchHostFunc`, default stream arguments, template `cudaMalloc`). Then:
- `3c18849` unchanged: no errors.
- Patch 3 alone, patch 4 alone, and patches 1-4 together: no errors.

This is not a compile. Device code, `#ifdef` branches for HIP, Windows and Metal, the link and the run are all untested. The first
real compile of these hunks is plan R1.

## E9. Patch application from the base commit (revision 2)

Revision 1's plan ran `git am docs/experimental-patches/…` after switching to `3c18849`. That cannot work: the patch files are on
the docs branch, not on the base. The revised plan (R1) takes them out with `git archive` before switching.

Tested on 2026-12-09 against the pushed fork, in a fresh blob-less clone (`git clone --filter=blob:none
https://github.com/reldo-dev/Strata`), with the plan's commands as written:
- `git fetch origin claude/local-inference-runtime-0euzj5`, `git archive FETCH_HEAD docs/experimental-patches
  docs/cloud-experiments | tar -x`, `git switch -c exp/validate 3c18849…`, `git am --keep-non-patch …/000*.patch`: the four
  patches applied in order with no conflict, titles kept as `[Engine] …`.
- The cherry-pick route (`git fetch` of the four `exp/` branches, `git cherry-pick 516000a8f 10aa9ce0c 1694563e0 d2b2cb2f2`):
  the same tree, `a167601ae9aed82711a1b9e41bac7be37adc3c1a`. That is the tree E7 ran (214 tests, 0 failed).
- The three tools ran from the extracted folder with `python3 -I`: `mem_guard.py --selftest`, `safe_test_config.py --selftest`
  and `tier_reads.py --selftest` PASS; `cpustub/tools/syntax_check_generate.sh` on the patched tree passes.

A first attempt with `git am -k` also applied cleanly, but `-k` keeps `[PATCH]` in each title as well; the plan uses
`--keep-non-patch`. Not tested: PowerShell's `Get-ChildItem` form, and Windows `tar` (both ship with Windows 10 and later).

## E10. An unmodified and an experimental build from one commit (revision 3)

Revision 3 compares two engines built here from the same commit with the same settings, not the test engine against production
0.1.76. `docs/cloud-experiments/build_pair.py` makes both: two detached worktrees (the foundation and the experimental branch),
one configure line for both, one build target, and a `manifest.json` with both commits, the patches between them, the compilers
CMake found and each program's SHA-256. It stops (exit 2) if the experimental branch is not built on the foundation, if the two
builds differ in compiler, compiler version, build type, CUDA architectures, flags, generator or geometry, or if a worktree has
local changes.

Tested on 2026-12-09, in this container, with the cpu-check preset's settings and the conversation cache test as the target (no
CUDA here):

```sh
python3 docs/cloud-experiments/build_pair.py --selftest --repo . \
    --base 3c18849d1ec6a9d737c05a691b0f339f502da6e5 --exp exp/stack-3c18849
```

- `exp/stack-3c18849` is the four experimental commits cherry-picked onto `3c18849`, unchanged. Its tree is
  `a167601ae9aed82711a1b9e41bac7be37adc3c1a`, the tree E7 and E9 tested.
- Both trees configured with the same arguments; the settings check found no difference; both worktrees were clean.
- `conversation_cache_test`: 14,408 checks passed on the unmodified build and 14,422 on the experimental one (patches 1 and 4
  add the 14). The two programs differ, as they must.
- Total time 19 s on 4 cores.

Not tested: the CUDA build of `strata` itself (no nvcc here), and Windows. On Windows the script needs the compilers on the
PATH, as the release build does ("x64 Native Tools" prompt). The settings check reads the CUDA compiler version from CMake's
own files, so it covers a CUDA toolkit that changed between the two builds.

`safe_test_config.py` gained `--exe`, `--name` and `--add-args`, so each test config names one test engine and never the
installed one. Its self-test covers them and still checks that the production config is only read.

## E11. CUDA compile for SM 8.9 without a GPU (revision 4)

Question: can the cloud catch compile errors before the laptop does?

Setup, all in a scratch folder, nothing system-wide:
- NVIDIA's download host was blocked in this container. PyPI's CUDA wheels were reachable, but `nvidia-cuda-nvcc-cu12`
  ships `ptxas` and NVVM without the `nvcc` driver, so it cannot build the engine.
- conda-forge was reachable. A `micromamba` binary from conda-forge installed CUDA 12.9 (nvcc 12.9.86, cudart, cuBLAS,
  CCCL, the driver and NVML headers and stubs): 1.4 GB. 12.9 is the toolkit of the release's `cuda12` Windows variant.
- `docs/cloud-experiments/cuda-compile/cloud_cuda_compile.sh` repeats the whole setup and the builds in one command.

Builds, with `build_pair.py` and the release build's arguments plus `-DSTRATA_GEOMETRY=q4_lite` and
`-DCMAKE_CUDA_ARCHITECTURES=89-real`, host g++ 13.3, Ninja, 4 jobs:
- `3c18849` (unmodified): 151 of 151 steps, 66 of them nvcc, 0 errors. About 45 minutes while two other CPU builds shared the
  4 cores; about 5 minutes on the same 4 cores when idle (E12). The program is 60 MB
  and `strata --geometry` prints `q4_lite`. It links `libcudart`, `libcublas` and `libcublasLt` and needs no `libcuda` to
  start, so the cloud can link it without a driver.
- `exp/stack-3c18849` (the four patches): 151 of 151, 0 errors. **This is the first real compile of patch 3's and patch 4's
  `generate.cpp` hunks** and of patch 3's `expert_source.cpp` change. The warnings of the two builds are the same 57 lines;
  the one difference is a line number that moved (`generate.cpp`, an unused variable that is in the foundation too).
- `manifest.json`: settings match (CUDA 12.9.86, `89-real`, the same flags), both worktrees clean.

The wrapped lend tests, with the real toolkit instead of the stub headers of E6: a configure of the stack with CUDA on and
`STRATA_BUILD_TESTS=ON` succeeds (no duplicate test target from patch 2; it registers `single_lend_complement_test` and
`split_lend_complement_test`). Both build with nvcc 12.9 and pass on this CPU without a GPU: their CUDA calls are replaced at
link time (`--wrap`), so nothing reaches a driver.

What this does not show: anything about GPU behaviour, correctness or speed. No kernel ran. The programs take `libstdc++`
from the toolkit folder through their RPATH and are not meant to be shipped or run.

## E12. CUDA compile of the three upstream branches (revision 4)

The same toolkit and arguments as E11, one `build_pair.py` run: the unmodified tree once and the three upstream branches, each
alone (`--exp itl=exp/batch-itl-target --exp kvlazy=exp/kv-host-lazy --exp kvpool=exp/kv-pool`).

| Build | Tree | Steps | Errors | Warnings beside the unmodified build | Program |
|---|---|---|---|---|---|
| unmodified `3c18849` | `0cee3826c` | 151 | 0 | (52 distinct, the reference) | 60.05 MB |
| #9041 `exp/batch-itl-target` | `7b5d2efb8` | 151 | 0 | none new | 60.05 MB |
| #8712 lazy K/V `exp/kv-host-lazy` | `5a8f8f706` | 151 | 0 | none new | 60.08 MB |
| #8908 `exp/kv-pool` | `1bf6228d0` | 152 | 0 | none new | 60.27 MB |

- `manifest.json`: settings match for all four (CUDA 12.9.86, `89-real`, the same flags); every worktree clean. Every program
  prints `q4_lite` for `--geometry`.
- Each full build took about 5 minutes on 4 idle cores (18:54-18:59, 18:59-19:04, 19:04-19:09, 19:09-19:14 UTC).
- ccache 4.14 was tried as the compiler launcher, so that files the trees share would compile once. It found 0 hits in 561
  cacheable calls, so every tree compiled in full; it is not used in the script. The 5-minute builds are the cores alone.
- The unmodified program built here has a different SHA-256 from the one built in E11 (the build commands changed with the
  launcher). Programs are only compared within one `build_pair.py` run.

Compile only: no kernel ran, and the lazy K/V's Linux-only code compiled because this is Linux. Windows builds were not tried.

## E13. The whole orchestration against the mock engine (revision 5)

What it checks: that `validate_local.py` (checks, then every arm, then the summary) handles the failures a long laptop run can
meet, and leaves nothing running. It runs the real `run_arm.py`, `mem_guard.py`, `safe_test_config.py`, `plumbing_driver.py`
and the real `terminal/serve/server.py` with `--engine mock`. Only the engine and `conctest2.py` are stand-ins.

```sh
python -m venv tv && tv/bin/pip install -r terminal/requirements.txt
tv/bin/python docs/cloud-experiments/validate_local.py --selftest --python tv/bin/python
tv/bin/python docs/cloud-experiments/run_arm.py --selftest
python3 docs/cloud-experiments/mem_guard.py --selftest
```

| Arm in the dry run | What it does | Expected and got |
|---|---|---|
| A1 | The plumbing check, then a second driver; 4 requests from 2 users, streamed and not | exit 0; drivers 0, 0; 4 of 4 answered |
| A2 | A driver that hangs; a 3 s driver limit | exit 4; the driver recorded as "timeout"; nothing left |
| A3 | A driver that lowers the (fake) available RAM to 1 GiB | exit 3: the guard stopped the tree; lowest available 1.0 GiB in the summary |
| A3v | An arm that requires "strata kv-pool: ON", which the mock never prints | exit 10, void |
| A4 | A server that never binds, with an "engine" in a session of its own | exit 6 after the 4 s limit; the "engine" is gone |
| A5 | A server that leaves a double-forked daemon behind, outside the tree | exit 7; the sweep by command line found and killed it |
| then | One engine file changed after the run | the check step fails on its SHA-256 and starts nothing (exit 1) |

Every arm had its own test config, with the bundle's engine, the arm's own spill folder (gone after the arm) and no
`--conversation-spill-persist`. After the run no process with the test folder in its command line was left, and the port was free.
The dry run takes about 40 s.

One fault was found by reading the server and then reproduced: the guard used to stop only its child's process group. The
server starts the engine in a group of its own (`terminal/serve/lifeline.py`), `run_arm.py` started the server in a session of
its own, and `run_arm.py` died on SIGTERM without its cleanup. On the laptop a guard stop would have left the server and the
engine running with their memory. With the old `mem_guard.py`, a child in its own session was still alive after the stop
(reproduced here). Both tools now stop the whole tree by parent links, and `run_arm.py` cleans up on SIGTERM; `mem_guard.py
--selftest` has the case (a grandchild in its own session that ignores SIGTERM).

Real run, CPU, mock engine. It shows the plumbing works; it measures nothing.

## E14. The engines kept as a bundle for Ubuntu 24.04 (revision 5)

What it checks: that the five engines the plan runs can be kept and moved to the laptop as files that are checked, complete
and independent of this container. Commands (`S` is the scratch folder, the toolkit as in E11):

```sh
python3 docs/cloud-experiments/build_pair.py --repo . --out $S/pair-bundle --base 3c18849d1ec6a9d737c05a691b0f339f502da6e5 \
    --exp stack=exp/stack-3c18849 --exp itl=exp/batch-itl-target --exp kvlazy=exp/kv-host-lazy --exp kvpool=exp/kv-pool \
    --target strata --jobs 4 [the release --cmake-arg list of the plan, with the toolkit's nvcc]
python3 docs/cloud-experiments/make_bundle.py --pair $S/pair-bundle --cuda $S/cuda129 --runtime-env $S/cuda-rt \
    --out $S/bundle-final/strata-validation-3c18849 --repo . --patchelf patchelf --micromamba micromamba --pack $S/pack-final
```

| Check | Result |
|---|---|
| One `build_pair.py` run, five engines | `settings_match` true; every worktree clean. Commits `3c18849d1`, `711ee52f3`, `b2a2ce7bd`, `f6759b2eb`, `33063c79b`. |
| Library path | Set to `$ORIGIN/../lib` with patchelf; the container's toolkit path is gone. The manifest keeps both SHA-256s of each engine. |
| `ldd` in a clean environment | Every library from `lib/` or `/lib/x86_64-linux-gnu`; libstdc++ and libgcc_s from the system. |
| Symbol versions against Ubuntu 24.04 (glibc 2.39, GLIBCXX_3.4.33) | Engines need at most `GLIBC_2.38`, `GLIBCXX_3.4.32`, `CXXABI_1.3.13`; the CUDA libraries at most `GLIBC_2.27`. |
| `strata --geometry` | `q4_lite` for all five, without a GPU. |
| The runtime from a lockfile | 9 conda-forge packages (`libcublas 12.9.2.10`, `cuda-cudart 12.9.79` and their dependencies) give libraries byte-identical to the build toolkit's. |
| Size | The engines, the five servers, the tools: one 67 MiB `.tar.xz` (under GitHub's 100 MiB file limit). The CUDA libraries would add 820 MiB, so they are not in git. |
| Kept | On the fork's branch `exp/validation-bundle`, with `SHA256SUMS`, `manifest.json`, `runtime-lock.txt`, `toolkit-lock.txt` and `fetch_bundle.sh`. A GitHub release was refused for this session type. |
| The laptop path, run here | `fetch_bundle.sh` from GitHub into an empty folder: every SHA-256 matched, micromamba (pinned by hash) installed the runtime, all three libraries matched the bundle's checksums, the venv was made, five engines printed `q4_lite`. Then `run_validation.sh --check` ran every check and refused to start for the expected reasons only: no GPU, no model file. |

Real run, CPU, no GPU. What it cannot check: that the NVIDIA driver on the laptop loads these engines and the model. The check
step's `--geometry` does not touch the GPU, so arm A1's start is the first real load.

## E15. #8908 (`--kv-pool`) under failure injection, random sequences and sanitizers (revision 5)

What it checks: the pull request's own code, unchanged, on a CPU. The engine side is the real `KvPoolManager`
(`engine/src/core/kv_pool.cpp`, `vmm.cpp`). The server side is the real `terminal/serve/server.py` of the branch. Nothing new
simulates the engine: the engine test reuses the `-Wl,--wrap` seam of the lend tests, and the server test reuses the fake-engine
pattern of `terminal/serve/test_parallel.py`. Both test branches add tests only; the pull request's code is not changed.

**Engine side** (branch `exp/kv-pool-tests`, `engine/tests/core/kv_pool_manager_test.cpp`, registered in the CUDA test build
like the lend tests):
- A fake CUDA runtime and driver (pinned memory, VMM reserve, create, map, unmap, release) that flags any contract violation:
  a double release, a double map, an unmap of something not mapped, a release while mapped. Device addresses are
  non-canonical, so a host read of one crashes.
- Failure injection at every call: 428 failure points (20 in init, 372 in `ensure_owner`, 36 in `transfer_owner`). Rollback
  was complete at every one: counters, pinned blocks, handles and mappings back to the state before the call.
- Random sequences: 150 seeds of 300 steps (admit, grow, transfer, release, copy, with random failures), with a tag per slab
  that detects lost or mixed data. A mutation check: six deliberate bugs, each caught.
- Results: PASS with plain g++ -O2 (38 s), PASS under ASan and UBSan with no report (1 min 25 s); in the CUDA 12.9 build,
  `ctest -R kv_pool` 7 of 7 (one test, and six known-failure entries that turn red when their defect is fixed). TSan was not
  run: the paths under test use no threads.
- Reused unchanged: `conversation_validation_test` (972 checks) and its transfer variant (2,111 checks) pass on the branch's
  build, the same counts as the unmodified build.

**Server side** (branch `exp/kv-pool-server-tests`, `terminal/serve/test_kv_pool_serve.py` and `fake_kvpool_engine.py`):
- A fake engine that speaks the serve protocol and the pool's lines ("kvpool full", "budget exceeded", preemption, overflow),
  logs every protocol violation, and gives each prompt a reply that any continuation can be checked against token by token.
- 39 tests: 29 pass, 10 are `expectedFailure` and each shows one finding (each was also run without its mark, to check it
  fails for the reason it names). Every test dumps all stacks on a hang. The file takes 54 s; three repeats, no flake.
- A randomized test: 24 seeds by default, 2 or 3 slots, small budgets, random arrivals, cancels, disconnects, preemptions
  and refusals. Per seed: every request ends exactly once, its tokens are a prefix of its uninterrupted reply, nothing is
  left busy or claimed, no protocol violation, no leaked thread. A long run of 400 seeds found one finding (a cancel that
  meets the pool's refusal ends as an error); then 500 seeds passed in 327 s, with 370 preemptions, 1,515 refusals, 685
  slot releases and 898 cancels. It does not restart the engine, so it cannot find the restart finding below.
- The branch's existing batch tests (14 files): 186 passed, 7,030 subtests, 0 failed.

What was found (the architecture review lists all, with their lines):

| Finding | Where | Evidence | For the reference configuration |
|---|---|---|---|
| A larger `--kv-pool-tokens` gives a smaller VMM budget: 114 chunks at 65,536 tokens, 97 at 131,072, where a 16K and a 19K conversation no longer fit together | `kv_pool.cpp:171-178` | test, and read here | **High** for arm A6 as planned in revision 4; the plan now adds `STRATA_KV_POOL_VRAM_MIB=228` |
| An engine restart while a request waits for the pool: the request reads the old engine's lines, a slot of the new engine stays busy for good, and every later request is one exchange out of step | `server.py:2665-2670` (the other re-takes at 2409, 2429, 2571, 2587 refresh the engine's queues; this one does not) | `expectedFailure` test, and read here | High when it happens; needs an engine death during a pool wait |
| A restore into a pool full of idle slots stops the engine | `conversation_snapshot.cpp:757`, `generate.cpp:20731-20741` | static | Medium |
| When pinned RAM cannot be allocated, the shortfall is reported as 0 and the policy preempts other slots for nothing | `generate.cpp:18806-18842`, `kv_pool.hpp:321` | test (policy), static (loop) | Medium, under RAM pressure |
| A request waiting for the pool has no deadline, and a preempted one no priority over later arrivals | `server.py:2458, 2607`; `2776-2791` | `expectedFailure` tests | Medium |
| `STRATA_KVPOOL_MAX_PREEMPTS` is not a hard bound | `kv_pool.hpp:315-317` | test | Low to medium |
| The device slab table of a released or moved owner still points at freed or another owner's memory | `kv_pool.cpp:700-710, 828-848` | test | Low today: every kernel path found uploads the table first (static) |

Real run, CPU. Nothing here ran on a GPU: the kernels that read the slab tables, real VMM on the RTX 4060, the speed of
preemption and re-admission, and the engine's real line order are arm A6's.

## E16. #8908's request isolation, fixed on a separate branch (revision 6)

What it checks: that with `--kv-pool`, a request only ever receives its own tokens, ends exactly once, and leaves nothing
held, through pool refusals, cancels, preemption and engine restarts. The pull request (`exp/kv-pool`, `33063c7`) is not
changed. The fix is on `exp/kv-pool-fix`, which is `exp/kv-pool` plus both test branches, then:

- `81da56f` **[Other]**: `terminal/serve/server.py` only.
- `864f933` **[Engine]**: the exhaustion fix of E17.
- `5589824` **[Other]**: a hang limit per random restart seed in the tests.
- `529287e` **[Other]**: four more server fixes, from an independent review of `81da56f` (below).
- `dc691d2` **[Other]**: a request's line is checked when it is written, not before (an outside audit, below). The bundle's
  `kvpoolfix` server is this commit. Its engine is the same file as at `864f933`.

**The bug.** After "ERR BGEN: kvpool full" the server gives its slot and the control lines back and waits for another slot
to release room. Then it tries again.
- In the pull request, the retry took the control lines inline, but kept the engine generation (`born`) and the line
  queues it noted before the wait. After a restart during the wait, its next admission went to the new engine while it
  read the old engine's queue. The new engine's answer then waited on the control lines, and the next request read it as
  its own.
- A first fix only removed that inline take and left it to the slot-pick loop. The loop takes the lines back only after
  waiting for a slot. With a slot free at once, the admission went out without the control lines and with the old `born`.
  The trace (`STRATA_BATCH_TRACE=1`) shows it: a `BGEN` sent with `holding False`, `born 1`, while the engine was already
  generation 2.
- The fix: after the wait, the request takes the control lines again and notes the engine and queues it now has, as every
  other re-take in `generate_batched` does (the #4451 rule).

The same commit fixes the other server findings of E15:
- a release between the engine's check and the wait is no longer missed;
- a pool that stays full with nothing else running ends after 3 paced tries with `GpuBusy` (HTTP 503, Retry-After 5),
  instead of an unpaced resend loop;
- the queue deadline still applies while a refused request waits;
- a cancel that meets a refusal ends as cancelled;
- "ERR GEN: kvpool full" on the solo path waits like a slot admission, instead of a 400;
- the overflow error without `--batch` raises `EngineKvPoolOverflow`.

**The second review.** A second agent was given `81da56f` and asked to break it, and to prove each finding with a run
(pstack's `interrogate`, applied by hand). It reported four. Each is now a test that fails on `81da56f` and passes on
`529287e`:
- **A restart between taking the control lines and the send.** `restart()` sets the new engine process first and moves the
  engine generation only once the engine is ready. An admission sent in between went to the new engine while the request
  read the old engine's queues, and the next request read its answer. Admissions now go through `_send_for(born, …)`, which
  refuses a send to another generation, or while a restart is under way. This window is older than the pool: the pull
  request's parent shows it too.
- **The queue deadline.** It applied only inside the pool wait. A refused request with a 1 s deadline waited 9.4 s behind
  another request's prompt read, and could then still run. It now applies to every wait of a refused request that has no
  output yet: the control lines, a slot, the pool.
- **A stale pool deadline.** A later pass on the same request (the thinking-budget wrap-up) failed with `QueueWaitExpired` at its
  first refusal. The deadline is now dropped once the request is admitted.
- **No `--batch`.** "ERR GEN: kvpool full" was a 400. It is now a 503 with Retry-After, as with `--batch`.

**An outside audit.** A test written outside this work (`audit_restart_gap.py`) ran a restart to completion between
`_send_for`'s check and the write. On `529287e` it failed: request A's `BGEN` went to the new engine, and the next request,
C, received `[124000]`, the first token of A's reply, instead of its own. The check was right but too early: `_send` reads
the engine process only at the write. Now `_send` reads the process first, then runs the request's check under the write
lock: the same engine generation, and no restart under way. A restart sets a new process only while `starting` is set, and
moves the generation before it clears it, so a line can reach only the engine whose queues the request reads. The STOP of a
solo read and the BSTOP of a slot released in the background get the same check. Upstream's `_send_for` checks and then
writes the same way (from reading the code at `3c18849`; not run there). Not changed: the BCO lines of
`STRATA_COALESCE_PREFILL`, which is off unless a Strix Halo option is set. The audit is now a regression test, with a second
one for the STOP and BSTOP check. Both fail with the new check removed.

Three findings stay marked `expectedFailure`, because they are not ownership bugs: F5 (a preempted request has no priority
over a later one), F8 (a server-side stop frees the slot's cached conversation) and F11 (a waiting request is not counted
in the status).

**New tests** (class `Isolation` in `test_kv_pool_serve.py`):
- a restart while two requests wait for the pool;
- a restart during a slot admission's prompt read;
- a restart during a solo leg;
- a cancel while waiting, then a restart;
- a pool that stays full: a 503, the same engine process, and exact replies after;
- a restart between taking the control lines and the send, at two points;
- a restart that finishes between the check and the write (the outside audit), and the same check for STOP and BSTOP;
- the queue deadline while a refused request waits for the control lines;
- a later pass on the same request after a pool wait;
- "kvpool full" without `--batch` over HTTP (a 503);
- seeded random restarts (`STRATA_KVPOOL_RESTART_SEEDS`, 8 by default): 3-6 requests of every kind (slot, solo,
  pool-refused, preempted, cancelled), then a restart at a random moment.

Every test checks four things:
- each request's tokens are a prefix of its own reply, and the whole reply when it completed;
- an error is one of `EngineDied`, `EngineClosing`, `GpuBusy` or `QueueWaitExpired`;
- the next two requests read exactly their own replies;
- slots, claims, waiters and the control lock are free, with no frame dropped as stale.

| Run | Pull request's server (`cc84a47`) | First fix (`81da56f`) | Second fix (`529287e`) | Fixed server (`dc691d2`) |
|---|---|---|---|---|
| `test_kv_pool_serve.py`, all | 29 passed, 10 known failures (E15) | 42 passed, 3 known failures (F5, F8, F11), 59 s | 46 passed, 3 known failures | 48 passed, 3 known failures, 71 s |
| The four tests of the second review, each run alone | not run | 4 fail | 4 pass | 4 pass |
| The outside audit (`audit_restart_gap.py`, as uploaded) | not run | not run | fails: C reads `[124000]` | passes |
| `Isolation`, 24 random restart seeds | Requests that never end; a `ValueError` instead of a 503; another request's tokens in a reply, for example `320058, 326000` (a request with seed 13 started its reply inside one with seed 10) and a next request whose first token was another request's | 6 passed | passed | passed |
| `test_random_restarts`, 200 seeds | not run | passed, 155 s | passed, 142 s | passed, 144 s |
| `test_random_sequences`, 300 seeds | 500 seeds passed (E15), with finding F14 allowed by the check | passed (seeds 1000-1299), 179 s | passed (seeds 2000-2299), 181 s | passed (seeds 3000-3299), 174 s |
| The 14 batch-server test files | 186 passed (E15) | 186 passed, 7,030 subtests, 147 s | 186 passed | the whole `py-serve` check: 2,851 passed, 0 failed, 31 skipped, 17 min |

Real run, CPU, with the fake pooled engine. Not run: the real engine with `--kv-pool`, any GPU.

## E17. Pool exhaustion without ending the engine (revision 6)

What it checks: every path where `--kv-pool` runs out of room or fails an allocation. The engine must refuse the request
or end only that request, never end itself. An agent read every path in `generate.cpp` of `exp/kv-pool`. The engine
fix is commit `fc5e215` on the agent's branch, cherry-picked onto `exp/kv-pool-fix` as `864f933`.

| Path | What happens | Ends the engine? |
|---|---|---|
| GEN/BGEN admission | Idle owners are reclaimed first; then "ERR … kvpool full" or "budget exceeded" for that request | No |
| Batch decode growth | Reclaim, then preempt one slot (`BDONE … preempt`); a slot alone over the budget ends with `BDONE … kvpool_full` | No |
| Solo decode growth | "ERR kvpool full" for that request | No |
| Resident VRAM overflow | "ERR kvpool resident VRAM overflow" or `BDONE … kvpool_overflow` for that request | No |
| Owner transfers (admission, yield, hand-back) | Both owners released; the request ends early or reads its prompt from token 0 | No |
| Parked restore, borrowed prefix, slot read | The image or borrow is dropped and the prompt is read plainly | No |
| `RESTORE` of a session file | Mapped inside the restore, after device writes began: a file longer than `--kv-pool-tokens`, or pinned RAM running out, gave FATAL and the engine ended | **Yes. Fixed:** owner 0 is mapped before any write, and a failure answers `SERR memory … kvpool full` and keeps the live session |
| Start-up | Pool init failure falls back to the standard K/V; a VA reservation failure ends the start (not runtime) | Start-up only |
| A failed small heap allocation in the pool (`new SlabBundle`) | `std::bad_alloc` is not caught: `std::terminate` | Plausible, not fixed (needs a heap failure of a few hundred bytes; the rest of the decode loop has the same exposure) |

Corrections to E15:
- `RESTORE` refuses `--batch` (`generate.cpp:20567`), so the restore path is not reachable with the reference config's
  `--batch 2`. It was rated medium; it is an engine exit only with `--batch 0` and a long session file.
- The preemption shortfall after an allocation failure inside the budget was reported as 0. It now reports the whole
  need (`kv_pool_preempt_shortfall`), so a victim that frees nothing is not chosen. The old code still freed the cheapest
  slot, so the effect is small: rated low, not medium.

Validation:
- `kv_pool_manager_test` on the fix: PASS, 150 seeds of 300 steps, 37 s.
- A longer run of the same test: 2,000 seeds of 300 steps, 0 failed, 72 min (`-O2`).
- The same test under ASan and UBSan: PASS, no report.
- The six known-failure checks still fail as recorded.
- New checks:
  - after a refused or failed `ensure_owner`, owner 0's slabs, index chunks, GDN mapping and data tags are unchanged;
  - the new shortfall matches the old formula over the budget, and gives the whole need after an injected allocation
    failure;
  - a mutation of the helper is caught.
- CUDA 12.9 build (Release, q4_lite, SM 8.9): `strata` and the test build. `ctest -R kv_pool` 7 of 7.

The engine change is **compiled, not run on a GPU**. Only the laptop can show the `SERR` refusal end to end (with
`--batch 0`), and a real pinned-RAM shortage during batch decode. The HIP build was not run.

## E18. The runner checks the driver's arguments, and a baseline-only mode (revision 6)

What it checks: that a wrong `conctest2.py` command line is caught before any model loads, and that A1 can run alone
first. `validate_local.py --selftest`, against the server's mock engine:

| Case | Result |
|---|---|
| The plumbing driver with an option it does not have (`--bogus 1`) | The `--help` check fails and names `--bogus`; exit 1; no arm folder is made |
| A driver without a `.py` script that prints "usage:" and exits 2 | The `--help` check is a warning (none to read); the run against the mock engine fails; exit 1 |
| The plan's driver line as it is | Both checks pass; the driver's own file is found in `$OUT/driver-check/` |
| `--baseline`, then `--resume` | The first run writes only A1 and makes no other arm folder; the second keeps A1 and runs the other five, which end with their expected exit codes (E13) |
| `--arms A6-orig,A1` with an optional arm | Runs those two, in the plan's order |

The check costs about 3 s per driver line, plus the driver's own run against the mock engine (at most 90 s). Real run, CPU,
mock engine. `conctest2.py` itself is not in the repository, so its own options are checked only on the laptop.

**The bundle, revision 6.** `build_pair.py` was run again with a sixth engine, `kvpoolfix` (`exp/kv-pool-fix` at `864f933`;
later rebuilt at `529287e` and `dc691d2`, which change only the server: the engine is the same file, `969b95ff…`).
- The other five were reused byte for byte: the same SHA-256s as in E14.
- `settings_match` is true, and every worktree is clean.
- `kvpoolfix` needs the same symbol versions as the others (at most `GLIBC_2.38`, `GLIBCXX_3.4.32`) and prints `q4_lite`.
- The archive is now 76 MiB, on `exp/validation-bundle` (`14afa81`; `3e79d95` with the `529287e` server and the runner
  fixes of E19; `630375e` with the `dc691d2` server).

Then the laptop path was repeated here:
- `fetch_bundle.sh` from GitHub into an empty folder: every checksum matched, the CUDA libraries included, and all six
  engines ran `--geometry`.
- `run_validation.sh --check` from that copy: all six engines' checks and the driver check passed.
- It refused to start only for the reasons this container gives: no GPU, no model file, a small disk.

## E19. An adversarial review of the runner, proven by runs (revision 6)

What it checks: that the runner keeps its promises when someone tries to break it. The promises are these:
- one command runs the arms;
- the drivers' arguments are checked before any model loads;
- each arm is isolated and cleaned up;
- the rows of arms not run now are kept;
- the summary says which arm failed and why.

A separate agent was given only the runner and asked to break it. It had to prove each finding with a run (pstack's
`interrogate`, applied by hand, nothing installed). It used the mock engine and fake drivers. It reported 12 findings and
dropped 8 attempts that did not fail. The 12 were fixed in `672a9c7`. Then each reproduction was run again, with the
reviewer's own fake drivers, against the fixed runner:

| # | Finding (before) | After the fix (rerun) |
|---|---|---|
| 1 | A helper that a driver starts in its own session outlived the driver check and every arm, and the arms passed | The check warns; each arm that leaves one is exit 7 with it named; 0 left running |
| 2 | An arm that could not start (exit 9) wiped the rows of the arms not asked for | The other rows are kept: A1 9, A2 0, A3 0 |
| 3 | `--resume` kept a row after the engine file was rebuilt | Rerun: the row's engine SHA-256 now matches the manifest |
| 4 | SIGTERM to the runner left the arm running, with no summary | Exit 3; the arm is recorded; the port is free; 0 processes left |
| 5 | `tail -f` of an arm's log was killed, and the arm failed with exit 7 | A1 exit 0; the `tail` keeps running |
| 6 | A subcommand driver (`sub.py bench --url …`) and a wrapper (`taskset --cpu-list 0 …`) failed the option check | The subcommand gets a warning; the wrapper passes; both runs against the mock engine pass |
| 7 | A tools folder with a space in its path failed every arm | A1 exit 0, both drivers 0 |
| 8 | `"expert_budget": "from:A1"` took another arm's value when A1 logged none | Refused: exit 9, "A1's expert RAM is not known" |
| 9 | An arm's own `server` path was never checked; a wrong one showed hours later as "never ready" | The check of that arm's `server.py` fails before anything starts |
| 10 | A driver line with JSON braces crashed the checks | No traceback; the checks run and report the line |
| 11 | The `--help` probe left a non-argparse driver's helper running | 0 left |
| 12 | `--baseline --arms A2` ran A1 without a word | An error: give one or the other |

How it is fixed, in short:
- Every process of an arm carries `STRATA_VALIDATION_TAG` in its environment, and the leftover sweep finds them by it. It no
  longer matches command lines that name the arm folder, so a user's `tail -f` is safe.
- Each row stores its arm's settings, the drivers and the engine's SHA-256, and `--resume` compares them.
- The runner stops the arm in order on SIGTERM, SIGHUP or Ctrl-C.
- Placeholders are replaced by name only.

The selftest gained a SIGTERM case and passes. The rerun took about 4 minutes. Real run, CPU, mock engine. With `conctest2.py`
itself, only the laptop can show cases 1 and 6.

## Patch 3: one-GPU lend reservation (revision 2)

The file is [experimental-patches/0003-…](experimental-patches/0003-Engine-experimental-opt-in-one-GPU-lend-reservation.patch),
on branch `exp/single-gpu-lend-reserve` (commit `1694563e0e491c40438b76f4b313859a21fc7fb4`), pushed to the authorized fork and
not merged.

What it changes: `STRATA_SINGLE_LEND_RESERVE` (unset: off) reserves part or all of the one-GPU lend region before the ranked
complement, and logs how many ranked experts that pushes out of the RAM copy. With the opt-in set, `generate.cpp`'s soft fallback
keeps a lend region too. **That `generate.cpp` hunk is uncompiled by nvcc.** See the
[architecture review, problem 1](runtime-architecture-review.md#1-ram-aware-prefill-planning).

The test fixture: one GPU cache of 4 slots holding experts 0-1 of 2 layers; the complement is experts 2-3 (4 blobs), ranked
(0,2), (1,2), (0,3), (1,3); the lend region is slots 2-3.

| Setting, budget | RAM copy holds | Lent slots kept | Ranked experts displaced |
|---|---|---|---|
| unset, `0`, `off`, `yes`, `-5`, `101`, empty; 4 blobs | the 4 complement experts | 0 of 2 | 0 |
| `full`; 4 blobs | (0,2), (1,2) and both lent experts | 2 of 2 | 2 |
| `50`; 4 blobs | (0,2), (0,3), (1,2) and slot 3's expert | 1 of 2 | 1 |
| unset, `full`, `50`; 6 blobs | everything | 2 of 2 | 0 |
| `full`; 1 blob | slot 3's expert | 1 of 2 | 1 |

It also checks that lent experts are served from the copy with the file's bytes and no file read, that a displaced expert is
one blob read from the file, that no profile means no change, and that a split ignores the setting.

## Patch 4: recurrent-state accounting (revision 2)

The file is [experimental-patches/0004-…](experimental-patches/0004-Engine-experimental-opt-in-recurrent-state-accounting.patch),
on branch `exp/recurrent-state-accounting` (commit `d2b2cb2f2cf1eb155ac35bb05c892ab50665a7c1`), pushed and not merged.

What it changes: header helpers that sum the recurrent-state bytes of a chain, an image and the whole cache, and one log line
naming each holder and the total outside `--conversation-cache-mib`. With `STRATA_RECURRENT_ACCOUNT=1`, `generate.cpp` prints it at
each request's start and after each batch admission. **That hunk is uncompiled by nvcc.** No behaviour changes. 12 new checks
in `conversation_cache_test`.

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
5. **Revision 2: the first expected value in `single_lend_complement_test`'s 50% case was wrong.** The test asked for 5 experts in a
   4-blob copy; its own comment listed the right 4. The code was right; the test was fixed.
6. **Revision 2: the first stub link crashed.** `active_numa_split` was unresolved and the link ignores unresolved symbols, so the
   test segfaulted inside `expert_source.cpp`. Compiling `kernels/cpu/pool.cpp` fixed it. This is why E6 warns that a missing
   stub crashes rather than fails to link.
7. **llama.cpp's `test-backend-ops` on a CPU-only build tests nothing by default**: it skips the CPU backend, which is its
   reference. With `-b CPU` it compares the CPU with itself (98/98 GDN cases "OK"). That is a smoke test, not a check.

## Blockers recorded

| Blocker | Effect |
|---|---|
| The "attached benchmark reports and system handoff" were not attached (revision 1) | Revision 1's evidence came from the repository's docs. Revision 2 uses the owner's reference measurements. |
| No nvcc (revision 2) | The `generate.cpp` hunks of patches 3 and 4 are syntax-checked only (E8) |
| No two-conversation driver in the repository (revision 2) | Plan R4 needs the owner's own full-stack driver |
| No `--dump-routing` trace anywhere | E5 not run |
| No GPU, no nvcc, no hipcc | `generate.cpp` cannot be compiled; no GPU configure check of patch 2 |
| `download.pytorch.org` refused by the network policy (HTTP 403) | No CPU torch, so vLLM's CPU-friendly scheduler and BlockPool tests were not run |
| SGLang's CPU unit tests | The attempt to run them was denied by this session's permission check, and not retried. Not run. |
