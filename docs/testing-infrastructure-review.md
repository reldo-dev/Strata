# Testing infrastructure review: what to test without a GPU

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`.

The brief asks: for each kind of test, should we reuse a tool unchanged, write an adapter, extend an existing suite, or build
something new? And prefer testing the real production code over re-implementing its logic in a simulator.

**The answer: Strata already has the test harness it needs.** Its host-side policy lives in CPU-only headers and in the Python
server, and both already run under tests without a GPU. The gaps are a few registrations and one replay tool that copies engine
logic. No new framework is needed, and no outside simulator would test Strata's code; each models its own idea of a server.

## 1. What Strata has (verified here)

### The CPU preset

```sh
cd engine && cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check
```

[ran] On a 4-core cloud container this built 483 steps and ran 209 tests: 0 failed, 3 skipped (`io_priority_test`,
`expert_parity`, `pool_test`). That was with patch 1 applied, which adds `conversation_cache_property_test`.

`python tools/check` runs this preset as the `cmake-cpu` step, along with the Python, host and docs steps.

What it covers, for the eight problems:

| Problem | CPU tests in the preset |
|---|---|
| 1 prefill planning | `prefill_plan_test`, `loan_rules_test`, `resident_ram_copy_test`, `host_limits_test` |
| 2 UMA accounting | `uma_cache_test`, `hy4_uma_pool_test`, `cgroup_mem_test`, `conversation_memory_test` |
| 3 checkpoints | `conv_cache_test`, `prompt_checkpoint_grid_test`, `message_boundary_test`, `conversation_cache_test` |
| 4 parking | `conversation_cache_test`, `conversation_segment_pool_test`, `conversation_buffer_pool_test`, `park_pool_policy_test`, `conversation_spill_test`, `conversation_file_test` |
| 5 solo and batch | `batch_groups_test`, `batch_rows_test`, `batch_telemetry_test` |
| 6 demand K/V | `kv_grow_rules_test`, `kv_host_dma_test`, `ink_kv_grow_test`, `ink_kv_reserve_test` |
| 7 scheduling | `batch_read_test`, `batch_groups_test` |
| 8 experts | `pcie_share_rule_test`, `adapt_async_default_test`, `adapt_coverage_rules_test`, `adapt_decay_test`, `adaptive_range_test`, `low_vram_rules_test`, `window_evict_test` |

### The gap the preset misses

Five tests build and pass on the CPU, but are registered only inside the CUDA/HIP macro
(`engine/cmake/strata_gpu_engine.cmake`; the whole macro is under `if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)`):
- `ple_residency_test` (924 checks)
- `auto_cache_test` (11 checks)
- `qwen35_sampling_test`
- `exchange_storage_test`
- `memory_guard_test`

So `cpu-check` never runs them. Two of them, `ple_residency_test` and `auto_cache_test`, cover problems 1 and 8.
**Patch 2** ([experimental-patches/0002-…](experimental-patches/0002-Engine-cpu-check-register-five-host-only-policy-test.patch))
registers them in CPU-only builds. [ran] 5/5 pass in 1.35 s. Not checked: a GPU configure for duplicate targets (plan G0).

### The server and its fake engine

`terminal/serve/test_parallel.py` holds `FAKE_BATCH`, a Python stand-in for the engine. It speaks the real line protocol
(`GEN`, `BGEN`, `BT`, `BDONE`, `BADM`, `BSTOP`, `BYIELD`) behind the real `StrataEngine` and `Service`. Many server tests use it:
`test_parallel_yield.py`, `test_slots.py`, `test_yield_accounting.py`, and others.

There are similar stand-ins for the other engines:
- `terminal/tools/q4s_mock_engine.py`
- `inkling_mock_engine.py`
- `hy4_mock_engine.py`
- `ling32_mock_engine.py`

[ran] In a venv with `terminal/requirements.txt` (Python 3.13), these seven files pass: 133 tests and 4,025 subtests in 107 s.

```sh
cd terminal
python -m pytest -q serve/test_parallel.py serve/test_slots.py serve/test_admit_order.py serve/test_slot_alloc.py \
    serve/test_conversation_cache_budget.py serve/test_parallel_yield.py serve/test_yield_accounting.py
```

An earlier run without the `regex` module failed 86 tests, all on that one import. That was an environment gap, not a code
fault.

### Replay tools for problem 8

- `terminal/tools/bench_eviction.py` replays a `--dump-routing` trace against fill-only, LRU, LFU-decay and Belady.
  [ran] `test_bench_eviction.py`: 14 passed.
- `terminal/tools/replay_cache_policy.py` replays the same trace through **a Python copy** of `generate.cpp`'s `adapt()` lambda
  (`generate.cpp:16316`).

That copy can drift from the engine. It is the one place where Strata tests a re-implementation instead of the production code.

Both tools are blocked on the same input: no trace exists in the repository (plan G1).

## 2. Decision per test need

| Need (from the brief) | Decision | What, concretely | Done here? |
|---|---|---|---|
| Randomized allocation sequences | **Extend an existing suite** | A property test beside `conversation_cache_test`, calling the production header with random operations | Yes: `conversation_cache_property_test` in patch 1 (693,839 checks, 0.56 s). The longer research version is [conv_cache_fuzz.cpp](cloud-experiments/conv_cache_fuzz.cpp). |
| Concurrent reservation | **Reuse unchanged, under sanitizers** | Build the pool tests with `-fsanitize=thread` and `address,undefined` | Yes: E3, clean. The tests are mostly single-threaded, so this shows no race in them, not none in the engine. |
| Scheduler fairness and starvation | **Adapter** | Call the production `_admit_next()` on a virtual clock. The fake engine covers the protocol side. | Yes: [admit_sim.py](cloud-experiments/admit_sim.py), E4 |
| Checkpoint ownership and eviction | **Reuse unchanged** plus the property test | `conv_cache_test`, `conversation_cache_test`, `park_pool_policy_test` already cover it. The property test adds pins and the guarded donor under random order. | Yes |
| Expert cache trace replay | **Reuse unchanged** | `bench_eviction.py` and `replay_cache_policy.py`. Later, move `adapt()` into a header so the replay calls engine code. | Blocked: no trace |
| Hardware-independent policy decisions | **Reuse unchanged** | The rule headers (`prefill_plan.hpp`, `kv_grow_rules.hpp`, `uma_cache.hpp`, `ple_residency.hpp`, ...) are already pure functions with tests | Yes, plus patch 2 |
| State save, restore and copy on the real architecture, without weights | **Build new, small, later** | llama.cpp's idea: generate a tiny random-weight model of the real architecture (GDN, attention, MoE) and compare solo and batched runs, and save, restore and copy, on the CPU. Strata would need a CPU forward path for its own format. | No. A design idea; it needs an engine CPU path. |

## 3. Recommended changes, smallest first

1. **Merge patch 2.** Five tests start running in `cpu-check`.
2. **Merge patch 1's property test** (with or without the `put()` change). It is deterministic, takes 0.56 s, and caught the old
   order with 578 failures in a mutation check.
3. **Move `adapt()` out of `generate.cpp` into a header**, as was done for the other rules. Then `replay_cache_policy.py` can call
   it through a small binding, or a C++ replay can include it. That removes the one copied implementation.
4. **Keep [admit_sim.py](cloud-experiments/admit_sim.py) as a research script, not a test.** If the `_admit_next()` key changes,
   add a starvation case to `serve/test_admit_order.py`: a long waiter must be admitted within a bound under steady short
   arrivals.
5. **Do not adopt an outside simulator for these questions** (section 4). Use outside load tools only where they drive a real
   server.

<!-- SIMULATORS-TESTING -->

## 5. Not verified

- A GPU configure with patch 2 (plan G0).
- Windows and macOS runs of `cpu-check`. The cloud run was Linux only.
- vLLM's and SGLang's own CPU tests: not run (torch blocked; the SGLang command was denied).
