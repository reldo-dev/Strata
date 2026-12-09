# Testing infrastructure review: what to test without a GPU

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`.

Revision 2 (same day) adds the outside simulators and load tools, and a CPU harness for the wrapped-CUDA policy tests.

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
registers them in CPU-only builds. [ran] 5/5 pass in 1.35 s. A GPU configure and build of the `strata` target with patch 2 ran in the cloud (cloud results, E11); `STRATA_BUILD_TESTS=ON` with CUDA was not configured.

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

Both tools are blocked on the same input: no trace exists in the repository (validation plan, "What is still missing").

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

## Outside simulators, load tools and traces

Checked on 2026-12-09, from shallow clones at the commits below. The question: could an
outside tool answer Strata's questions better than Strata's own CPU tests and benchmark tools?

| Tool | Commit | License | What ran here | Fits Strata? |
|---|---|---|---|---|
| Vidur (`microsoft/vidur`) | `abae7f63` | MIT | [ran] on the CPU with its bundled A100 / Llama-3-8B profile: 128 requests simulated in about 1 s after 17 min of model training | No. Dense models only: no MoE, no host RAM tier, no recurrent layers. |
| Frontier (`NetX-lab/Frontier`) | `db5a85b6` | MIT | not run | The closest datacenter model: MoE and GDN layers, Qwen3-Next profiles. No consumer GPU, no experts computed on the CPU. |
| LLMServingSim (`casys-kaist/LLMServingSim`) | `d6f3a690` | MIT | not run (needs Docker and an ASTRA-Sim build) | MoE routing and a CPU prefix-cache tier, but no experts computed on the CPU. Profiles for RTX 4090 (Llama only) and RTX PRO 6000. |
| BLIS (`inference-sim/inference-sim`) | `55e9ee11` | Apache-2.0 | built; running it was denied in this session | Datacenter GPUs only. |
| llm-d-inference-sim | `f2847575` | Apache-2.0 | [ran] as a fake vLLM server | A mock for testing a load pipeline without a GPU. Its latency formula is not Strata's. |
| aiperf 0.14.0 (`ai-dynamo/aiperf`) | `87293a55` | Apache-2.0 | [ran] against the mock: a synthetic load and a Mooncake trace replay. No torch needed. | Yes, as a load client for a real Strata server. Needs the model's own tokenizer on disk, and `--use-server-token-count`. |
| GuideLLM | `0cb73f86` | Apache-2.0 | not installed: torch is a hard dependency | Maybe, with a CPU torch. |

What none of them model: MoE experts computed on the CPU from host RAM beside a consumer GPU, with an adaptive VRAM expert
cache. Using one would need a new execution-time model and new profiles measured on Strata's hardware. That is a new simulator,
not reuse. The architecture review's "do not build a simulator" stands.

**Real workload traces** that a load client could replay against a real Strata server:
- Alibaba Bailian usage traces (`alibaba-edu/qwen-bailian-usagetraces-anon`, Apache-2.0): sessions, turns and 16-token prefix
  hashes from a Qwen serving cluster. The best match for chat and agent use. aiperf has a loader.
- Mooncake FAST'25 (`kvcache-ai/Mooncake`): prefix hashes, no sessions.
- BurstGPT v2 (sessions, no hashes), Azure LLM 2023/2024 (neither), the GitHub Copilot coding-agent traces 2026 (sessions and
  cached-token counts), ServeGen conversations.

**Real routing traces.** The only verified per-token expert traces for one of Strata's model families are for
Qwen3.8-Flash-Next (`IvanPanzera/fnmr-qwen3.8-flash-next`, `6f51254e`). Limits: an IQ3_S quant, speculative decoding during
capture, synthetic Italian prompts, context up to 2,048, and a license header that names other projects. None was verified for
Qwen3.6 or Qwen4-35B-A3B. Strata's own expert profile stores ranks only, so one `--dump-routing` capture on the laptop (validation plan, "What is still missing") is still the
way to get a trace of the user's own workload.

**What Strata's server lacks for these tools** (static reading of `terminal/serve/`): no `/v1/completions` route, and no
`ignore_eos` or `min_tokens` on the chat path, so a fixed output length does not hold. Score with the server's own token counts.

## A CPU harness for the wrapped-CUDA policy tests (revision 2)

Some of the engine's most useful policy tests are registered only in GPU builds, although they run on a CPU: they wrap the
device calls at the link (`-Wl,--wrap=cudaMalloc` and so on). `split_lend_complement_test` is one. Without a CUDA toolkit they
cannot be built, because `expert_source.cpp` includes `cuda_runtime.h`.

[ran] `docs/cloud-experiments/cpustub/` makes them run on any Linux PC with g++:
- `stub/cuda_runtime.h`, `cuda.h`, `cuda_fp16.h`: host-only declarations of the CUDA calls these files use.
- `stub/cuda_stub.cpp`: plain-memory definitions (malloc, memcpy).
- `tools/run_stub_test.sh ENGINE_DIR TEST_CPP OUT_DIR`: compiles the real `expert_source.cpp`, `expert_cache.cpp` and their
  dependencies against the stubs, links the test with the same `--wrap` flags CMake uses, and runs it.
- `tools/syntax_check_generate.sh ENGINE_DIR`: `g++ -fsyntax-only` of `generate.cpp` with the q4_lite and CUDA defines. It
  catches wrong names and types in host code. It does not compile device code, link or run anything.

Results on 2026-12-09:
- `split_lend_complement_test` at `3c18849`, unchanged: PASS.
- `single_lend_complement_test` (patch 3): PASS. `split_lend_complement_test` with patch 3 applied: PASS.
- `generate.cpp` at `3c18849` and with patches 1-4 applied: syntax check passed.

Limits: the stubs are not CUDA. A test that depends on device behaviour (streams overlapping, pinned memory, errors from the
driver) is not covered. The link ignores unresolved symbols, so a test that reaches an unstubbed call crashes rather than fails
to link. Use it to run the existing wrapped tests and to check host code before a real GPU build, not instead of one.

## The laptop run's harness (revision 5)

Nothing new was built to simulate the engine. The laptop run is put together from what exists:
- **The server's own mock engine** (`terminal/serve/server.py --engine mock`) stands in for the engine in the dry run of the
  whole orchestration (cloud results, E13). The real server, the real `run_arm.py` and `mem_guard.py` run; only the engine and
  `conctest2.py` are replaced.
- **The fake batched engine** in `terminal/serve/test_parallel.py` (it speaks the engine's GEN/BGEN/BT/BDONE protocol) is
  reused for the server side of #8908 (E15).
- **The `--wrap` link pattern** of the engine's own GPU-build policy tests (`engine/cmake/strata_gpu_engine.cmake`) is reused to
  run #8908's `KvPoolManager` on a CPU with failure injection and sanitizers (E15).

`docs/cloud-experiments/validate_local.py` runs the checks, the arms and the summary in one command (plan, "The single command").
Its `--selftest` is the dry run: about 40 s, the server's requirements in a venv, no GPU.

## 5. Not verified

- A GPU configure with patch 2 and `STRATA_BUILD_TESTS=ON` (the `strata` target alone compiled in the cloud, E11).
- Windows and macOS runs of `cpu-check`. The cloud run was Linux only.
- vLLM's and SGLang's own CPU tests: not run (torch blocked; the SGLang command was denied).
