# Ecosystem reuse matrix

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`.

This page lists what already exists, in Strata and elsewhere, for the eight runtime problems. For each: what can be reused, under
which license, and the smallest way to use it. The question behind it: what do we not need to build?

How each project was checked:
- Shallow clones on 2026-12-09, at the commits below.
- Source files read at the lines given.
- Built and run where that was possible without a GPU.

Labels:
- **[src]**: read in the source at that path and line
- **[ran]**: built or run here
- **[doc]**: only a README or docstring says so
- **[not verified]**: looked for and not confirmed

Line numbers belong to the commit in the table, and will move on later commits.

## 1. Projects and commits

### Inference engines and caches

| Project | Commit (HEAD on 2026-12-09) | License (from LICENSE) | What Strata may take |
|---|---|---|---|
| llama.cpp (ggml-org) | `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12` | MIT | Ideas only. Strata is removing ggml-derived code, so copy no code. |
| vLLM | `d8f358c6bec9a9f03333c81d2696b3b10faf8f96` | Apache-2.0 | Ideas; Python test tooling with attribution |
| SGLang | `f0707d2d2e98678a14206ce34abf7193644cd272` | Apache-2.0 | Same |
| KTransformers (kvcache-ai) | `350fefb23894eeedb8e362b46a05edd4f421a9fc` (2026-12-07) | Apache-2.0 | Same |
| KTransformers' SGLang fork (submodule pin) | `2c4085a01cf75cde927d35a259b4adaa7b07b3ab` (2026-11-10) | Apache-2.0, inherited. Sparse checkout, so its LICENSE was not opened. | Same |
| LMCache | `ac25e1e45e9de67df91d1b90f130b12eae766d3f` | Apache-2.0 | Same |
| kvcached (ovg-project) | `e265161cb48aec3e67bf6383237e92f8b874434a` | Apache-2.0 | Same |

<!-- SIMULATORS-TABLE -->

## 2. The matrix

The **Strata today** column is the most important one. In six of eight rows the smallest change reuses Strata's own code.

| # | Problem | Strata today | Best external reference | Fit for Strata | Smallest integration |
|---|---|---|---|---|---|
| 1 | RAM-aware prefill planning | `prefill_plan.hpp` (chunk and ring against MemAvailable); splits reserve the lend region first (`expert_source.cpp:4142-4160`) | SGLang `host_memory.py:47-219` (cgroup-aware headroom); vLLM "profile one maximum step, give the rest to cache" (`gpu_worker.py:723-830`) | Ideas only. No engine sizes prompt chunks from free host RAM while running. | Lend-first on one GPU, opt-in (architecture review, problem 1) |
| 2 | Unified memory accounting | Six separate constants (`expert_cache.cpp`, `uma_cache.hpp`, `ple_residency.hpp`, `uma_pool.py`, Mac) | llama.cpp `ggml-cuda.cu:4095-4125` and vLLM `mem_utils.py:106-126`: MemAvailable as free memory on integrated GPUs. vLLM `mem_utils.py:48-80`: release cached memory under pressure. | Strata already does the MemAvailable part. Neither engine has one ledger for CPU and GPU. | None now |
| 3 | Recurrent checkpoint lifetime | `conv_cache.hpp` (pinned root, LRU, tail, pins, spread), `prompt_checkpoint_grid.hpp`, `message_boundary.hpp` | vLLM `MambaManager` and block-aligned chunk ends (`scheduler.py:620-700`); SGLang `state_cost` eviction (`evict_policy.py:95-117`) and int8 idle states (`mamba_checkpoint_pool.py:61-187`); llama.cpp `checkpoint_min_step` | Strata's design is close to llama.cpp's and simpler than SGLang's. int8 idle states are the one new idea; unmeasured on Strata's GDN. | Defaults only (plan G3) |
| 4 | Lower-copy parking | `ConversationCache`, segment pool, SSD spill, many opt-ins (async park, VRAM staging, rewind-keep) | vLLM `kv_offload` (refcounted chunks, `cpu/manager.py:66-160`); LMCache (refcounts, 256-token chunks); SGLang HiCache | Copy-on-write needs paged, immutable K/V. Strata's K/V is contiguous per session and baked into graphs. | Patch 1; a budget warning; measure the existing opt-ins |
| 5 | Solo and batch allocations | N+1 sessions (`generate.cpp:8389`, `8737-8748`); Inkling uses slot 0 as the solo path | vLLM one `BlockPool` for all requests (`block_pool.py`); llama.cpp `--kv-unified` (`llama-kv-cache.cpp:85`); SGLang unified arena | Every engine shares one pool. Strata's nearest copy is Inkling. | Slot 0 as the solo session in the main engine |
| 6 | Demand-driven KV | `--kv-grow` (one request only, `generate.cpp:8372-8388`); q4lite elastic slots (`q4_main.cpp:544`, `602-604`) | kvcached map/unmap/trim (`csrc/page_allocator.cpp:175-560`); vLLM extensible KV (commit once after warmup); SGLang `KvVmmArena` | Same VMM approach as Strata's. kvcached's `trim` shows how to give pages back. | `--kv-grow` for slot sessions, following q4lite |
| 7 | Latency-aware scheduling | `_admit_next()`, BYIELD, decode share, piped pieces, queue deadlines | vLLM decode-first plus `long_prefill_token_threshold`, off when alone (`scheduler.py:854-855`, `3405-3415`); SGLang `hrrn` and `shortest-prefill-first` with an aging factor (`schedule_policy.py:190-209`), `new_token_ratio` | The vLLM model fits the in-chunk interleave Strata's docs ask for. SGLang has HRRN as a built-in policy. | Change `_admit_next()`'s key (E4); later the in-chunk interleave |
| 8 | Adaptive CPU/GPU experts | Adaptive tier, async rounds, PcieAuto, coverage defaults, replay tools | llama.cpp MoE cache (ClassLRU plus a CPU share for cold misses, `llama-moe-cache.cpp`) and batch-size offload (`ggml-cuda.cu:4724-4743`); KTransformers deferral (`experts_base.py:557-690`, changes numerics) | Strata already has the measured core. Others are candidates for trace replay. | Capture a trace (plan G1); replay before any change |

## 3. Licensing

- **llama.cpp (MIT).** The license would allow copying with attribution, but Strata is removing ggml-derived code. Use ideas and
  test designs only, written in Strata's own code.
- **vLLM, SGLang, KTransformers, LMCache, kvcached (Apache-2.0).** Copying needs the license, the NOTICE file where one exists, and
  a statement of changes. No copying is proposed here. Every integration above is a design idea expressed in Strata's existing
  code.
- No GPL or non-commercial license was found among the projects that matter for the matrix.

<!-- SIMULATORS-LICENSES -->

## 4. Verified by running (no GPU)

| Project | What ran | Result |
|---|---|---|
| llama.cpp | CPU build (`-DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_HTML=OFF`), 3 min 26 s on 4 cores | Built |
| llama.cpp | `test-kv-cache` | exit 0, 0.007 s |
| llama.cpp | `test-batch-alloc` | 62 tests, 412 assertions, 0 failures |
| llama.cpp | `test-llama-archs -a '^(qwen3next\|qwen35moe\|llama)$'` | Wrote tiny random-weight models of each architecture (4.5-9.9 MB) in 0.2 s |
| llama.cpp | `test-llama-context` on those models | 4/4 models passed in 0.83 s. `qwen35moe` passed every recurrent-state case. `qwen3next` skipped the rollback cases (not supported for it). |
| llama.cpp | `test-backend-ops` | Tests nothing on a CPU-only build by default: the CPU is its reference. `-b CPU` compares the CPU with itself, a smoke test only. |
| vLLM | `pip install --dry-run vllm` | 200 packages, over 2.7 GB of CUDA wheels. CPU torch from `download.pytorch.org` was refused by the network policy (HTTP 403). The PyPI torch wheel does not import without CUDA libraries. **Tests not run.** |
| SGLang | `test_evict_policy.py`, `test_host_memory.py` | The command was denied by this session's permission check and not retried. **Not run.** |
| KTransformers, LMCache, kvcached | none | Not run: they need torch or compiled extensions |

The most useful external idea for testing comes from llama.cpp's `test-llama-archs`: generate a tiny random-weight model of the
real architecture, then test state save, restore, copy, rollback, and batched-against-solo equality on a CPU. See the
[testing infrastructure review](testing-infrastructure-review.md).

## 5. Claims checked and not confirmed

- vLLM's `device_memory_info` docstring names GH200, but the code decides "integrated" from `torch`'s `is_integrated`. GH200 has
  its own HBM and probably reports false. [not verified]
- KTransformers' published speedups for dynamic expert placement: docs only. [not verified]
- SGLang's Unified Radix Cache README claims beyond the functions cited above. [not verified]
- Whether vLLM checks host RAM before it sizes the KV-offload CPU pool: a grep found no check. [not verified]
- `mamba_radix_cache.py` and `hiradix_cache.py`, named in older SGLang write-ups, no longer exist at this commit. They were
  folded into `unified_radix_cache.py`. [src]
- llama.cpp's zero-copy path for integrated GPUs is turned off in the code (`ggml-cuda.cu:413`, "Temporarily disabled due to
  issues with corrupted output"). [src]

<!-- SIMULATORS-SECTION -->
