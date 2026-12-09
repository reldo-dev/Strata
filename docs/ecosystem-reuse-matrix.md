# Ecosystem reuse matrix

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`.

Revision 2 (same day) adds the projects named in the brief, Strata's derivatives, the licensing notes for them, and
section 6: a check of whether a better implementation already exists for the focus items.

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

### Other projects named in the brief, and Strata's derivatives

Cloned with `--depth 1` on 2026-12-09. "[src]" means checked in the source at that commit; "[doc]" means only the README
says it.

| Project | Commit | License | What it is | What Strata may take |
|---|---|---|---|---|
| Basalt (`jesdga95/basalt`) | `4a16bd4ccfa95b94f5ee92b990a1b81b31d03329` | MIT | A fork of Strata for NVIDIA sm_120/121 [src: README, THIRD_PARTY_LICENSES] | Its elastic K/V for slot sessions (below, section 6). Same lineage and license, so code can come back with attribution. |
| PolyStrata (`simplexai-labs/PolyStrata`) | `3649b66fa5ac447fc996ffabb2acd4f620c513a4` | MIT | Strata's engine unchanged plus a second "poly" engine for 13 other models [readme, src] | Nothing new for these problems: `prefill_plan.hpp`, `loan_rules.hpp` are identical to Strata's [src] |
| atomic-engine (`AtomicBot-ai/atomic-engine`) | `dbcd8d6f3f9c1dbab33ca93bbda02ac8f2d5c18d` | MIT | A PolyStrata fork for low and mid devices [doc] | Nothing new: `expert_source.cpp` is Strata at `adab4d45e` plus one line [src] |
| alesha-pro/Strata (a GitHub fork) | `ead3842d` | MIT | Strata with Qwen4 speed-ups, some already merged as `q4_opt.hpp` | Its "zero-borrow" chunk applies only when every expert is in VRAM [src: `generate.cpp:25555-25600`] |
| RustingStrata (`RustingStudio/RustingStrata`) | `441c65b1843118e764216cf3af4af5eb82ee3f31` | Custom "RustingStrata License 1.0", not OSI | A Rust GGUF engine with CPU MoE workers [src] | Ideas only: it measures candidate chunk sizes on the user's machine |
| ik_llama.cpp (`ikawrakow/ik_llama.cpp`) | `6a5d03ca` | MIT | A llama.cpp fork with CPU-side MoE work | Ideas only (Strata copies no ggml code): upload experts only when a batch is large enough, and mark streamed pages cold (below) |
| BigMoeOnEdge (`Helldez/BigMoeOnEdge`) | `e2316ffb61ee7c3de5a6d60e6f024b18965914aa` | Apache-2.0 | A llama.cpp-based engine that streams experts from flash [src] | Small real route traces for other models; a planner that gives cache memory to prefill only if the user's request mix says so |
| Tideway (`Afterglow231/Tideway`) | `8a5789babc747aee769a3b6c22f60b3d41dc0e43` | Apache-2.0 | Python and CUDA research runtime: GPU, RAM and NVMe tiers for MoE [src] | The closest design to Strata's lend region (below). Measured on an RTX 5090 only [doc]. |
| moe-anywhere (`carl0sfelipe/moe-anywhere`) | `ac90f1eaf0f97d95ac6f0a0c6d47e7da8e44fdd9` | Apache-2.0 | llama.cpp patches plus a trace and replay toolkit, with a Qwen3.6-35B-A3B config [src] | Replay code ideas. Its Hugging Face traces could not be checked (blocked). It also has a synthetic trace generator: never present its output as data. |
| moe-cache-lab (`dutch1710/moe-cache-lab`) | `33c4a17374c381b271c17f7f1ad92eaeb50708cc` | Apache-2.0 | A strict routing-trace format, validator and cache simulator [src] | The trace format, if Strata ever exports per-token routing |
| LLM-Emu (`AKafakA/llm-emu`) | `b71c6025b189784cbd4b926d15afa8257738ea39` | Apache-2.0 | A vLLM 0.18.1 plugin that replaces the GPU forward with measured latencies [src] | Nothing: it emulates vLLM, not Strata |
| Apto | not found | | Seven GitHub searches found only unrelated repositories | |
| "ONNX Runtime inference-sim" | not found as named | | Probably BLIS (`inference-sim/inference-sim`, `55e9ee11`) or `llm-d/llm-d-inference-sim` (`f2847575`); neither is ONNX Runtime | See the testing review |

Simulators, load tools and workload traces are compared in the
[testing infrastructure review](testing-infrastructure-review.md#outside-simulators-load-tools-and-traces).

## 2. The matrix

The **Strata today** column is the most important one. In six of eight rows the smallest change reuses Strata's own code.

| # | Problem | Strata today | Best external reference | Fit for Strata | Smallest integration |
|---|---|---|---|---|---|
| 1 | RAM-aware prefill planning | `prefill_plan.hpp` (chunk and ring against MemAvailable); splits reserve the lend region first (`expert_source.cpp:4142-4160`) | SGLang `host_memory.py:47-219` (cgroup-aware headroom); vLLM "profile one maximum step, give the rest to cache" (`gpu_worker.py:723-830`) | Ideas only. No engine sizes prompt chunks from free host RAM while running. | Lend-first on one GPU, opt-in: patch 3 (plan R3) |
| 2 | Unified memory accounting | Six separate constants (`expert_cache.cpp`, `uma_cache.hpp`, `ple_residency.hpp`, `uma_pool.py`, Mac) | llama.cpp `ggml-cuda.cu:4095-4125` and vLLM `mem_utils.py:106-126`: MemAvailable as free memory on integrated GPUs. vLLM `mem_utils.py:48-80`: release cached memory under pressure. | Strata already does the MemAvailable part. Neither engine has one ledger for CPU and GPU. | None now |
| 3 | Recurrent checkpoint lifetime | `conv_cache.hpp` (pinned root, LRU, tail, pins, spread), `prompt_checkpoint_grid.hpp`, `message_boundary.hpp` | vLLM `MambaManager` and block-aligned chunk ends (`scheduler.py:620-700`); SGLang `state_cost` eviction (`evict_policy.py:95-117`) and int8 idle states (`mamba_checkpoint_pool.py:61-187`); llama.cpp `checkpoint_min_step` | Strata's design is close to llama.cpp's and simpler than SGLang's. int8 idle states are the one new idea; unmeasured on Strata's GDN. | Defaults only, after the accounting run (plan R4) |
| 4 | Lower-copy parking | `ConversationCache`, segment pool, SSD spill, many opt-ins (async park, VRAM staging, rewind-keep) | vLLM `kv_offload` (refcounted chunks, `cpu/manager.py:66-160`); LMCache (refcounts, 256-token chunks); SGLang HiCache | Copy-on-write needs paged, immutable K/V. Strata's K/V is contiguous per session and baked into graphs. | Patch 1; a budget warning; measure the existing opt-ins |
| 5 | Solo and batch allocations | N+1 sessions (`generate.cpp:8389`, `8737-8748`); Inkling uses slot 0 as the solo path | vLLM one `BlockPool` for all requests (`block_pool.py`); llama.cpp `--kv-unified` (`llama-kv-cache.cpp:85`); SGLang unified arena | Every engine shares one pool. Strata's nearest copy is Inkling. | Slot 0 as the solo session in the main engine |
| 6 | Demand-driven KV | `--kv-grow` (one request only, `generate.cpp:8372-8388`); q4lite elastic slots (`q4_main.cpp:544`, `602-604`) | kvcached map/unmap/trim (`csrc/page_allocator.cpp:175-560`); vLLM extensible KV (commit once after warmup); SGLang `KvVmmArena` | Same VMM approach as Strata's. kvcached's `trim` shows how to give pages back. | `--kv-grow` for slot sessions, following q4lite |
| 7 | Latency-aware scheduling | `_admit_next()`, BYIELD, decode share, piped pieces, queue deadlines | vLLM decode-first plus `long_prefill_token_threshold`, off when alone (`scheduler.py:854-855`, `3405-3415`); SGLang `hrrn` and `shortest-prefill-first` with an aging factor (`schedule_policy.py:190-209`), `new_token_ratio` | The vLLM model fits the in-chunk interleave Strata's docs ask for. SGLang has HRRN as a built-in policy. | Change `_admit_next()`'s key (E4); later the in-chunk interleave |
| 8 | Adaptive CPU/GPU experts | Adaptive tier, async rounds, PcieAuto, coverage defaults, replay tools | llama.cpp MoE cache (ClassLRU plus a CPU share for cold misses, `llama-moe-cache.cpp`) and batch-size offload (`ggml-cuda.cu:4724-4743`); KTransformers deferral (`experts_base.py:557-690`, changes numerics) | Strata already has the measured core. Others are candidates for trace replay. | Capture a trace (plan R5); replay before any change |

## 3. Licensing

- **llama.cpp (MIT).** The license would allow copying with attribution, but Strata is removing ggml-derived code. Use ideas and
  test designs only, written in Strata's own code.
- **vLLM, SGLang, KTransformers, LMCache, kvcached (Apache-2.0).** Copying needs the license, the NOTICE file where one exists, and
  a statement of changes. No copying is proposed here. Every integration above is a design idea expressed in Strata's existing
  code.
- No GPL or non-commercial license was found among the projects that matter for the matrix.

- **The derivatives (Basalt, PolyStrata, atomic-engine, alesha-pro/Strata)** are MIT and carry Strata's own copyright line.
  Code could come back with its attribution kept.
- **RustingStrata** has a custom source-available license that is not OSI-approved. Ideas only.
- **ProMoE and AdapMoE** have no license file. Do not copy from them.
- **The fnmr routing traces** say MIT, but their copyright lines name other projects. Ask the author before redistributing them.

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

## 6. Challenge: does a better implementation already exist?

Revision 2, for the focus items. The question for each: is there an outside implementation that is better than what Strata has,
and small enough to take? Nothing below was built or run, and nothing was measured on an 8 GB card. Papers could not be fetched
(arxiv.org is blocked here), so paper claims are left out.

**Prefill chunk size against RAM and file reads.** No engine read here picks its prompt chunk from PCIe speed, drive speed or
free RAM. Strata's `prefill_plan.hpp` is the only cost model of chunk size against file reads in the set. The others avoid the
problem by how they use memory:
- llama.cpp (`279ba5e9`) uploads the experts each micro-batch routes to into one layer's worth of compute buffer, reserved once,
  not borrowed from an expert cache (`ggml-backend.cpp:1850-1880`). Its MoE cache is read-only for batches over 32 tokens, so a
  prompt never evicts the decode set (`llama-moe-cache.cpp:960`, `1444`, `1484-1516`). It does not re-read the file only because
  the model stays in the OS page cache. On a 32 GB PC with a 14 GB GGUF that holds; Strata's resident RAM copy plays that role.
- ik_llama.cpp (`6a5d03ca`) uploads experts only when `batch × k ≥ 32 × experts`, which is 1,024 tokens for 256 experts and
  top-8; smaller batches run on the CPU (`ggml-cuda.cu:6117-6153`). An opt-in read-ahead marks the pages a prompt streamed as
  cold, so they do not push the decode set out of the page cache (`ggml-moe-prefetch.cpp:389-410`, Linux only).
- KTransformers keeps two whole-layer slots for the prompt, reserved before the K/V is sized (`kt_ep_wrapper.py:3450-3495`).
  The memory is dedicated, not borrowed. All experts stay in RAM, so it never reads the file while serving.
- Tideway copies the experts a prompt displaces into RAM before borrowing their GPU slots (`runtime.py:543-580`), and can
  protect the RAM set during a prompt (`phase_policy.py:756-775`, off by default). That is Strata's lend region with its RAM
  copy. Strata already has it; on one GPU the RAM budget decides how much of it is kept (architecture review, problem 1).
- The Strata derivatives changed neither the planner nor the one-GPU lend order.

Verdict: no better planner exists to take. The one-GPU lend reservation (patch 3) is the same idea as Tideway's and Strata's own
split path. ik_llama.cpp's threshold and llama.cpp's "a prompt never evicts the decode set" are ideas to test against Strata's
measured result that `--prefill 1024` removed the file reads.

**Recurrent-state checkpoints.** No outside engine was found that bounds every copy of a recurrent-state checkpoint across slots,
parked images and a writer queue. vLLM and SGLang share state blocks by reference inside one pool; Strata copies them (see the
architecture review, problem 3). Refcounted sharing is the structural answer, and it is not small.

**Solo session reuse.** Every outside engine serves solo and batched requests from one shared K/V pool. Inside Strata's own
lineage, Basalt makes slot 0 the solo session (`session_engine.cpp:169-177` at `4a16bd4`, from the external-prefill report, not
re-read). That is the same idea as Inkling's.

**Elastic K/V.** Basalt's Qwen4 engine turns elastic K/V on by default for slot sessions too: 32,768 cells per session at start
and 4,096 per slot session, with more taken from the expert cache when a request needs them (`include/basalt/core/elastic_kv.hpp:13-14`,
checked). This is the most reusable outside code found: MIT, the same lineage, and the same problem. Limits: it is built for
sm_120 only, the swap and preempt paths were not read, and it grows GPU-resident K/V. No project grows a host-streamed K/V copy
on demand (architecture review, problem 6).


**Upstream's own open work (revision 3).** The closest "better implementation" may be upstream Strata itself, so the open pull
requests after the foundation were read too ([architecture review](runtime-architecture-review.md#upstream-pull-requests-after-the-foundation-revision-3)).
None does what the four experimental patches do. #9037, #8908 and #8712 are opt-in candidates for problem 6, and #9041 for
problem 7. They are measured as their own arms rather than reimplemented.
