# Runtime architecture review: eight problems, one plan

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, engine 0.1.74.

The question: what is the simplest architecture that removes unnecessary computation, memory use and data movement, while
keeping model quality, quick answers and the range of hardware Strata runs on?

The short answer: **keep the engine Strata has.** No other engine solves the problems below for this case: consumer GPUs,
hybrid GDN and attention models, MoE experts split between the CPU and the GPU, several agents at once. Each problem that is
still open has a fix that is a few hundred lines in one place, and Strata already has a working version of most of them in
another engine or path in this repository. The open work is to use those versions in the main engine, and to measure the
change on a GPU first.

How this was checked:
- Strata's code and docs were read at the commit above.
- Six other engines were cloned and read; see the [ecosystem reuse matrix](ecosystem-reuse-matrix.md).
- Experiments ran on a CPU only; see the [cloud experiment results](cloud-experiment-results.md).

A claim marked **(static)** comes from reading code. It was not run. A number with a machine next to it was measured on that
machine by the doc named. None was measured for this review.

**Missing input.** The brief mentions attached benchmark reports and a system handoff. Neither arrived. The reference computer's
hardware is therefore unknown, and the priorities below follow the measurements in the repository, not that computer.

## The five steps

The brief asks for this order: question the requirement, delete, simplify, speed up, automate.

1. **Question the requirement.** For each problem: is there a measured cost a user feels? Three of the eight (2, 3 and 8) have
   no evidence of a speed loss that a new mechanism would remove. They need defaults or tests, not code.
2. **Delete.** Three open problems are about work or memory that does not need to exist:
   - the solo session kept beside the slot sessions (5)
   - slot K/V sized for the full context before it is used (6)
   - a park that throws away its older copy and then fails (4, patch 1)

   Delete those before optimizing anything.
3. **Simplify.** Reuse a design already in the tree, not a new one:
   - Inkling already uses slot 0 as its solo path.
   - q4lite already grows slot K/V on demand.
   - The layer split already reserves the lend region first.
4. **Speed up.** Only after 1-3, and only where a measurement shows a gain (1, 7).
5. **Automate.** Move the CPU-testable rules into headers with tests (patch 2, and the `adapt()` replay copy), so the next change
   is checked without a GPU.

## Problem by problem

The table gives the verdict. Each section below gives the evidence, the source, and the smallest change.

| # | Problem | Needs solving? | Smallest change | Already in Strata elsewhere |
|---|---|---|---|---|
| 1 | RAM-aware prefill planning | Yes, on single-GPU boxes with 32 GB RAM or less | Reserve the lend region before the ranked experts on one GPU, opt-in, as splits do | `STRATA_SPLIT_LEND_RESERVE` (splits) |
| 2 | Unified memory accounting | Not for speed. Maybe for crashes. | None now. Later: one pure function that adds up the shared pool. | Pieces in 6 places |
| 3 | Recurrent checkpoint lifetime | No new mechanism | Defaults, after a measurement | Pinned root, LRU, tail, pins, spread |
| 4 | Lower-copy parking | Partly | Patch 1 (contract), a warning or larger budget for the 2048 MiB cliff, measure the existing opt-ins | Many opt-ins, off by default |
| 5 | Redundant solo and batch allocations | Yes | Use slot 0 as the solo session in the main engine | Inkling |
| 6 | Demand-driven KV | Yes, for slots and streamed K/V | Let `--kv-grow` cover slot sessions | q4lite elastic pools |
| 7 | Latency-aware scheduling | Partly | Fix the aging rule in `_admit_next()`. The in-chunk decode interleave is a larger engine change. | Many opt-ins |
| 8 | Adaptive CPU/GPU experts | No new mechanism | Capture one routing trace, then tune by replay | Adaptive tier, PcieAuto, replay tools |

### 1. RAM-aware prefill planning

**Evidence.** RX 7900 XTX 24 GB, 32 GB RAM, Windows 11, Qwen4-35B-A3B UD-Q4_K_XL, engine 0.1.75.1
(`docs/bench-results/2026-12-06-community-rx-7900-xtx-32gb-ram-qwen4-ud-q4-k-xl/README.md`):
- With the default 8 GiB headroom, 111 of 866 lend slots are resident, and the 3.0K-token prompt runs at about 1,565 tok/s.
- With `STRATA_RESIDENT_HEADROOM_GIB=4`, 866 of 866 are resident and the same prompt runs at about 3,393 tok/s (2.2×). Decode did
  not move.
- The report did not separate this knob from `--ple-io direct` and `STRATA_PREFILL_WARM`.

**Cause (static).** On one GPU, the automatic RAM copy holds the ranked experts first and the lend region last
(`engine/src/core/expert_source.cpp:4207-4237`, inside `FileExpertSource::pin_cache_complement`). A smaller budget therefore cuts
the lend region first. The layer split already does the opposite: it reserves the lend region before the ranked experts (#6583,
`expert_source.cpp:4142-4160`, `STRATA_SPLIT_LEND_RESERVE`). The prompt planner (`engine/include/strata/program/prefill_plan.hpp`)
works and is tested. It only shapes chunks for a placement it is given.

**Challenge.** The split measured a cost for reserving first, because the reservation comes out of what decode reads. Switching
it off on a RAM-tight RTX 4090 + 3090 split gave +9% decode (82.6 → 90.1 tok/s) and cost about 5% of cold prompt speed at 18K
tokens. On 2× A6000 it gave +5.5% decode and -17% prompt (comment for #7089, `expert_source.cpp:4147-4150`). So this is a
trade-off between prompt speed and decode speed, and a box with plenty of RAM gains nothing.

**Smallest change.** Apply the same lend-first reservation on one GPU, behind an opt-in. Today `STRATA_SPLIT_LEND_RESERVE` only
acts when there are stage lend regions, which means a split. Then A/B it on a box with 32 GB or less, with the knobs separated.
No new planner.

**External.**
- SGLang's cgroup-aware host headroom (`python/sglang/srt/mem_cache/host_memory.py:47-219`) is the best model for reading free
  RAM.
- llama.cpp's CPU backend on Linux reports `free = total` (`ggml/src/ggml-cpu/ggml-cpu.cpp:365-381`). Do not copy that.
- No engine sizes prompt chunks from free host RAM while it runs.

### 2. Unified memory reservation and accounting

**Evidence.**
- 128 GB Strix Halo, Linux and Windows:
  - pinned RAM costs about twice its size in the shared pool (`terminal/strata_control/uma_pool.py:1-12`)
  - starts that failed at 25.75-28.1 GiB and worked at 22.75 GiB (`engine/include/strata/core/uma_cache.hpp:44-50`, "one
    bracket, not a derived limit")
- Arc B390 iGPU: its occupancy cannot be read at all (`docs/bench-results/2026-12-06-community-arc-b390-igpu-qwen4-ud-q4-k-xl/README.md:18`).

**Current state (static).** The rules for one shared pool live in at least six places, each with its own constant:
- 6 GiB in `expert_cache.cpp`
- max(8 GiB, 8% of RAM) in `uma_cache.hpp`
- 22.75 GiB in `uma_cache.hpp`
- the 2× factor in setup only
- 4 or 8 GiB fallback headroom in `ple_residency.hpp`
- 7 GB or 15% on Mac

**Challenge.** The cost is failed starts and OOM kills on single machines, not lost speed. Nothing shows a speed gain from merging
the constants. Each one is a fix measured on one box.

**Recommendation.** Do not build a "unified memory manager" now. If more crash reports arrive, write one pure header function
that prices every consumer against one pool (expert cache, pinned complement × 2, pinned K/V per session, PLE, conversation
cache), test it on the CPU, and call it from the existing places. Both llama.cpp (`ggml-cuda.cu:4095-4125`) and vLLM
(`vllm/utils/mem_utils.py:106-126`) use MemAvailable as free memory on integrated GPUs. Strata already does too.

### 3. Recurrent-state checkpoint lifetime

**Evidence.** Tesla P100, Qwen3.8-Flash-Next IQ2_XS (`docs/RESEARCH_RUNS.md:1-22`):
- About 118 MiB per checkpoint.
- Follow-ups through the chat API take 55.5 s each, because they re-read up to `--prompt-cache-every` (16,384) tokens.

2× Tesla P100 (`docs/DETAILS.md:1792`):
- Eight agents with the defaults: 19 evictions.
- With `--conversation-cache-slots 16 --conversation-cache-mib 16384 --prompt-cache 12`: no evictions. One run each.

**Current state (static).** Retention already has:
- a pinned root, LRU, a tail rule, explicit pins and a spread mode (`engine/include/strata/program/conv_cache.hpp`)
- a periodic grid (`prompt_checkpoint_grid.hpp`)
- message boundaries (`message_boundary.hpp`)

All of it is tested on the CPU.

**Challenge.** The measured pain is from defaults on a slow card (about 286 tok/s on the P100). A fast card re-reads the same
16K tokens about ten times faster. Nothing shows a lifetime bug.

**What others do.** vLLM aligns state checkpoints to a block grid. SGLang evicts by rebuild cost (`state_cost`) and stores idle
states in int8 (`mamba_checkpoint_pool.py`). Both are worth knowing. Neither is needed until a measurement on current hardware
shows the defaults costing time.

**Recommendation.** Measure `--prompt-cache-tail` and `STRATA_CACHE_MESSAGE_BOUNDARY` on the reference computer (plan G3). Turn
on whichever removes the re-read. No new code.

### 4. Lower-copy conversation parking

**Evidence.**
- Tesla P100: admitting a branch copies the prefix K/V, 3 s at 262K (`docs/RESEARCH_RUNS.md:38-39`).
- Parking 460K tokens takes 4.7-5.0 s (`conv_cache.hpp:95-97`).
- RTX 5090: restoring 66K tokens takes 82 ms
  (`docs/bench-results/2026-10-02-community-rtx-5090-iq3s/README.md:103-115`).

**Findings from this review:**
- **Patch 1 (correctness).** A refused `put()` could drop the older copy of the same conversation first. That happened in about
  0.95% of refusals in random sequences (E1). The patch makes `put()` refuse before it drops anything. In production it reaches
  only the restore-skip retry today. `park_source` drops before `put()` and needs a matching change in `generate.cpp`, which was
  not written because it cannot be compiled here.
- **The budget cliff (E2, synthetic).** Once one parked image is larger than the whole budget, every park is refused and every
  turn re-reads the whole history. With the P100 byte sizes, 2048 MiB hits this at about 136K tokens, and that cost about 6 hours
  of re-reading at P100 prompt speed over a 61-turn session. Several published benchmark configs pass 2048 MiB. The automatic size
  (up to 8192 MiB) avoids it to about 605K tokens.

**Challenge.** Copy-on-write paging is what vLLM and SGLang do: refcounted, immutable blocks. In Strata it would change how K/V
is laid out, and the captured graphs depend on that layout ("addresses never move", in the K/V growth code). The measured copy
costs only matter past about 262K tokens with branching. **Do not build copy-on-write now.**

**Smallest changes:**
1. Patch 1, plus its `generate.cpp` follow-up.
2. When the configured budget is smaller than one image at `--max-context`, say so once at start. A warning, not a refusal:
   the user chose it.
3. Measure the existing opt-ins (`STRATA_PARK_ASYNC`, `STRATA_PARK_VRAM_MIB`, `--conversation-cache-rewind-keep`) on a mainstream
   card. So far only one outside reporter measured them, on a PCIe Gen2 x4 link.

### 5. Redundant solo and batch allocations

**Evidence.**
- RTX 5070 12 GB, Q2_0, 32K: one request alone is 9% slower with `parallel 2` and 22% slower with `parallel 4`, because each
  slot's 0.56 GiB comes out of the expert cache (`docs/BATCHING.md:684-705`).
- RTX 3090, 62 GiB RAM: each slot pins 10.31 GiB at 1M, and 4 slots pushed the box into swap
  (`docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md:83-90`).

**Cause (static).** The main session is allocated at `generate.cpp:8389`. Each of the N slot sessions is allocated for the full
`--max-context` at `generate.cpp:8737-8748`. That is N+1 sessions, and while every request runs in a slot, the main session sits
unused. Moving a request between the main session and a slot copies its whole K/V: 0.3 s at 178K tokens on 2× RTX 3090, as a
comment at `server.py:2216-2219` records.

**What others do.** vLLM, SGLang and llama.cpp (`--kv-unified`) keep one pool shared by solo and batched requests. Strata's own
Inkling engine routes the solo path through slot 0 (`docs/BATCHING.md:220-225`).

**Smallest change.** Delete the separate main session when `--batch` is on, and run the solo path in slot 0, as Inkling does.
This is an engine refactor, because captured graphs point at session buffers, but it removes memory and copies rather than adding
a mechanism. The server side already has the switch (`_may_go_solo`, `STRATA_PARALLEL_SOLO`). Measure the memory first (plan G6).

### 6. Demand-driven KV allocation

**Evidence.**
- R9700, 196,608 context: with `--kv-grow` there were 6,213 → 7,968 expert slots and decode went from 96.3 to 98.5 tok/s. At
  262,144 the default engine did not start, and `--kv-grow` did (`docs/DETAILS.md:1675`).
- RTX 5090, 125.6 GiB RAM, 1M context: 8 slots stopped the engine (pinning refused at 99 GiB) (`docs/BATCHING.md:186-189`).

**Cause (static).** `--kv-grow` turns itself off with `--batch`, with streamed K/V (`--kv-resident`), on a split, and in resident
CPU mode (`generate.cpp:8372-8388`: `o.batch == 0`, `o.kv_resident <= 0`). Those are exactly the cases with the large measured
costs.

**What others do.** vLLM ("extensible KV", commit once after warmup), SGLang (`KvVmmArena`) and kvcached (map and unmap per page,
with `trim`) all reserve address space and commit pages as needed. q4lite already does this per slot, by default
(`engine/src/q4lite/q4_main.cpp:544`, `602-604`).

**Smallest change.** Extend `--kv-grow` to slot sessions, following q4lite. The pure rules (`kv_grow_rules.hpp`) are already
CPU-tested. The pinned host copy of streamed K/V is a second step. Single-request VRAM gains are small (×1.023 above), so measure
slots specifically.

### 7. Latency-aware scheduling

**Evidence.** 3× V100 16 GB, Qwen4-35B-A3B: one 45K prompt read beside three decoding streams drops the writers to 9-33 tok/s
(`docs/QWEN4_35B.md:138-167`). Four mitigations were tried there and rejected. The doc names the fix as engine-level continuous
batching inside a pipelined chunk. On one RTX 3090 the writers fall from 68-72 to about 26 tok/s.

**Finding from this review (E4, synthetic).** `_admit_next()` (`server.py:2185-2195`) ranks a waiter as short if its prompt is
short **or** it has waited `STRATA_ADMIT_MAX_WAIT_S`. Inside that class it orders by arrival. Once the queue is backed up past the
aging window, every waiter qualifies and the order is FIFO again. In the simulation at 95% load, the shipped opt-in (30 s) gives
the FIFO numbers (short p95 166 s). Highest-response-ratio-next keeps short p99 at 17.4 s and cannot starve a long prompt.

**Smallest change.**
1. Change the sort key in `_admit_next()` to the response ratio, or rank by prompt length within the aged class. It is one Python
   expression, and it can be tested with the existing `serve/test_admit_order.py` and the fake batched engine.
2. It stays opt-in until a GPU run confirms it (plan G4).

The in-chunk decode interleave is the real fix for the writers' stall. It is the one engine change in this list that adds
behaviour. vLLM's model fits it: decode first, then a capped prefill chunk, with the cap off when a request is alone
(`vllm/v1/core/sched/scheduler.py:854-855`, `3405-3415`).

### 8. Adaptive CPU/GPU expert execution

**Evidence.** Many paired runs, for example on 2× RTX 3080 20 GB:
- `--adapt-async 1 --adapt-every 2`: 89.2 tok/s
- frozen profile: 69.5 tok/s
- `--adapt-every 0`: 45.2 tok/s

(`docs/BATCHING.md:476-487`). Defaults are already set per platform: mid-coverage is on for CUDA and off for HIP, where it was
slower.

**Challenge.** The mechanism exists and is measured. Two external designs might add to it:
- llama.cpp's experimental MoE cache, with frequency-and-recency eviction and a CPU share for cold misses
  (`src/llama-moe-cache.cpp`)
- KTransformers' expert deferral (`kt-kernel/python/experts_base.py:557-690`). It changes the numerics; its README warns about
  accuracy loss.

Neither should be adopted without a trace replay.

**Smallest change.** Capture one `--dump-routing` trace on real hardware (plan G1). Replay it through `bench_eviction.py` and
`replay_cache_policy.py`. Change nothing until a policy beats the current one in replay. Keep deferral out of the default path.

## What not to build

- **A new inference engine.** No candidate covers GDN-hybrid MoE with CPU/GPU expert splitting on consumer cards better than
  Strata. The external engines are references for ideas.
- **A discrete-event simulator of the engine.** The production policy code already runs without a GPU: the headers, the server's
  Python, and the fake batched engine in `terminal/serve/test_parallel.py`. E1, E2 and E4 call that code directly. A separate
  simulator would duplicate it and drift from it. See [testing infrastructure review](testing-infrastructure-review.md).
- **Copy-on-write K/V paging** (problem 4), until a workload that branches past 262K tokens is measured.
- **A unified memory manager** (problem 2), until it is tied to a failure rate.

## Order of work

1. Merge patch 2 (more CPU tests) after a GPU configure check. Risk-free.
2. Merge patch 1 after the GPU build and parking test (plan G0, G2). Then write the `generate.cpp` follow-up.
3. Capture the routing trace (G1). It unblocks every problem-8 question offline.
4. Measure the parked image size per token on the reference computer (G3). It confirms or moves the budget cliff. Add the
   start-up warning if it holds.
5. Measure slot memory and single-stream loss (G6), then decide on slot 0 as the solo session (5) and `--kv-grow` for slots (6).
6. The `_admit_next()` key change, with a GPU A/B (G4).
7. Lend-first on one GPU, on a box with 32 GB RAM or less (G5), only if such a box is available.

## Unresolved assumptions

- The reference computer's hardware and workload are unknown. The handoff was not delivered.
- Byte sizes in E2 come from one model at int8 K/V on a P100. The read-time line in E4 comes from one RTX 3090.
- Every "static" cause above was read from code, not traced at run time.
- The external engines' behaviour was read at one commit each. It was run only for llama.cpp (on the CPU).
