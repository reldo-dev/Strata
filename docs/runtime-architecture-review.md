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

**Revision 2 (same day).** The reference computer's measurements arrived after revision 1. They change the priorities: see the
next section. The problem sections keep revision 1's text and add a "Revision 2" paragraph where the new work changed the
answer. One revision-1 claim was wrong and is corrected in problem 5.

**Revision 3 (same day).** Development no longer follows the installed 0.1.76. The foundation is upstream `main`, pinned at
`3c18849` (still upstream's newest `main` on 2026-12-09), and validation compares an unmodified build of it against the
experimental build, made with the same settings ([local validation plan](local-validation-plan.md), revision 3). 0.1.76's
numbers stay as the historical reference that set the priorities. The section "Upstream pull requests after the foundation"
says which open upstream work touches these problems and what that means for each experimental patch.

**Revision 5 (same day).** No new architecture. This revision lowers the risk and the cost of the laptop run: an adversarial
review of #8908 with CPU tests against its own code (the section on #8908 below, cloud results E15), the engines kept as a
bundle for Ubuntu 24.04 (E14), and one command for the whole validation, dry-run against the mock engine (E13).

**Revision 6 (same day).** No new architecture. #8908's server could give one request's tokens to another; it is fixed on a
separate branch, `exp/kv-pool-fix`, with regression tests (cloud results E16). Pool exhaustion was reviewed path by path: one
path ended the engine and now refuses instead (E17). The pull request itself (`exp/kv-pool`) is unchanged, and both builds are
in the bundle under their own names. The runner checks the benchmark driver's arguments before any model loads and can run
the baseline alone (E18).

## Revision 2: priorities for the reference computer

The computer: RTX 4060 Laptop (Ada, SM 8.9, 8 GB VRAM), i9-13950HX, 32 GB DDR5. Native GGUF Qwen4-35B-A3B GSQ-RCO IQ3_XXS on
production engine 0.1.76 (program `strata`, q4_lite geometry). Two 64K K8V4 slots, 768 MiB conversation cache, 16 GiB spill
budget, 7 GiB resident headroom. Measured there, by the owner:
- Automatic prefill chose 5,888 tokens and produced 85 GB of logical expert-file reads. `--prefill 2048` gave 5.6-6.8 GB.
  `--prefill 1024` gave none beyond start-up.
- Two-slot parking kept about 1.95 GB of recurrent-state blocks.
- A full-stack test was stopped while parking a 658 MB snapshot, with 2.93 GB of RAM available.

Production 0.1.76 against `3c18849`: the lend region, RAM budget, prompt planner and conversation cache are the same code. The
one engine difference that matters here is an out-of-memory retry for speculative verify windows that production lacks
(details in the [validation plan](local-validation-plan.md#the-foundation)).

| Priority | Item | State after revision 2 | Next step |
|---|---|---|---|
| 1 | File reads during prompts (problem 1) | Patch 3: one-GPU lend reservation, opt-in, CPU-tested; its `generate.cpp` hunk uncompiled by nvcc. A settings-only fix (`--prefill 2048` or `1024`) may be enough. | Plan R0 (logs), R3 (6 loads) |
| 2 | Recurrent-state copies and the RAM floor (problem 3) | Traced: the retention settings do not bound every copy. Patch 4 prints who holds them. | Plan R4 (3 loads) |
| 3 | Solo session reuse (problem 5) | The smallest feasible version is designed, not written. Revision 1's "the main session sits unused" was wrong. | After R5's one-slot cost, if the loss is real on this card |
| 4 | Elastic host K/V (problem 6) | The idea fits streamed host K/V; q4lite's code does not. A pure growth rule exists in draft. | Only if the user runs `--kv-resident`; first check that |
| 5 | Outside implementations | No better prefill planner found. Basalt's elastic slot K/V is the one reusable lead. | See the [reuse matrix](ecosystem-reuse-matrix.md#6-challenge-does-a-better-implementation-already-exist) |

Dropped for now, as asked: the 2048 MiB cache-budget cliff, 256K contexts, four slots, an 8192 MiB RAM conversation cache.

## Revision 4: the reference computer's reports

Three reports from the reference computer (2026-12-08: a parallel-slots test, a memory investigation, and a technical handoff)
arrived after revision 3. They are not in the repository. They measure on 0.1.76 and Windows 11 what this review had only read.
"(report)" marks their numbers.

| Problem | What this review said | What the reports measured | Verdict |
|---|---|---|---|
| 1. Prompt-path reads | The lend region is sized from the chunk at start; on one GPU the RAM copy fills the complement first, so a large chunk's lent experts are re-read from the file (static) | Lent slots / of them in the RAM copy: 4096, 1,415 / 697-744; auto (5,888), 1,898 / 747; 2048, 865 / 789-812; 1024, 590 / 590. File reads 44-47 GB, 85 GB, 5.6-6.8 GB, none (report) | Confirmed by measurement |
| 3. Checkpoint copies | Copies outside the cache budget: the main chain and each slot's chain, about 66 MB each (static) | 31 blocks of 62-63 MB kept (1.95 GB); 20 fresh copies, 3 reused; the explicit pools small (report) | Consistent: about 12 in the 768 MiB cache plus 18 in three chains of 6. Patch 4 prints the real split. |
| 4. Park copies | A park copies the snapshot while the spill writer may still hold the previous image (static) | A 658 MB park with another spill running took Available from 3.65 to 2.93 GB in one second (report) | Consistent |
| 5. Solo and slot sessions | With `--batch` the main session is kept beside the slots (revision 2) | Three pinned host K/V of 0.50 GiB (main + 2 slots); 0.29 GiB VRAM per slot session from the expert cache; a 2 s pause of a running job when a chat was admitted ("slot copy + prompt read") (report) | Confirmed and sized: "slot 0 is the main session" would save one 0.50 GiB pinned K/V, one 0.29 GiB VRAM session, and the copy into the slot |
| 6. K/V on demand | Applies only with streamed host K/V; "check `--kv-resident` first" | `--kv-resident 16384`: K/V is streamed, and each session pins the whole 64K context (report) | Applies. The workload's conversations are 16K, 19K and 42K tokens: 0.125, 0.15 and 0.33 GiB of k8v4 host K/V each (816 B x 10 layers per token), against 0.50 GiB pinned per session |
| 7. Latency | A chat beside a long read waits for chunk boundaries | Chat beside the 42K read: 8.4 tok/s with 5 gaps over 1 s at share 0.5; 14.0 tok/s and 2 gaps at share 2.0 (report) | Confirmed |

Two things change the reading for the target system:
- **Linux.** On Ubuntu the mapped GGUF pages are page cache: they count as available and are dropped under pressure. So on Linux
  problem 1 costs time and physical reads rather than available RAM, and pinned memory (K/V, the expert copy) is what pressure
  leaves. That moves problems 5 and 6 (pinned host K/V) up, and makes problem 1 a speed question first.
- **Settings already found.** `--prefill 2048` with decode share 2.0 and parking on is the report's best balance. A patch must beat
  that, not the auto chunk.

| Priority (revision 4) | Item | Why | Next step |
|---|---|---|---|
| 1 | Recurrent-state copies and transient park copies (problems 3, 4) | They are what stopped the full-stack run | Plan A2 (split), then A7 or a patch that bounds slot chains and frees held images |
| 2 | Pinned host K/V on demand (problem 6) | 1.5 GiB pinned for sessions that use 0.13-0.33 GiB each | Upstream #8712's lazy host K/V as arm A5 (see "Upstream pull requests"); our own design only if it does not fit |
| 3 | The extra session (problem 5) | 0.50 GiB pinned and 0.29 GiB VRAM | "Slot 0 is the main session", after A2/A5 show what is left |
| 4 | Prompt-path reads (problem 1) | Solved by a setting at a measured cost of about 17% prompt speed | Plan A3: does patch 3 win back the 17% without the reads? |
| 5 | Chat gaps beside a long read (problem 7) | Measured; decode share 2.0 already helps | Upstream #9041 as arm A4 |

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

**Revision 2.** Patch 3 (`exp/single-gpu-lend-reserve`, `docs/experimental-patches/0003-…`) is the opt-in:
- `STRATA_SINGLE_LEND_RESERVE` unset, `0`, `off` or not understood: nothing runs; the copy is the release's.
- `full` or `1`..`100`: that share of the lend region, highest slot first, is reserved before the ranked complement. The lend
  loop that already exists then fills it.
- A dry pass counts the ranked experts the reservation pushes out of the RAM copy, and the log line names them with their GiB.
  Decode reads those from the file instead: that is the decode cost #7089 measured on splits.
- A layer split is untouched.
- `generate.cpp`: with the opt-in set, the #467 soft fallback passes the lend region instead of `-1`, so the reservation reaches
  that path too. **Uncompiled by nvcc** (a host `g++ -fsyntax-only` with stub CUDA headers passes).
- Tests: `single_lend_complement_test` (8 cases: off is byte-identical for 7 spellings, full, 50%, free when it fits, capped by
  the budget, no profile, a split ignores it, the parser) and the existing `split_lend_complement_test`, both PASS on a CPU
  through a stub-header harness ([testing review](testing-infrastructure-review.md#a-cpu-harness-for-the-wrapped-cuda-policy-tests-revision-2)).
  Not built with nvcc, not run on a GPU, no speed measured.

Two more facts from reading the code, both unconfirmed until plan R0:
- The lend region's size is fixed at start from the prompt chunk (`plan_lend(chunk)`, `generate.cpp:12736-12758`). A bigger
  chunk borrows more cache slots. That fits the owner's numbers: 5,888 → 85 GB, 2,048 → about 6 GB, 1,024 → none.
- An automatic chunk passes through the small-card prompt rule, which can switch to unfused experts and a layer-major walk
  (`generate.cpp:13389-13436`). An explicit `--prefill 2048` never does. So the auto and 2048 runs may differ in prompt path as
  well as chunk size.

So the cheapest fix may be a setting: an explicit `--prefill 2048` or `1024`. Plan R3 measures its prompt-speed cost against the
reservation's decode cost. No outside engine sizes its prompt chunk from RAM or drive speed; see the
[reuse matrix, section 6](ecosystem-reuse-matrix.md#6-challenge-does-a-better-implementation-already-exist).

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

**Recommendation (revision 1).** Measure `--prompt-cache-tail` and `STRATA_CACHE_MESSAGE_BOUNDARY`. Turn on whichever removes the
re-read. No new code.

**Revision 2: who owns the copies, and do the settings bound them? (static, unconfirmed)**

One q4_lite checkpoint is about 66.18 MB: 30 GDN layers × (128·32·128 + 8192·3) × 4 bytes = 65,863,680 bytes, plus 294,912 bytes
of PLE history and 20,520 of indexer state (`conversation_state.cpp:128-150`, `session.cpp:41-44`). The same formula gives the
"~118 MB" the help text states, which is the Qwen3.8-Flash-Next figure. The owner's 1.95 GB is about 30 checkpoints. The 768 MiB
budget holds about 12. So at least about 1.15 GB sat outside `--conversation-cache-mib`.

| Holder | Bounded by | Charged to the cache budget? |
|---|---|---|
| Main chain `checks` (`generate.cpp:14745`) | `--prompt-cache` count only | No |
| Each slot's chain `sl.checks` (`generate.cpp:17799`): an admission **copies** every checkpoint that prefixes the conversation (#6533, `generate.cpp:25336-25349`) | nothing of its own; freed at the next admission into that slot | No |
| Parked images (live state + a copy of the chain) | `--conversation-cache-mib`, `-slots` | Yes |
| Checkpoint pool | `STRATA_CKPT_POOL` (2 at 768 MiB) | Yes, as idle bytes |
| Images evicted to the SSD writer | held until `take_done()`, once per request (`generate.cpp:20997`) | No |
| Opt-in staging (`STRATA_CKPT_ASYNC`, `STRATA_CKPT_VRAM_SLOTS`) | never freed | No |

One mix that fits 30 checkpoints: main chain 6, each slot chain 6 (two slots), pool 2, one 658 MB image in the cache (live state
plus 4 checkpoints), and the other slot's image evicted and still held by the writer. The main and slot chains alone (about
1.19 GB) are more than the whole budget.

The RAM floor: `--conversation-cache-min-free-mib` defaults to 2560 MiB (2.68 GB). The park gate admits a park when available RAM
minus the floor covers it (`generate.cpp:15316-15388`), so **2.93 GB available is a state the engine's gate allows**. Whatever
stopped the test used a higher threshold than the engine. The gate also reserves nothing for the copies made after it in the
same request (the slot checkpoint copies, up to about 0.40 GB; copy-back; new prompt checkpoints; writer-held images), so RAM
can fall below the floor.

**Patch 4** (`exp/recurrent-state-accounting`, opt-in `STRATA_RECURRENT_ACCOUNT=1`) adds `checkpoint_chain_bytes`,
`recurrent_state_bytes`, `ConversationCache::recurrent_bytes` and a `RecurrentStateAccount` line, CPU-tested
(`conversation_cache_test`, 12 new checks). The `generate.cpp` hunk prints the line at each request's start and after each batch
admission; it is **uncompiled by nvcc**. No behaviour changes.

Smallest next changes, in order, none written: free writer-held images right after `put()` and `park_slot` (one or two lines);
an opt-in `max_keep` for the #6533 slot copy (header rule, CPU-testable); a floor check before the copies after the gate. The
structural fix is to share checkpoint payloads by reference instead of copying them. That touches save, the pool and
split/merge, so it is not small. Settings to try first, in plan R4: `--prompt-cache 3`, `STRATA_SLOT_CKPT_MOVE=1`, and a floor
above the harness's abort level.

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
`--max-context` at `generate.cpp:8737-8748`. That is N+1 sessions. Moving a request between the main session and a slot copies
its whole K/V: 0.3 s at 178K tokens on 2× RTX 3090, as a comment at `server.py:2216-2219` records.

**Correction (revision 2).** Revision 1 said the main session "sits unused" while every request runs in a slot. That is wrong.
Every batch admission reads its prompt and first token into the main session `ss`, then copies the state into the slot
(`generate.cpp:1043-1046`, `25210-25219`), and slots decode between that admission's prompt chunks. `ss` is also bound at start
to the solo verifier, the prefill and the conversation cache's park and restore. So the main session cannot simply be deleted.

**What others do.** vLLM, SGLang and llama.cpp (`--kv-unified`) keep one pool shared by solo and batched requests. Strata's own
Inkling engine routes the solo path through slot 0 (`docs/BATCHING.md:220-225`).

**Smallest change (revision 2, static).** Inkling has no scratch session: each request reads straight into its own slot of one
shared pool, and GEN is slot 0 with a solo flag (`ink_serve.h:332-335`, `812`, `1105-1131`). The main engine cannot copy that
without removing `ss` (196 uses). The smallest feasible version is an opt-in where **slot 0's session is `ss` itself**:
- the three slot copy functions do nothing for slot 0;
- one guard at request entry refuses any line that would write `ss` while slot 0 decodes;
- the server clears `slot_held[0]` on GEN and uses slot 0 only for the solo path or the last admission.

It saves one whole session: 677 MiB of VRAM per 64K session with K8V4 at `--kv-resident` off, or 199-424 MiB of VRAM plus
510 MiB of pinned RAM when streamed (derived from the q4_lite geometry: 10 attention layers, 816 bytes per token per layer). It
also saves one whole K/V copy per slot-0 admission. About 100-200 engine lines and 50-100 server lines. The risk is silent state
corruption if anything writes `ss` while slot 0 decodes. The server rules are CPU-testable (`terminal/serve/test_parallel.py`,
`test_slot_alloc.py`); the aliasing needs a GPU. Inside Strata's lineage, Basalt does the same: slot 0 is the solo session
(`session_engine.cpp:169-177`). Do it only after the one-slot cost (plan R5) shows a real single-request loss on the 8 GB card.
A server-only policy saves nothing: every admission needs a full-context `ss`.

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

**Revision 2: can q4lite's elastic K/V extend to streamed host K/V? (static, unconfirmed)**

q4lite reserves one VMM range per attention array for the whole context in 2 MiB chunks, maps chunks before each write, and
never moves the base, so captured graphs stay valid (`q4_kv_elastic.cu:42-58`, `85-97`; `q4_engine.cu:855`). It has no host or
streamed K/V at all. The main engine's streamed K/V is one pinned host allocation per layer per session, for the whole context
(`layer.cpp:936-953`), and its base pointers are recorded in graphs, DMA helpers and park/swap (`kv_stream.cu:33-58`,
`conversation_snapshot.cpp:840-903`). So the idea extends ("reserve once, commit as you grow, never move the base") but q4lite's
code does not. Options, all unbuilt:
- host-located VMM (`cuMemCreate` with a host location) in one reserved range: kernels, graphs and DMA unchanged; Linux CUDA
  only in the tree today (`split/src/store.cpp`); Windows and HIP unverified;
- reserve address space, then commit and `cudaHostRegister` pieces as the context grows: the smallest change, but it needs device
  pointer = host pointer per piece, and it is unsafe on HIP Windows (`pinned.cu:676-690`).

On this computer: k8v4 is 816 bytes per cell per layer, about 0.50 GiB per 64K session. With `--batch 2` that is 3 sessions,
about 1.49 GiB pinned, **if `--kv-resident` is in use**; the owner's settings do not say. A smaller `--max-context` already
shrinks it with no code. A pure growth rule (commit size, grow target with step and refusal, shrink with hysteresis) was drafted
and CPU-tested but not added to the tree: it is only worth it if plan R0 shows `--kv-resident` in the config. Basalt's elastic
K/V (MIT, the same lineage) grows GPU-resident slot K/V by default, 4,096 cells per slot at start
(`include/basalt/core/elastic_kv.hpp:13-14`); it does not solve the host copy.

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
2. It stays opt-in until a GPU run confirms it (plan R5, admission order).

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

**Smallest change.** Capture one `--dump-routing` trace on real hardware (plan R5). Replay it through `bench_eviction.py` and
`replay_cache_policy.py`. Change nothing until a policy beats the current one in replay. Keep deferral out of the default path.

## Upstream pull requests after the foundation (revision 3)

Checked on 2026-12-09: the 150 newest upstream pull request heads (#8771-#9072) were fetched, and the 37 that are not in `main`
and touch the files of these problems were read. All of it is **static**: GPU code was neither built nor run. The host-only
tests some of them add were built with g++ and run on each pull request's own tree (all passed: `slot_kv_vmm_test` #9037,
`slot_slim_test` #9038, `batch_read_test` #9041, `page_cache_drop_test` #8985, `kv_lazy_test` #8860, `conversation_cache_test`
#8782 and #9016, `conversation_spill_test` #9016).

No pull request touches the RAM copy of the one-GPU lend region (`expert_source.cpp:4207-4237`), `plan_lend`
(`generate.cpp:12736`), the #6533 per-slot checkpoint copy (`generate.cpp:25336-25349`) or the five host tests patch 2 registers.

| Problem | Upstream work | What it means here |
|---|---|---|
| 1. Prompt-path reads | #9041 (opt-in `STRATA_BATCH_ITL_TARGET_MS`) caps the loan and each prompt piece to about T ms, only while a slot is decoding. #8919 removes the loan only when every expert fits in VRAM, which an 8 GB card never does. | **Not addressed.** #9041 is a separate arm for problem 7 and could stack with patch 3. |
| 3. Checkpoint copies | #8961 (on by default): a park with no RAM room drops its retained K/V and goes to the SSD tier; a restore evicts until it fits. #9016 (a large bundle): opt-in `STRATA_SPILL_STREAM` writes to the SSD without a host copy. | **Not addressed.** Neither bounds the #6533 copies or reserves room for copies after the gate. In #8961, read here: `stage_reuse.clear()` (line 15324) is followed by `stage_reuse[k]` (15454), an out-of-range read under a layer split; `estimate = fresh_estimate` (15326) leaves out the stage estimates; and a park sent to the SSD tier skips the physical-RAM floor check (`if (!fits && !park_tier_only)`, 15403). Not a test arm until those are answered. |
| 4. Park copies | #9016's `STRATA_SPILL_STREAM` | A candidate arm, taken alone (#9016 is about 38,000 lines, too large to check its default path) |
| 5. Solo and batch sessions | #8876 (on by default) and #9038 (opt-in `STRATA_SLOT_SLIM`) trim about 16-25 MiB per slot at 64K; they conflict with each other. #8908 (`--kv-pool`) shares K/V across sessions. | **Partly, small.** Nothing removes the solo session or the copy into the slot; the "slot 0 is the solo session" design (problem 5) is still open. |
| 6. K/V on demand | #9037 (opt-in `STRATA_SLOT_KV_ELASTIC`): per-slot VMM K/V for **resident** K/V. #8908 (`--kv-pool`) and #8712's `STRATA_KV_HOST_LAZY` (in #8860 and #8948): **streamed** K/V. #8782's `STRATA_BATCH_KV_GROW` is limited to SM 8.6, so it is off on the 4060. | **Candidates exist.** Which applies depends on whether the reference config streams K/V; not confirmed. |

The four experimental branches:
- **None is obsolete.** No pull request does what any of them does.
- All four stack on `3c18849` with no conflict, and each merges cleanly with every pull request above except:
  - Patch 1 conflicts with #8782, #9065 and #9016 in neighbouring lines of `conversation_cache.hpp` (`drop_oldest`, `drop_superseded`, `put`). This is a text conflict, not a logic one: #9016's rewritten-tail rule never applies to pinned entries, so `room_after_superseded` gives the same answer.
  - Patch 4 conflicts with #9016 in the includes and helpers before `class ConversationCache`.
  - Patches 2 and 3 merge cleanly with all of them.
- If one of those pull requests reaches `main`, the foundation moves (validation plan, "The foundation") and patches 1 and 4 are rebased by hand.

### Revision 4: the three upstream changes for streamed host K/V and latency

Read in depth for the reference configuration (`--batch 2`, k8v4, `--kv-resident 16384`, native GGUF, one RTX 4060, Ubuntu as
the target). Everything here is **static**: the branches build and pass the CPU tests (cloud results, E11 and E12), but none
ran on a GPU. Each is its own branch on `3c18849`, never combined.

**#8712's lazy host K/V (`exp/kv-host-lazy`; `STRATA_KV_HOST_LAZY=1`).** Taken from #8860 (#8712 has no pull request ref of
its own): `b22f6e04e`, `b7a2c9e1d` and the lazy-K/V part of `93dfe2cd6`, cherry-picked with `-x`; the other #8712 topics
(`STRATA_KV_STREAM_FAST`, `STRATA_ROPE_TABLE_SKIP`, `STRATA_GDN_TC_ANY_SMS`) left out.
- What it does: each streamed state's host copy is reserved whole with an anonymous `mmap` and pinned with
  `cudaHostRegister` in steps of 8,192 cells as requests grow (first pin 16,384). The base address never moves. This is the
  "reserve once, pin as it grows, never move the base" design of problem 6, already written.
- Gates: Linux only (it says so and is ignored elsewhere); streamed K/V; k8v4 works.
- In this configuration: one global high-water mark for every session, and no shrink while batch slots exist. The three
  sessions pin 0.37 GiB at start, 0.56 GiB after the 16K and 19K conversations, 1.12 GiB once the 42K document is read, and
  1.49 GiB (today's figure) after any request past about 57K tokens, until a restart.
- **The RAM copy of experts eats the saving** (static, checked in this review): the copy is sized at start as available RAM
  minus the 7 GiB headroom (`expert_source.cpp:4255`). Today the full host K/V is already pinned then. With lazy K/V only
  0.37 GiB is, so the copy grows by up to 1.12 GiB, and the K/V's later growth comes out of the headroom. After the 42K
  document that is about 0.75 GiB **more** pinned than today, not less. A fair test fixes the expert budget
  (`--resident-budget-gib`) at the unmodified engine's value.
- A growth that fails under RAM pressure **stops the engine** ("ERR the K/V cannot grow …", then exit), except on the swap
  path.
- Parking, snapshots, checkpoints and spill are unchanged: they hold GDN state and token-sized images, not the host copy.
- Verdict: **partly replaces our problem-6 design.** Three changes would make it fit this computer, each small: count the
  reserved-but-unpinned bytes in the expert budget, grow each session to its own conversation instead of the global maximum,
  and refuse the request instead of stopping the engine when a growth fails. Write them only if arm A5 shows the pinned
  saving is worth it.

**#8908 `--kv-pool` (`exp/kv-pool`, the pull request unchanged; `STRATA_KV_POOL=1`).**
- What it does: one shared resident VRAM K/V window per attention layer for all sessions; host K/V in 2,048-token slabs from
  one shared token budget, allocated on demand; GDN state and `idx_pooled` in CUDA VMM ranges mapped on demand; ownership of a
  conversation moves between the main session and a slot **without a copy**; lean slot sessions; preemption when the budget
  is short. About 4,500 lines, no tests.
- Gates: `--serve`, one GPU, `--kv-resident` above 0 and below `--max-context`, CUDA VMM (not checked on the RTX 4060
  Laptop; the engine falls back with a warning), not fp8, no `--kv-grow`. k8v4 works. On Windows it also turns on a parallel
  preset and `STRATA_BATCH_SIDE_MIXER=1`; on Linux that preset is already the default.
- In this configuration: total pinned host K/V is at most the budget, 0.50 GiB by default (one 64K context for all owners)
  instead of 1.49 GiB. That default is tight for the workload: a 42K and a 19K conversation take 31 of 32 slabs, so the next
  slab preempts a slot. `--kv-pool-tokens 131072` (1.0 GiB) leaves room for the host K/V, but only with `STRATA_KV_POOL_VRAM_MIB=228`: from 131072 tokens on the VMM budget is sized for 262K and 4 slots and drops from 114 to 97 chunks with `--batch 2` (revision 5 review, below). Slot sessions drop from 0.29 GiB of VRAM each to
  about 1 MiB, and 228 MiB goes to the VMM budget: about +0.5 GiB for the expert cache (estimate). The three owners share one
  16K resident window.
- Parking works. The earlier note's "direct K/V copy is not supported on pooled states" cannot be reached on one GPU. Prompt
  re-reads still happen: a restore that does not fit the free budget, an idle slot reclaimed for budget (dropped **without**
  parking), and a preempted slot. A failed slab allocation is handled like a full budget; the engine does not exit.
- With the pool on it also changes speed settings (the solo prompt-lookup limit, PCIe sharing under `--batch`, a shared
  resolve). So an arm measures the pool as a package, not memory alone.
- Verdict: **partly replaces problems 5 and 6** at once. The zero-copy move between the main session and a slot is the copy
  that paused a running job for about 2 s in the report's S3. Its cost is its size, its preemption and drop rules, and the
  bundled speed changes.

**#8908, adversarial review (revision 5).** Its memory ownership, slab exhaustion, preemption, cancellation, state restoration
and allocation failures were tested on a CPU against the pull request's own code (cloud results, E15; branches
`exp/kv-pool-tests` and `exp/kv-pool-server-tests`, tests only). What holds: every one of 428 injected allocation and mapping
failures rolls back completely; random sequences lose or mix no data; ASan and UBSan are clean; a preempted request resumes
token for token; cancellation at any point frees everything; an overflow ends only its request. What does not, for this
configuration:
- **The VMM budget shrinks when the pool grows** (`kv_pool.cpp:171-178`, test, and read here). From 131,072 tokens on, the
  pool sizes VMM for 262K contexts and 4 slots; with `--batch 2` that is 97 chunks instead of 114, and a 16K and a 19K
  conversation no longer fit together. Arm A6 sets `STRATA_KV_POOL_VRAM_MIB=228` to get the 114 back.
- **A restart while a request waits for the pool desynchronises the server** (`server.py:2665-2670`, test, and read here).
  The pool-wait path takes the control lines again without noting the new engine, which the four other re-takes do. One slot
  stays busy until the server restarts and every later request reads the previous one's lines.
- **A restore into a full pool stops the engine** (`conversation_snapshot.cpp:757`, static): SAVE/RESTORE does not reclaim idle
  slots the way admission does.
- **Pinned-RAM failure preempts the wrong slots** (`generate.cpp:18806-18842`, policy by test, loop static): the shortfall is
  reported as 0, so the policy evicts the cheapest slot, again and again, until the growing one is alone and fails.
- **Waiting for the pool has no deadline and no priority** (`server.py`, tests): the queue timeout no longer applies, and a
  preempted 42K request can be passed by later arrivals. `STRATA_KVPOOL_MAX_PREEMPTS` is not a hard bound (test).
- Lower: a released owner's device table still points at freed memory (harmless today, static: every kernel path found
  re-uploads it first); "kvpool full" on the solo path is a 400; the budget rounds up to whole slabs; an unmap failure leaks.

None of this changes the verdict above: the design fits problems 5 and 6. It does say the pull request is not ready to be the
default for this computer.

**#8908, corrected (revision 6).** The restart finding was worse than revision 5 said. A request that the pool refused could
send its next admission without the control lines at all, and with the old engine's identity: the new engine's answer then
went to the next request (cloud results E16 has the trace). Under random restarts the pull request's server also put one
request's tokens inside another's reply. In a server for several users that is not acceptable, so arm A6 no longer runs the
pull request as it is. It runs `exp/kv-pool-fix`:
- the server re-takes the control lines after a pool wait like every other re-take does (#4451);
- a pool that stays full ends the request with a 503 after three paced tries, and the engine keeps running;
- the queue deadline and a cancel work during a pool wait;
- the solo path's "kvpool full" waits instead of a 400.
- A second, independent review of that fix found four more (E16): an admission could still reach a restarting engine
  between taking the control lines and the send (a window older than the pool), the queue deadline did not cover the wait
  for the control lines, a later pass of the same request met a stale deadline, and "kvpool full" without `--batch` was a
  400. Each is a test now; all four are fixed (`529287e`).
- An outside audit then showed the generation check ran too early: a restart that finished between the check and the write
  still sent the request's line to the new engine, and the next request read its reply. The check now runs at the write,
  under the write lock (`dc691d2`). Upstream's `_send_for` has the same order (from reading the code, not run).
- In the engine (E17), a session restore the pool cannot hold is refused before any write, instead of ending the engine.
  That needs `--batch 0`, so it is not reachable with the reference config; revision 5 rated it medium for the wrong
  configuration. The preemption shortfall after a pinned-RAM failure is the real need now; rated low.

Can pool exhaustion be handled without ending the engine? On every runtime path, yes, and it was already so except for the
restore: admission refuses, batch growth preempts or ends one slot, solo growth and overflow end one request, transfers roll
back (E17's table). Two exposures remain and are not fixed: a `std::bad_alloc` of a few hundred bytes inside the pool would
end the engine like any other in the decode loop, and pool init failure at start-up falls back to the standard K/V (not
runtime). On the server side, exhaustion is now bounded: a request either gets room, or ends with a 503 or its queue
deadline; nothing waits for ever, and no other request is touched.

Left as they are, because they are not ownership bugs: a preempted request has no priority over a later arrival (F5); a
server-side stop frees the slot's cached conversation (F8, speed); a request waiting for the pool is not counted in the
status (F11). `STRATA_KVPOOL_MAX_PREEMPTS` is still not a hard bound. The original build stays in the bundle as `kvpool`, for
arm A6-orig, run only on request.

**#9041 `STRATA_BATCH_ITL_TARGET_MS` (`exp/batch-itl-target`, the pull request unchanged).**
- What it does: while a slot decodes, each piece of a long prompt read, and the loan of cache slots for it, is capped to
  about T ms at the read's measured rate. The floor is the expert stream floor: 1,024 tokens with `--batch 2`, so any small T
  gives about 1,024-token pieces. Once capped, the read keeps the smaller pieces to its end.
- Reached on this configuration; nothing changes when unset (static).
- Expected (static): in S2 (a chat beside the 42K read) shorter gaps and a flat or better chat rate, and a slower document,
  close to the report's `--prefill 1024` run. No effect in S3: nothing decodes during that read. It does not change the large
  reads of a solo prompt, so it does not replace patch 3 or a `--prefill` setting, and it merges cleanly with both.
- Verdict: **partly replaces problem 7** (it is the capped-piece rule, not mixed batching). Does not replace problem 1.

## What not to build

- **A new inference engine.** No candidate covers GDN-hybrid MoE with CPU/GPU expert splitting on consumer cards better than
  Strata. The external engines are references for ideas.
- **A discrete-event simulator of the engine.** The production policy code already runs without a GPU: the headers, the server's
  Python, and the fake batched engine in `terminal/serve/test_parallel.py`. E1, E2 and E4 call that code directly. A separate
  simulator would duplicate it and drift from it. See [testing infrastructure review](testing-infrastructure-review.md).
- **Copy-on-write K/V paging** (problem 4), until a workload that branches past 262K tokens is measured.
- **A unified memory manager** (problem 2), until it is tied to a failure rate.

## Order of work (revision 6)

Nothing is merged. The experimental branches stay separate until the reference computer has run them. Plan steps named R0-R5
in the revision 2 and 3 text above refer to the plan's revision 3. In revision 4, R0 is answered by the reports, R1-R3 prepare
the branches, engines and configs, revision 3's R3 and R4 become arms A1-A3 (and A7), and R5's upstream work becomes A4-A6. In
revision 5 the bundle and `validate_local.py` do R1-R3, and the arms keep their names.

1. Done in the cloud: the six engines compile and link for SM 8.9 with CUDA 12.9 and are kept as a checked bundle for Ubuntu
   24.04 (cloud results, E11, E12, E14); the orchestration was dry-run against the mock engine (E13); #8908's policy code and
   server handling have CPU tests (E15); #8908's request isolation and exhaustion are fixed on `exp/kv-pool-fix` (E16, E17), and a second review of the fix and one of the runner were proven by runs and fixed (E16, E19).
2. On the laptop (plan, "The single command"): `--check`, which also runs `conctest2.py`'s command line against the mock
   engine; then `--baseline` (A1, one load); then `--resume` (A2-A6) and the summary.
3. A1-A3 (three loads, `conctest2.py` unchanged in each): the Ubuntu reference, the stack's default path with the recurrent-state
   split, and the reservation at chunk 4096 against `--prefill 2048`.
4. From A2's split: the smallest follow-up for problem 3 (bound the slot chains, or free the spill writer's images after a park),
   or the settings arm A7.
5. A4-A6: upstream #9041, #8712's lazy host K/V and #8908 corrected (A6), each alone. #8908 as it is (A6-orig) only on request.
6. Then "slot 0 is the main session" (problem 5), sized by what A2 and A5 leave.

## Unresolved assumptions

- Revision 2: the exact production build commit (read `BUILD.json`); the per-expert blob size of IQ3_XXS, which decides how many
  lent slots fit in RAM. Answered by the reports (revision 4): the config uses `--kv-resident 16384`; the driver is the owner's
  `conctest2.py`, which is not in the repository.
- Byte sizes in E2 come from one model at int8 K/V on a P100. The read-time line in E4 comes from one RTX 3090.
- Every "static" cause above was read from code, not traced at run time.
- The external engines' behaviour was read at one commit each. It was run only for llama.cpp (on the CPU).
