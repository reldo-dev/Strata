# Local validation plan (revision 4, for the reference computer)

Date: 2026-12-09. Foundation: upstream `Niko1221/Strata` main at `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, pinned.

Revision 4 reconciles the plan with the three reports from the reference computer: the technical handoff, the parallel-slots
test of 2026-12-08 and the memory investigation of the same evening. They are not in the repository. Numbers taken from them
are marked "(report)". Where they already answer a question, the plan reuses the answer instead of running it again.

The method is revision 3's. Every comparison is between engines built here from one commit with the same compiler, the same
CMake settings, the same model and the same workloads: an **unmodified** build of the foundation, and **experimental** builds
of the foundation plus one change each. The installed engine is not touched. Production 0.1.76 is the historical reference
only, and nothing is backported to it.

## The reference computer and its configuration (report)

| | |
|---|---|
| Computer | MSI Raider GE68HX 13VF: i9-13950HX (8P + 16E), RTX 4060 Laptop 8 GB (Ada, SM 8.9), 32 GB DDR5, NVMe SSD |
| OS | Historical runs: Windows 11. Target: native Ubuntu 24.04 (no Linux measurement yet) |
| Model | Qwen4-35B-A3B GSQ-RCO IQ3_XXS: 40 layers (30 GDN, 10 attention), 256 experts, 8 routed + 1 shared |
| Program | `strata` with `-DSTRATA_GEOMETRY=q4_lite`, native GGUF path: `--native --native-dense-gguf --ple-gguf` |
| Production (one user) | `--max-context 131072 --kv int8 --prefill 4096 --spec 2` |
| Two-user candidate ("best balance") | `--batch 2 --max-context 65536 --kv k8v4 --prefill 2048`, parking on, `STRATA_BATCH_DECODE_SHARE=2.0` |
| Common settings | `--expert-cache auto --vram-reserve-mib 640 --kv-resident 16384 --conversation-cache-mib 768 --conversation-cache-min-free-mib 1024 --conversation-cache-slots 8 --conversation-cache-min-tokens 2048 --conversation-spill-mib 16384`, `STRATA_RESIDENT_HEADROOM_GIB=7` |

K/V is **streamed**: 16K resident cells per attention layer in VRAM, and the whole context in pinned host memory for every
session. k8v4 is 816 B per cell per attention layer, so 0.50 GiB per 64K session.

## What the reports already answer (reused, not run again)

| Question | Answer (report, 0.1.76 on Windows 11, WSL off) | What it means for this plan |
|---|---|---|
| Is the lend region the source of the file reads? (revision 3's R0, H1) | Yes. Lent slots and how many had their experts in the RAM copy: chunk 4096, 1,415 lent, 697-744 in RAM; `--prefill auto` (5,888), 1,898 lent, 747 in RAM; 2048, 865 lent, 789-812 in RAM; 1024, 590 lent, all in RAM. Logical file reads: 44-47 GB, 85 GB, 5.6-6.8 GB, none beyond start-up. | H1 is confirmed by measurement. R0 is no longer needed. |
| What does a smaller chunk cost? | Cold 16K prompt: about 1,460 tok/s at 4096, 1,250 at 2048, 960 at 1024, 590 at 512. The 42K document: 34 s, 36-37 s, 48 s, 76 s. | The setting arms (`--prefill 2048`, `1024`, `512`, `auto`) are not repeated. The reservation (patch 3) has at most the 4096-vs-2048 gap to win: about 17% of prompt speed. |
| Does the decode share help a chat beside a long read? | Share 0.5 to 2.0: the chat's rate 8.4 to 14.0 tok/s, gaps over 1 s 5 to 2. | Every arm keeps 2.0, as the candidate does. |
| How repeatable is one run? | The candidate ran twice: TTFT within 0.1-1 s, lowest Available 4.60 / 4.74 GB, engine peak 17.3 / 17.3 GB. | One round per arm. A second only where the result decides something. |
| Where is the extra RAM of two slots? | Pinned: three K/V of 0.50 GiB (the solo session and two slots). Pageable: the mapped GGUF (up to 2.9-4.1 GB at large chunks), 31 recurrent-state blocks of 62-63 MB (1.95 GB), and park copies of 0.35-0.66 GB. Pinned memory does not grow with slots: the expert RAM copy is sized at start to leave 7 GiB free. | The static ownership trace fits: the 768 MiB cache holds about 12 blocks, and the main chain plus two slot chains at 6 each hold 18. That is 30 of the 31. Arm A2 prints the real split. |
| What stopped the full-stack test? | With a 2.5 GB VM running, parking a 658 MB snapshot while another spilled took Available from 3.65 to 2.93 GB in one second. | Static reading explains a double peak: the spill writer still held the older image while the new one was copied (architecture review, problem 3). |
| Is the GPU the limit? | No. VRAM stayed at 7.0-7.1 GB; each slot's session takes about 0.29 GiB from the expert cache. | No arm needs more VRAM than the candidate. |

## Corrections to revision 3

- **The parking floor is 1024 MiB in your configuration, not the default 2560.** The test configs raise it to 4096 for memory
  safety (rules, below). That refuses or spills some parks your historical runs made, so compare arms with each other, not with
  the historical tables, and count the "skip parking" lines in each arm.
- **The reference configuration is the two-user candidate, not production.** Every arm starts from it.
- **The workload is `conctest2.py`, unchanged**, not `ab_engine.py` or a separate driver per question. One engine start runs every
  scenario (S0-S5, and S6 when it is safe), as your reports did. Revision 3's ten loads become three for the patches, plus one
  per upstream change (A4-A6).
- **Linux counts memory differently.** On Ubuntu the mapped GGUF pages are page cache: they count as available and are dropped
  under pressure. So the large-chunk reads show up as time and physical disk reads there, not as lower available RAM. Windows'
  working-set numbers do not carry over. The unmodified build on Ubuntu (A1) is the new reference.

## The foundation

Checked on 2026-12-09 with `git ls-remote https://github.com/Niko1221/Strata` (twice; still `3c18849` at the second check):
- Upstream `main` is `3c18849d1ec6a9d737c05a691b0f339f502da6e5` (2026-12-08). The fork's `main` is the same commit.
- The other upstream branches (`ci/intel-0178`, `ci/intel-runner`, `hy4-flash-hpc`, `rel-02261e`) are either behind `main` or
  change only CI workflows. None changes the engine or the server.
- The four experimental branches were made on `3c18849`, so they need no rebase. They are stacked, unchanged, on
  `exp/stack-3c18849`.
- Open upstream pull requests that touch the same code are reviewed in the architecture review ("Upstream pull requests after
  the foundation"). None is in `main`, so none is part of the foundation. The ones worth measuring are arms A4-A6 below.

What 0.1.76 has that the foundation does not, and the other way round, matters only for reading the old numbers. 0.1.76 was cut
at about `aa611eaf7` (2026-12-07). From there to `3c18849` the lend region, the RAM budget, the prompt planner and the
conversation cache did not change (`expert_source.cpp`, `expert_source.hpp`, `conversation_cache.hpp`, `prefill_plan.hpp`,
`conv_cache.hpp`, `conversation_snapshot.cpp`). `generate.cpp` gained one change, `0ea01660b`: a speculative verify window that
runs out of VRAM is retried narrower (MTP and DFlash2). So the unmodified build should behave like 0.1.76 on these paths. Arm A1
checks that once. If it does not, record it: then the old numbers no longer describe the code under test, and the new `base`
numbers replace them.

The foundation moves only on purpose. To move it, run `git ls-remote https://github.com/Niko1221/Strata refs/heads/main`,
rebase the per-patch branches onto the new commit, rebuild **both** engines from it (R2), and repeat the runs whose decision
depends on the changed files. Never compare an experimental build against an unmodified build of a different commit.

## Rules for every run

**Preserve production.**
- Build both test engines in their own worktrees and build folders (R1). Do not replace the installed `strata.exe`, and do not
  write into the app's folders.
- Run every test from a test copy of the config, never from `$CFG` itself. `docs/cloud-experiments/safe_test_config.py` makes
  it and prints each change. The server would otherwise have every test engine write its learned expert profile over
  production's when it quits (`expert_profile_save`, `terminal/serve/server_parts/engines.py:903-915`). A test would also
  adopt or evict production's spilled conversations. The copy turns both off and keeps every other setting.
- The benchmark tools use port 8090 and write their own config copies to the temp folder (`ab_engine.py`, `ab_<arm>.json`).
- One 8 GB GPU cannot hold two servers. Note what `strata launch --status` prints, stop production with `strata launch --stop`,
  and start it again the same way when you finish.

**Compare like with like.**
- Every engine comes from `build_pair.py` (R2). It refuses to finish if the two builds differ in compiler, compiler version,
  build type, CUDA architectures, flags, generator or geometry, or if a worktree has local changes. Keep its `manifest.json`
  with the results.
- Every arm uses the same test config, the same model files, the same `conctest2.py` with the same scenario order, and a cold
  start (`run_arm.py --drop-caches`). An arm changes exactly one thing from its comparison arm: the program, or one setting.
- The engine reads every setting the arms change once, at start (`STRATA_SINGLE_LEND_RESERVE`, `STRATA_RECURRENT_ACCOUNT`,
  `STRATA_BATCH_ITL_TARGET_MS`, `STRATA_SLOT_CKPT_MOVE`, `--prefill`, `--prompt-cache`). So each arm is one start, and two arms
  never share one.

**Stay inside the memory you have.**
- Run each arm under `docs/cloud-experiments/mem_guard.py --abort-gib 3.0`. It samples every 0.5 s, writes a CSV and stops the
  whole test process tree (runner, server, engine, `conctest2.py`) after 2 s under 3.0 GiB. On Linux each row also has the
  tree's anonymous, file-mapped, shared, locked and pinned memory, its physical reads and writes, and the system's page cache
  and dirty pages. On Ubuntu those columns replace `conctest2.py`'s Windows samplers (typeperf, `memmap.py`).
- The test configs raise `--conversation-cache-min-free-mib` from your 1024 to 4096. The engine then refuses or spills a park
  before the guard has to stop the run: the 658 MB park plus a spill image held at the same time need about 1.3 GB above
  the guard. Keep `conctest2.py`'s own watchdog too, at its own thresholds.
- Keep the 16 GiB spill cap. The test copy points the spill folder into `$OUT/spill`.
- Run with the computer as in your phase 2 (WSL or other large programs off) first. Phase 3 conditions (the 2.5 GB VM running)
  come last, and only for the arm that wins.

Placeholders:

| Placeholder | What to put there |
|---|---|
| `$CFG2` | The candidate's run config (`strata-qwen4-gsq3-2x64k-k8v4-park-ds2-p2048.json` in your report) |
| `$REPO` | A clone of the authorized fork, for example `~/strata-src` |
| `$PAIR` | The folder `build_pair.py` writes to, for example `~/strata-pair` |
| `$BASE`, `$EXPE` | The unmodified and the experimental engine: `$PAIR/build-base/strata`, `$PAIR/build-exp/strata` |
| `$PY` | A Python with `terminal/requirements.txt` installed |
| `$OUT` | A folder for results, outside the app's folders |
| `$TOOLS` | The plan's scripts, taken from the docs branch in R1: `~/strata-tools/docs/cloud-experiments` |
| `$CONC` | Your `conctest2.py` command, pointed at `{base_url}` (the test server, port 8090) and writing under `{out}` |

## R1. Get the branches and the scripts (no GPU, 5 minutes)

```sh
git clone https://github.com/reldo-dev/Strata $REPO            # or reuse a clone
cd $REPO
git fetch origin main claude/local-inference-runtime-0euzj5 exp/stack-3c18849 \
    exp/batch-itl-target exp/kv-host-lazy exp/kv-pool         # updates origin/<name> for each
mkdir -p ~/strata-tools
git archive origin/claude/local-inference-runtime-0euzj5 docs/cloud-experiments docs/experimental-patches | tar -x -C ~/strata-tools
TOOLS=~/strata-tools/docs/cloud-experiments
git log --oneline 3c18849d1ec6a9d737c05a691b0f339f502da6e5..origin/exp/stack-3c18849   # the four "[Engine] …" commits
git rev-parse origin/exp/stack-3c18849^{tree}   # a167601ae9aed82711a1b9e41bac7be37adc3c1a, the tree tested in the cloud
```

| Branch | What it is | Default path | Checked in the cloud |
|---|---|---|---|
| `exp/stack-3c18849` | Our four patches: a refused park keeps the older copy (1), five more CPU tests (2), `STRATA_SINGLE_LEND_RESERVE` (3), `STRATA_RECURRENT_ACCOUNT` (4) | Patch 1 changes `put()`'s order when a park is refused; 3 and 4 change nothing when unset | CPU tests; CUDA compile for SM 8.9 (cloud results, E11) |
| `exp/batch-itl-target` | Upstream #9041 unchanged: `STRATA_BATCH_ITL_TARGET_MS` | unchanged when unset (static) | CPU tests (208, 0 failed), `batch_read_test`; CUDA compile (E12) |
| `exp/kv-host-lazy` | Upstream #8712's lazy host K/V only (`STRATA_KV_HOST_LAZY`, Linux): three commits cherry-picked from #8860 with `-x` | no default-on change found (static); not byte-identical | CPU tests (209, 0 failed, `kv_lazy_test`); CUDA compile (E12) |
| `exp/kv-pool` | Upstream #8908 unchanged: `--kv-pool` / `STRATA_KV_POOL` | no default-on change found (static); not byte-identical | CPU tests (208, 0 failed; it adds none); CUDA compile (E12) |

Each branch is one change on `3c18849`. They are never combined here: an arm measures one of them against the unmodified build.
The `.patch` files on the docs branch give the stack's tree without the branch (cloud results, E9).

## R2. Build the engines (no GPU; on the laptop about as long as one release build)

One `build_pair.py` run builds the unmodified engine once and every experimental one with the same arguments: the release build's
(`tools/packaging/build_cuda_windows.py`, `configure_args`), with the shape and only this card's architecture. The cloud already
compiled the unmodified tree, the stack and the three upstream branches with these arguments and CUDA 12.9 (cloud results,
E11 and E12), so a compile error on the laptop would point at the local toolkit, not at the code. About 5 minutes per
engine on 4 cloud cores.

```sh
$PY $TOOLS/build_pair.py --repo $REPO --out $PAIR --base 3c18849d1ec6a9d737c05a691b0f339f502da6e5 \
    --exp stack=origin/exp/stack-3c18849 --exp itl=origin/exp/batch-itl-target \
    --exp kvlazy=origin/exp/kv-host-lazy --exp kvpool=origin/exp/kv-pool --target strata \
    --cmake-arg=-GNinja --cmake-arg=-DCMAKE_BUILD_TYPE=Release --cmake-arg=-DSTRATA_ENABLE_CUDA=ON \
    --cmake-arg=-DSTRATA_BUILD_TESTS=OFF --cmake-arg=-DSTRATA_NATIVE_EXPERTS=ON --cmake-arg=-DSTRATA_PORTABLE=ON \
    --cmake-arg=-DSTRATA_GEOMETRY=q4_lite --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=89-real
for e in base stack itl kvlazy kvpool; do $PAIR/build-$e/strata --geometry; done   # each must name q4_lite
```

The engines are `$PAIR/build-<name>/strata`. `build_pair.py` exits 2, and says why, if any build's settings differ from the
unmodified one or a worktree has local changes. Build only the engines you will run: drop an `--exp` and add it later (the
script reuses what is built).

CPU checks of the stack (as in revision 3; the stack's numbers here: 214 tests, 0 failed, 3 skipped):

```sh
cd $PAIR/src-stack/engine && cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check
cd $PAIR/src-stack && python tools/check
```

## R3. Make the test configs (no model load, 2 minutes)

```sh
for e in base stack itl kvlazy kvpool; do
  $PY $TOOLS/safe_test_config.py $CFG2 $OUT --exe $PAIR/build-$e/strata --name $e
done
$PY $TOOLS/safe_test_config.py $CFG2 $OUT --exe $PAIR/build-stack/strata --name stack-p4096 --add-args "--prefill 4096"
```

Each config is the candidate's, with one engine named, the floor at 4096, the spill folder and log under `$OUT`, port 8090, and
no profile save. Check what each printed. A5 and A6 need their own flag or variable (the arms table); add it with `--add-args`
or `--env` as the table says. Make A5's config after A1 has run: it needs the RAM budget A1's log printed.

## R4. The arms (one cold start each; every `conctest2.py` scenario in each start)

One command per arm. `run_arm.py` drops the page cache (needs `sudo`), starts the server with the arm's config, runs your
`conctest2.py` unchanged, waits 60 s idle, stops the server, and keeps the engine log, the file reads per request and a record of
the run. `mem_guard.py` around it samples the whole process tree and stops it under 3.0 GiB available.

```sh
A=A1; CFGF=$OUT/test-config-base.json
$PY $TOOLS/mem_guard.py --abort-gib 3.0 --csv $OUT/$A-mem.csv -- \
  $PY $TOOLS/run_arm.py --arm $A --config $CFGF --server $PAIR/src-base/terminal/serve/server.py --out $OUT \
    --drop-caches --env STRATA_BATCH_DECODE_SHARE=2.0 --env STRATA_RESIDENT_HEADROOM_GIB=7 \
    --driver "$CONC"
```

| Arm | Engine | Config and extra settings | Compared with | Question |
|---|---|---|---|---|
| **A1** | base | `test-config-base.json` | the report's candidate runs (once) | The reference on Ubuntu. Same shape as the report's 2048 runs? |
| **A2** | stack | `test-config-stack.json`, `STRATA_RECURRENT_ACCOUNT=1` | A1 | The patches' default path (only refused parks may differ), and who holds the recurrent-state blocks |
| **A3** | stack | `test-config-stack-p4096.json`, `STRATA_SINGLE_LEND_RESERVE=full`, `STRATA_RECURRENT_ACCOUNT=1` | A1 | Does the reservation give 4096's prompt speed with 2048's reads and RAM? What does decode lose? |
| A4 | itl | `test-config-itl.json`, `STRATA_BATCH_ITL_TARGET_MS=150` | A1 | S2: the chat's p95 and longest gap, gaps over 1 s and 0.5 s, its tok/s, and the 42K document's TTFT; S3 is the control (nothing decodes there, so no change is expected). With `--batch 2` the floor is 1,024 tokens, so 150 ms means "1,024-token pieces while a slot decodes". Count the "busy lend cap" lines. |
| A5 | kvlazy | `test-config-kvlazy.json` with `--add-args "--resident-budget-gib G"`, G = the RAM budget A1's log printed; `STRATA_KV_HOST_LAZY=1` | A1 | Pinned host K/V ("lazy host K/V pinned to N cells"), lowest available RAM, the tree's RssAnon/RssShmem, and any "the K/V cannot grow" (it stops the engine). Without the fixed budget the expert copy takes the room the lazy K/V leaves (architecture review), and the arm would measure that instead. Linux only. |
| A6 | kvpool | `test-config-kvpool.json`; `STRATA_KV_POOL=1`, `STRATA_KV_POOL_TOKENS=131072`; server from `$PAIR/src-kvpool/terminal/serve/server.py` | A1 | First check the start: the pool is live only if the engine's ready line names `kvpool` (no CUDA VMM means a fallback, and the arm is void). Then: pinned host K/V, the expert cache's slot count, S3's pause of the running job when the chat is admitted, re-reads from preemption or a dropped idle slot (S1-S4), "kvpool full" errors, lowest available RAM. It also changes speed settings, so read it as a package. |
| A7 (if A2 says so) | stack | `test-config-stack.json` plus `--add-args "--prompt-cache 3"`, `STRATA_SLOT_CKPT_MOVE=1`, `STRATA_RECURRENT_ACCOUNT=1` | A2 | Do the existing settings bound the slot chains? If yes, confirm once on base |
| A3b (if A3 wins) | base | `--add-args "--prefill 4096"` | A3 | Is it the reservation, and not the Linux page cache, that removed the reads? |

A1-A3 are the minimum: three loads. A4-A6 are one load each; their branches were read in depth (architecture review,
"Revision 4: the three upstream changes"). A7 and A3b run only on the
condition given. The last run is the winner under your phase-3 conditions (the VM running), one load.

**Why three and not ten.** Revision 3 had six prompt-path loads with `ab_engine.py` and four parking loads with a separate
driver. Your reports already measured the setting arms (2048, 1024, 512, auto, decode share) and showed one run repeats closely.
`conctest2.py` exercises both the prompt path (S0 cold 16K, S2 42K) and parking (S1-S4) in one start, so the base and stack arms
each run once for both questions. The retention settings wait for A2's split. The settings cannot be changed inside one start:
the engine reads them once.

Record per arm:
- From `conctest2.py`: TTFT, per-user and aggregate tok/s, inter-token p50/p95/max and gaps over 1 s, isolation (S4) and the
  quality probes (S5), per scenario. On Ubuntu, leave its Windows samplers off; the guard's CSV has the memory.
- From `$OUT/<arm>-mem.csv`: lowest available RAM and when, the tree's peak RssAnon, RssFile and RssShmem, and physical read and
  write bytes per scenario (the driver's start and end times are in `<arm>-arm.json`).
- From the engine log (`<arm>-engine.log`, `<arm>-reads.txt`): file MB per request, the lend lines, the RAM budget line, the park
  lines (parked, skipped, "skip parking", spilled), the K/V streaming lines (pinned K/V per session) and, where on, the
  `recurrent state in RAM` lines, the `EXPERIMENTAL one-GPU lend reservation` line and the `busy lend cap` lines.

Decide:
1. **A2 against A1.** Same greedy answers and isolation, decode within 3%, TTFT within the report's repeat spread (0.1-1 s).
   A difference in parked or refused parks is patch 1: record which conversations each kept. Anything else: stop and report.
2. **A2's split.** If the slot chains and the main chain hold most of the blocks outside `--conversation-cache-mib`, run A7.
   If the spill writer's held images are large at "request start", the next patch frees them right after a park.
3. **A3 against A1.** Worth keeping if S0's cold 16K TTFT and S2's 42K TTFT come closer to the report's 4096 numbers than to
   2048's, file reads stay near A1's, the lowest available RAM is not lower than A1's, and decode (S0c/S5 tok/s) is within 3%.
   The reservation line says how many experts it pushed out of the RAM copy: those are decode's file reads.
4. **A4.** Keep it if S2's longest gap and gaps over 1 s fall, and the 42K document's TTFT rises by less than the report's
   `--prefill 1024` run did (48 s against 36-37 s), since that setting is the alternative.
5. **A5.** If the lowest available RAM rises by about the pinned saving (0.37 GiB after the 42K document) with nothing else
   changed, write the three fixes the architecture review lists (budget, per-session growth, refuse instead of stop) as one
   experimental branch on top of it. If not, drop it.
6. **A6.** Compare pinned K/V, the expert cache and S3's pause with A1, and count the re-reads it adds. If it removes the
   extra session's cost without more re-reads than A1, it is the candidate for problems 5 and 6 together, and our own
   "slot 0 is the main session" is not written.

## What is still missing

- **`conctest2.py` itself.** It is not in the repository, so its command line is `$CONC` here. If you add it to the fork (for
  example under `docs/cloud-experiments/conctest2/`, without its results), the cloud can run it through `run_arm.py` against the
  server's mock engine and check the plumbing before the laptop.
- **No Linux measurement yet.** A1 is the first.
- **A routing trace.** Still none: problem 8's offline replay waits for one `--dump-routing` run on the laptop.

## Summary

| Step | Model loads | Answers |
|---|---|---|
| R1-R3 | 0 | Branches, scripts, engines built with matching settings, test configs that cannot change production |
| A1-A3 | 3 | The Ubuntu reference; the patches' default path; who holds the recurrent state; whether the reservation beats `--prefill 2048` |
| A4-A6 | 1 each | Upstream #9041, #8712's lazy host K/V and #8908, each alone against A1 |
| A7, A3b | 0-2 | Only on their conditions |
| Phase-3 check | 1 | The winner with the VM running |

## What this plan does not cover

- Anything past 64K tokens, four slots, or a large RAM conversation cache (deprioritized).
- Combinations of the upstream changes. Each is measured alone first.
- "Slot 0 is the main session" (architecture review, problem 5): a design without a patch yet.
