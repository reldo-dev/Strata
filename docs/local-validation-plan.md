# Local validation plan (revision 6, for the reference computer)

Date: 2026-12-09. Foundation: upstream `Niko1221/Strata` main at `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, pinned.

Revision 6 changes three things. Arm A6 now runs a corrected K/V pool (`exp/kv-pool-fix`): the pull request's server could
hand one request's tokens to another (cloud results E16). The pull request as it is stays in the bundle as `kvpool` and runs
only when asked (`--arms A6-orig`). The script now runs `conctest2.py`'s real command line against the mock engine before any
model loads, and `--baseline` runs A1 alone first. A2, A3 and A4 are void, like A5 and A6, when their setting never acts. An
adversarial review of the runner found 12 ways to break it, each shown by a run; all are fixed (cloud results E19).

Before Ubuntu is installed, the bundle's correctness smoke tests can run in WSL2 on the same computer, behind a read-only
probe: [wsl-smoke-and-migration.md](wsl-smoke-and-migration.md). It also prepares the files for the move.

Revision 5 made the local run one command. The engines are built in the cloud and kept as a checked bundle. One script checks
the computer, runs every arm with the memory guard, and writes one summary. The script was dry-run here against the server's mock
engine, including the failure cases. Revision 4's arms, decisions and reuse of the reports are unchanged.

Revision 4 reconciled the plan with the three reports from the reference computer: the technical handoff, the parallel-slots test
of 2026-12-08 and the memory investigation of the same evening. They are not in the repository. Numbers taken from them are marked
"(report)". Where they already answer a question, the plan reuses the answer instead of running it again.

The method is revision 3's. Every comparison is between engines built from one commit with the same compiler, the same CMake
settings, the same model and the same workloads: an **unmodified** build of the foundation, and **experimental** builds of the
foundation plus one change each. The installed engine is not touched. Production 0.1.76 is the historical reference only, and
nothing is backported to it.

## The single command

On the laptop, with Ubuntu 24.04 and the NVIDIA driver installed, production stopped (`strata launch --stop`) and the charger
plugged in:

```sh
curl -fsSLO https://raw.githubusercontent.com/reldo-dev/Strata/exp/validation-bundle/fetch_bundle.sh
sh fetch_bundle.sh                       # once: download, check every SHA-256, unpack, add the CUDA runtime, make the venv
B=~/strata-validation/strata-validation-3c18849
sh $B/tools/run_validation.sh $CFG2 $CONC --check      # the checks only; no model is loaded
sh $B/tools/run_validation.sh $CFG2 $CONC --baseline   # A1 only (one load); look at $OUT/summary.md
sh $B/tools/run_validation.sh $CFG2 $CONC --resume     # keeps A1, runs A2-A6, then $OUT/summary.md
```

`--check` also runs `conctest2.py` with the plan's exact command line against the server's mock engine for up to 90 seconds,
so a wrong option stops the run before any model loads (see "What `validate_local.py` does"). `--baseline` gives A1's numbers
after one load. Compare them with the report's runs before you spend five more loads. `$OUT` is one folder per day
(`results-DATE`), so `--resume` finds A1 the same day; on another day, set `OUT` to that folder.

`fetch_bundle.sh` is on the bundle branch and the docs branch (`docs/cloud-experiments/fetch_bundle.sh`). It clones the fork's
branch `exp/validation-bundle` (public, no login), checks the SHA-256 of every part, unpacks the engines, installs the CUDA
runtime from conda-forge with the exact packages in `runtime-lock.txt` (no root, nothing system-wide), and checks each library
byte for byte against the bundle's checksums. It needs `git`, `curl`, `xz`, `bzip2` and `python3-venv`
(`sudo apt install python3-venv`). `$CFG2` is the candidate's run config, only read. `$CONC` is `conctest2.py`, run unchanged.
Its options are not known here: if they are not `--url URL --out PREFIX`, edit the `"drivers"` line of the plan file
(`tools/validate-plan.example.json`) once. `--check` tells you: it fails on an option that `conctest2.py --help` does not list,
and on an argument error when it runs. If a run stops halfway, the same command with `--resume` keeps the arms that finished
cleanly, with the same engine file and the same settings; an arm whose engine or settings changed runs again. `--arms A1,A6`
runs only those. Ctrl-C, or closing the terminal, stops the arm under way with everything it started, records it as exit 3
and keeps the other rows. Watching a log with `tail -f` while an arm runs is safe.

The engines are on a branch, not a GitHub release, because this cloud session may not create releases. The CUDA libraries are
not in git (cuBLAS alone is 715 MiB); the lockfile and the checksums make them reproducible instead.

What the bundle holds (cloud results, E14):

| Part | What it is |
|---|---|
| `base/`, `stack/`, `itl/`, `kvlazy/`, `kvpool/`, `kvpoolfix/` | The six engines (`strata`), built here from their commits by one `build_pair.py` run with the release settings for SM 8.9 and CUDA 12.9. The library path is set to the bundle's `lib/`. `kvpool` is pull request #8908 as it is (`exp/kv-pool`, `33063c7`); `kvpoolfix` is the corrected one (`exp/kv-pool-fix`, `dc691d2`; its engine is the same file as at `864f933`). Their names, commits and SHA-256s are in the manifest, so the two are never confused. |
| `lib/` | The CUDA runtime libraries the engines load: `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` (12.9), added by `fetch_bundle.sh` and checked against `SHA256SUMS`. The driver's `libcuda.so.1` comes with the NVIDIA driver. |
| `runtime-lock.txt`, `toolkit-lock.txt` | The runtime's 9 conda-forge packages, and the whole build toolkit's 35, each with its MD5: the same libraries, or the same compiler, can be installed again. |
| `src/NAME/terminal/` | The server of each build's commit. A6 runs `src/kvpoolfix/`'s server; A6-orig runs `src/kvpool/`'s. |
| `tools/` | `validate_local.py` and the tools it runs, the plan file, `fetch_bundle.sh`, `run_validation.sh`. |
| `manifest.json`, `build-manifest.json`, `SHA256SUMS` | Commits, trees, compiler and toolkit versions, both SHA-256s of each engine (as built and as bundled), the library check, and a checksum for every file. |

**Ubuntu 24.04.** The engines need at most `GLIBC_2.38` and `GLIBCXX_3.4.32`; Ubuntu 24.04 has glibc 2.39 and `GLIBCXX_3.4.33`.
The bundled CUDA libraries need at most `GLIBC_2.27`. `ldd` in a clean environment finds every library in `lib/` or a system
folder, and `strata --geometry` runs and prints `q4_lite` for each engine (checked in this Ubuntu 24.04.5 container, without a
GPU). **The driver:** 525.60.13 or newer runs these engines (CUDA 12 minor version compatibility; the engines carry real SM 8.9
code, no PTX); 575.51.03 or newer is the driver that ships with CUDA 12.9. The check step refuses an older driver and warns
between the two.

### What `validate_local.py` does

1. **Checks** (written to `$OUT/preflight.json`; a failed one stops the run before any engine starts): each engine's SHA-256
   against the manifest, `ldd`, `--geometry`; `nvidia-smi`, the driver version, no other process on the GPU, GPU memory in use;
   port 8090 free and no other `strata` engine or server running; mains power; the model files and `conctest2.py` exist; disk
   space; and, recorded, the CPU governor, the platform profile, swap in use, the load average, the OS, kernel and glibc, and
   whether `sudo -n` can drop the page cache.
   **The driver's arguments, before any model loads.** Each driver line of the plan is checked against the driver's `--help`:
   every `--option` in the line must be one it lists. Then the line runs as written against `server.py --engine mock` for up
   to 90 seconds (`"driver_check_s"`). Exit 2, "usage:", "unrecognized arguments" or "the following arguments are required"
   fail the check. A run that the time limit cut is fine: its arguments were taken. Its files are kept in `$OUT/driver-check/`,
   so you can see what `conctest2.py` writes. The mock engine's replies are not the model's, so another non-zero exit is only
   a warning.
2. **Each arm** in its own folder `$OUT/arms/ARM`, after the cooldown: its own test config (made by `safe_test_config.py` from
   `$CFG2`), log and spill folder; `mem_guard.py` around `run_arm.py`; first a short plumbing check
   (`plumbing_driver.py`, not a benchmark), then `conctest2.py`; `nvidia-smi` sampled every second. Afterwards it sweeps
   leftovers and deletes the arm's spill folder.
3. **The summary**, `$OUT/summary.md` and `summary.json`: per arm the exit code, each driver's exit code, the time to ready, the
   lowest available RAM, the process tree's peak anonymous and locked memory, swap, physical reads, the expert RAM the engine
   took, the GPU's peak temperature and any throttle reason, and the wall time. `conctest2.py`'s own files are in each arm's
   folder, with the engine log, `tier_reads.py`'s output and the memory and GPU CSVs.

Exit codes per arm: 0 fine; 3 the memory guard stopped it; 4 a driver failed or timed out; 5 the server died; 6 it was never
ready; 7 something was left running and had to be killed; 9 not started; 10 void (the arm's feature never started).

### Confounders fixed in revision 5

| Confounder | Before | Now |
|---|---|---|
| A memory-guard stop left the server and the engine running | The guard killed its child's process group. The server runs in a session of its own and starts the engine in a group of its own (`terminal/serve/lifeline.py`), and `run_arm.py` died on SIGTERM without cleaning up. Reproduced here with the old `mem_guard.py`: a child in its own session survived the stop. | The guard and `run_arm.py` follow parent links and stop the whole tree; `run_arm.py` catches SIGTERM and stops the server first. Tested: a grandchild in its own session that ignores SIGTERM is gone after the stop. |
| One spill folder for every arm | An arm could adopt conversations an earlier arm spilled. | One per arm, emptied before the start (only inside `$OUT`), deleted after; its size is recorded. |
| One log for arms that share a config (A2, A7) | The second arm's log copy held both. | One config and log per arm; an existing log is moved aside first. |
| The expert RAM copy moves with free RAM | It is Available RAM minus the headroom when the engine pins it. | Recorded for every arm from the engine's "resident RAM mode" line; an arm more than 0.25 GiB from A1's is flagged. A5 uses A1's value as `--resident-budget-gib` (`"expert_budget": "from:A1"`); any arm, or the whole plan, can. |
| Heat | Arms ran back to back. | 120 s cooldown and the GPU at 50 °C or below before each arm; temperature, clocks, power and throttle reasons every second. |
| Battery | Not checked. | On battery the check fails (override: `--allow-battery`). |
| Production or an earlier arm still running | Not checked. | Checked before every arm: no process from an arm folder, port free, nothing on the GPU. |
| A hung driver | Waited for ever. | A time limit per driver (2 hours by default); the driver and everything it started are stopped. |
| A feature that falls back quietly | The kv-pool arm without CUDA VMM would have measured the default path. | A5 and A6 must print their start line ("lazy host K/V pinned to", "strata kv-pool: ON"), or the arm is void (exit 10). Revision 6: A2 and A3 must print the "request start" accounting line, A3 the "one-GPU lend reservation" line, and A4 a "busy lend cap" or "busy piece" line. Each setting prints it only when it acts. |
| A driver command line that does not match `conctest2.py` (revision 6) | The plan's options are a guess; a wrong one showed only after a model load. | Checked against `--help` and run against the mock engine before any model loads. |
| Another program using the CPU (revision 6) | Not recorded. | The load average is checked at the start (a warning above 1.5) and recorded before each arm. |
| A changed or partly copied engine | Not checked. | SHA-256 against the manifest before anything starts. |
| A warm page cache | `--drop-caches` failed quietly without root. | `run_validation.sh` asks for `sudo` once at the start; every arm records whether the cache was dropped. |
| Swap | Not recorded. | In every memory sample; a check warns above 512 MiB in use at the start. |

Left as they are, and recorded: the order of the arms (add `{"name": "A1-end", "build": "base"}` as the last arm to see drift,
one more load), the CPU governor and the platform profile (setting them changes the machine), and other programs on the desktop.

### What needs the laptop's GPU, and what is done

| Done in the cloud, no GPU (not repeated on the laptop) | Needs the reference computer's GPU |
|---|---|
| The five engines compile for SM 8.9 with CUDA 12.9, settings match (E11, E12, E14) | Every arm, A1-A7: speed, memory, file reads, `conctest2.py`'s quality probes |
| The CPU tests of each branch and the wrapped lend tests (E9-E12) | Whether CUDA VMM works under the Linux driver: A6's "strata kv-pool: ON" |
| The K/V pool's policy code under failure injection, random sequences and sanitizers (E15) | The K/V pool's real allocation failures, slab exhaustion and preemption at real sizes (A6) |
| The server's K/V pool handling against a fake engine (E15) | Lazy host K/V growing with `cudaHostRegister`, and its failure path (A5) |
| The orchestration against the mock engine: guard stop, hung driver, never ready, an escaped process, a changed binary, a void arm (E13) | The driver and runtime pair loading a model (the check step runs `--geometry`, which does not touch the GPU) |
| The bundle's libraries and symbol versions against Ubuntu 24.04 (E14) | The CUDA parity tests that need a device (`STRATA_BUILD_TESTS=ON` with CUDA) |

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
rebase the per-patch branches onto the new commit, rebuild every engine from it (one `build_pair.py` run, as the bundle was made), and repeat the runs whose decision
depends on the changed files. Never compare an experimental build against an unmodified build of a different commit.

## Rules for every run

**Preserve production.**
- The engines come from the bundle. Nothing is built or installed into the app's folders, and the installed `strata` is not
  replaced.
- Every arm runs from a test copy of the config, never from `$CFG2` itself (`safe_test_config.py`, called for each arm). The
  server would otherwise have every test engine write its learned expert profile over production's when it quits
  (`expert_profile_save`, `terminal/serve/server_parts/engines.py:903-915`). A test would also adopt or evict production's spilled
  conversations. The copy turns both off and keeps every other setting.
- One 8 GB GPU cannot hold two servers. Note what `strata launch --status` prints, stop production with `strata launch --stop`,
  and start it again the same way when you finish. The check step refuses to start while another engine runs.

**Compare like with like.**
- Every engine comes from one `build_pair.py` run, which refuses to finish if any build differs from the unmodified one in
  compiler, compiler version, build type, CUDA architectures, flags, generator or geometry, or if a worktree has local changes.
  Its manifest is in the bundle.
- Every arm uses the same test config, the same model files, the same `conctest2.py` with the same scenario order, and a cold
  start. An arm changes exactly one thing from its comparison arm: the program, or one setting.
- The engine reads every setting the arms change once, at start (`STRATA_SINGLE_LEND_RESERVE`, `STRATA_RECURRENT_ACCOUNT`,
  `STRATA_BATCH_ITL_TARGET_MS`, `STRATA_SLOT_CKPT_MOVE`, `--prefill`, `--prompt-cache`). So each arm is one start, and two arms
  never share one.

**Stay inside the memory you have.**
- Every arm runs under `mem_guard.py --abort-gib 3.0`. It samples every 0.5 s, writes a CSV and stops the whole test process
  tree (runner, server, engine, `conctest2.py`) after 2 s under 3.0 GiB. Each row also has the tree's anonymous, file-mapped,
  shared, locked and pinned memory, its physical reads and writes, the system's page cache, dirty pages and swap in use. On
  Ubuntu those columns replace `conctest2.py`'s Windows samplers (typeperf, `memmap.py`).
- The test configs raise `--conversation-cache-min-free-mib` from your 1024 to 4096. The engine then refuses or spills a park
  before the guard has to stop the run: the 658 MB park plus a spill image held at the same time need about 1.3 GB above
  the guard. Keep `conctest2.py`'s own watchdog too, at its own thresholds.
- Keep the 16 GiB spill cap. Each arm's spill folder is under its own folder in `$OUT`.
- Run with the computer as in your phase 2 (WSL or other large programs off) first. Phase 3 conditions (the 2.5 GB VM running)
  come last, and only for the arm that wins.

## Without the bundle (fallback)

If the release cannot be used, build the same engines on the laptop and point the plan at them. Every step below is what the
bundle already did in the cloud.

```sh
git clone https://github.com/reldo-dev/Strata $REPO && cd $REPO
git fetch origin claude/local-inference-runtime-0euzj5 exp/stack-3c18849 exp/batch-itl-target exp/kv-host-lazy exp/kv-pool \
    exp/kv-pool-fix
git archive origin/claude/local-inference-runtime-0euzj5 docs/cloud-experiments | tar -x -C ~/strata-tools
TOOLS=~/strata-tools/docs/cloud-experiments
$PY $TOOLS/build_pair.py --repo $REPO --out $PAIR --base 3c18849d1ec6a9d737c05a691b0f339f502da6e5 \
    --exp stack=origin/exp/stack-3c18849 --exp itl=origin/exp/batch-itl-target \
    --exp kvlazy=origin/exp/kv-host-lazy --exp kvpool=origin/exp/kv-pool --exp kvpoolfix=origin/exp/kv-pool-fix \
    --target strata \
    --cmake-arg=-GNinja --cmake-arg=-DCMAKE_BUILD_TYPE=Release --cmake-arg=-DSTRATA_ENABLE_CUDA=ON \
    --cmake-arg=-DSTRATA_BUILD_TESTS=OFF --cmake-arg=-DSTRATA_NATIVE_EXPERTS=ON --cmake-arg=-DSTRATA_PORTABLE=ON \
    --cmake-arg=-DSTRATA_GEOMETRY=q4_lite --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=89-real
```

Then, in a copy of `$TOOLS/validate-plan.example.json`: drop `"bundle_dir"`, set `"manifest"` to `$PAIR/manifest.json` (the
engines are then the manifest's `build-NAME/strata`), and set `"server"` to `$PAIR/src-base/terminal/serve/server.py`, A6's to
`$PAIR/src-kvpoolfix/terminal/serve/server.py` and A6-orig's to `$PAIR/src-kvpool/terminal/serve/server.py`. Run `$PY $TOOLS/validate_local.py --plan THAT.json --python $PY`. About 5 minutes per
engine on 4 cloud cores; `docs/cloud-experiments/cuda-compile/cloud_cuda_compile.sh` installs the same CUDA 12.9 without root.

The pieces also run by hand, one arm at a time, as in revision 4: `safe_test_config.py`, then `mem_guard.py -- run_arm.py`
(`run_arm.py --help` lists `--driver-timeout`, `--fresh-spill` and `--stop-wait`).

Placeholders:

| Placeholder | What to put there |
|---|---|
| `$CFG2` | The candidate's run config (`strata-qwen4-gsq3-2x64k-k8v4-park-ds2-p2048.json` in your report) |
| `$CONC` | Your `conctest2.py` |
| `$OUT` | A folder for results, outside the app's folders (`run_validation.sh` picks `~/strata-validation/results-DATE`) |
| `$PY` | A Python with `terminal/requirements.txt` installed (`fetch_bundle.sh` makes `~/strata-validation/venv`) |
| `$REPO`, `$PAIR`, `$TOOLS` | Only for the fallback: a clone of the fork, `build_pair.py`'s folder, the scripts |

## The arms (one cold start each; every `conctest2.py` scenario in each start)

The plan file lists them (`tools/validate-plan.example.json`). Every arm keeps `STRATA_BATCH_DECODE_SHARE=2.0` and
`STRATA_RESIDENT_HEADROOM_GIB=7`, as the candidate does. A7 and A3b are conditional: put them in a second plan file, with the same
`$OUT`, when their condition holds.

| Arm | Engine | Extra settings (the plan file) | Compared with | Question |
|---|---|---|---|---|
| **A1** | base | none | the report's candidate runs (once) | The reference on Ubuntu. Same shape as the report's 2048 runs? |
| **A2** | stack | `STRATA_RECURRENT_ACCOUNT=1` | A1 | The patches' default path (only refused parks may differ), and who holds the recurrent-state blocks |
| **A3** | stack | `--prefill 4096`, `STRATA_SINGLE_LEND_RESERVE=full`, `STRATA_RECURRENT_ACCOUNT=1` | A1 | Does the reservation give 4096's prompt speed with 2048's reads and RAM? What does decode lose? |
| A4 | itl | `STRATA_BATCH_ITL_TARGET_MS=150` | A1 | S2: the chat's p95 and longest gap, gaps over 1 s and 0.5 s, its tok/s, and the 42K document's TTFT; S3 is the control (nothing decodes there, so no change is expected). With `--batch 2` the floor is 1,024 tokens, so 150 ms means "1,024-token pieces while a slot decodes". Count the "busy lend cap" lines. |
| A5 | kvlazy | `STRATA_KV_HOST_LAZY=1`; `--resident-budget-gib` set to the expert RAM A1's log printed (`"expert_budget": "from:A1"`); void without "lazy host K/V pinned to" | A1 | Pinned host K/V ("lazy host K/V pinned to N cells"), lowest available RAM, the tree's RssAnon/RssShmem, and any "the K/V cannot grow" (it stops the engine). Without the fixed budget the expert copy takes the room the lazy K/V leaves (architecture review), and the arm would measure that instead. Linux only. |
| A6 | kvpoolfix | `STRATA_KV_POOL=1`, `STRATA_KV_POOL_TOKENS=131072`, `STRATA_KV_POOL_VRAM_MIB=228`; the corrected pool's own server (`src/kvpoolfix/`); void without "strata kv-pool: ON" | A1 | The pool is live only if the engine prints "strata kv-pool: ON" (no CUDA VMM means a fallback to standard K/V; the script then marks the arm void). `STRATA_KV_POOL_VRAM_MIB=228` is needed: from 131072 tokens on, the pool sizes its VMM budget for 262K contexts and 4 slots, which with `--batch 2` gives 97 chunks instead of 114, and then a 16K and a 19K conversation no longer fit together (review finding, cloud results E15). 228 MiB gives back the 114. The corrected build fixes the server's request isolation (E16) and refuses a session restore the pool cannot hold instead of ending the engine (E17; a restore needs `--batch 0`, so it is not reachable with this config). Then: pinned host K/V, the expert cache's slot count, S3's pause of the running job when the chat is admitted, re-reads from preemption or a dropped idle slot (S1-S4), "kvpool full" errors, lowest available RAM. It also changes speed settings, so read it as a package. |
| A6-orig (only with `--arms A6-orig`) | kvpool | as A6, with the pull request's own server (`src/kvpool/`) | A6 | Only to show the difference the fix makes. Its server can give one request's tokens to another when the pool refuses an admission (E16), so a quality or isolation failure here is that bug, and its speed numbers are not a result. |
| A7 (if A2 says so) | stack | `--prompt-cache 3`, `STRATA_SLOT_CKPT_MOVE=1`, `STRATA_RECURRENT_ACCOUNT=1` | A2 | Do the existing settings bound the slot chains? If yes, confirm once on base |
| A3b (if A3 wins) | base | `--prefill 4096` | A3 | Is it the reservation, and not the Linux page cache, that removed the reads? |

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
- From `$OUT/summary.md`, and `$OUT/arms/ARM/mem.csv` for the detail: lowest available RAM and when, the tree's peak RssAnon,
  RssFile and RssShmem, and physical read and write bytes per scenario (the driver's start and end times are in `ARM-arm.json`).
- From `gpu.csv`: temperature, clocks and throttle reasons; an arm that throttled while another did not is not comparable.
- From the engine log (`ARM-engine.log`, `ARM-reads.txt`): file MB per request, the lend lines, the RAM budget line, the park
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

## The benchmark checklist, applied (revision 6)

This plan was checked by hand against a benchmark checklist (pstack's `benchmark-checklist`, read, not installed). Before a
run, write the claim, read the driver, look at the machine's load, and interleave if it is busy. Then answer seven questions
for every result. Where the plan already answers a question, the table says how. Where it does not, the gap is fixed or
written down.

| Question | How this plan answers it | Gap |
|---|---|---|
| The claim | The "Question" column of the arms table, and "Decide" below it, written before the run | None |
| Read the driver | `--check` runs `conctest2.py`'s real command line against the mock engine and keeps what it writes | `conctest2.py` was not read here: it is not in the repository |
| A busy machine | The load average is checked at the start (a warning above 1.5) and recorded before each arm; the cooldown waits for the GPU | Desktop programs are not closed for you |
| 1. Why not twice as fast: name the limiter | Every arm records file reads (`ARM-reads.txt`, the guard's read bytes), GPU clocks and throttle reasons, lowest available RAM and pinned memory. A verdict names one of these as the limiter | None, if the report names it |
| 2. Was each side tuned | Every arm runs a copy of the candidate config (`$CFG2`) with one change; A1 is the production settings | None |
| 3. Does it break a limit | Check the arithmetic before believing a gain: file MB per request divided by its time must stay under the SSD's read speed, and a TTFT gain cannot exceed the share of TTFT that file reads took in A1 | Done by hand when reading the summary |
| 4. Did it error | Driver exit codes, the plumbing driver's HTTP checks, `conctest2.py`'s quality probes (S5) and isolation (S4), "kvpool full" lines (A6), the guard's stop | `conctest2.py`'s own error count is not in the summary; read its files |
| 5. Does it reproduce: 5 or more runs, alternating, median and range | Not by default: one start per arm (six loads), so a single arm's result is a **ballpark**. The reports showed one run repeats closely (report), which is why. For a change you want to keep, run the two arms five times, alternating: `for i in 1 2 3 4 5; do OUT=$R/pass$i sh run_validation.sh $CFG2 $CONC --arms A1,A3; done`, with `R` a results folder. That is ten loads. Give the median and range; when the ranges overlap, use a rank-sum test (Mann-Whitney) or call it inconclusive | Costs loads: only for a winner |
| 6. Does it matter | `conctest2.py`'s scenarios are end to end, at real sizes (16K-42K prompts) and real concurrency (`--batch 2`) | None |
| 7. Did it even happen | Each experimental arm is void unless its setting's own log line appears (A2-A6); the driver check and the plumbing driver run before the benchmark; the expert-RAM line is recorded | None |

Write each verdict the same way. First the word: faster, slower, no measurable difference, or inconclusive. Then the
number with its unit, how many runs, the range, and the limiter. A verdict is inconclusive when it has no limiter, when one
side was not tuned, or when questions 4 and 7 were not checked. A one-run result is a ballpark, but questions 4 and 7 still
apply to it.

## What is still missing

- **`conctest2.py` itself.** It is not in the repository, so the dry run used `plumbing_driver.py` in its place, and its command
  line in the plan file is a guess. `--check` now catches a wrong guess on the laptop before any model loads (revision 6). If
  you add it to the fork (for example under `docs/cloud-experiments/conctest2/`, without its results), the cloud can run the
  same check earlier.
- **No Linux measurement yet.** A1 is the first.
- **A routing trace.** Still none: problem 8's offline replay waits for one `--dump-routing` run on the laptop.

## Summary

| Step | Model loads | Answers |
|---|---|---|
| Fetch and check | 0 | The bundle's checksums, libraries and driver; production stopped; mains power |
| A1-A3 | 3 | The Ubuntu reference; the patches' default path; who holds the recurrent state; whether the reservation beats `--prefill 2048` |
| A4-A6 | 1 each | Upstream #9041, #8712's lazy host K/V and #8908 (corrected), each alone against A1 |
| A6-orig | 0-1 | Only on request: #8908 as the pull request has it |
| A7, A3b | 0-2 | Only on their conditions |
| Phase-3 check | 1 | The winner with the VM running |

## What this plan does not cover

- Anything past 64K tokens, four slots, or a large RAM conversation cache (deprioritized).
- Combinations of the upstream changes. Each is measured alone first.
- "Slot 0 is the main session" (architecture review, problem 5): a design without a patch yet.
