# Local validation plan (revision 3, for the reference computer)

Date: 2026-12-09. Foundation: upstream `Niko1221/Strata` main at `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, pinned.

Revision 3 changes the method. Production 0.1.76 is no longer what the patches are checked against. It is the historical
reference for the numbers below. Every performance comparison is now between two engines built here from the same commit with
the same compiler, the same CMake settings, the same model and the same workloads: an **unmodified** build of the foundation
and an **experimental** build of the foundation plus the patches. Nothing is backported to 0.1.76. The installed app and its
engine are not touched.

## The reference computer and what it measured

| | |
|---|---|
| GPU | RTX 4060 Laptop, Ada (SM 8.9), 8 GB VRAM |
| CPU and RAM | i9-13950HX, 32 GB DDR5 |
| Model | Native GGUF Qwen4-35B-A3B, GSQ-RCO IQ3_XXS |
| Engine of the measurements | Production 0.1.76: program `strata`, built with `-DSTRATA_GEOMETRY=q4_lite` (`terminal/strata_control/qwen4_family.py:29-34`) |
| Settings | Two 64K slots with K8V4 K/V, 768 MiB conversation cache, 16 GiB spill budget, 7 GiB resident headroom |

Your measurements (historical reference, production 0.1.76):
1. The automatic prefill chose 5,888 tokens per chunk and produced 85 GB of logical expert-file reads.
2. `--prefill 2048` brought those reads down to 5.6-6.8 GB.
3. `--prefill 1024` removed them, apart from start-up.
4. Two-slot parking kept about 1.95 GB of recurrent-state blocks.
5. A full-stack test was stopped while parking a 658 MB snapshot, when available RAM fell to 2.93 GB.

Not a priority now: the 2048 MiB cache-budget cliff (P100 sizes), 256K contexts, four slots at once, and an 8192 MiB RAM
conversation cache.

## The foundation

Checked on 2026-12-09 with `git ls-remote https://github.com/Niko1221/Strata`:
- Upstream `main` is `3c18849d1ec6a9d737c05a691b0f339f502da6e5` (2026-12-08). The fork's `main` is the same commit.
- The other upstream branches (`ci/intel-0178`, `ci/intel-runner`, `hy4-flash-hpc`, `rel-02261e`) are either behind `main` or
  change only CI workflows. None changes the engine or the server.
- The four experimental branches were made on `3c18849`, so they need no rebase. They are stacked, unchanged, on
  `exp/stack-3c18849`.
- Open upstream pull requests that touch the same code are reviewed in the architecture review ("Upstream pull requests after
  the foundation"). None is in `main`, so none is part of the foundation. The ones worth measuring are listed under R5.

What 0.1.76 has that the foundation does not, and the other way round, matters only for reading the old numbers. 0.1.76 was cut
at about `aa611eaf7` (2026-12-07). From there to `3c18849` the lend region, the RAM budget, the prompt planner and the
conversation cache did not change (`expert_source.cpp`, `expert_source.hpp`, `conversation_cache.hpp`, `prefill_plan.hpp`,
`conv_cache.hpp`, `conversation_snapshot.cpp`). `generate.cpp` gained one change, `0ea01660b`: a speculative verify window that
runs out of VRAM is retried narrower (MTP and DFlash2). So the unmodified build should reproduce the 85 GB. R3's `base` arm
checks that once. If it does not, record it: then the old numbers no longer describe the code under test, and the new `base`
numbers replace them.

The foundation moves only on purpose. To move it, run `git ls-remote https://github.com/Niko1221/Strata refs/heads/main`,
rebase the per-patch branches onto the new commit, rebuild **both** engines from it (R1), and repeat the runs whose decision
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
- Both engines come from one `build_pair.py` run (R1). It refuses to finish if the two builds differ in compiler, compiler
  version, build type, CUDA architectures, flags, generator or geometry, or if a worktree has local changes. Keep its
  `manifest.json` with the results: it names both commits, the patches between them and the SHA-256 of both programs.
- Every arm of one comparison uses the same test config, the same model files and the same prompts. An arm changes exactly one
  thing: the program, or one setting, or one variable.
- Settings that need no code (`--prefill`, `--prompt-cache`, `STRATA_PF_SMALL`, `STRATA_SLOT_CKPT_MOVE`) are measured on the
  unmodified engine. Then a setting's effect is never mixed with a patch's.

**Stay inside the memory you have.**
- Wrap each run in `docs/cloud-experiments/mem_guard.py --abort-gib 3.0`. It samples available RAM every 0.5 s, writes a CSV,
  and stops the whole test process tree (bench, server, engine) after 2 s under 3.0 GiB. It never touches a process it did not
  start.
- The test config raises `--conversation-cache-min-free-mib` from the default 2560 to 4096. Then the engine refuses or spills a
  park before the guard has to stop the run. A 2560 MiB floor (2.68 GB) is below the 2.93 GB where your test stopped: the
  engine's own gate allowed that state. The 1.5 GB gap between the two floors also covers the copies the engine makes after its
  gate (up to about 0.4 GB of slot checkpoint copies, plus finished spill images held until the next request; see the
  architecture review, problem 3).
- Keep the 16 GiB spill cap. The test copy points the spill folder into `$OUT/spill`.
- Start each new kind of run with a short prompt (about 16K tokens) and one slot of traffic. Go to 64K only after the short run
  stayed above 4 GiB free.
- Close other large programs. Record available RAM before each start; the guard's CSV records the rest.

**Load the model as few times as possible.**
- R0 needs no load at all: it reads the logs you already have.
- Each arm is one server start. Arms share a start only where the knobs answer the same question.
- Use one round first. Add a second round, with the order reversed, only for the arms whose result decides something.
  `ab_engine.py` and `agent_turns_bench.py` already reverse the order on each round.

Placeholders:

| Placeholder | What to put there |
|---|---|
| `$CFG` | Production's run config, `launch/<name>.json` in Strata's state folder ([TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md)) |
| `$REPO` | A clone of the authorized fork, for example `~/strata-src` |
| `$PAIR` | The folder `build_pair.py` writes to, for example `~/strata-pair` |
| `$BASE` | The unmodified engine: `$PAIR/build-base/strata.exe` on Windows, `.../strata` on Linux |
| `$EXPE` | The experimental engine: `$PAIR/build-exp/strata.exe` |
| `$PY` | A Python with `terminal/requirements.txt` installed |
| `$OUT` | A folder for results, outside the app's folders |
| `$TOOLS` | The plan's own scripts, taken from the docs branch in R1: `~/strata-tools/docs/cloud-experiments` |

Commands are written for a POSIX shell (Git Bash on Windows works). On Windows the temp folder is `%TEMP%`, not `/tmp`.

## R0. Read the logs you already have (no model load, about 15 minutes)

The engine already prints the lines that answer most of the first questions. Run the log reader on the engine logs of the
auto, 2048 and 1024 runs you measured. They come from 0.1.76, but the code that prints and decides these lines is the same at the
foundation (above). Take `$TOOLS` from the docs branch first (the `git fetch` and `git archive` lines at the top of R1).

```sh
$PY $TOOLS/tier_reads.py <log of the auto run> <log of the 2048 run> <log of the 1024 run> > $OUT/r0.txt
```

It prints the file MB of each request (from the cumulative "expert tiers" line) and the start-up lines that decide where the
prompt path's experts come from.

| Look for | It tells you |
|---|---|
| `prompt path's lend region: N of its M slots keep their experts in RAM too` and `N of the prompt path's M lendable slots` | How much of the lend region the RAM copy held. N well under M means lent experts are re-read from the GGUF on every chunk. |
| `WARNING: K of M lendable slots (P%) will read their experts from the pack` | The same, as a share |
| `RAM budget X GiB: … by profile rank` | The automatic RAM budget, and how much of the complement it held |
| `the whole resident RAM mode does not fit` | The soft fallback ran. It keeps **no** lend region at all (`generate.cpp:12918-12933`). |
| `small expert cache: the default prompt path would read in chunks of …` | The auto run switched to the small-card prompt path (unfused experts, layer-major walk). An explicit `--prefill 2048` never takes it (`generate.cpp:13389-13436`). |
| `prompt chunk auto: …` and `prompt chunk A -> B tokens for this request` | The chunk at start, and any request that changed it |
| `strata generate: prefill N tokens in C chunks … experts streamed S` | How many experts each prompt streamed |

Hypothesis H1 (static, unconfirmed): the lend region's size is fixed at start from the prompt chunk (`plan_lend(chunk)`,
`generate.cpp:12736-12758`). A 5,888-token chunk borrows many more cache slots than a 1,024-token chunk. On one GPU the RAM
budget fills the ranked complement first and gives the lend region what is left (`expert_source.cpp:4207-4237`). So at 5,888
most lent experts would not be in RAM, and every chunk re-reads them. At 1,024 the loan is small enough to fit, or empty.

Decide from R0:
- **N close to M in the auto run, and still large reads:** H1 is wrong. Look at the per-request chunk changes and the small-card
  line, and skip R3's reservation arms.
- **N well under M at auto, and N = M (or no lend region) at 1,024:** H1 holds. R3 measures the fixes.
- **The soft-fallback line is present:** the lend region is not kept at all. Patch 3's `generate.cpp` change is the only one
  that reaches that path.
- **The small-card line is in the auto run only:** auto and 2048 used different prompt paths, so R3 needs the
  `STRATA_PF_SMALL=0` arm to separate path from chunk size.

## R1. Build both engines and run the CPU checks (no GPU run; about 1-2 hours, mostly compiling)

The patches are on the authorized fork (`reldo-dev/Strata`): one branch per patch for review, and `exp/stack-3c18849` with all
of them on the foundation. The plan's scripts are on the docs branch.

```sh
git clone https://github.com/reldo-dev/Strata $REPO            # or reuse a clone
cd $REPO
git fetch origin main claude/local-inference-runtime-0euzj5 exp/stack-3c18849   # updates origin/<name> for each
mkdir -p ~/strata-tools
git archive origin/claude/local-inference-runtime-0euzj5 docs/cloud-experiments docs/experimental-patches | tar -x -C ~/strata-tools
TOOLS=~/strata-tools/docs/cloud-experiments
git log --oneline 3c18849d1ec6a9d737c05a691b0f339f502da6e5..origin/exp/stack-3c18849   # the four "[Engine] …" commits
git rev-parse origin/exp/stack-3c18849^{tree}   # a167601ae9aed82711a1b9e41bac7be37adc3c1a, the tree tested in the cloud
```

If the stack branch is missing, the `.patch` files give the same tree (tested in a fresh clone, cloud results, E9). Then pass
`--exp exp/stack-3c18849` to `build_pair.py` below:
`git switch -c exp/stack-3c18849 3c18849d1ec6a9d737c05a691b0f339f502da6e5 && git am --keep-non-patch ~/strata-tools/docs/experimental-patches/000*.patch`.
In PowerShell, expand the list yourself: `git am --keep-non-patch (Get-ChildItem ~\strata-tools\docs\experimental-patches\000*.patch)`.

| Patch | Branch | What it does | Default path | Checked here |
|---|---|---|---|---|
| 1 | `exp/park-refusal-keeps-superseded` | A refused park keeps the older copy | changes `put()`'s order | CPU tests |
| 2 | `exp/cpu-check-registers-host-policy-tests` | Five host-only tests run in `cpu-check` | tests only | CPU tests |
| 3 | `exp/single-gpu-lend-reserve` | `STRATA_SINGLE_LEND_RESERVE`: one-GPU lend reservation | unchanged when unset | CPU tests through the stub harness; `generate.cpp` hunk **uncompiled by nvcc** |
| 4 | `exp/recurrent-state-accounting` | `STRATA_RECURRENT_ACCOUNT=1`: who holds checkpoint copies | unchanged when unset | CPU tests; `generate.cpp` hunk **uncompiled by nvcc** |

"Uncompiled by nvcc": those hunks passed a host-only `g++ -fsyntax-only` with stub CUDA headers and the q4_lite defines, and
nothing more. The experimental build below is their first compile.

**The two engines.** `build_pair.py` makes two worktrees, `$PAIR/src-base` at the foundation and `$PAIR/src-exp` at the stack,
configures both with the one argument list you give it, builds the `strata` target in each, and writes `$PAIR/manifest.json`.
The arguments are the release build's (`tools/packaging/build_cuda_windows.py`, `configure_args`), with the shape and only this
card's architecture. Run it from a shell where the compilers are on the PATH (on Windows, the "x64 Native Tools" prompt of
Visual Studio 2022, as the release build does):

```sh
$PY $TOOLS/build_pair.py --repo $REPO --out $PAIR \
    --base 3c18849d1ec6a9d737c05a691b0f339f502da6e5 --exp origin/exp/stack-3c18849 --target strata \
    --cmake-arg=-GNinja --cmake-arg=-DCMAKE_BUILD_TYPE=Release --cmake-arg=-DSTRATA_ENABLE_CUDA=ON \
    --cmake-arg=-DSTRATA_BUILD_TESTS=OFF --cmake-arg=-DSTRATA_NATIVE_EXPERTS=ON --cmake-arg=-DSTRATA_PORTABLE=ON \
    --cmake-arg=-DSTRATA_GEOMETRY=q4_lite --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=89-real
$BASE --geometry && $EXPE --geometry      # both must name q4_lite
```

It exits 2, and says why, if the two builds do not match or a worktree has local changes. Re-running it reuses the worktrees and
build folders, so a later foundation or a changed patch costs one incremental build each. The script was checked in the cloud
with the CPU test target: both trees built with the same settings, and the unmodified and experimental conversation cache tests
passed 14,408 and 14,422 checks (cloud results, E10).

`-DSTRATA_BUILD_HY4_FLASH=ON`, which the release adds, builds another program and is left out. The release's other
architectures are left out because they change only which cards the program runs on. Both builds get the same list, so they
stay comparable.

**CPU checks** on the experimental tree:

```sh
cd $PAIR/src-exp/engine
cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check
cd $PAIR/src-exp && python tools/check            # the whole check, as AGENTS.md asks before a merge
cd $PAIR/src-exp/engine                           # Linux only: the wrapped lend tests (GNU ld --wrap)
cmake -S . -B build/exp-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build/exp-tests --target single_lend_complement_test split_lend_complement_test
ctest --test-dir build/exp-tests -R "lend_complement"
```

Pass:
- `ctest` reports 0 failed in `cpu-check`. Here, on Linux, with all four patches: 214 tests, 0 failed, 3 skipped (cloud results,
  E7). Windows may skip different tests. The unmodified tree runs 208 of them (patch 2 registers the rest).
- `build_pair.py` exits 0. This is the first real compile of the uncompiled hunks.
- The two lend tests pass on Linux. On Windows they are not registered.

## R2. Make the safe test configs (no model load, 2 minutes)

```sh
$PY $TOOLS/safe_test_config.py $CFG $OUT --exe $BASE                       # test-config.json: the unmodified engine
$PY $TOOLS/safe_test_config.py $CFG $OUT --exe $EXPE --name exp             # test-config-exp.json
$PY $TOOLS/safe_test_config.py $CFG $OUT --exe $EXPE --name exp-pc3 --add-args "--prompt-cache 3"   # for R4
```

Read what it printed. Each test config keeps your two 64K K8V4 slots, the 768 MiB cache, the 16 GiB spill cap and the
headroom, and names one test engine. If your headroom is set with `STRATA_RESIDENT_HEADROOM_GIB` in the environment rather than
in the config, set it the same way for every arm below. `ab_engine.py` (R3) overrides the program per arm with `exe=`, so it
needs only `test-config.json`.

## R3. The prompt path and the file reads (focus item 1; 6 model loads for the first pass, about 1 hour)

Question: what removes the 85 GB of reads at the lowest cost in prompt speed, and what does each fix cost decode?

All arms use the test config, the same model files and the same prompts. `ab_engine.py` sends one warm-up, three short chats
(their decode speed is the decode number) and one long prompt (its prompt speed is the prompt number), with greedy output.
It takes each arm's program from `exe=`, so no arm uses the installed engine. Run it from the unmodified tree's `terminal`
folder: the patches change no Python, so the harness is the same for every arm.

```sh
cd $PAIR/src-base/terminal
$PY $TOOLS/mem_guard.py --abort-gib 3.0 --csv $OUT/r3-mem.csv -- \
  $PY tools/ab_engine.py $OUT/test-config.json \
    base:exe=$BASE \
    base-p2048:exe=$BASE,xargs=--prefill\;2048 \
    base-p1024:exe=$BASE,xargs=--prefill\;1024 \
    base-small0:exe=$BASE,STRATA_PF_SMALL=0 \
    exp-off:exe=$EXPE \
    exp-reserve:exe=$EXPE,STRATA_SINGLE_LEND_RESERVE=full \
    --rounds 1 --long-words 12000 --log $OUT/r3.jsonl | tee $OUT/r3.txt
$PY $TOOLS/tier_reads.py /tmp/ab_*_r0.log > $OUT/r3-reads.txt
```

What each arm is compared with:

| Arm | Against | It answers |
|---|---|---|
| `base` | your 0.1.76 numbers (once) | Does the unmodified foundation still show the 85 GB? It is the reference for everything below. |
| `base-p2048`, `base-p1024` | `base` | What the setting alone costs and saves. No patch involved. |
| `base-small0` | `base` | Whether the small-card prompt path is part of the reads |
| `exp-off` | `base` | The default path of the patches: same text, same speed, same reads. Patch 1 is the only default change, and this load does not park, so they should match. |
| `exp-reserve` | `exp-off` (and `base`) | What the reservation saves in reads and costs in decode |

Notes:
- The `--prefill` given in `xargs` comes after the config's own, and the engine reads flags in order, so it wins. Check the
  "prompt chunk" start-up line in each log.
- Drop `base-small0` if R0 showed no "small expert cache" line. Add `exp-half:exe=$EXPE,STRATA_SINGLE_LEND_RESERVE=50` if
  `exp-reserve` helps but costs decode.
- `--long-words 12000` gives a prompt of roughly 16K tokens (the words are short and common, so check `prompt_n` in the
  output). Once the first pass is safe, repeat the two or three best arms and `base` at `--long-words 36000` (roughly 48K
  tokens) with `--rounds 2`.
- The OS file cache carries over between arms. The alternating order in round 2 balances that.

Record per arm:
- prompt and decode tok/s (the medians `ab_engine.py` prints) and the greedy text (in `r3.jsonl`)
- file MB of the long request and of the chats (`r3-reads.txt`)
- the lend lines, the RAM budget line and, for `exp-reserve`, the `EXPERIMENTAL one-GPU lend reservation` line: how many lent
  slots it reserved, and how many ranked experts (and GiB) it pushed out of the RAM copy. Those are the experts decode now reads
  from the file.
- the lowest available RAM in `r3-mem.csv`
- `$PAIR/manifest.json`, copied to `$OUT`

Decide:
1. **Default path.** `exp-off` must give the same greedy text as `base`, decode within 3% and file reads within 10%. If not,
   stop and report it: a patch changed the default path.
2. **Reference.** If `base` does not show reads of the same order as 0.1.76's 85 GB, record both. The `base` numbers are the
   reference from now on, and the cause is in the code between `aa611eaf7` and `3c18849` or in the test config.
3. **Cheapest fix: a setting.** If `base-p2048` or `base-p1024` removes the reads and its prompt tok/s on the long prompt is within
   about 5% of `base`, that setting is the fix for this computer. No code change. Check decode too: a smaller chunk should not
   change it.
4. **The reservation.** If `exp-reserve` cuts the reads like `base-p1024`, gives a faster prompt than `base-p2048` and
   `base-p1024`, and keeps decode within 3% of `exp-off`, run it a second round. If decode falls by more than 3%, the trade is
   the one the split measured (#7089: +9% decode with the reservation off on an RTX 4090 + 3090). Then prefer the setting from 3.
5. **`base-small0`.** If it changes the reads at the same chunk, the small-card path is part of the cause. Report that
   separately. It is a default chosen on other cards.

## R4. Recurrent-state copies and the parking floor (focus item 2; 3 model loads, about 1 hour)

Question: where do the 1.95 GB of recurrent-state blocks sit, and which existing setting bounds them?

Static reading says (architecture review, problem 3): one q4_lite checkpoint is about 66 MB. 1.95 GB is about 30 of them, and the
768 MiB budget can hold about 12. So at least about 1.15 GB sat outside `--conversation-cache-mib`: the main chain, each slot's
chain (an admission copies every checkpoint that prefixes the conversation, #6533), and finished spill images held until the
next request. Patch 4 prints the split.

Use the driver of your full-stack test, the one that produced the 1.95 GB and the 658 MB park, pointed at port 8090. The
repository's tools drive one conversation at a time (`agent_turns_bench.py`) or independent questions (`serve_load.py`). Neither
alternates two growing conversations, so they cannot reproduce two-slot parking. If you have no scriptable driver, record that
as a gap; this run then waits.

Four arms, one server start each, all with the test config and the same driver script:

| Arm | Program | Extra | Compared with |
|---|---|---|---|
| `base` | `$BASE` | nothing | your 0.1.76 run (once); the reference for RAM and time to first token |
| `exp-acct` | `$EXPE` | `STRATA_RECURRENT_ACCOUNT=1` | `base` |
| `exp-pc3` | `$EXPE` | `STRATA_RECURRENT_ACCOUNT=1`, `--prompt-cache 3` (each chain keeps 3 checkpoints, not 6) | `exp-acct` |
| `exp-move` | `$EXPE` | `STRATA_RECURRENT_ACCOUNT=1`, `STRATA_SLOT_CKPT_MOVE=1` (an admission moves one checkpoint into the slot instead of copying it) | `exp-acct` |

`--prompt-cache 3` and `STRATA_SLOT_CKPT_MOVE` are settings, but they run on the experimental engine here, because only it
prints the split. Patch 4 only prints. Patch 1 changes what happens when a park is refused, so `base` against `exp-acct` shows
whether it matters on this load. If a setting wins, confirm it once on `$BASE` before using it.

```sh
cd $PAIR/src-base/terminal
# one arm: start the server under the guard, run your driver against it, stop the server
STRATA_RECURRENT_ACCOUNT=1 $PY $TOOLS/mem_guard.py --abort-gib 3.0 --csv $OUT/r4-exp-acct-mem.csv -- \
  $PY serve/server.py --engine strata --config $OUT/test-config-exp.json --port 8090 &
# … wait until http://127.0.0.1:8090/v1/models answers, run the driver at 16K first, then at 64K …
# the engine's log is $OUT/test-server-exp.log; copy it to $OUT/r4-exp-acct.log before the next arm
```

The other arms change only the config or the environment: `base` uses `test-config.json` without `STRATA_RECURRENT_ACCOUNT`,
`exp-pc3` uses `test-config-exp-pc3.json`, and `exp-move` uses `test-config-exp.json` with `STRATA_SLOT_CKPT_MOVE=1` added to
the server's environment.

Record per arm:
- every `recurrent state in RAM: …` line: main chain, slot chains, parked images, pool, spill writer, and the total outside
  `--conversation-cache-mib`
- the `conversation cache: parked|skipped|skip parking` lines and any `RAM floor` lines
- the lowest available RAM (`r4-*-mem.csv`), and whether the guard stopped the run
- time to first token per turn from your driver. A smaller chain can mean more re-reading.

Decide:
- **Slot chains plus the main chain are most of the "outside" figure:** the next patch bounds the slot chains (an opt-in
  `max_keep` for the #6533 copy) and checks the RAM floor before the copies that come after the gate. Both are small and listed
  in the architecture review.
- **Writer-held images are large:** the next patch frees them right after `put()` and after `park_slot` (`spill_reclaim()`, one or
  two lines).
- **`exp-pc3` or `exp-move` keeps RAM above the floor with no longer time to first token:** confirm that setting once on `$BASE`
  (one more load). Then it is a fix that needs no code.
- **The guard stopped `exp-acct` but not `exp-pc3` or `exp-move`:** the same, and record the margin.
- **`base` and `exp-acct` differ in parked or refused parks, or in the lowest RAM:** that is patch 1 at work. Record which
  conversations each kept.

## R5. Later (not part of the minimum)

- **Routing trace** (revision 1's G1): one `agent_turns_bench.py` round with `--dump-routing`, then `bench_eviction.py` and
  `replay_cache_policy.py`. It unblocks problem 8 offline. 1 load.
- **Admission order** (revision 1's G4): only if agents and chat share this server. 3 loads.
- **One-slot cost** (revision 1's G6, reduced): `ab_engine.py` with `p0:xargs=--batch;0` and `p2:xargs=--batch;2` gives the
  single-request decode loss of two slots on this card. Do it only before deciding on "slot 0 is the solo session"
  (architecture review, problem 5). 2 loads.

Upstream pull requests worth an arm, once R3 and R4 have answered (architecture review, "Upstream pull requests after the
foundation"). Each would be built with `build_pair.py` as its own experimental tree on `3c18849`
(`git fetch https://github.com/Niko1221/Strata pull/<N>/head:upr/<N>`, then `--exp upr/<N>` and a new `--out`). Only read
access to upstream is needed. The unmodified build is the same each time, so its binary and manifest can be reused:
- **#9041** `STRATA_BATCH_ITL_TARGET_MS`: decode latency while another slot reads a prompt (problem 7). It shrinks the loan only
  while a slot decodes, so it does not replace patch 3.
- **#9037** `STRATA_SLOT_KV_ELASTIC` if the reference config keeps K/V resident; **#8712** `STRATA_KV_HOST_LAZY` (from #8860)
  or **#8908** `--kv-pool` if it streams K/V (problem 6). Check `strata launch --plan` for the K/V placement first.
- **#9016**'s `STRATA_SPILL_STREAM` alone, for the park copies (problem 4).
- Not **#8961** until its out-of-range read and its skipped RAM floor are answered: on this computer the floor is the guard.

## Summary

| Run | Model loads | GPU time | Answers |
|---|---|---|---|
| R0 | 0 | none | Which of the lend, soft-fallback and prompt-path explanations fits the 85 GB |
| R1 | 0 | none (compile) | Two engines from one commit with matching settings; whether the patches build and pass on this PC |
| R2 | 0 | none | Test configs that cannot change production |
| R3 | 6 (first pass), +4 to 6 (second) | about 1-2 h | The cheapest fix for the reads, its prompt cost and its decode cost; whether the patches keep the default path |
| R4 | 4 (+1 to confirm a setting) | about 1 h | Who holds the recurrent-state copies; whether a setting is enough |
| R5 | 1-5 | later | Problem 8 offline; admission; slot cost |

R0 to R2 need no GPU time. R3 and R4 are the minimum GPU set: about 10 model loads for the first pass.

## What this plan does not cover

- Anything past 64K tokens, four slots, or a large RAM conversation cache (deprioritized by you).
- A Windows run of the wrapped lend tests. They link with GNU ld `--wrap` and are Linux-only in CMake.
- Any comparison with the installed 0.1.76 engine beyond R3's one look at the `base` reads. No backport to 0.1.76 is planned.
- Elastic host K/V and "slot 0 is the solo session". Both are static designs so far (architecture review, problems 5 and 6),
  with no patch to test.
