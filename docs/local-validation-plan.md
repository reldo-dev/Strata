# Local validation plan (revision 2, for the reference computer)

Date: 2026-12-09. Source commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`. Production engine 0.1.76.

This plan replaces revision 1. It is built around the measurements you reported from the reference computer, and it uses only
the benchmark tools already in the repository. Every run says what it answers, what to record and how to decide.

## The reference computer and what it measured

| | |
|---|---|
| GPU | RTX 4060 Laptop, Ada (SM 8.9), 8 GB VRAM |
| CPU and RAM | i9-13950HX, 32 GB DDR5 |
| Model | Native GGUF Qwen4-35B-A3B, GSQ-RCO IQ3_XXS |
| Engine | Production 0.1.76: program `strata`, built with `-DSTRATA_GEOMETRY=q4_lite` (`terminal/strata_control/qwen4_family.py:29-34`) |
| Settings | Two 64K slots with K8V4 K/V, 768 MiB conversation cache, 16 GiB spill budget, 7 GiB resident headroom |

Your measurements:
1. The automatic prefill chose 5,888 tokens per chunk and produced 85 GB of logical expert-file reads.
2. `--prefill 2048` brought those reads down to 5.6-6.8 GB.
3. `--prefill 1024` removed them, apart from start-up.
4. Two-slot parking kept about 1.95 GB of recurrent-state blocks.
5. A full-stack test was stopped while parking a 658 MB snapshot, when available RAM fell to 2.93 GB.

Not a priority now: the 2048 MiB cache-budget cliff (P100 sizes), 256K contexts, four slots at once, and an 8192 MiB RAM
conversation cache. Revision 1's G3 is dropped. Its G1 (routing trace) and G4 (admission order) move to "later" (R5).

## Production 0.1.76 against the source used here

Production 0.1.76 was cut at about `aa611eaf7` (2026-12-07 16:02, "Revert #7919 for 0.1.76"), which is an ancestor of
`3c18849`. Git does not record the exact build commit. The engine package does: its `BUILD.json`, next to `strata.exe`, holds
the first 12 characters of the commit (`tools/packaging/build_cuda_windows.py`, the `BUILD.json` write; `strata doctor` reads
it). Please read it first:

```sh
git diff --stat <commit from BUILD.json> 3c18849d1ec6a9d737c05a691b0f339f502da6e5 -- \
    engine/src/core/expert_source.cpp engine/include/strata/core/expert_source.hpp \
    engine/include/strata/core/conversation_cache.hpp engine/include/strata/program/prefill_plan.hpp \
    engine/include/strata/program/conv_cache.hpp engine/src/core/conversation_snapshot.cpp \
    engine/src/program/generate.cpp terminal/serve/server.py
```

From `aa611eaf7` to `3c18849` (144 commits), checked here:
- `expert_source.cpp`, `expert_source.hpp`, `conversation_cache.hpp`, `prefill_plan.hpp`, `conv_cache.hpp` and
  `conversation_snapshot.cpp`: **no change**. The lend region, the RAM budget, the prompt planner and the conversation cache are
  the same code.
- `generate.cpp`: one change, `0ea01660b`. When a speculative verify window runs out of VRAM, the source retries it with a
  narrower window (MTP and DFlash2) instead of failing the request. On an 8 GB card that can happen, so watch for "not enough
  VRAM left for a … verify window" in the test logs. Production does not have it.
- `server.py`: one rule for Intel SYCL integrated GPUs only.
- #7919 (a root-checkpoint split) was reverted for 0.1.76 and is **not** back in `3c18849`. The checkpoint code is the same.
- The other engine changes in the range are SYCL, q4lite and Inkling-SYCL files, which the `strata` CUDA program does not build.

If `BUILD.json` names a commit after `3c18849`, re-run the diff above and tell whoever reads the results.

## Rules for every run

**Preserve production.**
- Build the test engine in a separate checkout (below). Do not replace the installed `strata.exe` or write into the app's folders.
- Run every test from a test copy of the config, never from `$CFG` itself. `docs/cloud-experiments/safe_test_config.py` makes
  it and prints each change. The server would otherwise have every test engine write its learned expert profile over
  production's when it quits (`expert_profile_save`, `terminal/serve/server_parts/engines.py:903-915`). A test would also
  adopt or evict production's spilled conversations. The copy turns both off and keeps every other setting.
- The benchmark tools use port 8090 and write their own config copies to the temp folder (`ab_engine.py`, `ab_<arm>.json`).
- One 8 GB GPU cannot hold two servers. Note what `strata launch --status` prints, stop production with `strata launch --stop`,
  and start it again the same way when you finish.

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
| `$EXP` | The checkout for the test engine (R1), for example `~/strata-exp` |
| `$ENGINE` | The test engine: `$EXP/engine/build/exp/strata.exe` on Windows, `.../strata` on Linux |
| `$PY` | A Python with `terminal/requirements.txt` installed |
| `$OUT` | A folder for results, outside the app's folders |
| `$TOOLS` | `$EXP/docs/cloud-experiments` |

Commands are written for a POSIX shell (Git Bash on Windows works). On Windows the temp folder is `%TEMP%`, not `/tmp`.

## R0. Read the logs you already have (no model load, about 15 minutes)

The engine already prints the lines that answer most of the first questions. Run the log reader on the engine logs of the
auto, 2048 and 1024 runs you measured:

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

## R1. Build the test engine and run the CPU checks (no GPU run; about 30-60 minutes, mostly compiling)

The four experimental patches are on the authorized fork (`reldo-dev/Strata`). The `.patch` files are on the docs branch, not
on `3c18849`, so take them from there before switching to the base. This sequence was tested in a fresh clone (see
[cloud experiment results](cloud-experiment-results.md#e9-patch-application-from-the-base-commit-revision-2)):

```sh
git clone https://github.com/reldo-dev/Strata $EXP        # or reuse a clone: git -C <clone> worktree add $EXP
cd $EXP
git fetch origin claude/local-inference-runtime-0euzj5
mkdir -p ../strata-exp-files
git archive FETCH_HEAD docs/experimental-patches docs/cloud-experiments | tar -x -C ../strata-exp-files
git switch -c exp/validate 3c18849d1ec6a9d737c05a691b0f339f502da6e5
git am --keep-non-patch ../strata-exp-files/docs/experimental-patches/000*.patch
git log --oneline -5        # four "[Engine] …" commits on top of 3c18849d1
git rev-parse HEAD^{tree}   # a167601ae9aed82711a1b9e41bac7be37adc3c1a, the tree tested in the cloud
TOOLS=$(cd ../strata-exp-files/docs/cloud-experiments && pwd)
```

In PowerShell, expand the file list yourself: `git am --keep-non-patch (Get-ChildItem ..\strata-exp-files\docs\experimental-patches\000*.patch)`.

The same four commits, as branches, if you prefer cherry-picking:

```sh
git fetch origin exp/park-refusal-keeps-superseded exp/cpu-check-registers-host-policy-tests \
    exp/single-gpu-lend-reserve exp/recurrent-state-accounting
git switch -c exp/validate 3c18849d1ec6a9d737c05a691b0f339f502da6e5
git cherry-pick 516000a8f 10aa9ce0c 1694563e0 d2b2cb2f2
```

| Patch | Branch | What it does | Default path | Checked here |
|---|---|---|---|---|
| 1 | `exp/park-refusal-keeps-superseded` | A refused park keeps the older copy | changes `put()`'s order | CPU tests |
| 2 | `exp/cpu-check-registers-host-policy-tests` | Five host-only tests run in `cpu-check` | tests only | CPU tests |
| 3 | `exp/single-gpu-lend-reserve` | `STRATA_SINGLE_LEND_RESERVE`: one-GPU lend reservation | unchanged when unset | CPU tests through the stub harness; `generate.cpp` hunk **uncompiled by nvcc** |
| 4 | `exp/recurrent-state-accounting` | `STRATA_RECURRENT_ACCOUNT=1`: who holds checkpoint copies | unchanged when unset | CPU tests; `generate.cpp` hunk **uncompiled by nvcc** |

"Uncompiled by nvcc": those hunks passed a host-only `g++ -fsyntax-only` with stub CUDA headers and the q4_lite defines, and
nothing more. The real build below is their first compile.

CPU checks, then the build:

```sh
cd $EXP/engine
cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check
cd $EXP && python tools/check            # the whole check, as AGENTS.md asks before a merge
cd $EXP/engine
cmake -S . -B build/exp -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/exp --target strata
build/exp/strata --geometry               # must name q4_lite
cmake -S . -B build/exp-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/exp-tests --target single_lend_complement_test split_lend_complement_test   # Linux only: the --wrap link
ctest --test-dir build/exp-tests -R "lend_complement"
```

The release build adds more options (`tools/packaging/build_cuda_windows.py`, the `args` list): `-DSTRATA_PORTABLE=ON`,
`-DSTRATA_BUILD_HY4_FLASH=ON` and a list of architectures. They do not change the code paths under test. R3's parity arm checks
that.

Pass:
- `ctest` reports 0 failed in `cpu-check`. Here, on Linux, with all four patches: 214 tests, 0 failed, 3 skipped (cloud results,
  E7). Windows may skip different tests.
- `build/exp` builds. This is the first real compile of the uncompiled hunks.
- The two lend tests pass on Linux. On Windows they are not registered (the `--wrap` link is GNU ld only).

## R2. Make the safe test config (no model load, 2 minutes)

```sh
$PY $TOOLS/safe_test_config.py $CFG $OUT
```

Read what it printed. The test config keeps your two 64K K8V4 slots, the 768 MiB cache, the 16 GiB spill cap and the headroom.
If your headroom is set with `STRATA_RESIDENT_HEADROOM_GIB` in the environment rather than in the config, set it the same way
for every arm below.

## R3. The prompt path and the file reads (focus item 1; 6 model loads for the first pass, about 1 hour)

Question: what removes the 85 GB of reads at the lowest cost in prompt speed, and what does each fix cost decode?

All arms use the test config. `ab_engine.py` sends one warm-up, three short chats (their decode speed is the decode number)
and one long prompt (its prompt speed is the prompt number), with greedy output.

```sh
cd $EXP/terminal
$PY $TOOLS/mem_guard.py --abort-gib 3.0 --csv $OUT/r3-mem.csv -- \
  $PY tools/ab_engine.py $OUT/test-config.json \
    prod: \
    off:exe=$ENGINE \
    p2048:exe=$ENGINE,xargs=--prefill\;2048 \
    p1024:exe=$ENGINE,xargs=--prefill\;1024 \
    small0:exe=$ENGINE,STRATA_PF_SMALL=0 \
    reserve:exe=$ENGINE,STRATA_SINGLE_LEND_RESERVE=full \
    --rounds 1 --long-words 12000 --log $OUT/r3.jsonl | tee $OUT/r3.txt
$PY $TOOLS/tier_reads.py /tmp/ab_*_r0.log > $OUT/r3-reads.txt
```

Notes:
- `prod` runs the production engine named in the config; `off` runs the test engine with every opt-in off. Together they are
  the parity check, so no separate run is needed.
- The `--prefill` given in `xargs` comes after the config's own, and the engine reads flags in order, so it wins. Check the
  "prompt chunk" start-up line in each log.
- Drop `small0` if R0 showed no "small expert cache" line. Add `half:exe=$ENGINE,STRATA_SINGLE_LEND_RESERVE=50` if `reserve`
  helps but costs decode.
- `--long-words 12000` gives a prompt of roughly 16K tokens (the words are short and common, so check `prompt_n` in the
  output). Once the first pass is safe, repeat the two or three best arms at `--long-words 36000` (roughly 48K tokens) with
  `--rounds 2`.
- The OS file cache carries over between arms. The alternating order in round 2 balances that.

Record per arm:
- prompt and decode tok/s (the medians `ab_engine.py` prints) and the greedy text (in `r3.jsonl`)
- file MB of the long request and of the chats (`r3-reads.txt`)
- the lend lines, the RAM budget line and, for `reserve`, the `EXPERIMENTAL one-GPU lend reservation` line: how many lent slots it
  reserved, and how many ranked experts (and GiB) it pushed out of the RAM copy. Those are the experts decode now reads from
  the file.
- the lowest available RAM in `r3-mem.csv`

Decide:
1. **Parity.** `off` must give the same greedy text as `prod`, decode within 3% and file reads within 10%. If not, stop: the
   source does not match production. Read `BUILD.json`, rebuild from that commit with the patches, and repeat.
2. **Cheapest fix: a setting.** If `p2048` or `p1024` removes the reads and its prompt tok/s on the long prompt is within about
   5% of `off`, set that `--prefill` in production's config. No code change. Check the decode numbers too: a smaller chunk does
   not change decode.
3. **The reservation.** If `reserve` cuts the reads like `p1024` and gives a faster prompt than `p2048`/`p1024`, and decode is
   within 3% of `off`, it is worth a second round and then an issue upstream. If decode falls by more than 3%, the trade is the
   one the split measured (#7089: +9% decode with the reservation off on an RTX 4090 + 3090). Then prefer the setting from 2.
4. **`small0`.** If it changes the reads at the same chunk, the small-card path is part of the cause. Report that separately.
   It is a default chosen on other cards.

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

Three arms, one server start each, all with `STRATA_RECURRENT_ACCOUNT=1` and the test config:

| Arm | Extra |
|---|---|
| `acct` | nothing |
| `pc3` | `--prompt-cache 3` (each chain keeps 3 checkpoints, not 6) |
| `move` | `STRATA_SLOT_CKPT_MOVE=1` (an admission moves one checkpoint into the slot instead of copying it) |

```sh
cd $EXP/terminal
# one arm: start the server under the guard, run your driver against it, stop the server
STRATA_RECURRENT_ACCOUNT=1 $PY $TOOLS/mem_guard.py --abort-gib 3.0 --csv $OUT/r4-acct-mem.csv -- \
  $PY serve/server.py --engine strata --config $OUT/test-config.json --port 8090 &
# … wait until http://127.0.0.1:8090/v1/models answers, run the driver at 16K first, then at 64K …
# the engine's log is $OUT/test-server.log (set by the test config); copy it to $OUT/r4-acct.log before the next arm
```

For `pc3`, make a second test config with `--prompt-cache 3` added to its `args`. For `move`, set the variable in the environment
of the server.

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
- **`pc3` or `move` keeps RAM above the floor with no longer time to first token:** set it in production now. No code.
- **The guard stopped `acct` but not `pc3` or `move`:** the same, and record the margin.

## R5. Later (not part of the minimum)

- **Routing trace** (revision 1's G1): one `agent_turns_bench.py` round with `--dump-routing`, then `bench_eviction.py` and
  `replay_cache_policy.py`. It unblocks problem 8 offline. 1 load.
- **Admission order** (revision 1's G4): only if agents and chat share this server. 3 loads.
- **One-slot cost** (revision 1's G6, reduced): `ab_engine.py` with `p0:xargs=--batch;0` and `p2:xargs=--batch;2` gives the
  single-request decode loss of two slots on this card. Do it only before deciding on "slot 0 is the solo session"
  (architecture review, problem 5). 2 loads.

## Summary

| Run | Model loads | GPU time | Answers |
|---|---|---|---|
| R0 | 0 | none | Which of the lend, soft-fallback and prompt-path explanations fits the 85 GB |
| R1 | 0 | none (compile) | Whether the four patches build and pass on this PC |
| R2 | 0 | none | A test config that cannot change production |
| R3 | 6 (first pass), +4 to 6 (second) | about 1-2 h | The cheapest fix for the reads, its prompt cost and its decode cost; parity of source and production |
| R4 | 3 | about 1 h | Who holds the recurrent-state copies; whether a setting is enough |
| R5 | 1-5 | later | Problem 8 offline; admission; slot cost |

R0 to R2 need no GPU time. R3 and R4 are the minimum GPU set: about 9 model loads for the first pass.

## What this plan does not cover

- Anything past 64K tokens, four slots, or a large RAM conversation cache (deprioritized by you).
- A Windows run of the wrapped lend tests. They link with GNU ld `--wrap` and are Linux-only in CMake.
- Elastic host K/V and "slot 0 is the solo session". Both are static designs so far (architecture review, problems 5 and 6),
  with no patch to test.
