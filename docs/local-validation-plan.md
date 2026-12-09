# Local validation plan (for the reference computer)

Date: 2026-12-09. Strata commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`.

This is the minimum set of GPU runs that would confirm or refute the cloud results. Each run has a question, the commands, what
to record, and how to decide. The runs are ordered by value per hour of GPU time.

**Unknown before starting.** The system handoff was not delivered, so the reference computer's GPU, RAM, operating system and
model pack are not known here. Commands use these placeholders:

| Placeholder | What to put there |
|---|---|
| `$REPO` | A source checkout of Strata at the commit above, or later |
| `$CFG` | The run config `strata launch` wrote: `launch/<name>.json` in Strata's state folder ([TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md)). On Linux: `find ~ -path '*strata*/launch/*.json'`. |
| `$PY` | A Python with `terminal/requirements.txt` installed |
| `$OUT` | A folder for results |

The harness tools used below are all in the repository already. Nothing new needs to be written to run this plan:
- `terminal/tools/ab_engine.py`: arms, restarts and alternating order
- `terminal/tools/agent_turns_bench.py`: 23 agent turns from about 2.5K to about 100K tokens
- `terminal/tools/serve_load.py`
- `terminal/tools/parking_test.py`
- `terminal/tools/batch_test.py`
- `terminal/tools/bench_eviction.py`
- `terminal/tools/replay_cache_policy.py`

## Before any GPU run: the CPU checks (about 10 minutes, no GPU)

These run on any machine. They confirm the patches apply and pass on the target OS.

```sh
cd $REPO
git switch -c exp/validate 3c18849d1ec6a9d737c05a691b0f339f502da6e5
git am docs/experimental-patches/0001-Engine-conversation-cache-a-refused-park-keeps-the-o.patch
git am docs/experimental-patches/0002-Engine-cpu-check-register-five-host-only-policy-test.patch
cd engine && cmake --preset cpu-check && cmake --build --preset cpu-check && ctest --preset cpu-check
cd .. && python tools/check            # the whole check, as AGENTS.md asks before a merge
```

Pass: `ctest` reports 0 failed. The cloud run had 209 tests and 3 skipped, and with patch 2 there should be 5 more. Windows and
macOS may skip different tests. The cloud run used Linux only.

## G0. GPU build of both patches (compile only, about 20-40 minutes)

Question: do the patches build in GPU configurations? Patch 2 must not create duplicate test targets when CUDA or HIP is on.

```sh
cd $REPO/engine
# NVIDIA
cmake --preset cuda-compile && cmake --build --preset cuda-compile
cmake -S . -B build/cuda-tests -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
# AMD (instead of the two lines above)
cmake --preset hip-compile && cmake --build --preset hip-compile
# the engine used by G1-G6
cmake -S . -B build/run -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/run --target strata
```

Pass:
- The `build/cuda-tests` configure step ends without "another target with the same name already exists".
- Both builds finish.

AGENTS.md asks for every backend a file touches to be built. Patch 1 touches only a CPU header and its tests, but the header is
included by `generate.cpp`, so build CUDA and HIP if both are available.

## G1. Capture one routing trace (about 15 minutes of GPU time)

Question: none yet. This run unblocks problem 8 for offline work. The cloud run could not do E5, because no ordered trace exists
and the saved profiles hold ranks only.

```sh
cd $REPO/terminal
$PY tools/agent_turns_bench.py $CFG trace:xargs=--dump-routing\;$OUT/agent.trace --rounds 1 --log $OUT/g1.jsonl
ls -l $OUT/agent.trace
$PY tools/bench_eviction.py $OUT/agent.trace --slots 2000,4000,8000 --csv $OUT/g1-eviction.csv
$PY tools/replay_cache_policy.py $OUT/agent.trace data/expert-profile.bin 4000   # use the profile the config loads
```

Notes:
- `agent_turns_bench.py` takes arms the way `ab_engine.py` does. `xargs` adds engine arguments, separated by `;`.
- The engine refuses `--dump-routing` without the expert pool (`generate.cpp:11287`).
- The trace format (int32 layer, int32 k, k ids, k weights) is written once per token and layer in the verify window. Expect
  tens of MB for 23 turns of 256 new tokens. That size is an estimate, not a measurement.
- Set `--slots` to the expert slot count the engine prints at start.

Record:
- the trace size
- the slot count
- `bench_eviction.py`'s table
- the engine's own hit rate from its log, to check that replay matches the engine

Decide:
- If replay's `fill-only` or adaptive rate is within about 1 point of the engine's own rate, the replay tools are trustworthy, and
  every later problem-8 question can be answered on a CPU.
- If they disagree, fix the tool before using it.

Privacy: a trace holds routed expert ids, not text, but keep it local unless the user decides otherwise.

## G2. Parking correctness with patch 1 (about 20 minutes)

Question: does a parked and restored conversation still decode the same tokens with patch 1? The patch changes `put()`.

```sh
cd $REPO/terminal
for i in 1 2 3; do
  $PY tools/parking_test.py --exe ../engine/build/run/strata --config $CFG \
      --extra "--conversation-cache-mib 8192 --conversation-cache-slots 4 --pcie-frac 0 --adapt-every 1000000"
done
```

Pass: the tool reports equal tokens in all three runs. Run it once on the unpatched engine as well, to confirm the same setup
passes there.

## G3. Parked image size and the cache-budget cliff (about 1 hour)

Questions:
- How many MiB does a parked image take per token on this machine's model and K/V type? The cloud model assumed 12,703 bytes per
  token plus up to 6 × 118 MiB of checkpoints, from a P100 with Qwen3.8-Flash-Next at `--kv int8`.
- Does a 2048 MiB budget refuse parks where 8192 MiB does not?

```sh
cd $REPO/terminal
$PY tools/agent_turns_bench.py $CFG \
    c2048:xargs=--conversation-cache-mib\;2048 c8192:xargs=--conversation-cache-mib\;8192 \
    --rounds 2 --log $OUT/g3.jsonl
grep -h "conversation cache" /tmp/agent_turns_c*_r*.log > $OUT/g3-park-lines.txt   # %TEMP% on Windows
grep -c "skip parking (snapshot" /tmp/agent_turns_c*_r*.log
```

The bench writes each server log to the system temp folder as `agent_turns_<arm>_r<round>.log`.

Record:
- the per-turn decode rates from the bench
- the count of "skip parking (snapshot … MiB exceeds available budget)" lines per arm
- each snapshot's MiB and its token count, from the park lines

Fit MiB = a + b × tokens.

Decide:
- If the fitted size of a 256K-token image is over 2048 MiB, the cliff is real on this machine. Then add a one-line warning at
  start when `--conversation-cache-mib` is smaller than one image at `--max-context`.
- If it is not, close the item.

The agent session reaches only about 100K tokens, so the cliff itself may not show. The fit is what decides.

Also in this run, if time allows, for problem 3: add the arms `tail:xargs=--prompt-cache-tail` and `mb:STRATA_CACHE_MESSAGE_BOUNDARY=1`.
Compare the per-turn time to first token with the base arm.

## G4. Admission order under mixed load (about 1 hour)

Question: does the synthetic E4 result hold on a GPU? With short-first and 30 s aging, chat questions behind agent prompts wait as
long as with FIFO once the queue backs up.

Setup: a server with `"parallel": 4` (or the machine's usual value), started three times:
- default
- with `STRATA_ADMIT_SHORT_FIRST=2048`
- with `STRATA_ADMIT_SHORT_FIRST=2048 STRATA_ADMIT_MAX_WAIT_S=100000` (no aging)

In each, run two loads at once: long prompts, and short questions. `serve_load.py`'s `--words` sets the answer length, not the
prompt, so the long prompts come from a short script. It sends four at once, each a different repository file with a nonce in
front, so the prompt cache cannot help.

```sh
cd $REPO/terminal
# terminal 1: start the server for one arm (repeat per arm)
STRATA_ADMIT_SHORT_FIRST=2048 $PY serve/server.py --engine strata --config $CFG --port 8080
# terminal 2: long prompts (about 10K-30K tokens each), 4 at once, for about 10 minutes
$PY - <<'PY' > $OUT/g4-long-<arm>.txt
import json, pathlib, threading, time, urllib.request, uuid
files = sorted(pathlib.Path("../docs").glob("*.md"), key=lambda p: -p.stat().st_size)[:12]
def ask(text):
    body = {"model": "strata", "max_tokens": 32, "stream": False,
            "messages": [{"role": "user", "content": f"[{uuid.uuid4()}]\n{text}\n\nSummarize in one line."}]}
    t0 = time.time()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600).read()
    print(f"long {len(text)} chars {time.time() - t0:.1f} s", flush=True)
def worker(k):
    end = time.time() + 600
    while time.time() < end:
        ask(files[(k + int(time.time())) % len(files)].read_text(encoding="utf-8")[:120000])
ts = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
PY
# terminal 3, started 30 s later: short questions
$PY tools/serve_load.py http://127.0.0.1:8080 --clients 2 --rounds 20 --max-tokens 64 --stagger 2 --json $OUT/g4-short-<arm>.json
```

Record, per arm:
- for the short questions: time to first token, p50 and p95, from `serve_load.py`'s JSON
- for the long prompts: each one's total time

Decide:
- If the short questions' p95 with 30 s aging is near the FIFO arm while the no-aging arm is much lower, E4 is confirmed. Then
  write the `_admit_next()` key change (response ratio) as an opt-in, test it with `serve/test_admit_order.py`, and A/B it here.
- If not, drop the item.

Limits: both loads are bursts, not Poisson arrivals. Their prompts start with a nonce, so the prompt cache cannot help. That
is closer to E4's model than a real agent session is.

## G5. Lend region on one GPU with 32 GB RAM or less (about 1 hour; only on such a box)

Question: which of the three knobs changed in the RX 7900 XTX report moves the 2.2× prompt speed?
- `STRATA_RESIDENT_HEADROOM_GIB=4`
- `--ple-io direct`
- `STRATA_PREFILL_WARM`

The report changed them together.

```sh
cd $REPO/terminal
$PY tools/ab_engine.py $CFG base: hr4:STRATA_RESIDENT_HEADROOM_GIB=4 \
    direct:xargs=--ple-io\;direct hr4direct:STRATA_RESIDENT_HEADROOM_GIB=4,xargs=--ple-io\;direct \
    --rounds 3 --long-words 6000 --log $OUT/g5.jsonl
grep -h "lendable slots\|resident" /tmp/ab_*_r*.log | sort | uniq -c > $OUT/g5-lend.txt
```

Record:
- prompt and decode tok/s per arm (the medians `ab_engine.py` prints)
- the "N of M lendable slots" warning per arm

Decide: if `hr4` alone gives most of the prompt gain at no decode cost, implement lend-first reservation on one GPU as an opt-in
([architecture review, problem 1](runtime-architecture-review.md#1-ram-aware-prefill-planning)). If decode drops, as on the
splits, leave the default alone and document the knob.

## G6. Memory and single-stream cost of slots (about 45 minutes)

Questions, before any change to problems 5 and 6:
- How much does each slot session cost on this machine?
- How much does one request lose when slots exist?

```sh
cd $REPO/terminal
$PY tools/batch_test.py --exe ../engine/build/run/strata --config $CFG --batch 4 --n 4 \
    --extra "--pcie-frac 0 --adapt-every 1000000" > $OUT/g6-batch.txt
$PY tools/ab_engine.py $CFG p0: p2:xargs=--batch\;2 p4:xargs=--batch\;4 --rounds 3 --log $OUT/g6.jsonl
grep -h "slot sessions\|expert slots\|session" /tmp/ab_p*_r*.log | sort | uniq -c > $OUT/g6-mem.txt
```

Record:
- that `batch_test.py` reports every slot equal to its solo run
- the single-request decode tok/s at batch 0, 2 and 4
- the slot session size and the expert slot count from the logs

Decide:
- If one request alone loses more than about 5% at `--batch 2` or `4` (it lost 9% and 22% on the RTX 5070 12 GB), the
  "slot 0 is the solo session" refactor is worth it on this machine.
- If the slot sessions' pinned RAM, multiplied by the user's slot count, comes near the RAM limit, then `--kv-grow` for slots
  comes first.

## What this plan does not cover

- Long-context branching past 262K tokens (copy-on-write; problem 4). It is not scheduled until a workload needs it.
- Unified-memory machines (problem 2), unless the reference computer is one. If it is, run G6 and watch for failed starts.
- vLLM's and SGLang's own tests. They are references, not part of Strata's check.

## Summary: minimum GPU set

| Run | GPU time | Unblocks |
|---|---|---|
| G0 | 20-40 min (compile) | Merging patches 1 and 2 |
| G1 | about 15 min | All of problem 8 offline (E5) |
| G2 | about 20 min | Merging patch 1 |
| G3 | about 1 h | The budget-cliff warning; problem 3 defaults |
| G6 | about 45 min | The decision on problems 5 and 6 |
| G4 | about 1 h | The admission change (problem 7) |
| G5 | about 1 h, only on a box with 32 GB RAM or less | Problem 1 |

G0, G1 and G2 are the minimum: about 1.5 hours, most of it compiling. G3 and G6 make the next engine decision. G4 and G5 can wait.
