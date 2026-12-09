"""E4: admission fairness / starvation with the PRODUCTION StrataEngine._admit_next (terminal/serve/server.py), on a virtual
clock.  Admission is serialized (one prompt read on the control lines at a time, the `ctl` lock), which is the server's
documented behaviour.  SYNTHETIC arrivals (Poisson) and mix; the read time is a linear fit to MEASURED prompt reads on an
RTX 3090 with Qwen4-35B-A3B (docs/bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b: 546 tok 0.287 s, 4,020 tok
1.00 s, 16,058 tok 3.66 s):  read_s = 0.15 + tokens / 4400.
FIFO stands for ADMIT_SHORT_FIRST=0 ("whoever gets the lock first"; CPython's Lock is not strictly FIFO, so this is the
fair approximation of the default).  Run from the repository root:  python -I docs/cloud-experiments/admit_sim.py terminal
(a Python with terminal/requirements.txt installed)
"""
import collections
import heapq
import os
import random
import statistics
import sys
import threading

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "terminal"))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

VNOW = [0.0]
server.time.monotonic = lambda: VNOW[0]          # the module's clock -> the virtual clock


def read_s(tokens):
    return 0.15 + tokens / 4400.0


def engine():
    e = StrataEngine("missing-executable", [], lazy=True)
    e.wait_lens = []
    e.slot_cv = threading.Condition()
    return e


def run(policy, rho, seed, hours=2.0, long_share=0.3):
    rnd = random.Random(seed)
    if policy == "fifo":
        server.ADMIT_SHORT_FIRST, server.ADMIT_MAX_WAIT_S = 0, 30.0
    elif policy == "short-first+aging30":
        server.ADMIT_SHORT_FIRST, server.ADMIT_MAX_WAIT_S = 2048, 30.0
    elif policy == "short-first-no-aging":
        server.ADMIT_SHORT_FIRST, server.ADMIT_MAX_WAIT_S = 2048, 1e12
    elif policy == "short-first+aging120":
        server.ADMIT_SHORT_FIRST, server.ADMIT_MAX_WAIT_S = 2048, 120.0
    elif policy == "hrrn":          # NOT production: highest response ratio next, (wait + read) / read
        server.ADMIT_SHORT_FIRST, server.ADMIT_MAX_WAIT_S = 0, 30.0
    e = engine()
    # mean service time of the mix -> arrival rate for the target utilisation rho
    def draw():
        return rnd.randint(16384, 65536) if rnd.random() < long_share else rnd.randint(200, 1500)
    sample = [draw() for _ in range(20000)]
    mean_s = statistics.fmean(read_s(t) for t in sample)
    lam = rho / mean_s
    rnd = random.Random(seed * 7 + 1)
    t, arrivals = 0.0, []
    while t < hours * 3600:
        t += rnd.expovariate(lam)
        arrivals.append((t, draw()))
    waits = {"short": [], "long": []}
    busy_until, i, queue = 0.0, 0, []
    VNOW[0] = 0.0
    while i < len(arrivals) or e.wait_lens:
        # the next event: an arrival, or the control lines freeing up
        next_arrival = arrivals[i][0] if i < len(arrivals) else float("inf")
        if e.wait_lens and busy_until <= next_arrival:
            VNOW[0] = max(VNOW[0], busy_until)
            if policy == "fifo":
                pick = min(e.wait_lens, key=lambda x: x[1])
            elif policy == "hrrn":
                pick = max(e.wait_lens, key=lambda x: ((VNOW[0] - x[1]) + read_s(x[0])) / read_s(x[0]))
            else:
                pick = e._admit_next()                 # production code decides
            e.wait_lens.remove(pick)
            waits["short" if pick[0] <= 2048 else "long"].append(VNOW[0] - pick[1])
            busy_until = VNOW[0] + read_s(pick[0])
        else:
            VNOW[0] = next_arrival
            e.wait_lens.append([arrivals[i][1], next_arrival, True, None, None])
            i += 1
            if not e.wait_lens[:-1] and busy_until < VNOW[0]:
                busy_until = VNOW[0]
    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
    return {k: (len(v), q(v, 0.5), q(v, 0.95), q(v, 0.99), max(v) if v else float("nan")) for k, v in waits.items()}


if __name__ == "__main__":
    print("policy,rho,class,n,p50_s,p95_s,p99_s,max_s  (median over 3 seeds of each statistic)")
    for rho in (0.5, 0.8, 0.95):
        for policy in ("fifo", "short-first+aging30", "short-first+aging120", "short-first-no-aging", "hrrn"):
            runs = [run(policy, rho, s) for s in (1, 2, 3)]
            for cls in ("short", "long"):
                cols = list(zip(*[r[cls] for r in runs]))
                med = [statistics.median(c) for c in cols]
                print(f"{policy},{rho},{cls},{int(med[0])},{med[1]:.2f},{med[2]:.2f},{med[3]:.2f},{med[4]:.1f}")
