"""A fake engine for the --kv-pool server tests (serve/test_kv_pool_serve.py).  No GPU: a Python script that speaks the
engine's serve protocol (GEN / BGEN / BT / BDONE / BADM / BSTOP / STOP) as serve/test_parallel.py's FAKE_BATCH does, plus
the pool's lines from engine/src/program/generate.cpp on the --kv-pool branch:

- `INFO ... kv_pool=1` and `READY <ctx> stop hold holdb kvpool` (the server's kv_pool and kv_pool_active);
- `ERR BGEN: kvpool full (...)` / `ERR GEN: kvpool full (...)` at admission when the shared budget has no room;
- `ERR kvpool budget exceeded (...)` when a prompt can never fit;
- `BDONE <slot> <n> preempt <ms>` (decode-time preemption), `BDONE <slot> <n> kvpool_full <ms>` (a slot alone exceeds the
  budget), `BDONE <slot> <n> kvpool_overflow <ms>` and `ERR kvpool resident VRAM overflow (...)`;
- `BFREE <slot>` and `FREE` from the server (no answer line, as the engine).

The pool is a token budget shared by owner 0 (the solo path) and owners 1..N (the slots), in slabs of SLAB tokens.  A
finished slot keeps its slabs (a cached slot) until an admission reclaims it or the server sends BFREE.

Prompts.  A structured prompt starts with MARK, then <seed> <reply length L> <flags> <arg>; its reply is
reply_of(seed, L): L distinct tokens and EOS, so a prompt that ends with part of the reply (a request continued after a
preemption or a hand-back to the solo path: the server sends ids + out) continues it exactly where it stopped.  Any other
prompt is bytes (ByteTokenizer, the HTTP tests): its reply is b"ok, done." and 257, or a longer one for b"LONGREPLY".

Every protocol event the tests check goes to the --log file, one line each.  A line that starts with VIOLATION is a
server message the engine would refuse or that breaks the protocol (a BGEN for a slot that is still active, a BFREE for an
active slot, a continuation that does not match the reply)."""

MARK = 9000
EOS = 248046            # <|im_end|> in the server's default EOS_IDS
BYTE_EOS = 257          # ByteTokenizer's <|im_end|>

# flags (the prompt's 4th token)
OVERFLOW = 1            # BDONE kvpool_overflow once the slot has produced 2 tokens (once per seed)
ADMIT_OVERFLOW = 2      # ERR kvpool resident VRAM overflow at admission (once per seed)
RACE = 4                # at admission, when it does not fit: the other active slots end first (BDONE), then the ERR
ALWAYS_FULL = 8         # every admission of this prompt: ERR <BGEN|GEN>: kvpool full
PREEMPT_N = 16          # preempt this request's slot after its first slot token, <arg> times in all
SOLO_FULL = 32          # a GEN of this prompt: ERR GEN: kvpool full (once per seed)
ALONE_FULL = 64         # BDONE kvpool_full once the slot has produced 3 tokens
BUDGET_EXCEEDED = 128   # ERR kvpool budget exceeded at admission
SOLO_OVERFLOW = 256     # a GEN of this prompt: 2 tokens, then ERR kvpool resident VRAM overflow (once per seed)


def reply_of(seed: int, length: int) -> list[int]:
    base = 100000 + seed * 2000
    return [base + i for i in range(length)] + [EOS]


def structured(seed: int, length: int, n: int, flags: int = 0, arg: int = 0) -> list[int]:
    """A prompt of n tokens (n >= 5) whose reply is reply_of(seed, length)."""
    head = [MARK, seed, length, flags, arg]
    return head + [1 + (seed * 31 + i * 7) % 997 for i in range(max(0, n - len(head)))]


SCRIPT = r'''import queue, random, sys, threading, time
MARK, EOS, BYTE_EOS = %(MARK)d, %(EOS)d, %(BYTE_EOS)d
OVERFLOW, ADMIT_OVERFLOW, RACE, ALWAYS_FULL, PREEMPT_N, SOLO_FULL, ALONE_FULL, BUDGET_EXCEEDED, SOLO_OVERFLOW = %(FLAGS)s
args = sys.argv[1:]
def opt(name, default, cast=str):
    return cast(args[args.index(name) + 1]) if name in args else default
SLOTS = opt("--batch", 0, int)
BUDGET = opt("--fake-budget", 4096, int)
SLAB = opt("--fake-slab", 64, int)
STEP = opt("--fake-step", 0.01, float)
CTX = opt("--max-context", 65536, int)
P_PREEMPT = opt("--fake-p-preempt", 0.0, float)
P_FULL = opt("--fake-p-full", 0.0, float)
rng = random.Random(opt("--fake-seed", 0, int))
CH = 64
LOG = open(args[args.index("--log") + 1], "a") if "--log" in args else None
def log(s):
    if LOG:
        LOG.write(s + "\n"); LOG.flush()
def out(s):
    print(s, flush=True)

lines, stop = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "STOP":
            stop.set()
            log("STOP")
        else:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()

info = "INFO engine=0.1.74"
if SLOTS >= 2:
    info += f" batch_slots={SLOTS}"
if "--fake-no-info-kvpool" not in args:
    info += f" kv_pool=1 kv_pool_tokens={BUDGET}"
if "--fake-slotcache" in args:
    info += " slot_cache=1"
out(info)
out(f"READY {CTX} stop hold holdb" + ("" if "--fake-no-ready-kvpool" in args else " kvpool"))

alloc = {}        # owner (0 = solo, b + 1 = slot b) -> tokens of slabs mapped
act = {}          # slot -> state of its request
fired = set()
preempted = {}    # seed -> how often PREEMPT_N preempted it

def slabs(n):
    return -(-n // SLAB) * SLAB
def used():
    return sum(alloc.values())
def reclaim_idle(keep):
    for o in sorted(alloc):
        if o != keep and alloc[o] > 0 and (o == 0 or (o - 1) not in act):
            log(f"RECLAIM {o}")
            del alloc[o]
            return True
    return False
def ensure(owner, need):
    want = slabs(need)
    have = alloc.get(owner, 0)
    if want <= have:
        return True
    while used() + want - have > BUDGET:
        if not reclaim_idle(owner):
            return False
    alloc[owner] = want
    return True
def release(owner):
    alloc.pop(owner, None)

def parse(ids):
    """-> (reply, how much of it the prompt already ends with, seed, flags, arg)"""
    if ids and ids[0] == MARK and len(ids) >= 5:
        seed, L, flags, arg = ids[1], ids[2], ids[3], ids[4]
        R = [100000 + seed * 2000 + i for i in range(L)] + [EOS]
        k = 0
        v = ids[-1]
        if v == EOS:
            log(f"VIOLATION prompt-ends-with-eos seed={seed}")
        j = v - (100000 + seed * 2000)
        if 0 <= j < L:
            k = j + 1
            if ids[-k:] != R[:k] or len(ids) < 5 + k:
                log(f"VIOLATION bad-continuation seed={seed} k={k}")
                k = 0
        return R, k, seed, flags, arg
    pb = bytes(int(x) & 255 for x in ids)
    flags = 0
    for word, bit in ((b"KVOVERFLOW", OVERFLOW), (b"KVADMITOVF", ADMIT_OVERFLOW), (b"KVSOLOOVF", SOLO_OVERFLOW),
                      (b"KVSOLOFULL", SOLO_FULL), (b"KVALONEFULL", ALONE_FULL), (b"KVALWAYSFULL", ALWAYS_FULL)):
        if word in pb:
            flags |= bit
    long_one = b"LONGREPLY" in pb
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [BYTE_EOS]
    k = max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
    return R, k, -1 - (sum(pb) %% 100000), flags, 0

def once(seed, flag):
    if (seed, flag) in fired:
        return False
    fired.add((seed, flag))
    return True

def bdone(b, fin):
    s = act.pop(b)
    out(f"BDONE {b} {s['produced']} {fin} 1.0")
    log(f"BDONE {b} {fin} seed={s['seed']} produced={s['produced']}")
    if fin in ("preempt", "kvpool_full", "kvpool_overflow"):
        release(b + 1)

def preempt_for(b):
    """slot b cannot grow: the cheapest other slot (the smallest position) goes, or b itself when it is cheaper"""
    victim = min(act, key=lambda u: (act[u]["pos"], -u))
    log(f"PREEMPT {victim} for {b}")
    bdone(victim, "preempt")
    return victim

def window():
    for b in sorted(act):
        if b not in act:
            continue
        s = act[b]
        if s["flags"] & OVERFLOW and s["produced"] >= 2 and once(s["seed"], OVERFLOW):
            bdone(b, "kvpool_overflow"); continue
        if s["flags"] & ALONE_FULL and s["produced"] >= 3:
            bdone(b, "kvpool_full"); continue
        if s["flags"] & PREEMPT_N and s["produced"] >= 1 and s["produced"] > s["at_admit"] and preempted.get(s["seed"], 0) < s["arg"]:
            preempted[s["seed"]] = preempted.get(s["seed"], 0) + 1
            log(f"PREEMPT {b} forced")
            bdone(b, "preempt"); continue
        if P_PREEMPT and len(act) >= 2 and rng.random() < P_PREEMPT:
            v = rng.choice(sorted(act))
            log(f"PREEMPT {v} random")
            bdone(v, "preempt")
            if v == b:
                continue
        ok = True
        while not ensure(b + 1, min(CTX, s["pos"] + 2)):
            if len(act) <= 1:
                bdone(b, "kvpool_full"); ok = False; break
            if preempt_for(b) == b:
                ok = False; break
        if not ok:
            continue
        t = s["R"][s["k"]] if s["k"] < len(s["R"]) else s["R"][-1]
        s["k"] += 1; s["produced"] += 1; s["pos"] += 1
        out(f"BT {b} {t}")
        if t in (EOS, BYTE_EOS) or s["stop"] or s["produced"] >= s["max_new"]:
            bdone(b, "stop" if t in (EOS, BYTE_EOS) else "cancel" if s["stop"] else "length")

def read_prompt(n, slot):
    """the prompt read: a chunk at a time, the slots decoding between chunks; False when a STOP ended it"""
    for q in range(CH, n - 1, CH):
        time.sleep(STEP / 2)
        out(f"PP {q} {n} 1 1")
        held = []
        while True:
            try:
                l2 = lines.get_nowait()
            except queue.Empty:
                break
            if l2 is not None and l2.startswith("BSTOP "):
                b2 = int(l2.split()[1])
                if b2 in act:
                    act[b2]["stop"] = True
            elif l2 is not None and l2.startswith("BYIELD "):
                pass
            else:
                held.append(l2)
        for l2 in held:
            lines.put(l2)
        if stop.is_set():
            return False
        if act:
            window()
    return True

while True:
    try:
        line = lines.get(timeout=STEP if act else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if not line:
        window()
        continue
    if line.startswith("BYIELD "):
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        log(f"BSTOP {b}")
        if b in act:
            act[b]["stop"] = True
            act[b]["max_new"] = 0
        continue
    if line.startswith("BFREE "):
        b = int(line.split()[1])
        if b in act:
            log(f"VIOLATION BFREE-active {b}")
        else:
            log(f"BFREE {b}")
            release(b + 1)
        continue
    if line == "FREE":
        log("FREE")
        release(0)
        continue
    if line == "KSTAT":
        out(f"KSTAT {used() // SLAB} {BUDGET // SLAB} 0 0 0 0 0")
        continue
    if line.startswith(("GEN ", "BGEN ")):
        f = line.split()
        slot = int(f[1]) if f[0] == "BGEN" else None
        left = int(f[2] if f[0] == "BGEN" else f[1])
        keys = dict(k.split("=", 1) for k in f[2 if slot is None else 3:-1] if "=" in k)
        ids = [int(x) for x in f[-1].split(",")]
        n = len(ids)
        R, k, seed, flags, arg = parse(ids)
        pre = int(keys.get("preempts", 0))
        log(f"{f[0]} {slot} n={n} seed={seed} k={k} left={left} preempts={pre} used={used()}")
        if slot is not None and (slot in act or not 0 <= slot < SLOTS):
            log(f"VIOLATION BGEN-active {slot}")
            out(f"ERR BGEN: no such free slot (--batch {SLOTS}) or a bad max_new")
            continue
        what = "BGEN" if slot is not None else "GEN"
        need = min(CTX, n + 16)
        if flags & BUDGET_EXCEEDED or need > BUDGET:
            log(f"ERRBUDGET {slot} seed={seed}")
            out(f"ERR kvpool budget exceeded (need_tokens={need} exceeds pool budget {BUDGET} tokens, slabs_budget={BUDGET // SLAB}, vmm_budget=0)")
            continue
        if flags & ADMIT_OVERFLOW and once(seed, ADMIT_OVERFLOW):
            log(f"ERROVF {slot} seed={seed}")
            out("ERR kvpool resident VRAM overflow (attention aborted rather than returning masked blocks)")
            continue
        if flags & ALWAYS_FULL or (slot is None and flags & SOLO_FULL and once(seed, SOLO_FULL)):
            log(f"ERRFULL {slot} seed={seed} forced")
            out(f"ERR {what}: kvpool full (slabs=0/0 vmm=0/0 need_tokens={need})")
            continue
        release(0)                                   # owner 0's slabs: handed over or dropped at every admission
        if slot is not None:
            release(slot + 1)                        # the admission overwrites what the slot held
        owner = 0 if slot is None else slot + 1
        others = [u for u in act if u != slot]
        full = (P_FULL and others and rng.random() < P_FULL) or not ensure(owner, need)
        if full:
            if flags & RACE and act:                 # a release the engine's check did not see, before the ERR reaches the server:
                u = max(act, key=lambda v: alloc.get(v + 1, 0))   # the slot that holds the most ends now
                s = act[u]
                out(f"BT {u} {EOS if s['R'][-1] == EOS else BYTE_EOS}")
                s["produced"] += 1
                bdone(u, "stop")
                release(u + 1)
                time.sleep(0.3)
            log(f"ERRFULL {slot} seed={seed} used={used()} need={need}")
            out(f"ERR {what}: kvpool full (slabs={used() // SLAB}/{BUDGET // SLAB} vmm=0/0 need_tokens={need})")
            continue
        stop.clear()
        if not read_prompt(n, slot):
            log(f"READSTOP {slot} seed={seed}")
            out(f"DONE 0 {n} 5.0 0.0 cancel 0 0 0")
            if slot is not None:
                out(f"BADM {slot} 0")
            continue
        if slot is not None:
            t = R[k] if k < len(R) else R[-1]
            out(f"T {t}")
            cont = t not in (EOS, BYTE_EOS) and left > 1
            out(f"DONE 1 {n} 5.0 0.0 {'stop' if not cont and t in (EOS, BYTE_EOS) else 'length'} 0 0 0")
            if cont:
                act[slot] = {"R": R, "k": k + 1, "seed": seed, "flags": flags, "arg": arg, "max_new": left,
                             "produced": 1, "at_admit": 1, "pos": n + 1, "stop": False}
            log(f"ADMIT {slot} seed={seed} cont={int(cont)}")
            out(f"BADM {slot} {1 if cont else 0}")
            continue
        # the solo path: owner 0, STOP-aware, the slots (if any) decode between its tokens
        sent, oom = 0, False
        for t in R[k:k + left]:
            if stop.is_set():
                break
            if flags & SOLO_OVERFLOW and sent >= 2 and once(seed, SOLO_OVERFLOW):
                break
            if not ensure(0, n + sent + 2):          # the engine's kvpool_solo_oom: ERR <kvpool full ...>, no DONE
                oom = True
                break
            out(f"T {t}")
            sent += 1
            time.sleep(STEP)
            if act:
                window()
        if flags & SOLO_OVERFLOW and sent == 2 and (seed, SOLO_OVERFLOW) in fired and not stop.is_set():
            release(0)
            log(f"SOLOOVF seed={seed}")
            out("ERR kvpool resident VRAM overflow (attention aborted rather than returning masked blocks)")
            continue
        if oom:
            release(0)
            log(f"SOLOFULL seed={seed} sent={sent}")
            out(f"ERR kvpool full (slabs={used() // SLAB}/{BUDGET // SLAB} vmm=0/0 need_tokens={n + sent + 2})")
            continue
        last = R[k + sent - 1] if sent else None
        fin = "stop" if last in (EOS, BYTE_EOS) else "cancel" if stop.is_set() else "length"
        log(f"SOLODONE seed={seed} sent={sent} fin={fin}")
        out(f"DONE {sent} {n} 5.0 {sent * STEP * 1000:.1f} {fin} 0 0 0")
        continue
    log(f"VIOLATION unknown {line[:30]}")
    out("ERR unknown " + line[:20])
'''


def script_text() -> str:
    flags = ", ".join(str(v) for v in (OVERFLOW, ADMIT_OVERFLOW, RACE, ALWAYS_FULL, PREEMPT_N, SOLO_FULL, ALONE_FULL,
                                       BUDGET_EXCEEDED, SOLO_OVERFLOW))
    return SCRIPT % {"MARK": MARK, "EOS": EOS, "BYTE_EOS": BYTE_EOS, "FLAGS": flags}
