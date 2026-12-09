"""Run one benchmark command and stop it, with every process it started, before the PC runs out of RAM.

    python mem_guard.py --abort-gib 3.5 --csv run.csv -- python tools/ab_engine.py cfg.json base: ...

It wraps the existing harness (ab_engine.py, agent_turns_bench.py, parking_test.py): nothing in them changes. Every
`--every` seconds it reads the available RAM (Linux: MemAvailable in /proc/meminfo; Windows: GlobalMemoryStatusEx's
ullAvailPhys) and writes one CSV row. When the reading stays under `--abort-gib` for `--grace` seconds it stops the
whole process tree: the bench, the server it started and the engine. It never touches a process it did not start, so a
production server on another port keeps running. Exit code: the command's, or 3 when the guard stopped it.

On Linux each row also records what the process tree holds, from /proc (summed over the command and every process it
started): RssAnon, RssFile (mapped files: the GGUF pages a prompt reads), RssShmem, VmLck and VmPin, the bytes it read
from and wrote to storage (/proc/PID/io read_bytes and write_bytes, physical I/O, not page-cache hits), and the system's
Cached, Dirty and swap in use. That stands in for the Windows samplers of a harness (typeperf, a working-set walk) on Linux. A
cudaHostAlloc buffer is counted in RssAnon or RssShmem, depending on the driver; VmLck/VmPin show whether it is locked.
On Windows those columns stay empty.

Standard library only. Written for the local validation plan; tested on Linux with a fake meminfo and a real child that
allocates and writes (see --selftest).
"""
from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys
import time


def available_gib(meminfo: str = "/proc/meminfo") -> float:
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise OSError("GlobalMemoryStatusEx failed")
        return m.ullAvailPhys / 2**30
    with open(meminfo) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    raise OSError(f"no MemAvailable in {meminfo}")


TREE_KEYS = ("RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin")
COLUMNS = ["t_s", "available_gib", "cached_gib", "dirty_mib", "tree_procs"] + \
          ["tree_" + k.lower() + "_mib" for k in TREE_KEYS] + ["tree_read_mib", "tree_write_mib", "swap_used_mib"]


def _descendants(root: int) -> list[int]:
    """root and every live process below it, from the PPid lines in /proc."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def tree_sample(root: int, meminfo: str = "/proc/meminfo") -> dict:
    """The tree's memory and I/O, and the system's Cached and Dirty (Linux only; {} elsewhere)."""
    if not os.path.isdir("/proc/self"):
        return {}
    r = {k: 0 for k in TREE_KEYS}
    r.update(read=0, write=0, procs=0)
    for pid in _descendants(root):
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    if k in TREE_KEYS:
                        r[k] += int(v.split()[0])          # kB
            with open(f"/proc/{pid}/io") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    if k == "read_bytes":
                        r["read"] += int(v)
                    elif k == "write_bytes":
                        r["write"] += int(v)
            r["procs"] += 1
        except (OSError, ValueError):
            continue
    try:
        with open(meminfo) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("Cached", "Dirty", "SwapTotal", "SwapFree"):
                    r[k] = int(v.split()[0])
    except OSError:
        pass
    return r


def _row(t: float, a: float, s: dict) -> list[str]:
    if not s:
        return [f"{t:.1f}", f"{a:.3f}"] + [""] * (len(COLUMNS) - 2)
    return [f"{t:.1f}", f"{a:.3f}", f"{s.get('Cached', 0) / 2**20:.3f}", f"{s.get('Dirty', 0) / 1024:.1f}",
            str(s["procs"])] + [f"{s[k] / 1024:.1f}" for k in TREE_KEYS] + \
           [f"{s['read'] / 2**20:.1f}", f"{s['write'] / 2**20:.1f}",
            f"{(s.get('SwapTotal', 0) - s.get('SwapFree', 0)) / 1024:.1f}"]


def _start_time(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def tree_snapshot(root: int) -> list[tuple[int, str]]:
    """root and everything below it, as (pid, start time), so a later signal never hits a reused PID.

    It follows the parent links, not the process group: the server starts the engine in a process group of its own
    (serve/lifeline.py, role "engine"), so a killpg on the server's group alone would leave the engine and its RAM
    behind."""
    if not os.path.isdir("/proc/self"):
        return []
    return [(p, st) for p in _descendants(root) if (st := _start_time(p)) is not None]


def alive(snap: list[tuple[int, str]]) -> list[tuple[int, str]]:
    return [(p, st) for p, st in snap if _start_time(p) == st]


def _signal_all(snap: list[tuple[int, str]], sig: int) -> None:
    for p, _ in alive(snap):
        try:
            os.kill(p, sig)
        except (ProcessLookupError, PermissionError):
            pass


def stop_tree(proc: subprocess.Popen, grace: float = 15.0, term_all: bool = True) -> list[tuple[int, str]]:
    """Stop proc and every process below it: SIGTERM to its group (and, with term_all, to each process below it), up to
    `grace` seconds, then SIGKILL to whatever is left. term_all=False leaves the engine to the server, which ends it the
    clean way on SIGTERM; the guard uses term_all=True because memory is running out. Returns what was still alive
    after the SIGKILL (normally nothing)."""
    if sys.platform == "win32":
        if proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        return []
    snap = tree_snapshot(proc.pid)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    if term_all:
        _signal_all(snap, signal.SIGTERM)
    t = time.time()
    while time.time() - t < grace:
        proc.poll()
        snap = list({*snap, *tree_snapshot(proc.pid)}) if proc.returncode is None else snap
        if not alive(snap):
            break
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    _signal_all(snap, signal.SIGKILL)
    for _ in range(50):
        proc.poll()
        if not alive(snap):
            break
        time.sleep(0.1)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        pass
    return alive(snap)


def guard(cmd: list[str], abort_gib: float, every: float, grace: float, csv_path: str | None,
          meminfo: str = "/proc/meminfo") -> int:
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    proc = subprocess.Popen(cmd, **kw)
    out = open(csv_path, "w", newline="") if csv_path else None
    w = csv.writer(out) if out else None
    if w:
        w.writerow(COLUMNS)
    t0 = time.time()
    low_since = None
    lowest = float("inf")
    stopped = False
    try:
        while proc.poll() is None:
            a = available_gib(meminfo)
            lowest = min(lowest, a)
            t = time.time() - t0
            if w:
                w.writerow(_row(t, a, tree_sample(proc.pid, meminfo) if sys.platform != "win32" else {}))
                out.flush()
            if a < abort_gib:
                low_since = t if low_since is None else low_since
                if t - low_since >= grace:
                    print(f"mem_guard: available RAM {a:.2f} GiB under {abort_gib} GiB for {grace:.0f} s: "
                          f"stopping the run", file=sys.stderr, flush=True)
                    left = stop_tree(proc)
                    if left:
                        print(f"mem_guard: still alive after SIGKILL: {[p for p, _ in left]}", file=sys.stderr, flush=True)
                    stopped = True
                    break
            else:
                low_since = None
            time.sleep(every)
    except KeyboardInterrupt:
        stop_tree(proc)
        raise
    finally:
        if out:
            out.close()
    rc = proc.wait()
    print(f"mem_guard: lowest available RAM {lowest:.2f} GiB", file=sys.stderr, flush=True)
    return 3 if stopped else rc


def selftest() -> int:
    import tempfile
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "meminfo")
    with open(fake, "w") as f:
        f.write("MemTotal: 33554432 kB\nMemAvailable: 2097152 kB\n")   # 2 GiB
    assert abs(available_gib(fake) - 2.0) < 1e-9
    # a child that would run 60 s and starts a grandchild: both must be gone after the stop
    # The grandchild starts a session of its own (as the server does for the engine) and ignores SIGTERM: the guard
    # must still find it by its parent link and kill it.
    t = time.time()
    mark = os.path.join(d, "gc.pid")
    gc = ("import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
          f"open({mark!r},'w').write(str(os.getpid())); time.sleep(60)")
    rc = guard([sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',sys.argv[1]], "
                "start_new_session=True); time.sleep(60)", gc],
               abort_gib=3.0, every=0.1, grace=0.3, csv_path=os.path.join(d, "g.csv"), meminfo=fake)
    assert rc == 3 and time.time() - t < 40, (rc, time.time() - t)
    if sys.platform == "linux":
        gpid = int(open(mark).read())
        assert not os.path.exists(f"/proc/{gpid}") or open(f"/proc/{gpid}/stat").read().split()[2] == "Z", "grandchild left"
    with open(fake, "w") as f:
        f.write("MemAvailable: 8388608 kB\n")   # 8 GiB: the command finishes on its own
    rc = guard([sys.executable, "-c", "raise SystemExit(7)"], abort_gib=3.0, every=0.1, grace=0.3, csv_path=None, meminfo=fake)
    assert rc == 7, rc
    # a real child that holds 256 MiB of anonymous memory and writes 64 MiB to a file: the tree columns must see both
    with open(fake, "w") as f:
        f.write("MemAvailable: 8388608 kB\nCached: 1048576 kB\nDirty: 2048 kB\nSwapTotal: 4194304 kB\nSwapFree: 4190208 kB\n")
    blob = os.path.join(d, "blob")
    code = ("import os,time; b=bytearray(256<<20); b[::4096]=b'x'*(len(b)//4096); "
            f"f=open({blob!r},'wb'); f.write(os.urandom(64<<20)); f.flush(); os.fsync(f.fileno()); f.close(); time.sleep(2)")
    g = os.path.join(d, "g2.csv")
    rc = guard([sys.executable, "-c", code], abort_gib=3.0, every=0.2, grace=0.3, csv_path=g, meminfo=fake)
    assert rc == 0, rc
    rows = list(csv.DictReader(open(g)))
    assert rows and list(rows[0].keys()) == COLUMNS
    if sys.platform != "win32":
        anon = max(float(r["tree_rssanon_mib"] or 0) for r in rows)
        wrote = max(float(r["tree_write_mib"] or 0) for r in rows)
        assert anon >= 200, anon
        assert wrote >= 60 or os.environ.get("MEM_GUARD_NO_IO_ACCT"), wrote   # 0 where the kernel keeps no task I/O accounting
        assert rows[0]["cached_gib"] == "1.000" and rows[0]["dirty_mib"] == "2.0" and rows[0]["swap_used_mib"] == "4.0"
        print(f"mem_guard selftest: tree peak RssAnon {anon:.0f} MiB, written {wrote:.0f} MiB")
    print("mem_guard selftest: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abort-gib", type=float, default=3.5)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--grace", type=float, default=2.0)
    ap.add_argument("--csv")
    ap.add_argument("--meminfo", default="/proc/meminfo", help="read the available RAM from this file (a dry run uses a fake one)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("give the command after --")
    return guard(cmd, a.abort_gib, a.every, a.grace, a.csv, a.meminfo)


if __name__ == "__main__":
    sys.exit(main())
