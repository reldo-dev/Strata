"""Run one benchmark command and stop it, with every process it started, before the PC runs out of RAM.

    python mem_guard.py --abort-gib 3.5 --csv run.csv -- python tools/ab_engine.py cfg.json base: ...

It wraps the existing harness (ab_engine.py, agent_turns_bench.py, parking_test.py): nothing in them changes. Every
`--every` seconds it reads the available RAM (Linux: MemAvailable in /proc/meminfo; Windows: GlobalMemoryStatusEx's
ullAvailPhys) and writes one CSV row. When the reading stays under `--abort-gib` for `--grace` seconds it stops the
whole process tree: the bench, the server it started and the engine. It never touches a process it did not start, so a
production server on another port keeps running. Exit code: the command's, or 3 when the guard stopped it.

Standard library only. Written for the local validation plan; tested on Linux with a fake meminfo (see --selftest).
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


def stop_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(100):
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def guard(cmd: list[str], abort_gib: float, every: float, grace: float, csv_path: str | None,
          meminfo: str = "/proc/meminfo") -> int:
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    proc = subprocess.Popen(cmd, **kw)
    out = open(csv_path, "w", newline="") if csv_path else None
    w = csv.writer(out) if out else None
    if w:
        w.writerow(["t_s", "available_gib"])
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
                w.writerow([f"{t:.1f}", f"{a:.3f}"])
                out.flush()
            if a < abort_gib:
                low_since = t if low_since is None else low_since
                if t - low_since >= grace:
                    print(f"mem_guard: available RAM {a:.2f} GiB under {abort_gib} GiB for {grace:.0f} s: "
                          f"stopping the run", file=sys.stderr, flush=True)
                    stop_tree(proc)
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
    t = time.time()
    rc = guard([sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"],
               abort_gib=3.0, every=0.1, grace=0.3, csv_path=os.path.join(d, "g.csv"), meminfo=fake)
    assert rc == 3 and time.time() - t < 20, (rc, time.time() - t)
    with open(fake, "w") as f:
        f.write("MemAvailable: 8388608 kB\n")   # 8 GiB: the command finishes on its own
    rc = guard([sys.executable, "-c", "raise SystemExit(7)"], abort_gib=3.0, every=0.1, grace=0.3, csv_path=None, meminfo=fake)
    assert rc == 7, rc
    print("mem_guard selftest: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abort-gib", type=float, default=3.5)
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--grace", type=float, default=2.0)
    ap.add_argument("--csv")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("give the command after --")
    return guard(cmd, a.abort_gib, a.every, a.grace, a.csv)


if __name__ == "__main__":
    sys.exit(main())
