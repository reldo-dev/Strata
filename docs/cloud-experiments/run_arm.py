"""One arm of the validation plan: one engine start, then every workload driver against that same loaded engine.

    python run_arm.py --arm base --config OUT/test-config.json --server SRC/terminal/serve/server.py --out OUT \
        [--env STRATA_RECURRENT_ACCOUNT=1 ...] [--idle 60] [--drop-caches] \
        --driver "python conctest2.py --url {base_url} --out {out}/{arm}-conctest2.jsonl" [--driver "..."]

Run it under mem_guard.py, so the guard's CSV covers the server, the engine and the drivers as one process tree:

    python mem_guard.py --abort-gib 3.0 --csv OUT/base-mem.csv -- python run_arm.py --arm base ...

Steps:
1. With --drop-caches (Linux), `sync` and drop the page cache first, so the first request is cold the way a drained
   restart on the reference computer was. It needs root (it tries `sudo -n`); without it, it says so and goes on.
2. Start `server.py --engine strata --config CONFIG --port PORT` with the extra environment, and wait for /v1/models.
3. Run each --driver in order, unchanged, as a shell command. {base_url}, {port}, {out} and {arm} are replaced first.
   The drivers own their workloads: this script never builds prompts, so conctest2.py's scenario definitions stay as they
   are. A driver that fails is recorded, and the next one still runs unless --stop-on-fail.
4. Stay idle --idle seconds (the reports' "after 60 s idle" reading), then stop the server and the engine.
5. Copy the engine log named by the config ("log") to OUT/ARM-engine.log, run tier_reads.py on it, and write
   OUT/ARM-arm.json: the program and its SHA-256, the config's SHA-256, the environment added, start and ready times,
   each driver's command, start, end and exit code.

Cleanup: the server runs the engine in a process group of its own, so every stop here (the end of the arm, a driver
timeout, SIGTERM from mem_guard) walks the process tree by parent links and ends all of it. A process still alive
afterwards is listed in "left_alive" and the exit code is 7. Exit codes: 0 fine, 3 stopped by a signal (the guard),
4 a driver failed or timed out, 5 the server died during the drivers, 6 the server was never ready, 7 leftovers.

Standard library only. `--selftest` runs the whole sequence against the server's mock engine (needs the packages in
terminal/requirements.txt, as the server does).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem_guard  # noqa: E402  (same folder: the process-tree helpers)


class Stopped(Exception):
    """SIGTERM or SIGINT reached this script (the memory guard stopping the run): unwind, so the finally block still
    stops the server and the engine. Without it the default SIGTERM action ends this script at once and leaves the
    server, which runs in a session of its own, and the engine behind."""


def _on_signal(signum, _frame):
    raise Stopped(f"signal {signum}")


def sha256(p: str) -> str | None:
    if not p or not os.path.isfile(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def drop_caches() -> str:
    if sys.platform != "linux":
        return "skipped: not Linux"
    subprocess.run(["sync"])
    for cmd in (["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], ["sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"]):
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return "dropped"
    return "not dropped: needs root (run `sudo true` first, or drop the caches by hand); the first request may be warm"


def wait_ready(port: int, proc: subprocess.Popen, timeout: float) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with {proc.returncode} before it was ready")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
            return time.time()
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"the server was not ready after {timeout:.0f} s")


def stop(proc: subprocess.Popen, wait: float = 60) -> list[int]:
    """Stop the server, then anything it started that is still alive. The server ends the engine itself on SIGTERM
    (STOP, then QUIT), so it gets `wait` seconds first. Returns the PIDs that survived even SIGKILL."""
    if sys.platform == "win32":
        if proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            proc.wait()
        return []
    return [p for p, _ in mem_guard.stop_tree(proc, grace=wait, term_all=False)]


def spill_dir(cfg: dict) -> str | None:
    args = [str(x) for x in cfg.get("args", [])]
    for i, x in enumerate(args[:-1]):
        if x == "--conversation-spill-dir":
            return args[i + 1]
    return None


PLACEHOLDER_RE = re.compile(r"\{(base_url|port|out|arm)\}")


def fill(line: str, subst: dict) -> str:
    """The placeholders {base_url} {port} {out} {arm}, and nothing else: a driver line may hold JSON or other braces."""
    return PLACEHOLDER_RE.sub(lambda m: subst[m.group(1)], line)


def run_driver(line: str, env: dict, timeout: float | None) -> tuple[int | str, list[int]]:
    """One driver in a session of its own, so a timeout ends it and everything it started."""
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    p = subprocess.Popen(line, shell=True, env=env, **kw)
    try:
        return p.wait(timeout), []
    except subprocess.TimeoutExpired:
        left = stop(p, wait=10)
        return "timeout", left
    except Stopped:
        stop(p, wait=10)
        raise


def run_arm(a: argparse.Namespace) -> int:
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(a.config, encoding="utf-8"))
    env = dict(os.environ)
    added = dict(kv.split("=", 1) for kv in a.env)
    env.update(added)
    rec = {"arm": a.arm, "config": os.path.abspath(a.config), "config_sha256": sha256(a.config),
           "exe": cfg.get("exe"), "exe_sha256": sha256(cfg.get("exe", "")), "env_added": added,
           "engine": a.engine, "port": a.port, "drivers": []}
    log = cfg.get("log")
    if log and os.path.exists(log):
        # an earlier run with the same config appends to the same log: move it aside, so this arm's copy is its own
        old = f"{log}.{time.strftime('%Y%m%d-%H%M%S')}.prev"
        os.replace(log, old)
        rec["log_moved_aside"] = old
    sp = spill_dir(cfg)
    if a.fresh_spill and sp:
        # an arm must not adopt the conversations an earlier arm spilled; only a folder under --out is ever emptied
        out_real = os.path.realpath(a.out)
        if os.path.commonpath([os.path.realpath(sp), out_real]) != out_real:
            raise SystemExit(f"run_arm: --fresh-spill: {sp} is not under {a.out}; refusing to empty it")
        shutil.rmtree(sp, ignore_errors=True)
        os.makedirs(sp, exist_ok=True)
        rec["spill_dir_emptied"] = sp
    if a.drop_caches:
        rec["drop_caches"] = drop_caches()
        print(f"run_arm: page cache {rec['drop_caches']}", flush=True)
    srv_out = open(os.path.join(a.out, f"{a.arm}-server.out"), "w")
    cmd = [a.python, a.server, "--engine", a.engine, "--port", str(a.port)] + (["--config", a.config] if a.engine == "strata" else [])
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    rec["server_cmd"] = cmd
    rec["t_start"] = time.time()
    old_handlers = {}
    if sys.platform != "win32":
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            old_handlers[sig] = signal.signal(sig, _on_signal)
    proc = subprocess.Popen(cmd, env=env, stdout=srv_out, stderr=subprocess.STDOUT, **kw)
    rc = 0
    try:
        rec["t_ready"] = wait_ready(a.port, proc, a.ready_timeout)
        print(f"run_arm: {a.arm}: ready after {rec['t_ready'] - rec['t_start']:.1f} s", flush=True)
        subst = {"base_url": f"http://127.0.0.1:{a.port}", "port": str(a.port), "out": os.path.abspath(a.out), "arm": a.arm}
        for d in a.driver:
            line = fill(d, subst)
            t = time.time()
            print(f"run_arm: {a.arm}: driver: {line}", flush=True)
            drc, dleft = run_driver(line, env, a.driver_timeout)
            rec["drivers"].append({"cmd": line, "t_start": t, "t_end": time.time(), "rc": drc, "left_alive": dleft})
            if drc != 0:
                rc = rc or 4
                print(f"run_arm: {a.arm}: driver {'timed out' if drc == 'timeout' else f'exited {drc}'}", file=sys.stderr, flush=True)
                if a.stop_on_fail:
                    break
            if proc.poll() is not None:
                print(f"run_arm: {a.arm}: the server exited ({proc.returncode}) during the drivers", file=sys.stderr)
                rc = 5
                break
        if proc.poll() is None and a.idle > 0:
            time.sleep(a.idle)
            rec["t_idle_end"] = time.time()
    except RuntimeError as e:
        print(f"run_arm: {a.arm}: {e}", file=sys.stderr)
        rc = 6
    except Stopped as e:
        print(f"run_arm: {a.arm}: stopped by {e}; ending the server and the engine", file=sys.stderr, flush=True)
        rec["stopped_by"] = str(e)
        rc = 3
    finally:
        for sig, h in old_handlers.items():
            signal.signal(sig, signal.SIG_IGN)      # a second signal must not interrupt the cleanup itself
        left = stop(proc, a.stop_wait)
        srv_out.close()
        rec["t_stop"] = time.time()
        rec["server_rc"] = proc.returncode
        rec["left_alive"] = left
        for sig, h in old_handlers.items():
            signal.signal(sig, h)
    if rec["left_alive"]:
        print(f"run_arm: {a.arm}: still alive after the stop: {rec['left_alive']}", file=sys.stderr, flush=True)
        rc = rc or 7
    if log and os.path.isfile(log):
        dst = os.path.join(a.out, f"{a.arm}-engine.log")
        shutil.copyfile(log, dst)
        rec["engine_log"] = dst
        with open(os.path.join(a.out, f"{a.arm}-reads.txt"), "w") as f:
            rec["tier_reads_rc"] = subprocess.run([sys.executable, os.path.join(HERE, "tier_reads.py"), dst], stdout=f).returncode
    with open(os.path.join(a.out, f"{a.arm}-arm.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"run_arm: {a.arm}: wrote {os.path.join(a.out, a.arm + '-arm.json')} (exit {rc})", flush=True)
    return rc


def selftest(python: str) -> int:
    server = os.path.join(HERE, "..", "..", "terminal", "serve", "server.py")
    d = tempfile.mkdtemp(prefix="run-arm-")
    try:
        cfg = os.path.join(d, "test-config.json")
        json.dump({"exe": "none", "args": [], "log": os.path.join(d, "nolog")}, open(cfg, "w"))
        drv1 = f"{python} -c \"import urllib.request,sys; print(urllib.request.urlopen('{{base_url}}/v1/models').read()[:40]); open('{{out}}/{{arm}}-d1.txt','w').write('ok')\""
        drv2 = f"{python} -c \"import sys,os; sys.exit(0 if os.environ.get('ARM_FLAG')=='7' else 9)\""
        ns = argparse.Namespace(arm="mock", config=cfg, server=os.path.abspath(server), out=d, port=8096, engine="mock",
                                env=["ARM_FLAG=7"], driver=[drv1, drv2], idle=1, drop_caches=False, ready_timeout=120,
                                stop_on_fail=False, python=python, driver_timeout=60, stop_wait=10, fresh_spill=False)
        rc = run_arm(ns)
        rec = json.load(open(os.path.join(d, "mock-arm.json")))
        assert rc == 0 and [x["rc"] for x in rec["drivers"]] == [0, 0], (rc, rec["drivers"])
        assert open(os.path.join(d, "mock-d1.txt")).read() == "ok"
        assert rec["t_ready"] >= rec["t_start"] and rec["t_stop"] >= rec["drivers"][-1]["t_end"]
        assert rec["env_added"] == {"ARM_FLAG": "7"} and rec["server_rc"] is not None
        print("run_arm selftest: PASS")
        return 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm")
    ap.add_argument("--config")
    ap.add_argument("--server", help="serve/server.py of the unmodified tree")
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--engine", default="strata", choices=["strata", "mock"])
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE for the server and the engine")
    ap.add_argument("--driver", action="append", default=[], help="a workload command; give it once per workload")
    ap.add_argument("--idle", type=float, default=60)
    ap.add_argument("--drop-caches", action="store_true")
    ap.add_argument("--ready-timeout", type=float, default=1800)
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--driver-timeout", type=float, default=None,
                    help="seconds one driver may run; then it and everything it started are stopped (rc \"timeout\")")
    ap.add_argument("--stop-wait", type=float, default=60, help="seconds the server gets to end the engine before SIGKILL")
    ap.add_argument("--fresh-spill", action="store_true",
                    help="empty the config's --conversation-spill-dir first (only when it lies under --out)")
    ap.add_argument("--python", default=sys.executable, help="the Python that runs server.py")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.python)
    if not (a.arm and a.config and a.server and a.out and a.driver):
        ap.error("give --arm, --config, --server, --out and at least one --driver")
    return run_arm(a)


if __name__ == "__main__":
    sys.exit(main())
