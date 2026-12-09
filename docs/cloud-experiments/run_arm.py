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

Standard library only. `--selftest` runs the whole sequence against the server's mock engine (needs the packages in
terminal/requirements.txt, as the server does).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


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


def stop(proc: subprocess.Popen, wait: float = 60) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        proc.wait()
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def run_arm(a: argparse.Namespace) -> int:
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(a.config, encoding="utf-8"))
    env = dict(os.environ)
    added = dict(kv.split("=", 1) for kv in a.env)
    env.update(added)
    rec = {"arm": a.arm, "config": os.path.abspath(a.config), "config_sha256": sha256(a.config),
           "exe": cfg.get("exe"), "exe_sha256": sha256(cfg.get("exe", "")), "env_added": added,
           "engine": a.engine, "port": a.port, "drivers": []}
    if a.drop_caches:
        rec["drop_caches"] = drop_caches()
        print(f"run_arm: page cache {rec['drop_caches']}", flush=True)
    srv_out = open(os.path.join(a.out, f"{a.arm}-server.out"), "w")
    cmd = [a.python, a.server, "--engine", a.engine, "--port", str(a.port)] + (["--config", a.config] if a.engine == "strata" else [])
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    rec["server_cmd"] = cmd
    rec["t_start"] = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=srv_out, stderr=subprocess.STDOUT, **kw)
    rc = 0
    try:
        rec["t_ready"] = wait_ready(a.port, proc, a.ready_timeout)
        print(f"run_arm: {a.arm}: ready after {rec['t_ready'] - rec['t_start']:.1f} s", flush=True)
        subst = {"base_url": f"http://127.0.0.1:{a.port}", "port": str(a.port), "out": os.path.abspath(a.out), "arm": a.arm}
        for d in a.driver:
            line = d.format(**subst)
            t = time.time()
            print(f"run_arm: {a.arm}: driver: {line}", flush=True)
            r = subprocess.run(line, shell=True, env=env)
            rec["drivers"].append({"cmd": line, "t_start": t, "t_end": time.time(), "rc": r.returncode})
            if r.returncode != 0:
                rc = rc or 4
                print(f"run_arm: {a.arm}: driver exited {r.returncode}", file=sys.stderr, flush=True)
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
    finally:
        stop(proc)
        srv_out.close()
        rec["t_stop"] = time.time()
        rec["server_rc"] = proc.returncode
    log = cfg.get("log")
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
                                stop_on_fail=False, python=python)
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
