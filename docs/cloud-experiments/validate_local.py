"""The whole local validation in one command: checks first, then every arm of the plan, then one summary.

    python validate_local.py --plan validate-plan.json            # check, run every arm, summarise
    python validate_local.py --plan validate-plan.json --check    # the checks only; nothing starts
    python validate_local.py --plan validate-plan.json --resume   # skip the arms that already finished cleanly
    python validate_local.py --plan validate-plan.json --baseline # the first arm (A1) only; --resume runs the rest
    python validate_local.py --plan validate-plan.json --arms A1,A6   # these arms only (an "optional_arms" one too)
    python validate_local.py --selftest                           # the dry run against the server's mock engine

It only puts together the tools next to it: safe_test_config.py (a test copy of the production config per arm),
run_arm.py (one engine start, every driver against it), mem_guard.py (the RAM guard and the process-tree sampler) and
tier_reads.py (the expert reads in the engine log). It builds no prompts: the drivers named in the plan (conctest2.py)
own the workloads, unchanged.

What it does, in order:
1. Checks (written to OUT/preflight.json). A "fail" stops the run before anything starts:
   - each arm's program is in the build manifest and its SHA-256 matches; `ldd` finds every library; `--geometry` runs;
   - nvidia-smi works, the driver is new enough, no other process uses the GPU, little GPU memory is in use;
   - the port is free and no other `strata` engine runs (stop production first: `strata launch --stop`);
   - the laptop is on mains power (a battery run is slower; --allow-battery to override);
   - the model files and the driver scripts exist; there is room on the disk; swap, CPU governor, platform profile,
     the OS and glibc are recorded; `sudo -n` works when the plan drops the page cache;
   - the benchmark drivers' own arguments, before any model is loaded: each driver line of the plan is checked against
     the driver's `--help` (every --option of the line must be one it lists), then run as written against server.py's
     mock engine for up to `driver_check_s` seconds (default 90). An argument error (exit 2, "usage:", "unrecognized
     arguments", "the following arguments are required") fails the check; a run that was only cut by the time limit is
     fine (its arguments were taken). Its files are kept in OUT/driver-check/.
2. For each arm, in the plan's order:
   - its own folder OUT/arms/ARM with its own test config, log and spill folder (emptied before the start), so no arm
     appends to another's log or adopts the conversations another spilled;
   - wait until the GPU has cooled to `gpu_temp_max_c` and `cooldown_s` has passed since the last arm;
   - check that nothing from an earlier arm is left: no process with an arm folder in its command line, the port free,
     no process on the GPU;
   - run mem_guard -> run_arm with the plan's environment, drivers, timeouts and idle time; sample nvidia-smi every
     second into OUT/arms/ARM/gpu.csv (temperature, clocks, power, memory, throttle reasons);
   - afterwards: kill and record any leftover, record and delete the spill folder, read the expert RAM the engine took;
     an arm with "require_log" (the K/V pool's "strata kv-pool: ON") that never printed it is void (exit 10): its
     feature fell back to the default path, so its numbers would be A1's.
3. The expert RAM budget: by default it is Available RAM minus the headroom when the engine pins it, so it moves with
   whatever else the computer holds. "expert_budget" in the plan (or per arm) decides: "check" (default) records each
   arm's value and flags an arm more than 0.25 GiB from the first arm's; "from:A1" passes A1's value as
   `--resident-budget-gib` (fixed); a number passes that number.
4. OUT/summary.json and OUT/summary.md: one row per arm (exit codes, the guard, lowest Available RAM, peak anonymous
   and locked memory of the process tree, swap, expert reads, GPU temperature and throttling, the expert RAM, times).

Arms. The plan's "arms" run in their order; "optional_arms" run only when --arms names them (A6-orig, the K/V pool as
the pull request has it). --baseline runs the first arm only, so its numbers can be looked at before the other arms run;
--resume then keeps it and runs the rest. An arm that is not run this time keeps its row from OUT/summary.json.

Exit code: 0 every arm that was asked for finished cleanly, 1 a check failed, 2 an arm failed. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mem_guard  # noqa: E402
import run_arm  # noqa: E402
import safe_test_config  # noqa: E402

# CUDA 12.x programs built for real SM89 code (no PTX) run on drivers from 525.60.13 on (minor version compatibility);
# 575.51.03 is the driver that ships with CUDA 12.9, which the bundle's runtime is.
DRIVER_MIN = (525, 60, 13)
DRIVER_SHIPPED = (575, 51, 3)
BUDGET_TOLERANCE_GIB = 0.25
GPU_QUERY = "timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,pstate"


# --------------------------------------------------------------------------------------------------- small helpers

def sha256(p: str) -> str | None:
    if not p or not os.path.isfile(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return -1, f"{type(e).__name__}: {e}"


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                out[k] = int(v.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return out


def port_free(port: int) -> bool:
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def procs_matching(needles: list[str], comm: str | None = None) -> list[dict]:
    """Processes (not this one) whose command line contains one of needles, or whose name is comm."""
    out = []
    me = os.getpid()
    for d in os.listdir("/proc") if os.path.isdir("/proc/self") else []:
        if not d.isdigit() or int(d) == me:
            continue
        try:
            cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            name = open(f"/proc/{d}/comm").read().strip()
        except OSError:
            continue
        if not cmd:
            continue
        if (comm and name == comm) or any(n and n in cmd for n in needles):
            out.append({"pid": int(d), "comm": name, "cmd": cmd[:300]})
    return out


TAG = "STRATA_VALIDATION_TAG"


def procs_tagged(prefix: str) -> list[dict]:
    """Processes (not this one) whose environment has TAG=<a value under prefix>: an arm's server, engine, drivers and
    whatever they started, a daemon that left the tree included."""
    out = []
    me = os.getpid()
    want = f"{TAG}={prefix}".encode()
    for d in os.listdir("/proc") if os.path.isdir("/proc/self") else []:
        if not d.isdigit() or int(d) == me:
            continue
        try:
            env = open(f"/proc/{d}/environ", "rb").read().split(b"\0")
            if not any(e.startswith(want) for e in env):
                continue
            cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            name = open(f"/proc/{d}/comm").read().strip()
        except OSError:
            continue
        out.append({"pid": int(d), "comm": name, "cmd": cmd[:300]})
    return out


def kill_pids(pids: list[int]) -> None:
    import signal
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in pids:
            try:
                os.kill(p, sig)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(3)


def nvsmi(query: str) -> tuple[int, list[list[str]]]:
    rc, out = sh(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"])
    if rc != 0:
        return rc, []
    return 0, [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def gpu_apps() -> list[list[str]]:
    rc, rows = nvsmi("compute-apps=pid,process_name,used_memory")
    return [r for r in rows if r and r[0] not in ("", "No running processes found")] if rc == 0 else []


def gpu_temp() -> float | None:
    rc, rows = nvsmi("gpu=temperature.gpu")
    try:
        return max(float(r[0]) for r in rows) if rc == 0 and rows else None
    except ValueError:
        return None


def cpu_temps() -> dict[str, float]:
    out = {}
    for z in sorted(os.listdir("/sys/class/thermal")) if os.path.isdir("/sys/class/thermal") else []:
        try:
            t = open(f"/sys/class/thermal/{z}/type").read().strip()
            v = int(open(f"/sys/class/thermal/{z}/temp").read()) / 1000
            out[f"{z}:{t}"] = v
        except (OSError, ValueError):
            continue
    return out


def expand(x):
    if isinstance(x, str):
        return os.path.expandvars(os.path.expanduser(x))
    if isinstance(x, list):
        return [expand(v) for v in x]
    if isinstance(x, dict):
        return {k: expand(v) for k, v in x.items()}
    return x


def ver(s: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", s)[:3])


BUDGET_RE = re.compile(r"(?:resident RAM mode|resident RAM): ([\d.]+) GiB of experts in RAM")


def expert_ram_gib(log_path: str | None) -> float | None:
    """The expert RAM copy the engine took, from its log (the first "resident RAM mode: X GiB of experts in RAM")."""
    if not log_path or not os.path.isfile(log_path):
        return None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = BUDGET_RE.search(line)
            if m:
                return float(m.group(1))
    return None


# --------------------------------------------------------------------------------------------------- the plan

def load_plan(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        p = expand(json.load(f))
    p.setdefault("engine", "strata")
    p.setdefault("port", 8090)
    p.setdefault("abort_gib", 3.0)
    p.setdefault("min_free_mib", 4096)
    p.setdefault("idle_s", 60)
    p.setdefault("cooldown_s", 120)
    p.setdefault("gpu_temp_max_c", 50)
    p.setdefault("cooldown_max_s", 1200)
    p.setdefault("ready_timeout_s", 1800)
    p.setdefault("driver_timeout_s", 7200)
    p.setdefault("stop_wait_s", 60)
    p.setdefault("drop_caches", True)
    p.setdefault("min_disk_gib", 40)
    p.setdefault("expert_budget", "check")
    p.setdefault("common_env", {})
    p.setdefault("common_args", "")
    p.setdefault("smoke_driver", True)
    p.setdefault("keep_spill", False)
    p.setdefault("driver_check", True)
    p.setdefault("driver_check_s", 90)
    p.setdefault("optional_arms", [])
    for k in ("out", "prod_config", "manifest", "server", "drivers", "arms"):
        if k not in p:
            raise SystemExit(f"validate_local: the plan has no \"{k}\"")
    names = [a["name"] for a in p["arms"] + p["optional_arms"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"validate_local: arm names repeat: {names}")
    builds = {b: v for b, v in json.load(open(p["manifest"], encoding="utf-8"))["builds"].items()}
    for a in p["arms"] + p["optional_arms"]:
        if a["build"] not in builds:
            raise SystemExit(f"validate_local: arm {a['name']}: build {a['build']!r} is not in the manifest ({sorted(builds)})")
    p["_builds"] = builds
    p["_order"] = list(p["arms"]) + list(p["optional_arms"])
    return p


def select_arms(plan: dict, names: list[str] | None = None, baseline: bool = False) -> dict:
    """The plan with only the arms to run now in "arms" (in the plan's order); "_order" keeps them all."""
    if baseline:
        if names:
            raise SystemExit("validate_local: --baseline runs the first arm only; give it or --arms, not both")
        names = [plan["arms"][0]["name"]]
    if not names:
        return plan
    known = {a["name"] for a in plan["_order"]}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"validate_local: --arms: no arm {unknown} in the plan ({sorted(known)})")
    return dict(plan, arms=[a for a in plan["_order"] if a["name"] in names])


# --------------------------------------------------------------------------------------------------- driver arguments

USAGE_RE = re.compile(r"^usage:|unrecognized arguments|the following arguments are required|error: argument ",
                      re.M | re.I)
OPTION_RE = re.compile(r"(?<![\w-])(--[A-Za-z0-9][\w-]*)")


def script_args(line: str) -> list[str]:
    """The arguments after the driver's .py script (a wrapper's own options before it, `taskset --cpu-list`, are not
    the driver's); the whole line when it names no .py script."""
    try:
        toks = shlex.split(line)
    except ValueError:
        toks = line.split()
    i = next((k for k, t in enumerate(toks) if t.endswith(".py")), None)
    return toks[i + 1:] if i is not None else toks


def driver_options(line: str) -> list[str]:
    """The --options a driver line passes to the driver (the name only: `--out=X` is `--out`)."""
    return [t.split("=", 1)[0] for t in script_args(line) if t.startswith("--") and len(t) > 2]


def driver_help(line: str, timeout: float = 30, tag: str | None = None) -> tuple[int | None, str]:
    """`<interpreter> <script.py> --help` of a driver line: its exit code and text (None: no .py in the line)."""
    try:
        toks = shlex.split(line)
    except ValueError:
        return None, "the line does not parse"
    i = next((k for k, t in enumerate(toks) if t.endswith(".py")), None)
    if i is None:
        return None, "no .py script in the line"
    # in a session of its own, with the tag: a driver without --help that just runs is stopped with all it started
    env = {**os.environ, TAG: tag} if tag else None
    try:
        p = subprocess.Popen(toks[:i + 1] + ["--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=env, start_new_session=True)
    except OSError as e:
        return 1, str(e)
    try:
        out, _ = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        mem_guard.stop_tree(p, grace=5, term_all=True)
        out, rc = f"--help did not end in {timeout:.0f} s", 1
    if tag:
        kill_pids([x["pid"] for x in procs_tagged(tag)])
    return rc, out


def unknown_options(line: str, help_text: str) -> list[str]:
    """The options of the line that the help does not list (argparse takes a unique prefix too: such one is known)."""
    listed = set(OPTION_RE.findall(help_text))
    out = []
    for o in driver_options(line):
        if o in listed:
            continue
        if len([x for x in listed if x.startswith(o)]) == 1:
            continue
        out.append(o)
    return out


def check_drivers(plan: dict, py: str) -> list[dict]:
    """Before any model is loaded: every driver line of the plan against its --help, then run as written against the
    server's mock engine (run_arm.py --engine mock, the same placeholders as an arm: {base_url} {port} {out} {arm})."""
    res: list[dict] = []
    ddir = os.path.join(os.path.abspath(plan["out"]), "driver-check")
    if os.path.isdir(ddir):
        shutil.rmtree(ddir)
    os.makedirs(ddir)
    subst = {"base_url": f"http://127.0.0.1:{plan['port']}", "port": str(plan["port"]), "out": ddir, "arm": "driver-check"}
    for k, d in enumerate(plan["drivers"]):
        line = run_arm.fill(d, subst)
        rc, text = driver_help(line, tag=ddir + os.sep)
        name = f"driver {k + 1} arguments (--help)"
        sub = script_args(line)
        if rc is not None and sub and not sub[0].startswith("-"):
            res.append({"check": name, "status": "warn",
                        "detail": f"a subcommand ({sub[0]}): its options are not in the top --help; only the run below checks them"})
        elif rc is None:
            res.append({"check": name, "status": "warn", "detail": f"{text}: only the run below checks it"})
        elif rc != 0:
            res.append({"check": name, "status": "warn", "detail": f"--help exited {rc}: only the run below checks it"})
        else:
            bad = unknown_options(line, text)
            res.append({"check": name, "status": "fail" if bad else "ok",
                        "detail": f"options the driver does not have: {bad} (its --help: {ddir}/driver-{k + 1}-help.txt)"
                        if bad else driver_options(line)})
        open(os.path.join(ddir, f"driver-{k + 1}-help.txt"), "w").write(text)
    if not port_free(plan["port"]):
        res.append({"check": "driver run against the mock engine", "status": "fail", "detail": f"port {plan['port']} is in use"})
        return res
    cfg = os.path.join(ddir, "mock-config.json")
    json.dump({"exe": "none", "args": [], "log": os.path.join(ddir, "mock-engine.log")}, open(cfg, "w"))
    cmd = [py, os.path.join(HERE, "run_arm.py"), "--arm", "driver-check", "--config", cfg, "--server", plan["server"],
           "--out", ddir, "--port", str(plan["port"]), "--engine", "mock", "--idle", "0", "--ready-timeout", "120",
           "--driver-timeout", str(plan["driver_check_s"]), "--stop-wait", "10", "--python", plan.get("server_python", py)]
    for d in plan["drivers"]:
        cmd += ["--driver", d]
    log = os.path.join(ddir, "driver-check.log")
    t = time.time()
    with open(log, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, TAG: ddir + os.sep}).returncode
    left = procs_tagged(ddir + os.sep)                  # a helper a driver started outside its tree: not into the arms
    if left:
        kill_pids([x["pid"] for x in left])
        res.append({"check": "driver run against the mock engine: left running", "status": "warn",
                    "detail": f"killed {[x['cmd'][:80] for x in left]}: the driver starts processes it does not end, and "
                              "each arm will kill them the same way (exit 7)"})
    text = open(log, encoding="utf-8", errors="replace").read()
    try:
        drivers = json.load(open(os.path.join(ddir, "driver-check-arm.json")))["drivers"]
    except (OSError, ValueError, KeyError):
        drivers = []
    own = {"driver-check.log", "driver-check-arm.json", "driver-check-server.out", "mock-config.json", "mock-engine.log"}
    files = sorted(f for f in os.listdir(ddir) if f not in own and not re.fullmatch(r"driver-\d+-help\.txt", f))
    for k, d in enumerate(drivers):
        name = f"driver {k + 1} run against the mock engine"
        if d["rc"] == 2 or (d["rc"] not in (0, "timeout") and USAGE_RE.search(text)):
            res.append({"check": name, "status": "fail", "detail": f"exit {d['rc']}: an argument error (see {log})"})
        elif d["rc"] in (0, "timeout"):
            res.append({"check": name, "status": "ok", "detail": f"exit {d['rc']} after {d['t_end'] - d['t_start']:.0f} s"})
        else:
            res.append({"check": name, "status": "warn",
                        "detail": f"exit {d['rc']} (not an argument error; the mock engine's replies are not the model's: "
                                  f"see {log})"})
    if len(drivers) != len(plan["drivers"]):
        res.append({"check": "driver run against the mock engine", "status": "fail",
                    "detail": f"run_arm exited {rc} after {time.time() - t:.0f} s with {len(drivers)} of "
                              f"{len(plan['drivers'])} drivers run (see {log})"})
    elif USAGE_RE.search(text) and not any(r["status"] == "fail" for r in res):
        res.append({"check": "driver output", "status": "warn", "detail": f"a usage message was printed (see {log})"})
    res.append({"check": "driver files written against the mock engine", "status": "ok" if files else "warn",
                "detail": files or "none: check the driver's output options"})
    return res


def binary_of(plan: dict, build: str) -> str:
    """The program of a build: the bundle's copy when the plan names a bundle folder, else the manifest's path."""
    b = plan["_builds"][build]
    if plan.get("bundle_dir"):
        return os.path.join(plan["bundle_dir"], build, "strata")
    return b["binary"]


# --------------------------------------------------------------------------------------------------- 1. checks

def preflight(plan: dict, allow_battery: bool = False) -> list[dict]:
    res: list[dict] = []
    mock = plan["engine"] == "mock"

    def add(name: str, status: str, detail) -> None:
        res.append({"check": name, "status": status, "detail": detail})

    # the programs
    seen = set()
    for arm in plan["arms"]:
        b = arm["build"]
        if b in seen:
            continue
        seen.add(b)
        exe, want = binary_of(plan, b), plan["_builds"][b].get("sha256") or plan["_builds"][b].get("binary_sha256")
        got = sha256(exe)
        add(f"binary {b}: SHA-256", "ok" if got and got == want else "fail", {"path": exe, "manifest": want, "file": got})
        if mock:
            add(f"binary {b}: libraries and --geometry", "skip", "mock engine")
            continue
        rc, out = sh(["ldd", exe])
        missing = [l.strip() for l in out.splitlines() if "not found" in l]
        add(f"binary {b}: ldd", "ok" if rc == 0 and not missing else "fail", missing or "every library found")
        rc, out = sh([exe, "--geometry"], timeout=60)
        add(f"binary {b}: --geometry", "ok" if rc == 0 else "fail", out[-300:])
    # the GPU
    if mock:
        add("GPU", "skip", "mock engine")
    else:
        rc, rows = nvsmi("gpu=name,driver_version,memory.total,memory.used")
        if rc != 0 or not rows:
            add("nvidia-smi", "fail", "nvidia-smi did not answer: is the NVIDIA driver installed and loaded?")
        else:
            name, drv, tot, used = rows[0][:4]
            v = ver(drv)
            st = "fail" if v < DRIVER_MIN else "warn" if v < DRIVER_SHIPPED else "ok"
            add("NVIDIA driver", st, f"{name}, driver {drv} (needs >= {'.'.join(map(str, DRIVER_MIN))}; "
                                     f"{'.'.join(map(str, DRIVER_SHIPPED))} or newer matches the bundled CUDA 12.9 runtime)")
            add("GPU memory in use", "ok" if float(used) < 500 else "warn", f"{used} of {tot} MiB")
            apps = gpu_apps()
            add("other GPU processes", "fail" if apps else "ok", apps or "none")
    # production and the port
    eng = procs_matching([], comm="strata") + procs_matching(["serve/server.py", "serve.server"])
    add("other strata engines or servers", "fail" if eng else "ok",
        {"found": eng, "fix": "stop production first (strata launch --stop) so it holds no RAM or VRAM"} if eng else "none")
    add(f"port {plan['port']}", "ok" if port_free(plan["port"]) else "fail", "free" if port_free(plan["port"]) else "in use")
    # power and clocks
    mains = []
    for d in os.listdir("/sys/class/power_supply") if os.path.isdir("/sys/class/power_supply") else []:
        try:
            if open(f"/sys/class/power_supply/{d}/type").read().strip() == "Mains":
                mains.append(open(f"/sys/class/power_supply/{d}/online").read().strip() == "1")
        except OSError:
            continue
    if not mains:
        add("mains power", "skip" if mock else "warn", "no Mains supply in /sys/class/power_supply")
    else:
        on = any(mains)
        add("mains power", "ok" if on else ("warn" if allow_battery or mock else "fail"),
            "on mains" if on else "on battery: plug the charger in (or --allow-battery)")
    govs = set()
    for c in os.listdir("/sys/devices/system/cpu") if os.path.isdir("/sys/devices/system/cpu") else []:
        try:
            govs.add(open(f"/sys/devices/system/cpu/{c}/cpufreq/scaling_governor").read().strip())
        except OSError:
            continue
    add("CPU governor", "ok" if len(govs) <= 1 else "warn", sorted(govs) or "not exposed")
    try:
        prof = open("/sys/firmware/acpi/platform_profile").read().strip()
    except OSError:
        prof = "not exposed"
    add("platform profile", "ok", prof)
    # memory, swap, disk
    m = meminfo()
    avail = m.get("MemAvailable", 0) / 2**20
    add("available RAM", "ok" if avail >= plan["abort_gib"] + 8 else "warn", f"{avail:.1f} GiB")
    sw = (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1024
    add("swap in use", "ok" if sw < 512 else "warn", f"{sw:.0f} MiB of {m.get('SwapTotal', 0) / 1024:.0f} MiB")
    os.makedirs(plan["out"], exist_ok=True)
    free = shutil.disk_usage(plan["out"]).free / 2**30
    add("disk free at OUT", "ok" if free >= plan["min_disk_gib"] else "fail", f"{free:.0f} GiB (wants {plan['min_disk_gib']})")
    if plan["drop_caches"]:
        rc, _ = sh(["sudo", "-n", "true"])
        add("sudo -n (drop the page cache)", "ok" if rc == 0 or os.geteuid() == 0 else "warn",
            "ok" if rc == 0 or os.geteuid() == 0 else "run `sudo -v` first, or the first request of each arm may be warm")
    # inputs
    try:
        prod = json.load(open(plan["prod_config"], encoding="utf-8"))
        add("production config", "ok", plan["prod_config"])
        ggufs = [a for a in map(str, prod.get("args", [])) if a.lower().endswith(".gguf")]
        miss = [g for g in ggufs if not os.path.isfile(g)]
        add("model files", "fail" if miss else "ok", miss or ggufs or "no .gguf in args")
    except (OSError, ValueError) as e:
        add("production config", "fail", str(e))
    scripts = sorted({t for d in plan["drivers"] for t in d.split() if t.endswith(".py") and "{" not in t})
    miss = [s for s in scripts if not os.path.isfile(s)]
    add("driver scripts", "fail" if miss else "ok", miss or scripts)
    add("server.py", "ok" if os.path.isfile(plan["server"]) else "fail", plan["server"])
    for arm in plan["arms"]:
        if arm.get("server") and arm["server"] != plan["server"]:
            add(f"server.py of {arm['name']}", "ok" if os.path.isfile(arm["server"]) else "fail", arm["server"])
    # the system, recorded
    osr = {}
    try:
        for line in open("/etc/os-release"):
            k, _, v = line.strip().partition("=")
            osr[k] = v.strip('"')
    except OSError:
        pass
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    add("system load", "warn" if load1 is not None and load1 > 1.5 else "ok",
        {"load_1min": load1, "cpus": os.cpu_count(),
         "note": "something else is running: close it, or the arms compete with it" if load1 and load1 > 1.5 else ""})
    add("system", "ok", {"os": osr.get("PRETTY_NAME"), "kernel": os.uname().release,
                         "glibc": os.confstr("CS_GNU_LIBC_VERSION") if hasattr(os, "confstr") else None,
                         "python": sys.version.split()[0]})
    return res


# --------------------------------------------------------------------------------------------------- 2. one arm

def wait_cool(plan: dict, last_stop: float | None, mock: bool) -> dict:
    t0 = time.time()
    rec = {"cpu_before": cpu_temps()}
    if last_stop is not None:
        time.sleep(max(0.0, plan["cooldown_s"] - (time.time() - last_stop)))
    if not mock:
        while True:
            t = gpu_temp()
            if t is None or t <= plan["gpu_temp_max_c"] or time.time() - t0 > plan["cooldown_max_s"]:
                rec["gpu_temp_c"] = t
                rec["cooled"] = t is None or t <= plan["gpu_temp_max_c"]
                break
            time.sleep(10)
    rec["waited_s"] = round(time.time() - t0, 1)
    rec["cpu_after"] = cpu_temps()
    return rec


def leftovers(plan: dict, mock: bool) -> dict:
    """Anything an earlier arm left: our processes (an arm folder in the command line), the port, GPU processes."""
    arms_dir = os.path.join(os.path.abspath(plan["out"]), "arms") + os.sep
    ours = procs_tagged(arms_dir)
    return {"processes": ours, "port_free": port_free(plan["port"]), "gpu_apps": [] if mock else gpu_apps()}


def start_gpu_sampler(path: str, mock: bool) -> subprocess.Popen | None:
    if mock or shutil.which("nvidia-smi") is None:
        return None
    q = GPU_QUERY
    rc, helptext = sh(["nvidia-smi", "--help-query-gpu"])
    q += ",clocks_event_reasons.active" if "clocks_event_reasons.active" in helptext else ",clocks_throttle_reasons.active"
    f = open(path, "w")
    f.write(q + "\n")
    f.flush()
    return subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-lms", "1000"],
                            stdout=f, stderr=subprocess.DEVNULL, start_new_session=True)


class Stopped(Exception):
    """SIGTERM or SIGHUP to the runner: the arm under way is stopped and recorded, then the run ends."""


def _on_signal(signum, frame):
    raise Stopped(f"signal {signum}")


def arm_key(plan: dict, arm: dict) -> dict:
    """What decides an arm's result: its settings and the SHA-256 of its program.  A kept row (--resume) must match."""
    return {"spec": {k: v for k, v in arm.items() if k != "name"}, "binary_sha256": sha256(binary_of(plan, arm["build"])),
            "drivers": plan["drivers"], "common_env": plan["common_env"], "common_args": plan["common_args"]}


def run_one(plan: dict, arm: dict, budgets: dict, py: str, extra_meminfo: str | None) -> dict:
    name = arm["name"]
    adir = os.path.join(os.path.abspath(plan["out"]), "arms", name)
    if os.path.isdir(adir):
        shutil.rmtree(adir)
    os.makedirs(adir)
    rec: dict = {"arm": name, "build": arm["build"], "dir": adir}
    exe = binary_of(plan, arm["build"])
    add_args = (plan["common_args"] + " " + arm.get("add_args", "")).split()
    budget = arm.get("expert_budget", plan["expert_budget"])
    if isinstance(budget, (int, float)) and not isinstance(budget, bool):
        add_args += ["--resident-budget-gib", f"{float(budget):.2f}"]
    elif isinstance(budget, str) and budget.startswith("from:"):
        src = budgets.get(budget[5:])                   # that arm's own value, never another's
        if src is None:
            rec["error"] = f"expert_budget {budget}: that arm's expert RAM is not known (did it run and log it?)"
            rec["rc"] = 9
            return rec
        add_args += ["--resident-budget-gib", f"{src:.2f}"]
    rec["expert_budget_rule"] = budget
    prod = json.load(open(plan["prod_config"], encoding="utf-8"))
    cfg, notes = safe_test_config.make_test_config(prod, adir, plan["min_free_mib"], exe=exe, name=name, add_args=add_args)
    cfg_path = os.path.join(adir, f"test-config-{name}.json")
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=1)
    os.makedirs(os.path.join(adir, "spill"), exist_ok=True)
    rec["config_notes"] = notes
    env = {**plan["common_env"], **arm.get("env", {})}
    env = {k: str(v).replace("{armdir}", adir) for k, v in env.items()}
    drivers = list(plan["drivers"])
    if plan["smoke_driver"]:
        drivers.insert(0, f"{shlex.quote(py)} {shlex.quote(os.path.join(HERE, 'plumbing_driver.py'))} --url {{base_url}} "
                          f"--out {{out}}/{{arm}}-plumbing.jsonl")
    rec["key"] = arm_key(plan, arm)
    ra = [py, os.path.join(HERE, "run_arm.py"), "--arm", name, "--config", cfg_path, "--server", arm.get("server", plan["server"]),
          "--out", adir, "--port", str(plan["port"]), "--engine", plan["engine"], "--idle", str(arm.get("idle_s", plan["idle_s"])),
          "--ready-timeout", str(arm.get("ready_timeout_s", plan["ready_timeout_s"])),
          "--driver-timeout", str(arm.get("driver_timeout_s", plan["driver_timeout_s"])),
          "--stop-wait", str(plan["stop_wait_s"]), "--fresh-spill", "--python", plan.get("server_python", py)]
    if plan["drop_caches"] and plan["engine"] != "mock":
        ra.append("--drop-caches")
    for k, v in env.items():
        ra += ["--env", f"{k}={v}"]
    for d in drivers:
        ra += ["--driver", d]
    guard = [py, os.path.join(HERE, "mem_guard.py"), "--abort-gib", str(plan["abort_gib"]), "--csv", os.path.join(adir, "mem.csv")]
    if extra_meminfo:
        guard += ["--meminfo", extra_meminfo]
    cmd = guard + ["--"] + ra
    rec["cmd"] = cmd
    sampler = start_gpu_sampler(os.path.join(adir, "gpu.csv"), plan["engine"] == "mock")
    t = time.time()
    stopped = None
    with open(os.path.join(adir, "orchestration.log"), "w") as lf:
        # a session of its own: Ctrl-C or a closed terminal reaches this runner only, which then stops the arm in order
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, TAG: adir + os.sep},
                             start_new_session=True)
        try:
            rec["rc"] = p.wait()
        except BaseException as e:                      # SIGTERM/SIGHUP (Stopped) or Ctrl-C: stop the arm, then record it
            stopped = e
            mem_guard.stop_tree(p, grace=float(plan["stop_wait_s"]) + 30, term_all=True)
            rec["rc"] = 3
            rec["runner_stopped"] = f"the runner was stopped ({type(e).__name__} {e})"
    rec["wall_s"] = round(time.time() - t, 1)
    if sampler:
        mem_guard.stop_tree(sampler, grace=5)
    # leftovers of this arm (by the tag every process of the arm inherits, or the test config in the command line):
    # killed here, recorded, and the arm counts as failed.  A user's `tail -f` of the arm's log is neither.
    left = procs_tagged(adir + os.sep) + [x for x in procs_matching([cfg_path]) if x["cmd"]]
    left = list({x["pid"]: x for x in left}.values())
    if left:
        kill_pids([p["pid"] for p in left])
        rec["leftovers_killed"] = left
        rec["rc"] = rec["rc"] or 7
    sp = os.path.join(adir, "spill")
    rec["spill_mib"] = round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(sp) for f in fs) / 2**20, 1)
    if not plan["keep_spill"]:
        shutil.rmtree(sp, ignore_errors=True)
    rec["expert_ram_gib"] = expert_ram_gib(os.path.join(adir, f"{name}-engine.log"))
    rec.update(summarise_arm(adir, name))
    # an arm whose feature did not start (no CUDA VMM for the K/V pool, say) falls back quietly: it is void, not a result
    req = arm.get("require_log", [])
    if req:
        text = ""
        for f in (f"{name}-engine.log", f"{name}-server.out"):
            fp = os.path.join(adir, f)
            if os.path.isfile(fp):
                text += open(fp, encoding="utf-8", errors="replace").read()
        missing = [r for r in req if not re.search(r, text)]
        rec["require_log_missing"] = missing
        if missing and rec["rc"] in (0, 4):
            rec["rc"] = 10
            rec["error"] = f"void: the logs never printed {missing}"
    if stopped is not None:
        rec["_stopped"] = stopped
    return rec


def _col(rows: list[dict], k: str, fn):
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get(k) or "nan"))
        except ValueError:
            continue
    vals = [v for v in vals if v == v]
    return round(fn(vals), 2) if vals else None


def summarise_arm(adir: str, name: str) -> dict:
    out: dict = {}
    try:
        a = json.load(open(os.path.join(adir, f"{name}-arm.json"), encoding="utf-8"))
        out["drivers_rc"] = [d["rc"] for d in a.get("drivers", [])]
        out["ready_s"] = round(a["t_ready"] - a["t_start"], 1) if "t_ready" in a else None
        out["exe_sha256"] = a.get("exe_sha256")
        out["stopped_by"] = a.get("stopped_by")
        out["drop_caches"] = a.get("drop_caches")
    except (OSError, ValueError, KeyError):
        out["arm_json"] = "missing"
    try:
        rows = list(csv.DictReader(open(os.path.join(adir, "mem.csv"))))
        out["min_available_gib"] = _col(rows, "available_gib", min)
        out["peak_tree_rssanon_mib"] = _col(rows, "tree_rssanon_mib", max)
        out["peak_tree_vmlck_mib"] = _col(rows, "tree_vmlck_mib", max)
        out["peak_tree_vmpin_mib"] = _col(rows, "tree_vmpin_mib", max)
        out["tree_read_mib"] = _col(rows, "tree_read_mib", max)
        out["peak_swap_used_mib"] = _col(rows, "swap_used_mib", max)
    except OSError:
        pass
    g = os.path.join(adir, "gpu.csv")
    if os.path.isfile(g):
        lines = open(g).read().splitlines()
        hdr = [h.strip() for h in lines[0].split(",")] if lines else []
        rows = [dict(zip(hdr, [c.strip() for c in l.split(",")])) for l in lines[1:]]
        out["gpu_max_temp_c"] = _col(rows, "temperature.gpu", max)
        out["gpu_max_mem_mib"] = _col(rows, "memory.used", max)
        reasons = {r.get("clocks_event_reasons.active") or r.get("clocks_throttle_reasons.active") for r in rows}
        # 0x1 is "GPU idle"; anything else (power cap, thermal) during an arm is worth a look
        out["gpu_throttle_reasons"] = sorted(x for x in reasons if x and x not in ("0x0000000000000000", "0x0000000000000001"))
    rp = os.path.join(adir, f"{name}-reads.txt")
    if os.path.isfile(rp):
        out["tier_reads"] = open(rp).read().strip()[-400:]
    return out


# --------------------------------------------------------------------------------------------------- 3. summary

def write_summary(plan: dict, pre: list[dict], arms: list[dict]) -> None:
    out = plan["out"]
    base = next((a.get("expert_ram_gib") for a in arms if a.get("expert_ram_gib") is not None), None)
    for a in arms:
        e = a.get("expert_ram_gib")
        a["expert_ram_flag"] = (e is not None and base is not None and abs(e - base) > BUDGET_TOLERANCE_GIB
                                and a.get("expert_budget_rule") == "check")
    json.dump({"plan": {k: v for k, v in plan.items() if not k.startswith("_")}, "preflight": pre, "arms": arms},
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1, default=str)
    cols = [("arm", "arm"), ("build", "build"), ("rc", "rc"), ("drivers_rc", "drivers"), ("ready_s", "ready s"),
            ("min_available_gib", "min avail GiB"), ("peak_tree_rssanon_mib", "anon MiB"), ("peak_tree_vmlck_mib", "locked MiB"),
            ("peak_swap_used_mib", "swap MiB"), ("tree_read_mib", "read MiB"), ("expert_ram_gib", "expert RAM GiB"),
            ("gpu_max_temp_c", "GPU max C"), ("gpu_throttle_reasons", "throttle"), ("load_1min_before", "load before"),
            ("wall_s", "wall s")]
    lines = ["# Local validation summary", "", f"Plan: `{plan.get('_path', '')}`. Exit codes: 0 fine, 3 stopped (the memory "
             "guard stopped it, or the runner was stopped), 4 a driver failed or timed out, 5 the server died, 6 never ready, 7 something was left running, "
             "9 not started, 10 void (the arm's feature never started: see require_log).", "", "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for a in arms:
        lines.append("| " + " | ".join("" if a.get(k) is None else str(a.get(k)) for k, _ in cols) + " |")
    notes = [f"- {a['arm']}: {a.get('runner_stopped') or a.get('error')}" for a in arms
             if a.get("runner_stopped") or a.get("error")]
    if notes:
        lines += ["", "Why some arms did not finish:", ""] + notes
    flagged = [a["arm"] for a in arms if a.get("expert_ram_flag")]
    if flagged:
        lines += ["", f"Expert RAM differs by more than {BUDGET_TOLERANCE_GIB} GiB from the first arm in: {', '.join(flagged)}. "
                  "Compare their speed with care, or rerun with \"expert_budget\": \"from:A1\"."]
    bad = [p for p in pre if p["status"] in ("warn", "fail")]
    if bad:
        lines += ["", "Checks that were not clean:", ""] + [f"- {p['check']}: {p['status']}: {p['detail']}" for p in bad]
    lines += ["", "The drivers' own results (conctest2's files) are in each arm's folder, OUT/arms/ARM/."]
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def validate(plan: dict, check_only: bool = False, resume: bool = False, allow_battery: bool = False,
             force: bool = False, py: str = sys.executable, meminfo_override: dict | None = None) -> int:
    os.makedirs(plan["out"], exist_ok=True)
    pre = preflight(plan, allow_battery)
    if plan["driver_check"] and not [p for p in pre if p["status"] == "fail" and p["check"] in ("driver scripts", "server.py")]:
        print("validate_local: checking the drivers' arguments against the mock engine (no model is loaded)", flush=True)
        pre += check_drivers(plan, py)
    json.dump(pre, open(os.path.join(plan["out"], "preflight.json"), "w"), indent=1, default=str)
    for p in pre:
        print(f"  [{p['status']:4}] {p['check']}: {p['detail'] if p['status'] != 'ok' else ''}"[:200], flush=True)
    failed = [p for p in pre if p["status"] == "fail"]
    if failed and not force:
        print(f"validate_local: {len(failed)} check(s) failed; nothing was started (see {plan['out']}/preflight.json)")
        return 1
    if check_only:
        return 0
    prev_all = {}
    sp = os.path.join(plan["out"], "summary.json")
    if os.path.isfile(sp):
        prev_all = {a["arm"]: a for a in json.load(open(sp)).get("arms", [])}
    prev = {k: a for k, a in prev_all.items() if a.get("rc") == 0} if resume else {}
    selected = {a["name"] for a in plan["arms"]}
    order = plan.get("_order", plan["arms"])
    arms_out, last_stop = [], None
    mock = plan["engine"] == "mock"

    def rows() -> list[dict]:
        """This run's rows, and the earlier rows of the arms it did not reach or was not asked for, in the plan's order."""
        have = {a["arm"] for a in arms_out}
        extra = {n: r for n, r in prev_all.items() if n not in have}
        by = {a["arm"]: a for a in arms_out}
        return [by.get(a["name"]) or extra[a["name"]] for a in order if a["name"] in by or a["name"] in extra]

    def budgets() -> dict:
        return {r["arm"]: r["expert_ram_gib"] for r in rows() if r.get("expert_ram_gib") is not None}

    old = {}
    if sys.platform != "win32":
        for sig in (signal.SIGTERM, signal.SIGHUP):
            old[sig] = signal.signal(sig, _on_signal)
    try:
        return _run_arms(plan, pre, py, meminfo_override, order, selected, prev, prev_all, arms_out, rows, budgets, mock)
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


def _run_arms(plan, pre, py, meminfo_override, order, selected, prev, prev_all, arms_out, rows, budgets, mock) -> int:
    last_stop = None
    for arm in order:
        name = arm["name"]
        if name not in selected:
            continue                                    # its earlier row, if any, stays in the summary (rows())
        if name in prev and prev[name].get("key") == arm_key(plan, arm):
            print(f"validate_local: {name}: done before, kept (--resume)", flush=True)
            arms_out.append(prev[name])
            continue
        if name in prev:
            print(f"validate_local: {name}: done before with another program or other settings: run again", flush=True)
        cool = wait_cool(plan, last_stop, mock)
        left = leftovers(plan, mock)
        if left["processes"]:
            kill_pids([p["pid"] for p in left["processes"]])
        if left["gpu_apps"] or not left["port_free"]:
            time.sleep(10)
            left = leftovers(plan, mock)
        if left["gpu_apps"] or not left["port_free"]:
            rec = {"arm": name, "build": arm["build"], "rc": 9, "error": "the GPU or the port is still in use", "before": left}
            arms_out.append(rec)
            print(f"validate_local: {name}: not started: {rec['error']}: {left}", flush=True)
            write_summary(plan, pre, rows())
            break
        print(f"validate_local: {name}: starting ({arm['build']})", flush=True)
        mi = (meminfo_override or {}).get(name)
        rec = run_one(plan, arm, budgets(), py, mi)
        stopped = rec.pop("_stopped", None)
        rec["cooldown"] = cool
        rec["load_1min_before"] = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
        rec["before"] = left
        rec["meminfo_before"] = {k: meminfo().get(k) for k in ("MemAvailable", "SwapTotal", "SwapFree", "Cached")}
        arms_out.append(rec)
        last_stop = time.time()
        print(f"validate_local: {name}: exit {rec['rc']} in {rec.get('wall_s')} s", flush=True)
        if stopped is not None:
            write_summary(plan, pre, rows())
            print(f"validate_local: stopped ({stopped}); {name} was stopped and recorded; nothing else runs", flush=True)
            return 3
        write_summary(plan, pre, rows())
    print(f"validate_local: summary in {os.path.join(plan['out'], 'summary.md')}")
    done = {a["arm"]: a.get("rc") for a in arms_out}
    return 0 if all(done.get(n) == 0 for n in selected) else 2


# --------------------------------------------------------------------------------------------------- dry run

FAKE_SERVER = r'''
import os, subprocess, sys, time
mode, mark = os.environ.get("FAKE_MODE", ""), os.environ.get("FAKE_MARK", "")
if mode == "never-ready":
    # an "engine" in a session of its own (as serve/lifeline.py starts it), and a server that never binds
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", mark], start_new_session=True)
    time.sleep(600)
elif mode == "escape":
    # a daemon that leaves the tree altogether (double fork): only the sweep by command line can find it
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            os.execv(sys.executable, [sys.executable, "-c", "import time; time.sleep(600)", mark])
        os._exit(0)
    os.wait()
    os.execv(sys.executable, [sys.executable, os.environ["REAL_SERVER"]] + sys.argv[1:])
'''


def selftest(py: str) -> int:
    """The orchestration against the server's mock engine: a clean arm, a hung driver, a guard trip, a server that is
    never ready, a process that escapes the tree, a checksum mismatch; then: nothing left running, results collected."""
    d = os.path.realpath(tempfile.mkdtemp(prefix="validate-local-"))
    server = os.path.realpath(os.path.join(HERE, "..", "..", "terminal", "serve", "server.py"))
    try:
        bins = {}
        for b in ("base", "exp"):
            os.makedirs(os.path.join(d, "bundle", b))
            p = os.path.join(d, "bundle", b, "strata")
            open(p, "w").write(f"#!/bin/sh\necho fake {b}\n")
            bins[b] = {"binary": p, "sha256": sha256(p)}
        json.dump({"builds": bins}, open(os.path.join(d, "manifest.json"), "w"))
        model = os.path.join(d, "model.gguf")
        open(model, "w").write("x")
        json.dump({"exe": "/prod/strata", "log": os.path.join(d, "prod.log"),
                   "args": ["--model", model, "--conversation-spill-dir", "/prod/spill", "--conversation-spill-persist"]},
                  open(os.path.join(d, "prod.json"), "w"))
        fake = os.path.join(d, "fake_server.py")
        open(fake, "w").write(FAKE_SERVER)
        low = os.path.join(d, "meminfo-low")
        open(low, "w").write("MemAvailable: 16777216 kB\n")     # 16 GiB until the driver lowers it
        hang = f"{py} -c \"import time; time.sleep(600)\""
        lower = f"{py} -c \"import time; open('{low}','w').write('MemAvailable: 1048576 kB\\n'); time.sleep(600)\""
        plan = {"_path": "(selftest)", "out": os.path.join(d, "out"), "prod_config": os.path.join(d, "prod.json"),
                "manifest": os.path.join(d, "manifest.json"), "bundle_dir": os.path.join(d, "bundle"), "server": server,
                "engine": "mock", "port": 8097, "idle_s": 0.5, "cooldown_s": 0, "drop_caches": False, "min_disk_gib": 1,
                "ready_timeout_s": 60, "driver_timeout_s": 30, "stop_wait_s": 10, "common_env": {"STRATA_BATCH_DECODE_SHARE": "2.0"},
                "drivers": [f"{py} {os.path.join(HERE, 'plumbing_driver.py')} --url {{base_url}} --out {{out}}/{{arm}}-conc.jsonl"],
                "arms": [{"name": "A1", "build": "base"},
                         {"name": "A2", "build": "exp", "driver_timeout_s": 3, "add_args": "--x 1"},
                         {"name": "A3", "build": "exp"},
                         {"name": "A3v", "build": "exp", "require_log": ["strata kv-pool: ON"]},
                         {"name": "A4", "build": "base", "server": fake, "ready_timeout_s": 4,
                          "env": {"FAKE_MODE": "never-ready", "FAKE_MARK": "{armdir}/engine"}},
                         {"name": "A5", "build": "base", "server": fake,
                          "env": {"FAKE_MODE": "escape", "FAKE_MARK": "{armdir}/daemon", "REAL_SERVER": server}}]}
        # A2 gets the hung driver after the smoke driver, A3 the driver that lowers the fake Available RAM
        p = os.path.join(d, "plan.json")
        json.dump({k: v for k, v in plan.items() if not k.startswith("_")}, open(p, "w"))
        pl = load_plan(p)
        pl["_path"] = p
        per_arm_drivers = {"A2": [hang], "A3": [lower]}
        orig_run_one = globals()["run_one"]

        def run_one_with(plan_, arm, bb, py_, mi):
            if arm["name"] in per_arm_drivers:
                plan_ = dict(plan_, drivers=per_arm_drivers[arm["name"]])
            return orig_run_one(plan_, arm, bb, py_, mi)

        # the drivers' arguments are checked before anything starts: an option the driver does not have, and a driver
        # that ends on an argument error without a --help to read
        t = time.time()
        bad_opt = dict(pl, out=os.path.join(d, "out-badopt"),
                       drivers=[pl["drivers"][0] + " --bogus 1"])
        assert validate(bad_opt, py=py, check_only=True) == 1
        pre = {p["check"]: p for p in json.load(open(os.path.join(bad_opt["out"], "preflight.json")))}
        assert pre["driver 1 arguments (--help)"]["status"] == "fail" and "--bogus" in str(pre["driver 1 arguments (--help)"]["detail"]), pre
        assert not os.path.exists(os.path.join(bad_opt["out"], "arms")), "an arm started after a failed check"
        usage = f"{py} -c \"import sys; print('usage: conc [--url URL]', file=sys.stderr); sys.exit(2)\""
        bad_run = dict(pl, out=os.path.join(d, "out-badrun"), drivers=[usage])
        assert validate(bad_run, py=py, check_only=True) == 1
        pre = {p["check"]: p["status"] for p in json.load(open(os.path.join(bad_run["out"], "preflight.json")))}
        assert pre["driver 1 arguments (--help)"] == "warn" and pre["driver 1 run against the mock engine"] == "fail", pre
        print(f"validate_local selftest: driver argument checks in {time.time() - t:.0f} s")
        globals()["run_one"] = run_one_with
        try:
            t = time.time()
            # force: this container may run other servers' tests; the checks themselves are asserted below
            # --baseline first (A1 only), then --resume runs the rest and keeps A1
            assert validate(select_arms(pl, baseline=True), py=py, force=True) == 0
            s0 = json.load(open(os.path.join(pl["out"], "summary.json")))
            assert [a["arm"] for a in s0["arms"]] == ["A1"], s0["arms"]
            assert not os.path.exists(os.path.join(pl["out"], "arms", "A2"))
            rc = validate(pl, py=py, force=True, resume=True, meminfo_override={"A3": low})
        finally:
            globals()["run_one"] = orig_run_one
        s = json.load(open(os.path.join(pl["out"], "summary.json")))
        arms = {a["arm"]: a for a in s["arms"]}
        got = {k: a["rc"] for k, a in arms.items()}
        print(f"validate_local selftest: exit codes {got} in {time.time() - t:.0f} s")
        assert rc == 2, rc
        assert got == {"A1": 0, "A2": 4, "A3": 3, "A3v": 10, "A4": 6, "A5": 7}, got
        assert arms["A1"]["drivers_rc"] == [0, 0], arms["A1"]
        assert arms["A2"]["drivers_rc"] == [0, "timeout"], arms["A2"]
        assert arms["A3"]["stopped_by"] and arms["A3"]["min_available_gib"] <= 1.0, arms["A3"]
        assert arms["A5"]["leftovers_killed"] and "daemon" in arms["A5"]["leftovers_killed"][0]["cmd"], arms["A5"]
        for a in ("A1", "A2", "A3"):
            c = json.load(open(os.path.join(pl["out"], "arms", a, f"test-config-{a}.json")))
            assert c["exe"] == os.path.join(d, "bundle", arms[a]["build"], "strata"), c["exe"]
            sp = c["args"][c["args"].index("--conversation-spill-dir") + 1]
            assert sp == os.path.join(pl["out"], "arms", a, "spill") and "--conversation-spill-persist" not in c["args"]
            assert not os.path.exists(sp), "the spill folder is deleted after the arm"
        assert json.load(open(os.path.join(pl["out"], "arms", "A2", "test-config-A2.json")))["args"][-2:] == ["--x", "1"]
        rows = [json.loads(l) for l in open(os.path.join(pl["out"], "arms", "A1", "A1-conc.jsonl"))]
        assert len(rows) == 4 and all(r["status"] == 200 and r["chars"] > 0 for r in rows), rows
        assert os.path.isfile(os.path.join(pl["out"], "summary.md"))
        time.sleep(1)
        left = procs_matching([d + os.sep])
        assert not left, f"left running: {left}"
        assert port_free(8097)
        pre = {p["check"]: p["status"] for p in json.load(open(os.path.join(pl["out"], "preflight.json")))}
        assert pre["binary base: SHA-256"] == "ok" and pre["model files"] == "ok" and pre["driver scripts"] == "ok", pre
        assert pre["driver 1 arguments (--help)"] == "ok" and pre["driver 1 run against the mock engine"] == "ok", pre
        assert pre["driver files written against the mock engine"] == "ok", pre
        # an optional arm runs only when named; the other arms keep their rows
        opt = dict(pl, optional_arms=[{"name": "A6-orig", "build": "base"}])
        opt["_order"] = list(opt["arms"]) + opt["optional_arms"]
        assert [a["name"] for a in select_arms(opt)["arms"]] == ["A1", "A2", "A3", "A3v", "A4", "A5"]
        assert [a["name"] for a in select_arms(opt, ["A6-orig", "A1"])["arms"]] == ["A1", "A6-orig"]
        # a changed binary is caught before anything starts
        open(os.path.join(d, "bundle", "exp", "strata"), "a").write("# changed\n")
        assert validate(pl, py=py, check_only=True) == 1
        pre = json.load(open(os.path.join(pl["out"], "preflight.json")))
        assert [p["status"] for p in pre if p["check"] == "binary exp: SHA-256"] == ["fail"]
        # --resume keeps a row only for the same program and settings: A1 (base) is unchanged, A3v (exp) is not
        spec = {a["name"]: a for a in pl["arms"]}
        assert arms["A1"]["key"] == arm_key(pl, spec["A1"]) and arms["A3v"]["key"] != arm_key(pl, spec["A3v"])
        # placeholders only (a driver line may hold JSON), options after the script only, subcommands are not options
        assert run_arm.fill('x --url {base_url} --body \'{"a": 1}\' {arm}', {"base_url": "U", "port": "1", "out": "O",
                            "arm": "A"}) == 'x --url U --body \'{"a": 1}\' A'
        assert driver_options("taskset --cpu-list 0 python3 c.py --url u --n=3") == ["--url", "--n"]
        assert script_args("python3 bench.py run --url u")[0] == "run"
        try:
            select_arms(pl, ["A2"], baseline=True)
            raise AssertionError("--baseline with --arms was accepted")
        except SystemExit:
            pass
        # SIGTERM to the runner (a closed terminal, a kill): the arm under way is stopped, recorded as exit 3, the
        # earlier rows stay, and nothing it started is left running
        sig_out = os.path.join(d, "out-sig")
        sp_ = os.path.join(d, "plan-sig.json")
        json.dump(dict({k: v for k, v in plan.items() if not k.startswith("_")}, out=sig_out, drivers=[hang],
                       driver_timeout_s=120, driver_check=False), open(sp_, "w"))
        os.makedirs(sig_out, exist_ok=True)
        json.dump({"arms": [arms["A3"]]}, open(os.path.join(sig_out, "summary.json"), "w"))
        t = time.time()
        vp = subprocess.Popen([py, os.path.abspath(__file__), "--plan", sp_, "--arms", "A1", "--force", "--python", py],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log2 = os.path.join(sig_out, "arms", "A1", "A1-arm.json")
        while not os.path.exists(os.path.join(sig_out, "arms", "A1", "orchestration.log")) and time.time() - t < 120:
            time.sleep(0.5)
        time.sleep(8)                                   # the server is up and the hung driver runs
        vp.send_signal(signal.SIGTERM)
        out_, _ = vp.communicate(timeout=120)
        ss = {a["arm"]: a for a in json.load(open(os.path.join(sig_out, "summary.json")))["arms"]}
        assert vp.returncode == 3, (vp.returncode, out_[-2000:])
        assert ss["A1"]["rc"] == 3 and "stopped" in ss["A1"].get("runner_stopped", ""), ss["A1"]
        assert "A3" in ss, "an earlier row was lost"
        time.sleep(1)
        assert not procs_tagged(sig_out + os.sep), procs_tagged(sig_out + os.sep)
        assert port_free(8097)
        print(f"validate_local selftest: stop on SIGTERM in {time.time() - t:.0f} s ({log2 if os.path.exists(log2) else 'no arm.json'})")
        assert expert_ram_gib(None) is None
        lg = os.path.join(d, "e.log")
        open(lg, "w").write("x\nstrata generate: resident RAM mode: 12.34 GiB of experts in RAM (page-locked), 5 in the GPU cache\n")
        assert expert_ram_gib(lg) == 12.34
        print("validate_local selftest: PASS")
        return 0
    finally:
        for p in procs_matching([d + os.sep]):
            kill_pids([p["pid"]])
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan")
    ap.add_argument("--check", action="store_true", help="run the checks only")
    ap.add_argument("--resume", action="store_true", help="keep the arms that already finished with exit 0")
    ap.add_argument("--baseline", action="store_true", help="run the first arm (A1) only; --resume later runs the rest")
    ap.add_argument("--arms", help="run these arms only, comma-separated (an optional arm too, e.g. A6-orig)")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--force", action="store_true", help="start even when a check failed (recorded in the summary)")
    ap.add_argument("--python", default=sys.executable, help="the Python for the tools and server.py (the server's venv)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.python)
    if not a.plan:
        ap.error("give --plan (see validate-plan.example.json)")
    plan = load_plan(a.plan)
    plan["_path"] = os.path.abspath(a.plan)
    plan = select_arms(plan, [x for x in (a.arms or "").split(",") if x], a.baseline)
    return validate(plan, a.check, a.resume, a.allow_battery, a.force, a.python)


if __name__ == "__main__":
    sys.exit(main())
