#!/usr/bin/env python3
"""Can the precompiled Linux validation bundle run its GPU smoke tests inside this WSL2 Ubuntu?  Read-only: it loads no
model, changes no setting and starts no server.

    python3 wsl_probe.py [--bundle DIR] [--config WSL_CONFIG.json] [--conc conctest2.py] [--python VENV_PY] [--out probe.json]

It checks, in order:
  1. this is WSL2 Ubuntu 24.04, the GPU is reached through /dev/dxg, and the CUDA driver library is the one Windows
     provides (/usr/lib/wsl/lib), not a Linux NVIDIA driver installed inside WSL;
  2. CUDA through that library (ctypes, no toolkit): driver version, the card, compute capability 8.9 (the bundle is SM 8.9
     only), free VRAM (production must be stopped);
  3. the driver's virtual memory API (cuMemCreate / cuMemAddressReserve / cuMemMap / cuMemSetAccess), which the shared
     K/V pool (--kv-pool, arm A6) needs: the attribute, then one real 2 MiB map, write and unmap;
  4. page-locked RAM: how much cuMemHostAlloc gives in all (the pool's host slabs use it), and whether cuMemHostRegister
     of ordinary memory works (the expert arena and the KV host copy use it under WSL2);
  5. memory and disk: the WSL VM's RAM and swap, the .wslconfig on the Windows side (shown, never changed), free disk;
  6. production: strata*.exe processes on Windows and GPU memory in use;
  7. with --bundle: each engine's libraries and --geometry; with --config: the model files and where they are;
     with --conc: conctest2.py's imports in the bundle's Python, and Windows-only code in it.
The verdict is GO, GO (smoke only) or DEFER, with the reasons.  DEFER means: test on native Ubuntu tomorrow.

Standard library only.  STRATA_PROBE_LIBCUDA names another libcuda (the selftest's fake one).
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import json
import mmap
import os
import re
import shutil
import subprocess
import sys

MiB, GiB = 1 << 20, 1 << 30
CU_VMM_ATTR, CC_MAJOR, CC_MINOR = 102, 75, 76
WANT_CC = (8, 9)
DRIVER_API_MIN = 12000          # CUDA 12.x minor-version compatibility: the bundle's 12.9 runtime and SM 8.9 code (no PTX JIT)
DRIVER_API_SHIPPED = 12090      # a driver of CUDA 12.9 or newer matches the bundle exactly


def sh(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def meminfo() -> dict[str, int]:
    out = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


class Cuda:
    """The few driver calls the probe needs, through ctypes."""

    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)

    def call(self, name: str, *args) -> int:
        try:
            f = getattr(self.lib, name)
        except AttributeError:
            return 9999                                 # no such entry point in this driver: reported as a failure
        return int(f(*args))


class MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class AllocProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", MemLocation),
                ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", AllocFlags)]


class AccessDesc(ctypes.Structure):
    _fields_ = [("location", MemLocation), ("flags", ctypes.c_int)]


def cuda_checks(libpath: str, pin_limit: int, register_bytes: int) -> dict:
    r: dict = {"library": libpath}
    try:
        cu = Cuda(libpath)
    except OSError as e:
        r["error"] = f"the CUDA driver library did not load: {e}"
        return r
    rc = cu.call("cuInit", 0)
    if rc:
        r["error"] = f"cuInit failed ({rc}): the GPU is not reachable from WSL (driver, /dev/dxg, or a Linux driver inside WSL)"
        return r
    v = ctypes.c_int()
    cu.call("cuDriverGetVersion", ctypes.byref(v))
    r["driver_api"] = v.value
    n = ctypes.c_int()
    cu.call("cuDeviceGetCount", ctypes.byref(n))
    r["devices"] = n.value
    if n.value < 1:
        r["error"] = "no CUDA device"
        return r
    dev = ctypes.c_int()
    cu.call("cuDeviceGet", ctypes.byref(dev), 0)
    name = ctypes.create_string_buffer(256)
    cu.call("cuDeviceGetName", name, 256, dev)
    r["name"] = name.value.decode(errors="replace")
    a, b, vmm = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    cu.call("cuDeviceGetAttribute", ctypes.byref(a), CC_MAJOR, dev)
    cu.call("cuDeviceGetAttribute", ctypes.byref(b), CC_MINOR, dev)
    r["compute_capability"] = f"{a.value}.{b.value}"
    rc = cu.call("cuDeviceGetAttribute", ctypes.byref(vmm), CU_VMM_ATTR, dev)
    r["vmm_attribute"] = bool(vmm.value) if rc == 0 else None
    ctx = ctypes.c_void_p()
    rc = cu.call("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
    if rc == 0:
        rc = cu.call("cuCtxSetCurrent", ctx)
    if rc:
        r["error"] = f"no CUDA context ({rc})"
        return r
    try:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        cu.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        r["vram_free_mib"], r["vram_total_mib"] = free.value // MiB, total.value // MiB
        r["vmm_map"] = vmm_map_test(cu, dev.value) if r["vmm_attribute"] else "not tried (the attribute says no)"
        r["pinned_host_alloc_mib"] = pin_test(cu, pin_limit)
        r["host_register"] = register_test(cu, register_bytes)
    finally:
        cu.call("cuDevicePrimaryCtxRelease_v2", dev)
    return r


def vmm_map_test(cu: Cuda, dev: int) -> str:
    """One real 2 MiB (one granule) physical allocation, mapped, written and released: what the pool does per chunk."""
    prop = AllocProp()
    prop.type, prop.location.type, prop.location.id = 1, 1, dev       # PINNED, DEVICE
    gran = ctypes.c_size_t()
    rc = cu.call("cuMemGetAllocationGranularity", ctypes.byref(gran), ctypes.byref(prop), 0)
    if rc or not gran.value:
        return f"fail: cuMemGetAllocationGranularity ({rc})"
    size = gran.value
    h, va = ctypes.c_ulonglong(), ctypes.c_ulonglong()
    steps = []
    try:
        rc = cu.call("cuMemCreate", ctypes.byref(h), ctypes.c_size_t(size), ctypes.byref(prop), ctypes.c_ulonglong(0))
        if rc:
            return f"fail: cuMemCreate ({rc})"
        steps.append("create")
        rc = cu.call("cuMemAddressReserve", ctypes.byref(va), ctypes.c_size_t(size), ctypes.c_size_t(0),
                     ctypes.c_ulonglong(0), ctypes.c_ulonglong(0))
        if rc:
            return f"fail: cuMemAddressReserve ({rc})"
        steps.append("reserve")
        rc = cu.call("cuMemMap", va, ctypes.c_size_t(size), ctypes.c_size_t(0), h, ctypes.c_ulonglong(0))
        if rc:
            return f"fail: cuMemMap ({rc})"
        steps.append("map")
        acc = AccessDesc()
        acc.location.type, acc.location.id, acc.flags = 1, dev, 3      # DEVICE, READWRITE
        rc = cu.call("cuMemSetAccess", va, ctypes.c_size_t(size), ctypes.byref(acc), ctypes.c_size_t(1))
        if rc:
            return f"fail: cuMemSetAccess ({rc})"
        rc = cu.call("cuMemsetD8_v2", va, ctypes.c_ubyte(0x5A), ctypes.c_size_t(size))
        if rc:
            return f"fail: a write to the mapped range ({rc})"
        rc = cu.call("cuCtxSynchronize")
        if rc:
            return f"fail: cuCtxSynchronize after the write ({rc})"
        return f"ok ({size // 1024} KiB granule mapped, written, unmapped)"
    finally:
        if "map" in steps:
            cu.call("cuMemUnmap", va, ctypes.c_size_t(size))
        if "reserve" in steps:
            cu.call("cuMemAddressFree", va, ctypes.c_size_t(size))
        if "create" in steps:
            cu.call("cuMemRelease", h)


def pin_test(cu: Cuda, limit: int) -> int:
    """cuMemHostAlloc(PORTABLE|DEVICEMAP) in 256 MiB pieces until it refuses or `limit`; all freed.  The repository's own
    note (engine/src/core/layer.cpp) says WSL2 caps this at about 1 GiB in all."""
    got, ptrs = 0, []
    try:
        while got < limit:
            p = ctypes.c_void_p()
            if cu.call("cuMemHostAlloc", ctypes.byref(p), ctypes.c_size_t(256 * MiB), 0x1 | 0x2):
                break
            ptrs.append(p)
            got += 256 * MiB
    finally:
        for p in ptrs:
            cu.call("cuMemFreeHost", p)
    return got // MiB


def register_test(cu: Cuda, size: int) -> str:
    """cuMemHostRegister(PORTABLE|DEVICEMAP) of ordinary anonymous memory, as the expert arena does under WSL2."""
    if size <= 0:
        return "not tried (too little free RAM)"
    m = mmap.mmap(-1, size)
    try:
        buf = (ctypes.c_char * size).from_buffer(m)
        ptr = ctypes.c_void_p(ctypes.addressof(buf))
        rc = cu.call("cuMemHostRegister_v2", ptr, ctypes.c_size_t(size), 0x1 | 0x2)
        if rc:
            del buf
            return f"fail ({rc}) for {size // MiB} MiB"
        cu.call("cuMemHostUnregister", ptr)
        del buf
        return f"ok ({size // MiB} MiB)"
    finally:
        m.close()


def which_libcuda() -> tuple[str | None, list[str]]:
    rc, out = sh(["/sbin/ldconfig", "-p"])
    paths = [l.split("=>")[-1].strip() for l in out.splitlines() if "libcuda.so.1 " in l or l.strip().startswith("libcuda.so.1 ")]
    return (paths[0] if paths else None), paths


def windows_side() -> dict:
    """Interop (cmd.exe, tasklist.exe): the Windows user profile, .wslconfig (read only) and strata processes."""
    out: dict = {}
    rc, prof = sh(["cmd.exe", "/c", "echo %USERPROFILE%"], timeout=15)
    prof = prof.splitlines()[-1].strip() if rc == 0 and prof else ""
    if prof and "%" not in prof:
        rc, p = sh(["wslpath", "-u", prof])
        out["userprofile"] = p if rc == 0 else None
        cfg = os.path.join(p, ".wslconfig") if rc == 0 else None
        if cfg and os.path.isfile(cfg):
            out["wslconfig"] = open(cfg, encoding="utf-8", errors="replace").read()[:2000]
        else:
            out["wslconfig"] = None                  # none: WSL's defaults apply
    else:
        out["interop"] = "cmd.exe did not answer (WSL interop off?): the Windows side was not checked"
    rc, tl = sh(["tasklist.exe", "/FO", "CSV", "/NH"], timeout=20)
    if rc == 0:
        procs = [l.split('","')[0].strip('"') for l in tl.splitlines() if l.strip()]
        out["strata_processes"] = sorted({p for p in procs if p.lower().startswith("strata")})
    else:
        out["strata_processes"] = None
    return out


def nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else None)
    if not exe:
        return {"error": "nvidia-smi not found (on WSL it is /usr/lib/wsl/lib/nvidia-smi)"}
    rc, out = sh([exe, "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu", "--format=csv,noheader,nounits"])
    if rc != 0 or not out:
        return {"error": out[-300:]}
    f = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"path": exe, "name": f[0], "driver": f[1], "vram_total_mib": int(float(f[2])), "vram_used_mib": int(float(f[3])),
            "temp_c": f[4], "on_path": shutil.which("nvidia-smi") is not None}


def bundle_checks(bundle: str) -> dict:
    out = {}
    for b in ("base", "stack", "itl", "kvlazy", "kvpool", "kvpoolfix"):
        exe = os.path.join(bundle, b, "strata")
        if not os.path.isfile(exe):
            out[b] = "missing"
            continue
        rc, ld = sh(["ldd", exe])
        miss = [l.strip() for l in ld.splitlines() if "not found" in l]
        rc2, geo = sh([exe, "--geometry"], timeout=60)
        out[b] = "ok" if rc == 0 and not miss and rc2 == 0 else f"fail: {miss or geo[-200:]}"
    return out


def drvfs(path: str) -> str | None:
    """The filesystem type of the mount that holds path (9p/drvfs for a Windows drive)."""
    best, typ = "", None
    try:
        for line in open("/proc/mounts"):
            f = line.split()
            if len(f) >= 3 and path.startswith(f[1].rstrip("/") + "/") and len(f[1]) > len(best):
                best, typ = f[1], f[2]
    except OSError:
        pass
    return typ


def config_checks(cfg_path: str) -> dict:
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    args = [str(a) for a in cfg.get("args", [])]
    files = [a for a in args if a.lower().endswith(".gguf") or a.lower().endswith(".pack")]
    out = {"files": [], "missing": [], "total_gib": 0.0, "on_windows_drive": False}
    for f in files:
        if not os.path.isfile(f):
            out["missing"].append(f)
            continue
        size = os.path.getsize(f)
        fs = drvfs(os.path.abspath(f))
        out["files"].append({"path": f, "gib": round(size / GiB, 2), "fs": fs})
        out["total_gib"] += size / GiB
        out["on_windows_drive"] |= fs in ("9p", "drvfs", "v9fs") or f.startswith("/mnt/")
    out["total_gib"] = round(out["total_gib"], 2)
    out["kv_resident"] = "--kv-resident" in args
    out["batch"] = args[args.index("--batch") + 1] if "--batch" in args else None
    return out


WIN_ONLY = re.compile(r"\bmsvcrt\b|\bwinreg\b|\bwinsound\b|os\.startfile|ctypes\.windll|creationflags|CREATE_NEW_CONSOLE|"
                      r"\.exe['\"]|[A-Za-z]:\\\\|cmd\.exe|powershell|os\.system\(['\"]cls", re.I)


def conc_checks(conc: str, python: str | None) -> dict:
    src = open(conc, encoding="utf-8", errors="replace").read()
    mods = set()
    try:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods.add(node.module.split(".")[0])
    except SyntaxError as e:
        return {"error": f"not Python 3 this probe can read: {e}"}
    out = {"imports": sorted(mods), "windows_only_lines": []}
    for i, line in enumerate(src.splitlines(), 1):
        if WIN_ONLY.search(line):
            out["windows_only_lines"].append(f"{i}: {line.strip()[:120]}")
    if python:
        code = "import importlib.util,json,sys;print(json.dumps([m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]))"
        rc, res = sh([python, "-c", code, *sorted(mods)])
        try:
            out["missing_in_python"] = json.loads(res.splitlines()[-1]) if rc == 0 else res[-300:]
        except (ValueError, IndexError):
            out["missing_in_python"] = res[-300:]
    return out


def verdict(r: dict) -> tuple[str, list[str], list[str]]:
    stop, warn = [], []
    s = r["system"]
    if not s["wsl2"]:
        stop.append("not WSL2 (the bundle needs WSL2's /dev/dxg GPU path)")
    if not s["ubuntu_24_04"]:
        warn.append(f"not Ubuntu 24.04 ({s['os']}): the bundle needs GLIBC 2.38 / GLIBCXX 3.4.32 or newer")
    if s["linux_nvidia_driver_packages"]:
        stop.append(f"a Linux NVIDIA driver is installed inside WSL ({s['linux_nvidia_driver_packages']}): under WSL the "
                    "driver comes from Windows only; this is not fixed here")
    if s["libcuda"] and not s["libcuda"].startswith("/usr/lib/wsl/"):
        stop.append(f"libcuda.so.1 resolves to {s['libcuda']}, not the Windows one in /usr/lib/wsl/lib")
    c = r["cuda"]
    if c.get("error"):
        stop.append(c["error"])
    else:
        if c.get("compute_capability") != f"{WANT_CC[0]}.{WANT_CC[1]}":
            stop.append(f"compute capability {c.get('compute_capability')}: the bundle is built for 8.9 only")
        if c.get("driver_api", 0) < DRIVER_API_MIN:
            stop.append(f"the driver gives CUDA API {c.get('driver_api')}: the bundle's runtime needs 12.0 or newer")
        elif c.get("driver_api", 0) < DRIVER_API_SHIPPED:
            warn.append(f"the driver gives CUDA API {c.get('driver_api')}: older than the bundle's 12.9 runtime (minor-version "
                        "compatibility should hold for SM 8.9 code; a newer Windows driver removes the doubt)")
        used = (c.get("vram_total_mib") or 0) - (c.get("vram_free_mib") or 0)
        if c.get("vram_free_mib") is not None and used > 1536:
            stop.append(f"{used} MiB of VRAM in use ({c['vram_free_mib']} of {c['vram_total_mib']} free): stop production first")
        elif c.get("vram_free_mib") is not None and used > 512:
            warn.append(f"{used} MiB of VRAM in use with nothing of Strata's running (the Windows desktop?): the smoke test "
                        "has that much less")
        if not str(c.get("vmm_map", "")).startswith("ok"):
            warn.append(f"the virtual memory API failed ({c.get('vmm_map')}): the K/V pool (A6) cannot start here and falls back; "
                        "test A6 on native Ubuntu")
        pin = c.get("pinned_host_alloc_mib", 0)
        if pin < 4096:
            warn.append(f"cuMemHostAlloc gave {pin} MiB in all: the K/V pool's host slabs come from it, so A6 runs out of "
                        "pool room early here (refusals, then 503s); its exhaustion and isolation under load are for native Ubuntu")
        if not str(c.get("host_register", "")).startswith("ok"):
            stop.append(f"cuMemHostRegister failed ({c.get('host_register')}): the experts cannot be kept in page-locked RAM")
    w = r["windows"]
    if w.get("strata_processes"):
        stop.append(f"Strata is running on Windows ({', '.join(w['strata_processes'])}): stop production first")
    m = r["memory"]
    model = (r.get("config") or {}).get("total_gib")
    if m["available_gib"] < 8:
        stop.append(f"only {m['available_gib']} GiB free in the WSL VM: this is a WSL memory limit; not worked around here")
    elif model and m["available_gib"] < model + 6:
        warn.append(f"{m['available_gib']} GiB free in the WSL VM for {model} GiB of model files: fewer experts stay in RAM "
                    "than in production (slower, still correct)")
    cfg = r.get("config")
    if cfg:
        if cfg["missing"]:
            stop.append(f"model files not found: {cfg['missing']}")
        if cfg["on_windows_drive"]:
            warn.append("the model is read from the Windows drive (/mnt/...): loading is slow and the engine's unbuffered "
                        "reads may fall back; fine for a smoke test")
        if cfg["kv_resident"]:
            warn.append("the config streams the K/V cache (--kv-resident): under WSL2 its RAM copy is registered memory; "
                        "if the engine refuses it, run the smoke test without it (wsl_config.py --no-kv-resident)")
    b = r.get("bundle") or {}
    bad = {k: v for k, v in b.items() if v != "ok"}
    if bad:
        stop.append(f"bundle engines that do not start: {bad}")
    cc = r.get("conc") or {}
    if cc.get("missing_in_python"):
        stop.append(f"conctest2.py imports that the bundle's Python lacks: {cc['missing_in_python']}")
    if cc.get("windows_only_lines"):
        warn.append(f"conctest2.py has Windows-only lines: {cc['windows_only_lines'][:5]}")
    if stop:
        return "DEFER", stop, warn
    return ("GO" if not warn else "GO (smoke only)"), stop, warn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle")
    ap.add_argument("--config", help="the WSL copy of the run config (wsl_config.py)")
    ap.add_argument("--conc", help="conctest2.py")
    ap.add_argument("--python", help="the bundle's Python (to check conctest2.py's imports)")
    ap.add_argument("--pin-limit-mib", type=int, default=4096)
    ap.add_argument("--out")
    a = ap.parse_args()
    osr = {}
    try:
        for line in open("/etc/os-release"):
            k, _, v = line.strip().partition("=")
            osr[k] = v.strip('"')
    except OSError:
        pass
    rel = os.uname().release
    lib, all_libs = which_libcuda()
    rc, pk = sh(["dpkg-query", "-W", "-f=${Package} ${Status}\\n"])
    pkgs = [l.split()[0] for l in pk.splitlines() if re.match(r"^(nvidia-driver-|libnvidia-compute-|nvidia-utils-)", l)
            and "installed" in l]
    m = meminfo()
    r: dict = {"system": {"kernel": rel, "wsl2": "microsoft" in rel.lower() and os.path.exists("/dev/dxg"),
                          "os": osr.get("PRETTY_NAME"), "ubuntu_24_04": osr.get("VERSION_ID") == "24.04",
                          "glibc": os.confstr("CS_GNU_LIBC_VERSION"), "libcuda": lib, "libcuda_all": all_libs,
                          "linux_nvidia_driver_packages": pkgs}}
    r["nvidia_smi"] = nvidia_smi()
    avail = m.get("MemAvailable", 0)
    r["memory"] = {"total_gib": round(m.get("MemTotal", 0) / GiB, 1), "available_gib": round(avail / GiB, 1),
                   "swap_gib": round(m.get("SwapTotal", 0) / GiB, 1), "cpus": os.cpu_count()}
    libpath = os.environ.get("STRATA_PROBE_LIBCUDA") or lib or "libcuda.so.1"
    r["cuda"] = cuda_checks(libpath, a.pin_limit_mib * MiB, min(2 * GiB, avail // 4))
    r["windows"] = windows_side()
    home = os.path.expanduser("~")
    r["disk"] = {"home_free_gib": round(shutil.disk_usage(home).free / GiB, 1)}
    if os.path.isdir("/mnt/c"):
        r["disk"]["c_free_gib"] = round(shutil.disk_usage("/mnt/c").free / GiB, 1)
    if a.bundle:
        r["bundle"] = bundle_checks(a.bundle)
    if a.config:
        r["config"] = config_checks(a.config)
    if a.conc:
        r["conc"] = conc_checks(a.conc, a.python)
    r["verdict"], r["stop"], r["warn"] = verdict(r)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    c = r["cuda"]
    print(f"WSL2: {r['system']['wsl2']}  {r['system']['os']}  kernel {rel}")
    print(f"libcuda: {lib}  GPU: {c.get('name')}  CC {c.get('compute_capability')}  CUDA API {c.get('driver_api')}  "
          f"VRAM free {c.get('vram_free_mib')}/{c.get('vram_total_mib')} MiB")
    print(f"virtual memory API: attribute {c.get('vmm_attribute')}, map test {c.get('vmm_map')}")
    print(f"page-locked RAM: cuMemHostAlloc {c.get('pinned_host_alloc_mib')} MiB in all; cuMemHostRegister {c.get('host_register')}")
    print(f"WSL VM RAM: {r['memory']['total_gib']} GiB, {r['memory']['available_gib']} free, swap {r['memory']['swap_gib']} GiB; "
          f".wslconfig: {'none (defaults)' if r['windows'].get('wslconfig') is None else 'present (in the JSON)'}")
    print(f"\nVERDICT: {r['verdict']}")
    for s in r["stop"]:
        print(f"  stop: {s}")
    for s in r["warn"]:
        print(f"  warn: {s}")
    return 0 if r["verdict"].startswith("GO") else 3


if __name__ == "__main__":
    sys.exit(main())
