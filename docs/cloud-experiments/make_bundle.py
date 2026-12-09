"""Pack the engines build_pair.py made into one folder that runs on Ubuntu 24.04 without the build machine.

    python make_bundle.py --pair PAIR_OUT --cuda CUDA_PREFIX --out BUNDLE --repo . --patchelf PATCHELF \
        [--micromamba MM --mamba-root ROOT] [--pack DIST]

What goes in BUNDLE:
- NAME/strata for every build in PAIR_OUT/manifest.json, with its library path set to $ORIGIN/../lib (patchelf), so it
  takes the CUDA libraries from BUNDLE/lib and everything else (glibc, libstdc++, libgcc_s) from the system. The
  build machine's toolkit path is gone from the program.
- lib/: the CUDA runtime libraries the programs need (libcudart, libcublas, libcublasLt), copied from the toolkit
  under their SONAME. The GPU driver's libcuda.so.1 is not in it: it comes with the NVIDIA driver.
- runtime-lock.txt (with --runtime-env): the runtime's exact conda-forge packages with their MD5s (`micromamba env export
  --explicit --md5`), 9 packages that give byte-identical libraries; toolkit-lock.txt: the whole build toolkit the same way,
  so it can be installed again: `micromamba create -p DIR --file toolkit-lock.txt`.
- src/NAME/terminal/: the server and the Terminal at each build's commit (`git archive`), so an arm runs the server of
  its own tree where the plan says so (A6, the K/V pool).
- tools/: the validation scripts (validate_local.py and the tools it runs) and the example plan.
- build-manifest.json (build_pair's, unchanged), manifest.json (per build: the commit, the tree, the SHA-256 the build
  produced and the SHA-256 of the bundled copy, the toolkit, the library check), SHA256SUMS of every file.

The check it runs, and records in manifest.json: for each program, the highest GLIBC_ and GLIBCXX_ symbol versions it
and the bundled libraries ask for, against Ubuntu 24.04 (glibc 2.39, libstdc++ GLIBCXX_3.4.33); `ldd` must resolve
every library to BUNDLE/lib or a system folder, never to the build machine's toolkit; and `strata --geometry` must run.

With --pack DIST it also writes the folder that becomes the bundle branch (exp/validation-bundle): the archive of everything but
lib/ (strata-validation-BASE7-engines.tar.xz, in parts under 95 MiB, GitHub's limit is 100 MiB a file), the lockfiles, the
manifest, fetch_bundle.sh and SHA256SUMS. lib/ (about 820 MiB, 715 MiB of it libcublasLt) is not put in git: fetch_bundle.sh
installs the same conda-forge packages from runtime-lock.txt (their MD5s are in it) and checks each library against the
bundle's SHA256SUMS. --runtime-archive also archives lib/, for a place that takes large files.
Standard library only (plus patchelf, readelf from binutils, ldd, git, tar, xz).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
UBUNTU_2404 = {"GLIBC": (2, 39), "GLIBCXX": (3, 4, 33), "CXXABI": (1, 3, 15), "GCC": (14, 0, 0)}
CUDA_LIBS = ("libcudart.so", "libcublas.so", "libcublasLt.so")
TOOLS = ("validate_local.py", "run_arm.py", "mem_guard.py", "safe_test_config.py", "tier_reads.py", "plumbing_driver.py",
         "build_pair.py", "make_bundle.py", "validate-plan.example.json", "fetch_bundle.sh",
         "run_validation.sh")


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd: list[str], **kw) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(f"make_bundle: {' '.join(cmd)} failed ({r.returncode}): {r.stderr.strip()[-800:]}")
    return r.stdout


def symbol_versions(path: str) -> dict[str, str]:
    """The highest version the file asks for, per prefix (GLIBC, GLIBCXX, CXXABI, GCC), from its version needs."""
    out = run(["readelf", "-V", "-W", path])
    best: dict[str, tuple] = {}
    for m in re.finditer(r"Name: (GLIBC|GLIBCXX|CXXABI|GCC)_([0-9.]+)", out):
        v = tuple(int(x) for x in m.group(2).split("."))
        if v > best.get(m.group(1), ()):
            best[m.group(1)] = v
    return {k: ".".join(map(str, v)) for k, v in best.items()}


def too_new(vers: dict[str, str]) -> list[str]:
    return [f"{k}_{v} > {'.'.join(map(str, UBUNTU_2404[k]))}" for k, v in vers.items()
            if k in UBUNTU_2404 and tuple(int(x) for x in v.split(".")) > UBUNTU_2404[k]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, help="build_pair.py's OUT folder (manifest.json, build-NAME/strata)")
    ap.add_argument("--cuda", required=True, help="the CUDA toolkit prefix the programs were built with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=".", help="the git checkout that has the builds' commits")
    ap.add_argument("--patchelf", default="patchelf")
    ap.add_argument("--micromamba")
    ap.add_argument("--mamba-root")
    ap.add_argument("--runtime-env", help="a conda prefix with only the runtime (libcublas, cuda-cudart) of the same builds: "
                                          "its explicit lockfile becomes runtime-lock.txt")
    ap.add_argument("--pack", help="also write the folder that becomes the bundle branch: the engines archive (in parts "
                                   "under 95 MiB), the lockfiles, the manifest, fetch_bundle.sh, SHA256SUMS")
    ap.add_argument("--runtime-archive", action="store_true", help="with --pack: also archive lib/ (for a release, not git)")
    a = ap.parse_args()

    pm = json.load(open(os.path.join(a.pair, "manifest.json"), encoding="utf-8"))
    if not pm.get("settings_match"):
        raise SystemExit("make_bundle: the builds' settings differ (settings_match is false); rebuild them together")
    if os.path.exists(a.out):
        raise SystemExit(f"make_bundle: {a.out} exists; give a new folder")
    os.makedirs(os.path.join(a.out, "lib"))
    cuda_lib = os.path.realpath(os.path.join(a.cuda, "lib"))
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "base_commit": pm["base_commit"],
           "cmake_args": pm["cmake_args"], "host": pm.get("host"), "target_system": "Ubuntu 24.04 (glibc 2.39, GLIBCXX_3.4.33)",
           "driver_needed": "NVIDIA driver 525.60.13 or newer (CUDA 12 minor version compatibility, real SM 8.9 code); "
                            "575.51.03 or newer matches the bundled CUDA 12.9 runtime",
           "builds": {}, "libs": {}}
    shutil.copyfile(os.path.join(a.pair, "manifest.json"), os.path.join(a.out, "build-manifest.json"))

    # the CUDA libraries, under their SONAME
    for stem in CUDA_LIBS:
        src = os.path.join(a.cuda, "lib", stem + ".12")
        real = os.path.realpath(src)
        dst = os.path.join(a.out, "lib", stem + ".12")
        shutil.copyfile(real, dst)
        man["libs"][stem + ".12"] = {"from": os.path.basename(real), "sha256": sha256(dst), "size": os.path.getsize(dst),
                                     "needs": symbol_versions(dst)}
    if a.micromamba:
        env = dict(os.environ, **({"MAMBA_ROOT_PREFIX": a.mamba_root} if a.mamba_root else {}))
        lock = run([a.micromamba, "env", "export", "-p", a.cuda, "--explicit", "--md5"], env=env)
        open(os.path.join(a.out, "toolkit-lock.txt"), "w").write(lock)
        man["toolkit_lock_packages"] = sum(1 for l in lock.splitlines() if l.startswith("https://"))
        if a.runtime_env:
            # the runtime alone (9 packages): fetch_bundle.sh installs it and checks the libraries byte for byte
            rl = run([a.micromamba, "env", "export", "-p", a.runtime_env, "--explicit", "--md5"], env=env)
            open(os.path.join(a.out, "runtime-lock.txt"), "w").write(rl)
            man["runtime_lock_packages"] = sum(1 for l in rl.splitlines() if l.startswith("https://"))
            for ln in man["libs"]:
                got = sha256(os.path.realpath(os.path.join(a.runtime_env, "lib", ln)))
                if got != man["libs"][ln]["sha256"]:
                    raise SystemExit(f"make_bundle: {ln} from --runtime-env differs from the toolkit's; pin the same builds")
        man["cuda_packages"] = sorted(l.rsplit("/", 1)[1].split("#")[0] for l in lock.splitlines()
                                      if l.startswith("https://") and re.search(r"/(cuda-|libcublas|libcudart)", l))

    problems = []
    for name, b in pm["builds"].items():
        d = os.path.join(a.out, name)
        os.makedirs(d)
        exe = os.path.join(d, "strata")
        shutil.copyfile(b["binary"], exe)
        os.chmod(exe, 0o755)
        old_rp = run(["readelf", "-d", exe])
        run([a.patchelf, "--set-rpath", "$ORIGIN/../lib", exe])
        rp = re.findall(r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[(.*)\]", run(["readelf", "-d", exe]))
        # ldd from a clean environment: every library from BUNDLE/lib or a system folder
        ldd = run(["ldd", exe], env={"PATH": "/usr/bin:/bin"})
        bad = [l.strip() for l in ldd.splitlines() if "not found" in l or (cuda_lib in l) or ("=>" in l and "/tmp/" in l.split("=>")[1]
               and os.path.realpath(a.out) not in l)]
        geo = subprocess.run([exe, "--geometry"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=120)
        vers = symbol_versions(exe)
        nv = too_new(vers)
        for ln, li in man["libs"].items():
            nv += [f"{ln}: {x}" for x in too_new(li["needs"])]
        if bad or geo.returncode != 0 or nv:
            problems.append({"build": name, "ldd": bad, "geometry_rc": geo.returncode, "too_new": nv})
        # the server and the Terminal of this build's commit
        sd = os.path.join(a.out, "src", name)
        os.makedirs(sd)
        tar = subprocess.run(["git", "-C", a.repo, "archive", b["commit"], "terminal"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", sd], input=tar, check=True)
        man["builds"][name] = {"commit": b["commit"], "tree": b["tree"], "binary": f"{name}/strata", "sha256": sha256(exe),
                               "built_sha256": b.get("binary_sha256"), "rpath": rp, "rpath_before": re.findall(r"path: \[(.*)\]", old_rp),
                               "needs": vers, "geometry": (geo.stdout + geo.stderr).strip()[-300:],
                               "ldd": [l.strip() for l in ldd.splitlines()]}
        print(f"make_bundle: {name}: {b['commit'][:9]} needs {vers}; --geometry exit {geo.returncode}", flush=True)
    man["problems"] = problems
    os.makedirs(os.path.join(a.out, "tools"))
    for t in TOOLS:
        if os.path.isfile(os.path.join(HERE, t)):
            shutil.copy2(os.path.join(HERE, t), os.path.join(a.out, "tools", t))
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    sums = []
    for root, _, files in os.walk(a.out):
        for f in sorted(files):
            p = os.path.join(root, f)
            if os.path.relpath(p, a.out) != "SHA256SUMS":
                sums.append(f"{sha256(p)}  {os.path.relpath(p, a.out)}")
    open(os.path.join(a.out, "SHA256SUMS"), "w").write("\n".join(sorted(sums, key=lambda s: s[66:])) + "\n")
    print(f"make_bundle: {len(sums)} files in {a.out}; problems: {problems or 'none'}")
    if a.pack:
        os.makedirs(a.pack, exist_ok=True)
        tag = pm["base_commit"][:7]
        top = os.path.basename(os.path.normpath(a.out))
        parent = os.path.dirname(os.path.abspath(a.out))
        eng = os.path.join(a.pack, f"strata-validation-{tag}-engines.tar.xz")
        xz = dict(os.environ, XZ_OPT="-9 -T0")
        # sorted names, fixed owner and time, so two archives of one folder differ only where xz threads differ
        tar = ["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "--mtime=2026-12-09 00:00Z", "-C", parent]
        subprocess.run(tar + ["--exclude", f"{top}/lib", "-cJf", eng, top], check=True, env=xz)
        names = []
        part = 95 << 20
        if os.path.getsize(eng) > part:
            with open(eng, "rb") as f:
                i = 0
                while chunk := f.read(part):
                    pn = f"{eng}.part{i:02d}"
                    open(pn, "wb").write(chunk)
                    names.append(pn)
                    i += 1
            whole = sha256(eng)
            os.remove(eng)
        else:
            names.append(eng)
            whole = None
        if a.runtime_archive:
            rt = os.path.join(a.pack, f"strata-validation-{tag}-cuda-runtime.tar.xz")
            subprocess.run(tar + ["-cJf", rt, f"{top}/lib"], check=True, env=xz)
            names.append(rt)
        for f in ("runtime-lock.txt", "toolkit-lock.txt", "manifest.json"):
            if os.path.isfile(os.path.join(a.out, f)):
                shutil.copyfile(os.path.join(a.out, f), os.path.join(a.pack, f))
                names.append(os.path.join(a.pack, f))
        shutil.copyfile(os.path.join(HERE, "fetch_bundle.sh"), os.path.join(a.pack, "fetch_bundle.sh"))
        names.append(os.path.join(a.pack, "fetch_bundle.sh"))
        with open(os.path.join(a.pack, "SHA256SUMS"), "w") as f:
            for p in names:
                f.write(f"{sha256(p)}  {os.path.basename(p)}\n")
            if whole:
                f.write(f"{whole}  {os.path.basename(eng)}\n")   # the parts joined; checked after `cat`
        print(f"make_bundle: packed {[os.path.basename(n) for n in names]} in {a.pack}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
