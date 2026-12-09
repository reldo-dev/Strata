"""Build an unmodified engine and one or more experimental engines from the same base commit, with identical settings.

    python build_pair.py --repo PATH --base COMMIT --exp REF --out DIR [--target strata] [--cmake-arg ARG ...]
    python build_pair.py ... --exp stack=exp/stack-3c18849 --exp itl=exp/batch-itl-target --exp kvlazy=exp/kv-host-lazy

Steps:
1. Detached worktrees of the repository: DIR/src-base at COMMIT and DIR/src-<name> for each --exp (NAME=REF; a bare REF
   is named "exp"). Every REF must contain COMMIT (it is built on the base); otherwise the script stops.
2. The same CMake configure line for all (`cmake -S <src>/engine -B DIR/build-<name> <args>`), then the same build of
   `--target`. The unmodified engine is built once, however many experimental ones there are.
3. DIR/manifest.json: the commits, the tree ids, the patches between COMMIT and each REF, the configure arguments, the
   compilers and their versions as CMake recorded them, the build type, and each binary's path, size and SHA-256.
4. A check that every build used the same compilers, the same CMAKE_BUILD_TYPE and the same CUDA architectures as the
   unmodified one. If not, the script exits 2 and says which.

It never touches an installed engine: everything is under DIR. Re-running reuses the worktrees and build folders.
Standard library only. `--selftest --base A --exp B` builds and runs the CPU conversation cache test of both trees
in a temporary folder, with the cpu-check preset's settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

CACHE_KEYS = ("CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_VERSION", "CMAKE_C_COMPILER",
              "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_COMPILER_VERSION", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CXX_FLAGS",
              "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CUDA_FLAGS", "CMAKE_GENERATOR", "STRATA_GEOMETRY")
MUST_MATCH = ("CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_VERSION", "CMAKE_CUDA_COMPILER",
              "CMAKE_CUDA_COMPILER_VERSION", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CXX_FLAGS", "CMAKE_CUDA_FLAGS",
              "CMAKE_GENERATOR", "STRATA_GEOMETRY")


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout.strip()


def worktree(repo: str, path: str, ref: str) -> None:
    if os.path.isdir(path):
        git(path, "checkout", "-q", "--detach", ref)
    else:
        git(repo, "worktree", "add", "-q", "--detach", path, ref)


def cmake_cache(build: str) -> dict:
    out = {}
    p = os.path.join(build, "CMakeCache.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"^([A-Za-z0-9_]+):[A-Z_]+=(.*)$", line.rstrip("\n"))
            if m and m.group(1) in CACHE_KEYS:
                out[m.group(1)] = m.group(2)
    # the compiler versions are in the per-language files, not in CMakeCache.txt
    files = os.path.join(build, "CMakeFiles")
    if os.path.isdir(files):
        for d in os.listdir(files):
            for lang, key in (("CMakeCXXCompiler.cmake", "CMAKE_CXX_COMPILER_VERSION"),
                              ("CMakeCUDACompiler.cmake", "CMAKE_CUDA_COMPILER_VERSION")):
                f = os.path.join(files, d, lang)
                if os.path.exists(f):
                    m = re.search(r'set\(%s "([^"]*)"\)' % key, open(f, encoding="utf-8", errors="replace").read())
                    if m:
                        out[key] = m.group(1)
    return out


def find_binary(build: str, target: str) -> str | None:
    names = {target, target + ".exe"}
    for root, _, files in os.walk(build):
        if "CMakeFiles" in root:
            continue
        for f in files:
            if f in names:
                p = os.path.join(root, f)
                if os.access(p, os.X_OK) or f.endswith(".exe"):
                    return p
    return None


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_exps(exps: list[str] | str) -> list[tuple[str, str]]:
    out = []
    for e in ([exps] if isinstance(exps, str) else exps):
        name, ref = e.split("=", 1) if "=" in e else ("exp", e)
        if name == "base" or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in [n for n, _ in out]:
            raise SystemExit(f"build_pair: bad or repeated experimental name {name!r}")
        out.append((name, ref))
    return out


def build_pair(repo: str, base: str, exp: list[str] | str, out: str, target: str, cmake_args: list[str],
               jobs: int | None) -> int:
    repo = os.path.abspath(repo)
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    base_c = git(repo, "rev-parse", base + "^{commit}")
    exps = [(n, ref, git(repo, "rev-parse", ref + "^{commit}")) for n, ref in parse_exps(exp)]
    for n, ref, c in exps:
        if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", base_c, c]).returncode != 0:
            print(f"build_pair: {ref} ({c[:12]}) is not built on {base} ({base_c[:12]}): stop", file=sys.stderr)
            return 2
    patches = {n: git(repo, "log", "--format=%H %s", f"{base_c}..{c}").splitlines() for n, _, c in exps}
    exp_c = exps[0][2]
    manifest = {"base_commit": base_c, "exp_commit": exp_c, "exp_commits": {n: c for n, _, c in exps},
                "patches": patches[exps[0][0]] if len(exps) == 1 else patches, "cmake_args": cmake_args,
                "target": target, "host": {"system": platform.system(), "machine": platform.machine(),
                                           "python": platform.python_version()},
                "cmake_version": subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
                "builds": {}}
    for name, commit in [("base", base_c)] + [(n, c) for n, _, c in exps]:
        src = os.path.join(out, "src-" + name)
        bld = os.path.join(out, "build-" + name)
        worktree(repo, src, commit)
        cfg = ["cmake", "-S", os.path.join(src, "engine"), "-B", bld, *cmake_args]
        print("build_pair:", " ".join(cfg), flush=True)
        subprocess.run(cfg, check=True)
        b = ["cmake", "--build", bld, "--target", target] + (["-j", str(jobs)] if jobs else [])
        print("build_pair:", " ".join(b), flush=True)
        subprocess.run(b, check=True)
        exe = find_binary(bld, target)
        manifest["builds"][name] = {
            "commit": commit, "tree": git(src, "rev-parse", "HEAD^{tree}"), "worktree": src, "build_dir": bld,
            "clean": git(src, "status", "--porcelain") == "", "cache": cmake_cache(bld),
            "binary": exe, "binary_size": os.path.getsize(exe) if exe else None, "binary_sha256": sha256(exe) if exe else None}
    names = ["base"] + [n for n, _, _ in exps]
    diff = sorted({f"{n}: {k}" for n in names[1:] for k in MUST_MATCH
                   if manifest["builds"]["base"]["cache"].get(k) != manifest["builds"][n]["cache"].get(k)})
    manifest["settings_match"] = not diff
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    for name in names:
        b = manifest["builds"][name]
        print(f"build_pair: {name}: {b['binary']} sha256 {str(b['binary_sha256'])[:16]} tree {b['tree'][:12]} "
              f"clean {b['clean']}")
    if diff:
        print("build_pair: the builds differ from the unmodified one in " + ", ".join(diff) + ": not a fair comparison",
              file=sys.stderr)
        return 2
    if not all(manifest["builds"][n]["clean"] for n in names):
        print("build_pair: a worktree has local changes: not reproducible", file=sys.stderr)
        return 2
    print(f"build_pair: wrote {os.path.join(out, 'manifest.json')}")
    return 0


def selftest(repo: str, base: str, exp: list[str]) -> int:
    """Build conversation_cache_test of every tree with the cpu-check preset's settings and run both binaries."""
    d = tempfile.mkdtemp(prefix="build-pair-")
    try:
        rc = build_pair(repo, base, exp, d, "conversation_cache_test",
                        ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_BUILD_TESTS=ON",
                         "-DSTRATA_BUILD_CONVERSATION_TESTS=ON", "-DSTRATA_NATIVE_EXPERTS=OFF"], os.cpu_count())
        m = json.load(open(os.path.join(d, "manifest.json")))
        assert rc == 0 and m["settings_match"], (rc, m.get("settings_match"))
        names = ["base"] + [n for n, _ in parse_exps(exp)]
        for n in names:
            b = m["builds"][n]
            assert b["binary"] and b["binary_sha256"], n
            r = subprocess.run([b["binary"]], capture_output=True, text=True)
            print(f"build_pair selftest: {n} conversation_cache_test exit {r.returncode}: "
                  + (r.stdout.strip().splitlines() or [""])[-1])
            assert r.returncode == 0, n
        print(f"build_pair selftest: PASS ({len(names)} builds, settings match)")
        return 0
    finally:
        for n in ["base"] + [n for n, _ in parse_exps(exp)]:
            p = os.path.join(d, "src-" + n)
            if os.path.isdir(p):
                subprocess.run(["git", "-C", repo, "worktree", "remove", "--force", p], capture_output=True)
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--base")
    ap.add_argument("--exp", action="append", default=[], help="REF or NAME=REF; give it once per experimental engine")
    ap.add_argument("--out")
    ap.add_argument("--target", default="strata")
    ap.add_argument("--cmake-arg", action="append", default=[])
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--selftest", action="store_true", help="build and run conversation_cache_test of --base and --exp (default HEAD~1 and HEAD)")
    a = ap.parse_args()
    if a.selftest:
        return selftest(os.path.abspath(a.repo), a.base or "HEAD~1", a.exp or ["HEAD"])
    if not (a.base and a.exp and a.out):
        ap.error("give --base, --exp and --out")
    return build_pair(a.repo, a.base, a.exp, a.out, a.target, a.cmake_arg, a.jobs)


if __name__ == "__main__":
    sys.exit(main())
