"""Make a test copy of a production run config, so a benchmark cannot change what production uses.

    python safe_test_config.py PROD_CONFIG.json OUT_DIR [--min-free-mib 4096] [--exe PROGRAM] [--name NAME] [--add-args "..."]

It writes OUT_DIR/test-config.json (OUT_DIR/test-config-NAME.json with --name) and prints every change. The production file
is only read.

What it changes, and why:
- "expert_profile_save" (and "_every") are removed, and so is any `--expert-profile-save` in "args": the server would
  otherwise have each test engine write its learned expert profile over production's profile when it quits.
- `--conversation-spill-dir` points into OUT_DIR/spill, and `--conversation-spill-persist` is removed: a test must not
  adopt, evict or replace production's spilled conversations.
- `--conversation-cache-min-free-mib` is raised to at least --min-free-mib (default 4096): the engine then refuses or spills
  a park before the memory guard has to stop the run. The engine's own default is 2560.
- "log" goes to OUT_DIR/test-server.log (test-server-NAME.log) and "port" to 8090 (the benchmark tools set their own port
  and log as well).
- With --exe, "exe" names that program (a test build) instead of production's engine.
- With --add-args, those arguments are added after production's, so they win where the engine reads the last value.

Everything else, the model, the context, the slots and the caches, is kept as production has it.
Standard library only. Tested with --selftest.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile


def _drop_flag(args: list[str], flag: str, has_value: bool) -> tuple[list[str], list[str]]:
    out, dropped, i = [], [], 0
    while i < len(args):
        if args[i] == flag:
            dropped.append(" ".join(args[i:i + (2 if has_value else 1)]))
            i += 2 if has_value else 1
            continue
        out.append(args[i])
        i += 1
    return out, dropped


def make_test_config(cfg: dict, out_dir: str, min_free_mib: int, exe: str | None = None, name: str = "",
                     add_args: list[str] | None = None) -> tuple[dict, list[str]]:
    c = json.loads(json.dumps(cfg))
    notes = []
    for k in ("expert_profile_save", "expert_profile_save_every"):
        if k in c:
            notes.append(f"removed \"{k}\": {c.pop(k)!r}")
    args = [str(a) for a in c.get("args", [])]
    args, d = _drop_flag(args, "--expert-profile-save", True)
    notes += [f"removed {x}" for x in d]
    args, d = _drop_flag(args, "--expert-profile-save-every", True)
    notes += [f"removed {x}" for x in d]
    args, d = _drop_flag(args, "--conversation-spill-persist", False)
    notes += [f"removed {x}" for x in d]
    args, d = _drop_flag(args, "--conversation-spill-dir", True)
    spill = os.path.join(out_dir, "spill")
    args += ["--conversation-spill-dir", spill]
    notes.append(("replaced " + "; ".join(d) + " with" if d else "added") + f" --conversation-spill-dir {spill}")
    old = None
    if "--conversation-cache-min-free-mib" in args[:-1]:
        i = args.index("--conversation-cache-min-free-mib")
        old = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    floor = max(min_free_mib, old or 0)
    args += ["--conversation-cache-min-free-mib", str(floor)]
    notes.append(f"--conversation-cache-min-free-mib {old if old is not None else '2560 (default)'} -> {floor}")
    if add_args:
        args += add_args
        notes.append("added " + " ".join(add_args))
    c["args"] = args
    if exe:
        notes.append(f"exe {c.get('exe')!r} -> {exe!r}")
        c["exe"] = exe
    c["log"] = os.path.join(out_dir, f"test-server-{name}.log" if name else "test-server.log")
    c["port"] = 8090
    notes.append(f"log -> {c['log']}, port -> 8090")
    return c, notes


def selftest() -> int:
    prod = {"exe": "C:/Strata/engine/strata.exe", "port": 8080, "log": "prod.log",
            "expert_profile_save": "data/learned.bin", "expert_profile_save_every": 10,
            "args": ["--model", "m.gguf", "--batch", "2", "--conversation-cache-mib", "768",
                     "--conversation-spill-dir", "D:/spill", "--conversation-spill-persist",
                     "--conversation-cache-min-free-mib", "2048", "--expert-profile-save", "x.bin"]}
    d = tempfile.mkdtemp()
    t, notes = make_test_config(prod, d, 4096)
    a = t["args"]
    assert "expert_profile_save" not in t and "expert_profile_save_every" not in t
    assert "--expert-profile-save" not in a and "--conversation-spill-persist" not in a
    assert a[a.index("--conversation-spill-dir") + 1] == os.path.join(d, "spill") and a.count("--conversation-spill-dir") == 1
    assert a[a.index("--conversation-cache-min-free-mib") + 1] == "4096"
    assert a[:6] == ["--model", "m.gguf", "--batch", "2", "--conversation-cache-mib", "768"]
    assert t["exe"] == prod["exe"] and prod["port"] == 8080 and "expert_profile_save" in prod   # production untouched
    t2, _ = make_test_config({"args": ["--conversation-cache-min-free-mib", "6000"]}, d, 4096)
    assert t2["args"][t2["args"].index("--conversation-cache-min-free-mib") + 1] == "6000"     # a higher floor is kept
    t3, _ = make_test_config(prod, d, 4096, exe="/b/exp/strata", name="pc3", add_args=["--prompt-cache", "3"])
    assert t3["exe"] == "/b/exp/strata" and t3["args"][-2:] == ["--prompt-cache", "3"]
    assert t3["log"].endswith("test-server-pc3.log") and prod["exe"] == "C:/Strata/engine/strata.exe"
    print("safe_test_config selftest: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--min-free-mib", type=int, default=4096)
    ap.add_argument("--exe", help="the engine program the test config runs (a test build), instead of production's")
    ap.add_argument("--name", default="", help="write test-config-NAME.json and log to test-server-NAME.log")
    ap.add_argument("--add-args", default="", help="arguments added after production's, split on spaces")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.config or not a.out_dir:
        ap.error("give PROD_CONFIG.json and OUT_DIR")
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    os.makedirs(os.path.join(a.out_dir, "spill"), exist_ok=True)
    exe = os.path.abspath(a.exe) if a.exe else None
    if exe and cfg.get("exe") and os.path.abspath(cfg["exe"]) == exe:
        print("  note: --exe is production's own engine")
    t, notes = make_test_config(cfg, os.path.abspath(a.out_dir), a.min_free_mib, exe, a.name, a.add_args.split())
    path = os.path.join(a.out_dir, f"test-config-{a.name}.json" if a.name else "test-config.json")
    if os.path.abspath(path) == os.path.abspath(a.config):
        raise SystemExit("refusing to write over the production config")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(t, f, indent=1)
    for n in notes:
        print("  " + n)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
