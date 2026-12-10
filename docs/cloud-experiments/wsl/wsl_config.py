#!/usr/bin/env python3
"""A Linux copy of a Windows Strata run config, for the validation runner.  The original is only read.

    python3 wsl_config.py WINDOWS_CONFIG.json OUT.json [--root C=/mnt/c] [--model-dir NEW_DIR] [--no-kv-resident]

- Every Windows path in it (`C:\\...` or `C:/...`, in "exe", "log", "cwd", the arguments and "env") becomes a Linux path:
  by default the WSL mount, `C:` -> `/mnt/c`.  On native Ubuntu tomorrow, give the Windows partition's mount point
  (`--root C=/mnt/win`), or, after the models are copied, `--model-dir` to point every model file at the new folder
  (only the file name is kept).
- "api_key" becomes "none": the test server listens on 127.0.0.1 only, and no key is written into the copy or the results.
- `--no-kv-resident` drops `--kv-resident N` (if the engine refuses K/V streaming under WSL; see the probe).
- The exe stays as converted; the runner replaces it with each bundle engine anyway.
A note of every change is printed and written beside OUT (OUT.notes.txt).  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

WIN_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")
MODEL_EXT = (".gguf", ".pack", ".bin", ".safetensors")


def to_linux(s: str, roots: dict[str, str]) -> str:
    m = WIN_PATH.match(s)
    if not m:
        return s
    drive, rest = m.group(1).upper(), m.group(2).replace("\\", "/")
    root = roots.get(drive, f"/mnt/{drive.lower()}")
    return f"{root.rstrip('/')}/{rest}"


def convert(cfg: dict, roots: dict[str, str], model_dir: str | None, no_kv_resident: bool) -> tuple[dict, list[str]]:
    c = json.loads(json.dumps(cfg))
    notes: list[str] = []

    def conv(v, where):
        if isinstance(v, str):
            n = to_linux(v, roots)
            if model_dir and n.lower().endswith(MODEL_EXT) and ("/" in n or "\\" in v):
                n = os.path.join(model_dir, os.path.basename(n))
            if n != v:
                notes.append(f"{where}: {v} -> {n}")
            return n
        return v

    for k in ("exe", "log", "cwd"):
        if k in c:
            c[k] = conv(c[k], k)
    args = [str(a) for a in c.get("args", [])]
    out = []
    for i, a in enumerate(args):
        # a "--flag=C:\x" argument too
        if a.startswith("--") and "=" in a:
            f, _, v = a.partition("=")
            out.append(f"{f}={conv(v, f)}")
        else:
            out.append(conv(a, args[i - 1] if i and args[i - 1].startswith("--") else f"arg {i}"))
    if no_kv_resident and "--kv-resident" in out:
        i = out.index("--kv-resident")
        notes.append(f"dropped --kv-resident {out[i + 1]}")
        del out[i:i + 2]
    c["args"] = out
    if isinstance(c.get("env"), dict):
        c["env"] = {k: conv(v, f"env {k}") for k, v in c["env"].items()}
    if "api_key" in c and str(c["api_key"]).strip().lower() != "none":
        c["api_key"] = "none"
        notes.append("api_key -> none (not copied)")
    return c, notes


def selftest() -> int:
    win = {"exe": "C:\\Users\\me\\AppData\\Local\\Strata\\install\\engine\\strata.exe", "port": 8080, "api_key": "sk-strata-x",
           "log": "C:/Users/me/strata.log",
           "args": ["--model", "D:\\models\\Qwen\\model.gguf", "--batch", "2", "--kv-resident", "16384",
                    "--conversation-spill-dir=C:\\spill", "--draft", "C:\\Users\\me\\Strata\\models\\mtp.gguf", "--ctx", "65536"],
           "env": {"STRATA_X": "C:\\a\\b", "N": 3}}
    c, notes = convert(win, {}, None, False)
    assert c["exe"] == "/mnt/c/Users/me/AppData/Local/Strata/install/engine/strata.exe", c["exe"]
    assert c["args"][1] == "/mnt/d/models/Qwen/model.gguf" and c["args"][6] == "--conversation-spill-dir=/mnt/c/spill", c["args"]
    assert c["args"][3] == "2" and "--kv-resident" in c["args"] and c["env"] == {"STRATA_X": "/mnt/c/a/b", "N": 3}
    assert c["api_key"] == "none" and win["api_key"] == "sk-strata-x" and win["args"][1].startswith("D:\\"), "the original changed"
    c2, _ = convert(win, {"D": "/mnt/win-d"}, "/home/u/models", True)
    assert c2["args"][1] == "/home/u/models/model.gguf" and c2["args"][6] == "/home/u/models/mtp.gguf", c2["args"]
    assert "--kv-resident" not in c2["args"] and c2["args"][3] == "2"
    print("wsl_config selftest: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--root", action="append", default=[], help="DRIVE=PATH, e.g. C=/mnt/win (default: /mnt/<drive>)")
    ap.add_argument("--model-dir")
    ap.add_argument("--no-kv-resident", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.config or not a.out:
        ap.error("give WINDOWS_CONFIG.json and OUT.json")
    src = to_linux(a.config, {})                       # a Windows path to the config itself works too
    roots = {}
    for r in a.root:
        d, _, p = r.partition("=")
        roots[d.strip().rstrip(":").upper()] = p
    cfg = json.load(open(src, encoding="utf-8-sig"))
    c, notes = convert(cfg, roots, a.model_dir, a.no_kv_resident)
    if os.path.abspath(a.out) == os.path.abspath(src):
        sys.exit("wsl_config: OUT must not be the original config")
    json.dump(c, open(a.out, "w", encoding="utf-8"), indent=1)
    open(a.out + ".notes.txt", "w", encoding="utf-8").write(f"from {src}\n" + "\n".join(notes) + "\n")
    print(f"wsl_config: wrote {a.out} ({len(notes)} changes; {a.out}.notes.txt)")
    for n in notes:
        print(f"  {n}")
    missing = [x for x in c["args"] if x.lower().endswith(MODEL_EXT) and not os.path.isfile(x)]
    if missing:
        print(f"wsl_config: not found: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
