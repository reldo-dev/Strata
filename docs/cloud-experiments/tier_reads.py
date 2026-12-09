"""Per-request expert file reads, and the start-up lines that explain them, from engine logs you already have.

    python tier_reads.py LOG [LOG ...]

The engine prints, after each request, "strata serve: expert tiers: GPU N hits this request; since the start RAM N blobs,
files N blobs X MB read". The file count is cumulative, so this prints the difference per request. It also prints the
start-up lines that decide where the prompt path's experts come from (the RAM budget, the lend region, the small-card prompt
path, the soft fallback, the chosen chunk) and the per-request chunk changes. It reads logs only. Standard library only.
"""
from __future__ import annotations

import re
import sys

TIERS = re.compile(r"expert tiers: GPU (\d+) hits this request; since the start RAM (\d+) blobs, files (\d+) blobs ([\d.]+) MB read")
STARTUP = (
    "RAM budget", "lend region", "lendable slots", "the whole resident RAM mode does not fit", "small expert cache",
    "prompt chunk auto:", "prompt chunk ", "EXPERIMENTAL one-GPU lend reservation", "resident cache complement ready",
    "--prefill auto may take chunks", "recurrent state in RAM",
)


def scan(path: str, out=sys.stdout) -> list[float]:
    prev = 0.0
    per_request = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TIERS.search(line)
            if m:
                mb = float(m.group(4))
                per_request.append(mb - prev)
                print(f"  request {len(per_request):3d}: files {mb - prev:10.1f} MB (since start {mb:.1f} MB), "
                      f"GPU hits {m.group(1)}", file=out)
                prev = mb
            elif any(k in line for k in STARTUP):
                print("  | " + line.rstrip()[:240], file=out)
    print(f"  total file reads {sum(per_request) / 1000:.2f} GB over {len(per_request)} requests", file=out)
    return per_request


def selftest() -> int:
    import io
    import os
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "x.log")
    with open(p, "w") as f:
        f.write("FileExpertSource: the prompt path's lend region: 10 of its 400 slots keep their experts in RAM too\n"
                "strata serve: expert tiers: GPU 5 hits this request; since the start RAM 9 blobs, files 3 blobs 12.5 MB read\n"
                "noise\n"
                "strata serve: expert tiers: GPU 7 hits this request; since the start RAM 9 blobs, files 9 blobs 40.0 MB read\n")
    buf = io.StringIO()
    r = scan(p, buf)
    assert r == [12.5, 27.5], r
    assert "lend region: 10 of its 400" in buf.getvalue()
    print("tier_reads selftest: PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    for p in sys.argv[1:]:
        print(p)
        scan(p)
