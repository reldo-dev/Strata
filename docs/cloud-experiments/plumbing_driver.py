"""A stand-in workload driver that checks the plumbing only. It is NOT conctest2.py and its numbers mean nothing.

    python plumbing_driver.py --url http://127.0.0.1:8090 --out OUT/A1-plumbing.jsonl [--users 2] [--turns 2]

It sends `--turns` short chat requests from each of `--users` threads at once (streamed and not streamed, in turn) and
writes one JSON line per request: user, turn, stream, HTTP status, seconds, characters received. Exit code 0 when every
request got HTTP 200 with some text, 1 otherwise. validate_local.py uses it for the dry run against the mock engine, and
on the reference computer as a short smoke test before the real driver (conctest2.py) runs.

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request


def one(url: str, user: int, turn: int, stream: bool, key: str | None) -> dict:
    body = {"model": "local", "stream": stream, "max_tokens": 32,
            "messages": [{"role": "user", "content": f"plumbing check: user {user}, turn {turn}. Say hello."}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    t = time.time()
    rec = {"user": user, "turn": turn, "stream": stream}
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read().decode("utf-8", "replace")
            rec["status"] = r.status
        if stream:
            text = ""
            for line in data.splitlines():
                if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                    d = json.loads(line[6:])
                    for c in d.get("choices", []):
                        text += (c.get("delta") or {}).get("content") or ""
        else:
            text = json.loads(data)["choices"][0]["message"].get("content") or ""
        rec["chars"] = len(text)
    except Exception as e:  # noqa: BLE001 - recorded, and the exit code says it failed
        rec["status"] = getattr(e, "code", None)
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t, 3)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", type=int, default=2)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--api-key")
    a = ap.parse_args()
    recs: list[dict] = []
    lock = threading.Lock()

    def user(u: int) -> None:
        for t in range(a.turns):
            r = one(a.url, u, t, stream=(t % 2 == 1), key=a.api_key)
            with lock:
                recs.append(r)

    th = [threading.Thread(target=user, args=(u,)) for u in range(a.users)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in recs if r.get("status") != 200 or not r.get("chars")]
    print(f"plumbing_driver: {len(recs) - len(bad)}/{len(recs)} requests answered (plumbing only, not a benchmark)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
