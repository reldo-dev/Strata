#!/usr/bin/env python3
"""A correctness driver for the GPU smoke test: does each request get its own answer?  Not a benchmark; its times mean
nothing.

    python isolation_driver.py --url http://127.0.0.1:8090 --out OUT/A1-iso [--users 3] [--rounds 2] [--words 1500]

Each request carries its own code (for example `TEAL-4821`) inside a long text that differs per request, and asks for
the code back.  The users send at the same time (with `--batch 2`, more users than slots: one waits, or is read alone),
half of the requests streamed.  Then one streamed request is dropped after its first piece (a cancel), and one more round
must still be right.  Checks:
  - cross-talk (the decisive one): a reply that contains ANOTHER request's code;
  - an error other than a 503 "busy" (with the K/V pool, a full pool answers 503 and is counted, not failed);
  - echo: the share of replies that contain their own code (a model that answers at all should; below --min-echo fails).
Writes OUT-isolation.jsonl (one line per request) and OUT-isolation.json (the counts).  Exit 0 when there is no cross-talk,
no other error and the echo share is at least --min-echo; 1 otherwise.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

WORDS = ("river stone lantern harbor meadow copper falcon willow ember quartz orchard glacier canyon velvet beacon "
         "thistle marble compass saffron tundra").split()
COLORS = "TEAL AMBER CORAL OLIVE MAUVE IVORY SLATE OCHRE".split()


def make_prompt(rng: random.Random, code: str, words: int) -> str:
    body = " ".join(rng.choice(WORDS) for _ in range(words))
    cut = len(body) // 2
    return (f"Read the notes below. Somewhere in them is a secret code.\n\n{body[:cut]}\n\nThe secret code is {code}.\n\n"
            f"{body[cut:]}\n\nWhat is the secret code? Answer with the code only.")


def ask(url: str, key: str | None, prompt: str, stream: bool, max_tokens: int, drop_after_first: bool = False) -> dict:
    body = {"model": "local", "stream": stream, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    t = time.time()
    rec: dict = {"stream": stream}
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            rec["status"] = r.status
            text = ""
            if stream:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: ") or line[6:] == "[DONE]":
                        continue
                    d = json.loads(line[6:])
                    for c in d.get("choices", []):
                        delta = c.get("delta") or {}
                        text += (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if drop_after_first and text:
                        rec["dropped"] = True
                        break                           # leaving the with-block closes the connection: a cancel
            else:
                m = json.loads(r.read().decode("utf-8", "replace"))["choices"][0]["message"]
                text = (m.get("content") or "") + (m.get("reasoning_content") or "")
            rec["text"] = text
    except urllib.error.HTTPError as e:
        rec["status"] = e.code
        rec["error"] = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
    except Exception as e:  # noqa: BLE001 - recorded, and counted as an error
        rec["status"] = None
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t, 2)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True, help="a file prefix: OUT-isolation.jsonl and OUT-isolation.json are written")
    ap.add_argument("--users", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--words", type=int, default=1500, help="filler words per prompt (about 1.3 tokens each)")
    ap.add_argument("--max-tokens", type=int, default=512, help="room for a thinking model to reach its answer")
    ap.add_argument("--min-echo", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--api-key-env", help="the environment variable that holds the API key, if the server wants one")
    a = ap.parse_args()
    key = os.environ.get(a.api_key_env) if a.api_key_env else None
    rng = random.Random(a.seed)
    used: set[str] = set()
    recs: list[dict] = []
    lock = threading.Lock()

    def new_code() -> str:
        while True:
            c = f"{rng.choice(COLORS)}-{rng.randrange(1000, 9999)}"
            if c not in used:
                used.add(c)
                return c

    def one(tag: str, code: str, prompt: str, stream: bool, drop: bool = False):
        r = ask(a.url, key, prompt, stream, a.max_tokens, drop)
        r.update(tag=tag, code=code)
        with lock:
            recs.append(r)

    def round_(name: str, n: int, drop_first: bool = False):
        jobs = []
        for u in range(n):
            code = new_code()
            p = make_prompt(random.Random(rng.random()), code, a.words + 200 * u)    # different lengths, different texts
            jobs.append(threading.Thread(target=one, args=(f"{name}.u{u}", code, p, u % 2 == 1, drop_first and u == 0)))
        for j in jobs:
            j.start()
            time.sleep(0.2)                              # arrivals close together, not in one instant
        for j in jobs:
            j.join()

    t0 = time.time()
    for r in range(a.rounds):
        round_(f"r{r}", a.users)
    round_("cancel", 2, drop_first=True)                # one streamed request dropped after its first piece
    round_("after", a.users)                            # everything right after the cancel
    codes = {r["code"] for r in recs}
    cross, errors, busy, echo, answered = [], [], 0, 0, 0
    for r in recs:
        text = r.get("text") or ""
        others = sorted(c for c in codes if c != r["code"] and c in text)
        r["foreign_codes"] = others
        if others:
            cross.append(r["tag"])
        if r.get("dropped"):
            continue
        if r.get("status") == 503:
            busy += 1
        elif r.get("error") or r.get("status") != 200:
            errors.append(f"{r['tag']}: {r.get('error') or r.get('status')}")
        else:
            answered += 1
            echo += r["code"] in text
    share = echo / answered if answered else 0.0
    summary = {"requests": len(recs), "answered": answered, "busy_503": busy, "errors": errors, "cross_talk": cross,
               "echo": echo, "echo_share": round(share, 3), "min_echo": a.min_echo, "seconds": round(time.time() - t0, 1)}
    ok = not cross and not errors and share >= a.min_echo
    summary["result"] = "PASS" if ok else "FAIL"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + "-isolation.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps({**r, "text": (r.get("text") or "")[-400:]}) + "\n")
    json.dump(summary, open(a.out + "-isolation.json", "w", encoding="utf-8"), indent=1)
    print(f"isolation_driver: {summary['result']}: {answered} answered, {busy} busy (503), {len(errors)} errors, "
          f"cross-talk {cross or 'none'}, own code in {echo} of {answered} ({share:.0%})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
