# Validation bundle (experimental engines, not for production)

Six `strata` engines for the local validation plan (`docs/local-validation-plan.md` on branch
`claude/local-inference-runtime-0euzj5`, revision 6). They were built in one `build_pair.py` run with the release
settings, SM 8.9 (`89-real`), CUDA 12.9 and q4_lite, on Ubuntu 24.04.5 with g++ 13.3.

| Engine | Commit | What it is |
|---|---|---|
| `base` | `3c18849` | upstream, unmodified |
| `stack` | `711ee52` | `exp/stack-3c18849` |
| `itl` | `b2a2ce7` | `exp/batch-itl-target` (upstream #9041) |
| `kvlazy` | `f6759b2` | `exp/kv-host-lazy` (upstream #8712) |
| `kvpool` | `33063c7` | `exp/kv-pool`: upstream #8908 as it is. Its server can give one request's tokens to another; arm A6-orig only |
| `kvpoolfix` | `529287e` | `exp/kv-pool-fix`: #8908 with the request-isolation and exhaustion fixes; arm A6. Its engine is the same file as at `864f933` (the later commits change only the server and its tests) |

- `strata-validation-3c18849-engines.tar.xz`: the engines, the server of each build's commit, the tools and the plan file.
- `runtime-lock.txt`: the 9 conda-forge packages of the CUDA runtime (libcudart, libcublas, libcublasLt 12.9), with MD5s.
  The libraries are not in git; `fetch_bundle.sh` installs them and checks each against the archive's `SHA256SUMS`.
- `toolkit-lock.txt`: the whole build toolkit (35 packages), to build again with the same compiler.
- `manifest.json`: commits, trees, both SHA-256s of each engine (as built, and with its library path set to `lib/`), the
  GLIBC/GLIBCXX versions each needs (at most 2.38 / 3.4.32; Ubuntu 24.04 has 2.39 / 3.4.33), and `ldd`.
- `SHA256SUMS`: every file here.

Use on Ubuntu 24.04 with an NVIDIA driver 525.60.13 or newer (575.51.03 or newer matches CUDA 12.9):

```sh
sh fetch_bundle.sh
T=~/strata-validation/strata-validation-3c18849/tools
sh $T/run_validation.sh PROD_CONFIG.json conctest2.py --check      # checks; conctest2.py's arguments against the mock engine
sh $T/run_validation.sh PROD_CONFIG.json conctest2.py --baseline   # A1 only
sh $T/run_validation.sh PROD_CONFIG.json conctest2.py --resume     # A2-A6
```

Nothing here is merged or meant for upstream.
