# GPU smoke tests in WSL2 tonight, and the move to native Ubuntu tomorrow

Date: 2026-12-10. For the reference computer (RTX 4060 Laptop, SM 8.9) while it still runs Windows. The bundle is the one
of the local validation plan (revision 6, `exp/validation-bundle` at `630375e`).

## The short answer

The bundle can probably run its correctness smoke tests in WSL2 Ubuntu 24.04. It cannot give a benchmark there, and the
corrected K/V pool (arm A6) can only be partly tested. Nothing below was run on the computer yet: a read-only probe decides
on the computer, in about a minute, before any model loads. If it says DEFER, the GPU tests wait for native Ubuntu.

| Question | What the code says (unconfirmed until the probe runs) | What the probe checks |
|---|---|---|
| CUDA | Under WSL2 the GPU goes through `/dev/dxg` to the Windows driver (the engine's `under_wddm()`). `libcuda` must come from Windows (`/usr/lib/wsl/lib`). The bundle carries its own CUDA 12.9 runtime and SM 8.9 code only | WSL2, which `libcuda` loads, no Linux NVIDIA driver inside WSL, compute capability 8.9, the driver's CUDA version (12.0 or newer; 12.9 or newer matches the bundle exactly) |
| Page-locked RAM | The repository's own note (`engine/src/core/layer.cpp`): under WSL2 the driver caps `cudaHostAlloc` at about 1 GiB in all, while `cudaHostRegister` of ordinary memory is not capped. The expert arena and the K/V host copy register under WSL2. Setup drops `--kv-resident` under WSL (`terminal/setup.py`) | How much `cuMemHostAlloc` gives (up to 4 GiB), and one `cuMemHostRegister` of 2 GiB |
| Shared K/V pool (A6) | The pool needs the driver's virtual memory API (`cuMemCreate`, `cuMemMap`). Its host slabs use `cudaHostAlloc` (`kv_pool.cpp`), so under WSL2 they share the ~1 GiB cap: the pool runs short of room early | The API's attribute, then one real map, write and unmap |
| Memory | The WSL VM gets the RAM that `.wslconfig` allows. The engine keeps fewer experts in RAM when it has less: slower, still correct | The VM's RAM and swap; `.wslconfig` is shown, never changed |
| Model paths | The run config has Windows paths. From WSL the files are under `/mnt/c/...` (a 9P share): loading is slow, and the engine's unbuffered reads may fall back to buffered ones | `wsl_config.py` writes a Linux copy of the config; the probe finds each model file |
| `conctest2.py` | Not in the repository, so not read here | Its imports in the bundle's Python; Windows-only lines (`msvcrt`, `C:\`, `.exe`, …); then `--check` runs it against the mock engine |
| Production | It runs on Windows and holds the VRAM | No `strata*.exe` running on Windows; at most 1.5 GiB of VRAM in use |

What the WSL run cannot answer, so tomorrow still does: speed, RAM and pinned-memory behaviour, pool exhaustion under
load, the page-cache drop between arms, and power. WSL numbers are not compared with native ones.

## The files

All in `docs/cloud-experiments/wsl/` on branch `claude/local-inference-runtime-0euzj5`:

| File | Where it runs | What it does |
|---|---|---|
| `windows_prepare.ps1` | Windows PowerShell | Inventory and copies for tomorrow (run configs, settings, presets, `conctest2.py` and results), the model list with SHA-256s, and, with `-StopProduction`, a recorded stop of production. Copies only; never deletes or kills |
| `wsl_config.py` | WSL (or Ubuntu tomorrow) | A Linux copy of a Windows run config: paths converted, `api_key` set to `none`, optional `--no-kv-resident` and `--model-dir` |
| `wsl_probe.py` | WSL | The read-only checks above; verdict GO, GO (smoke only) or DEFER |
| `isolation_driver.py` | WSL | The GPU correctness driver: each request carries its own code and must get it back. Several users at once, half streamed, one cancel, then another round. Any reply with another request's code fails |
| `wsl-smoke-plan.json` | WSL | Arms A1 (unmodified) and A6 (corrected pool), correctness drivers only, no cooldown or cache drop |
| `wsl_smoke.sh` | WSL | All of it in order; the GPU part only with `--gpu` and only after a GO |

## Tonight, step by step

1. **Windows, inventory (production keeps running).** In PowerShell, from a folder for the scripts:

   ```powershell
   $u = "https://raw.githubusercontent.com/reldo-dev/Strata/claude/local-inference-runtime-0euzj5/docs/cloud-experiments/wsl"
   Invoke-WebRequest "$u/windows_prepare.ps1" -OutFile windows_prepare.ps1
   powershell -ExecutionPolicy Bypass -File windows_prepare.ps1 -Include C:\path\to\conctest2-folder -HashModels
   ```

   `-Include` takes every folder with the driver, its results and reports (several, comma-separated). `-HashModels`
   reads every model file once (a few minutes per 10 GB). The output folder's `README.txt` says what is where.

2. **WSL, the bundle and the scripts (no model).** In the Ubuntu 24.04 WSL terminal:

   ```sh
   sudo apt install -y python3-venv      # only if fetch_bundle.sh asks for it
   curl -fsSLO https://raw.githubusercontent.com/reldo-dev/Strata/exp/validation-bundle/fetch_bundle.sh && sh fetch_bundle.sh
   mkdir -p ~/strata-validation/wsl && cd ~/strata-validation/wsl
   u=https://raw.githubusercontent.com/reldo-dev/Strata/claude/local-inference-runtime-0euzj5/docs/cloud-experiments/wsl
   for f in wsl_probe.py wsl_config.py isolation_driver.py wsl-smoke-plan.json wsl_smoke.sh; do curl -fsSLO "$u/$f"; done
   ```

3. **WSL, the checks (no model).** Give the production run config as Windows shows it, and `conctest2.py`:

   ```sh
   sh wsl_smoke.sh 'C:\Users\YOU\AppData\Local\Strata\install\strata-TAG.json' /mnt/c/path/to/conctest2.py
   ```

   It prints the probe's verdict and runs tomorrow's `--check` (conctest2.py against the mock engine). Exit 0 is GO,
   exit 3 is DEFER with the reasons. A DEFER for a memory limit or a CUDA problem is not worked around: test on Ubuntu.

4. **Only after a GO: stop production, then the GPU smoke test.**

   ```powershell
   powershell -ExecutionPolicy Bypass -File windows_prepare.ps1 -StopProduction
   ```

   ```sh
   sh wsl_smoke.sh 'C:\Users\YOU\...\strata-TAG.json' /mnt/c/path/to/conctest2.py --gpu
   ```

   The probe runs again first and refuses if Strata still runs on Windows or the VRAM is in use. Loading from `/mnt/c` is
   slow; the plan allows an hour per arm. If A1's engine refuses `--kv-resident` under WSL, add `--no-kv-resident`.

5. **Read the result** in `~/strata-validation/wsl-smoke-DATE/gpu/summary.md`:
   - A1 exit 0 with `A1-isolation.json` "PASS": the bundle's engine and server load the model on the 4060 under the
     bundled CUDA runtime and answer each request with its own answer, through a cancel.
   - A6 exit 0 with "PASS": the corrected pool starts ("strata kv-pool: ON") and keeps requests apart. A 503 "busy" is
     counted, not failed: under WSL the pool runs short of room early.
   - A6 exit 10 (void): the pool did not start under WSL. Test it on Ubuntu.
   - Any `cross_talk` entry is a real failure: keep the run folder.

6. **Start production again** as `rollback\HOW-TO-RESTART.txt` in the migration folder says, and check it with
   `strata launch --status`.

## Rollback

- Windows: nothing is changed except the migration folder (delete it when no longer needed) and, with `-StopProduction`,
  production being stopped (start it again as above). No setting, `.wslconfig`, driver or model file is touched.
- WSL: everything is under `~/strata-validation` (`rm -rf ~/strata-validation`). `python3-venv`, if it was installed for
  this, can be removed with `sudo apt remove python3-venv`. No NVIDIA package is installed inside WSL.

## Tomorrow: the move to native Ubuntu 24.04

1. Install Ubuntu 24.04 on the new SSD; then the NVIDIA driver (575 or newer matches the bundle's CUDA 12.9 runtime).
2. Mount the Windows partition read-only (`sudo mount -o ro /dev/nvme…pN /mnt/win`) and copy the models and the migration
   folder to the new SSD. Check the copies: `cd NEW_MODEL_DIR && sha256sum -c /path/to/models.sha256`.
3. Make the Linux run config: `python3 wsl_config.py MIGRATION/configs/.../strata-TAG.json ~/cfg2.json --model-dir NEW_MODEL_DIR`.
   Native Ubuntu can stream the K/V cache, so keep `--kv-resident 16384` (the candidate config).
4. `sh fetch_bundle.sh`, then the plan's single command: `run_validation.sh ~/cfg2.json conctest2.py --check`, then
   `--baseline`, then `--resume` (docs/local-validation-plan.md).
5. The WSL results stay where they are and are not compared with these.

## What was tested here, and what was not

Run in the cloud container (no GPU, not WSL):
- `wsl_probe.py` against a fake `libcuda` written for it, which checks every argument and the struct layouts of the
  virtual memory calls against CUDA 12.9's `cuda.h` and reports leaks. Six cases (normal, a larger pinned cap, a failing
  `cuMemCreate`, no virtual memory support, busy VRAM, an old driver) give the expected verdicts; nothing leaked.
- `wsl_config.py --selftest`: paths, `--flag=path`, `env`, the API key, `--model-dir`, `--no-kv-resident`, the original unchanged.
- `isolation_driver.py` against three fake servers: a correct one (PASS), one that answers with the previous request's
  code (FAIL, cross-talk named), one that never gives a code (FAIL, echo 0%).
- `wsl_smoke.sh` end to end with the six-engine bundle and a Windows-style config: the config converted with the key
  removed, the probe's DEFER (not WSL, no `libcuda`), `--check` run, and no GPU step.

Not run: anything on WSL or the GPU, and `windows_prepare.ps1` (no PowerShell here; read it before running it). The 1 GiB
`cudaHostAlloc` cap under WSL2 is the repository's own note, not measured here; the probe measures it.
