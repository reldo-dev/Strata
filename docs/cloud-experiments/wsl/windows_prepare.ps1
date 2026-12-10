<#
.SYNOPSIS
  Gets the Windows side ready for the WSL smoke test and for tomorrow's move to native Ubuntu. Copies; never moves or deletes.

.DESCRIPTION
  Run in Windows PowerShell (no administrator rights needed):

    powershell -ExecutionPolicy Bypass -File windows_prepare.ps1 -Include C:\path\to\conctest2-folder [-HashModels] [-StopProduction]

  It writes one folder, -Dest (default %USERPROFILE%\strata-migration-DATE):
    inventory\     what is installed and running: the run configs, settings, presets, processes, `strata launch --status`,
                   the GPU driver (nvidia-smi), WSL (wsl -l -v, .wslconfig);
    configs\       copies of the run configs (strata-*.json), settings.json, app-settings.json, run-defaults.json and launch-presets;
    bench\         copies of each -Include folder (conctest2.py, its results, logs, reports); files over 200 MB are listed, not copied;
    models.txt     every model file the run configs name, with size and date (the files themselves stay where they are);
    models.sha256  with -HashModels: their SHA-256 in `sha256sum -c` format, to check the copies on Ubuntu tomorrow;
    rollback\      with -StopProduction: what was running before it was stopped, and how to start it again;
    manifest.json  every copied file with its SHA-256;  README.txt  tomorrow's steps.

  -StopProduction stops production with `strata launch --stop` and waits for it to end. It never kills a process: if Strata
  is still running (the desktop app), it says so and stops. Start production again as rollback\HOW-TO-RESTART.txt says.
  The run configs, settings and models are only read. Some run configs hold the API key ("api_key"): the copies stay on
  this computer; README.txt names them.

  Not run in the cloud where it was written (no PowerShell there): read what it does before running it.
#>
param(
    [string]$Dest = (Join-Path $env:USERPROFILE ("strata-migration-" + (Get-Date -Format yyyyMMdd))),
    [string[]]$Include = @(),
    [switch]$StopProduction,
    [switch]$HashModels,
    [int]$MaxCopyMB = 200
)
$ErrorActionPreference = "Stop"
$utf8 = New-Object System.Text.UTF8Encoding $false
function Write-Lf([string]$path, [string[]]$lines) { [IO.File]::WriteAllText($path, (($lines -join "`n") + "`n"), $utf8) }
function Run-Text([string]$exe, [string[]]$argv) {
    try { return (& $exe @argv 2>&1 | Out-String) } catch { return "($exe $($argv -join ' ') failed: $($_.Exception.Message))" }
}
function Safe-Name([string]$p) { return ($p -replace '[:\\/ ]+', '_').Trim('_') }

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
foreach ($d in "inventory", "configs", "bench", "rollback") { New-Item -ItemType Directory -Force -Path (Join-Path $Dest $d) | Out-Null }
$inv = Join-Path $Dest "inventory"
Write-Host "windows_prepare: writing to $Dest"

# ---------------------------------------------------------------- where Strata keeps things (strata_control/discovery.py)
$appData = Join-Path $env:APPDATA "Strata"            # the Terminal: settings.json, launch-presets\, run-defaults.json
$localData = Join-Path $env:LOCALAPPDATA "Strata"     # the app: app-settings.json, install\ (run configs), components\
$installs = New-Object System.Collections.Generic.List[string]
$installs.Add((Join-Path $localData "install"))
$settingsFiles = @((Join-Path $appData "settings.json"), (Join-Path $localData "app-settings.json"), (Join-Path $appData "run-defaults.json"))
foreach ($sf in $settingsFiles) {
    if (Test-Path $sf) {
        try {
            $j = Get-Content -Raw -Path $sf | ConvertFrom-Json
            foreach ($k in "installs", "install_dirs") {
                if ($j.PSObject.Properties.Name -contains $k) { foreach ($p in $j.$k) { if ($p -is [string]) { $installs.Add($p) } elseif ($p.path) { $installs.Add($p.path) } } }
            }
        } catch { Write-Host "windows_prepare: could not read $sf ($($_.Exception.Message))" }
    }
}
$installs = $installs | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique

# ---------------------------------------------------------------- run configs and the model files they name
$configs = @()
foreach ($dir in $installs) {
    $configs += Get-ChildItem -Path $dir -Filter "strata-*.json" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "*.shared-settings.json" }
}
$models = @{}
$withKey = @()
$cfgLines = @()
foreach ($c in $configs) {
    $cfgLines += $c.FullName
    try { $j = Get-Content -Raw -Path $c.FullName | ConvertFrom-Json } catch { $cfgLines += "  (not JSON)"; continue }
    if ($j.PSObject.Properties.Name -contains "api_key" -and "$($j.api_key)" -ne "none" -and "$($j.api_key)" -ne "") { $withKey += $c.FullName }
    $cfgLines += "  exe: $($j.exe)"
    foreach ($a in @($j.args)) {
        $s = "$a"
        if ($s -match '\.(gguf|pack)$' -and (Test-Path -LiteralPath $s)) { $models[(Resolve-Path -LiteralPath $s).Path] = $true }
    }
    $sub = Join-Path (Join-Path $Dest "configs") (Safe-Name $c.DirectoryName)
    New-Item -ItemType Directory -Force -Path $sub | Out-Null
    Copy-Item -LiteralPath $c.FullName -Destination $sub
}
Write-Lf (Join-Path $inv "run-configs.txt") $cfgLines
foreach ($sf in $settingsFiles) { if (Test-Path $sf) { Copy-Item -LiteralPath $sf -Destination (Join-Path $Dest "configs") } }
$presets = Join-Path $appData "launch-presets"
if (Test-Path $presets) { Copy-Item -Recurse -Force -LiteralPath $presets -Destination (Join-Path $Dest "configs") }

$mLines = @("# path`tbytes`tmodified (the files stay where they are; copy them to Ubuntu tomorrow)")
foreach ($m in ($models.Keys | Sort-Object)) {
    $fi = Get-Item -LiteralPath $m
    $mLines += "$($fi.FullName)`t$($fi.Length)`t$($fi.LastWriteTime.ToString('s'))"
}
Write-Lf (Join-Path $Dest "models.txt") $mLines
$totalGB = [math]::Round((($models.Keys | ForEach-Object { (Get-Item -LiteralPath $_).Length }) | Measure-Object -Sum).Sum / 1GB, 1)
Write-Host "windows_prepare: $($configs.Count) run config(s), $($models.Count) model file(s), $totalGB GB"
if ($HashModels) {
    $h = @()
    foreach ($m in ($models.Keys | Sort-Object)) {
        Write-Host "windows_prepare: SHA-256 of $m (a few minutes per 10 GB)"
        $h += ((Get-FileHash -Algorithm SHA256 -LiteralPath $m).Hash.ToLower() + "  " + (Split-Path -Leaf $m))
    }
    Write-Lf (Join-Path $Dest "models.sha256") $h
}

# ---------------------------------------------------------------- the benchmark driver and the historical results
$big = @()
foreach ($inc in $Include) {
    if (-not (Test-Path -LiteralPath $inc)) { Write-Host "windows_prepare: -Include $inc not found"; continue }
    $root = (Resolve-Path -LiteralPath $inc).Path
    $to = Join-Path (Join-Path $Dest "bench") (Safe-Name $root)
    $items = if ((Get-Item -LiteralPath $root).PSIsContainer) { Get-ChildItem -LiteralPath $root -Recurse -File } else { @(Get-Item -LiteralPath $root) }
    foreach ($f in $items) {
        if ($f.Length -gt ($MaxCopyMB * 1MB)) { $big += "$($f.FullName)`t$($f.Length)"; continue }
        $rel = if ((Get-Item -LiteralPath $root).PSIsContainer) { $f.FullName.Substring($root.Length).TrimStart('\') } else { $f.Name }
        $target = Join-Path $to $rel
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $f.FullName -Destination $target
    }
}
if ($big.Count) { Write-Lf (Join-Path $Dest "bench\not-copied-large-files.txt") $big }

# ---------------------------------------------------------------- what is running, the GPU, WSL
$strataCmd = Get-Command strata -ErrorAction SilentlyContinue
$status = if ($strataCmd) { Run-Text "strata" @("launch", "--status") } else { "(no strata command on PATH)" }
$presetList = if ($strataCmd) { Run-Text "strata" @("launch", "--list-presets") } else { "" }
Write-Lf (Join-Path $inv "launch-status.txt") @($status)
Write-Lf (Join-Path $inv "launch-presets.txt") @($presetList)
function Strata-Procs {
    Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like "strata*" -or ($_.CommandLine -and $_.CommandLine -match 'serve[\\/]server\.py|serve\.server|strata_control')
    } | Select-Object ProcessId, Name, CommandLine
}
$procs = @(Strata-Procs)
$procs | Export-Csv -NoTypeInformation -Path (Join-Path $inv "processes.csv")
$smi = Join-Path $env:SystemRoot "System32\nvidia-smi.exe"
if (-not (Test-Path $smi)) { $smi = "nvidia-smi" }
Write-Lf (Join-Path $inv "nvidia-smi.txt") @((Run-Text $smi @()))
Write-Lf (Join-Path $inv "wsl.txt") @((Run-Text "wsl.exe" @("--version")), (Run-Text "wsl.exe" @("-l", "-v")))
$wslcfg = Join-Path $env:USERPROFILE ".wslconfig"
if (Test-Path $wslcfg) { Copy-Item -LiteralPath $wslcfg -Destination (Join-Path $inv "wslconfig.txt") }

# ---------------------------------------------------------------- stop production (optional)
if ($StopProduction) {
    $rb = Join-Path $Dest "rollback"
    Write-Lf (Join-Path $rb "before-stop-status.txt") @($status)
    $procs | Export-Csv -NoTypeInformation -Path (Join-Path $rb "before-stop-processes.csv")
    Write-Lf (Join-Path $rb "HOW-TO-RESTART.txt") @(
        "Production was stopped by windows_prepare.ps1 on $(Get-Date -Format s).",
        "Nothing else was changed: the run configs, settings and models are as they were.",
        "To start it again, the way it ran before (see before-stop-status.txt and before-stop-processes.csv):",
        "  - the Strata app: open it again; or",
        "  - the Terminal: strata launch --preset NAME --yes --no-tui   (the presets are in ..\inventory\launch-presets.txt),",
        "    or simply: strata launch",
        "Then check: strata launch --status")
    if ($strataCmd) {
        Write-Host "windows_prepare: strata launch --stop"
        Write-Lf (Join-Path $rb "stop-output.txt") @((Run-Text "strata" @("launch", "--stop")))
    }
    $left = @()
    for ($i = 0; $i -lt 30; $i++) {
        $left = @(Strata-Procs | Where-Object { $_.Name -like "strata*" -or $_.CommandLine -match 'serve' })
        if (-not $left.Count) { break }
        Start-Sleep -Seconds 1
    }
    if ($left.Count) {
        $left | Format-Table -AutoSize | Out-String | Write-Host
        Write-Host "windows_prepare: Strata is still running (above). It is not killed: quit the Strata app from its tray icon,"
        Write-Host "then run this script again with -StopProduction. Do not load a model in WSL until this is clear."
        exit 3
    }
    Write-Lf (Join-Path $rb "after-stop-nvidia-smi.txt") @((Run-Text $smi @()))
    Write-Host "windows_prepare: production is stopped (nvidia-smi after: rollback\after-stop-nvidia-smi.txt)"
}

# ---------------------------------------------------------------- manifest and README
$man = @()
Get-ChildItem -LiteralPath $Dest -Recurse -File | Where-Object { $_.Name -ne "manifest.json" } | ForEach-Object {
    $man += [pscustomobject]@{ path = $_.FullName.Substring($Dest.Length).TrimStart('\'); bytes = $_.Length;
                               sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower() }
}
[IO.File]::WriteAllText((Join-Path $Dest "manifest.json"), ($man | ConvertTo-Json -Depth 3), $utf8)
$keyNote = if ($withKey.Count) { "These run configs hold an API key; their copies are in configs\ (keep the folder private):`n  " + ($withKey -join "`n  ") } else { "No run config holds an API key." }
Write-Lf (Join-Path $Dest "README.txt") @(
    "Strata migration folder, made $(Get-Date -Format s) on $env:COMPUTERNAME.",
    "",
    "Model files: models.txt ($($models.Count) files, $totalGB GB). They were not copied. On Ubuntu tomorrow, mount the Windows",
    "partition read-only, copy them to the new SSD, then check them: cd NEW_MODEL_DIR && sha256sum -c models.sha256",
    "(models.sha256 exists only with -HashModels).",
    "Run configs: configs\. Make the Linux copy with wsl_config.py: python3 wsl_config.py configs\...\strata-TAG.json",
    "  linux-config.json --model-dir NEW_MODEL_DIR   (on Ubuntu, --root C=/mnt/win maps C: when the models are read in place).",
    "Benchmark driver and results: bench\ (large files: bench\not-copied-large-files.txt).",
    $keyNote,
    "Rollback: this folder can be deleted; nothing else was changed. If -StopProduction was used: rollback\HOW-TO-RESTART.txt.")
Write-Host "windows_prepare: done. $Dest\README.txt says what is where."
