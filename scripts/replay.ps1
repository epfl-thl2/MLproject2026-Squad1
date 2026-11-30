# Replays bot runs from data\runs into data\replayed.
#   .\scripts\replay.ps1 -Run <name> [-Verify]
#   .\scripts\replay.ps1 -All [-Every 4]
param(
    [string]$Run = "",
    [switch]$All,
    [int]$Every = 0,
    [string]$Runs = "",
    [string]$Out = "",
    [string]$Processed = "",
    [string]$Rom = "",
    [switch]$Verify
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Runs) { $Runs = Join-Path $root "data\runs" }
if (-not $Out) { $Out = Join-Path $root "data\replayed" }
if (-not $Processed) { $Processed = Join-Path $root "data\processed" }
New-Item -ItemType Directory -Force $Out | Out-Null
$emu = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$lua = Join-Path $root "lua\safe.lua"
$py  = Join-Path $root ".venv\Scripts\python.exe"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }

if ($All) { $list = @(Get-ChildItem $Runs -Directory) }
elseif ($Run) { $list = @(Get-Item (Join-Path $Runs $Run)) }
else { throw "Pass -Run <name> or -All" }

foreach ($r in $list) {
    if (-not (Test-Path (Join-Path $r.FullName "races.csv"))) { Write-Host "skip $($r.Name) (incomplete)"; continue }
    Write-Host "replay $($r.Name) ..."
    $env:MK_REPLAY_RUN = $r.FullName.Replace("\", "/")
    $env:MK_OUT_ROOT = (Resolve-Path $Out).Path.Replace("\", "/")
    $env:MK_FRAME_EVERY = "$Every"
    $env:MK_LUA_MAIN = "replay.lua"
    $env:MK_ERROR_LOG = (Join-Path $Out "lua_errors.txt").Replace("\", "/")
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $emu -WorkingDirectory (Split-Path $emu) -PassThru -ArgumentList @(
        "`"$Rom`"", "--lua=`"$lua`"")
    if (-not $p.WaitForExit(45 * 60 * 1000)) { Write-Host "    TIMEOUT"; Stop-Process -Id $p.Id -Force }
    $errs = Join-Path $Out "lua_errors.txt"
    if (Test-Path $errs) { Write-Host "    Lua errors:"; Get-Content $errs | Select-Object -Last 12 | ForEach-Object { "      $_" } }
    $report = Join-Path $Out "$($r.Name)_replay_report.txt"
    if (Test-Path $report) { Get-Content $report | ForEach-Object { "    $_" } }
    Write-Host ("    done in {0:n0}s" -f $sw.Elapsed.TotalSeconds)

    $dirs = @(Import-Csv (Join-Path $r.FullName "races.csv") | ForEach-Object { $_.dir })
    if ($Every -gt 0) {
        & $py (Join-Path $root "python\compress_frames.py") @($dirs | ForEach-Object { Join-Path $Out $_ })
    }
    if ($Verify) {
        foreach ($d in $dirs) {
            & $py (Join-Path $root "python\verify_replay.py") (Join-Path $Processed $d) (Join-Path $Out $d)
        }
    }
}
