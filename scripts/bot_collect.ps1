# Runs the bot over GP cups and saves the races to data\processed.
#   .\scripts\bot_collect.ps1 -Runs 5
#   .\scripts\bot_collect.ps1 -Cups 0 -Races 1    (quick test)
param(
    [int[]]$Cups = @(0, 1, 2, 3),
    [int]$Runs = 1,
    [int]$Races = 4,
    [int]$CC = -1,          # -1 = random
    [int]$Char = -1,        # -1 = random
    [int]$Seed = -1,        # -1 = random
    [int]$Every = 4,
    [string]$Out = "",
    [string]$Rom = "",
    [double]$MinFreeGB = 3,
    [string]$RunsRoot = "",
    [int]$TimeoutMin = 45,
    [switch]$DebugLog
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not $Out) { $Out = Join-Path $root "data\processed" }
New-Item -ItemType Directory -Force $Out | Out-Null
$emu = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$lua = Join-Path $root "lua\safe.lua"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }
$cupNames = "mushroom", "flower", "star", "special"

for ($r = 1; $r -le $Runs; $r++) {
    foreach ($cup in $Cups) {
        $s  = if ($Seed -ge 0) { $Seed + $r - 1 } else { Get-Random -Maximum 1000000 }
        $cc = if ($CC -ge 0) { $CC } else { Get-Random -Maximum 3 }
        $ch = if ($Char -ge 0) { $Char } else { Get-Random -Maximum 8 }
        $run = "bot{0}_{1}_cc{2}_c{3}" -f $s, $cupNames[$cup], $cc, $ch

        $env:MK_CUP = "$cup"; $env:MK_CC = "$cc"; $env:MK_CHAR = "$ch"; $env:MK_SEED = "$s"
        $env:MK_RACES = "$Races"; $env:MK_FRAME_EVERY = "$Every"; $env:MK_RUN_ID = $run
        $env:MK_OUT_ROOT = (Resolve-Path $Out).Path.Replace("\", "/")
        $env:MK_RUNS_ROOT = (Join-Path $root "data\runs").Replace("\", "/")
        if ($RunsRoot) { $env:MK_RUNS_ROOT = $RunsRoot.Replace("\", "/") }
        $env:MK_DEBUG = if ($DebugLog) { "1" } else { "0" }

        Write-Host ("run {0}/{1}  {2} cup  {3}cc  char {4}  seed {5}" -f $r, $Runs, $cupNames[$cup], (50 * ($cc + 1)), $ch, $s)
        $env:MK_LUA_MAIN = "bot.lua"
        $env:MK_ERROR_LOG = (Join-Path $root "data\lua_errors.txt").Replace("\", "/")
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $p = Start-Process -FilePath $emu -WorkingDirectory (Split-Path $emu) -PassThru -ArgumentList @(
            "`"$Rom`"", "--lua=`"$lua`"")
        if (-not $p.WaitForExit($TimeoutMin * 60 * 1000)) {
            Write-Host "    TIMEOUT after $TimeoutMin min: closing the emulator and moving on"
            Stop-Process -Id $p.Id -Force
        }
        $made = @(Get-ChildItem $Out -Directory -Filter "*__$($run)_r*")
        foreach ($d in $made) {
            $n = 0; $csv = Join-Path $d.FullName "telemetry.csv"
            if (Test-Path $csv) { $n = (Get-Content $csv | Measure-Object -Line).Lines - 1 }
            Write-Host ("    {0}: {1} frames" -f $d.Name, $n)
        }
        if ($made.Count -gt 0) {
            & $py (Join-Path $root "python\compress_frames.py") @($made | ForEach-Object { $_.FullName })
        }
        $free = (Get-PSDrive (Split-Path (Resolve-Path $Out) -Qualifier).TrimEnd(':')).Free / 1GB
        if ($free -lt $MinFreeGB) {
            Write-Host ("Stopping: only {0:n1} GB free on disk (limit {1} GB)." -f $free, $MinFreeGB)
            exit 0
        }
        Write-Host ("    done in {0:n0}s" -f $sw.Elapsed.TotalSeconds)
    }
}
