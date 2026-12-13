# Runs the bot over GP cups and saves the races to data\processed.
#   .\scripts\bot_collect.ps1 -Runs 5
#   .\scripts\bot_collect.ps1 -Runs 10 -Workers 4    (4 emulators at once)
#   .\scripts\bot_collect.ps1 -Cups 0 -Races 1       (quick test)
#   .\scripts\bot_collect.ps1 -Driver sim -Model models\direction.pt   (simulated blind player)
#   .\scripts\bot_collect.ps1 -Driver sim -Mode argmax -Tag argmax -Seed 1000
#       -Mode overrides the cue decision stored in the model; -Tag goes into the run names
#       (sim<Tag><seed>_...) so settings don't overwrite each other: compare them with python\eval_sim.py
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
    [int]$TimeoutMin = 90,
    [ValidateSet("bot", "ai", "mix", "sim")]
    [string]$Driver = "bot",
    [string]$Model = "",    # sim: the model the simulated player listens to
    [ValidateSet("spoken", "continuous", "mix")]
    [string]$Listen = "mix",
    [ValidateSet("argmax", "cost", "angle", "blend")]
    [string]$Mode = "",     # sim: cue decision instead of the one stored in the model
    [ValidatePattern('^[A-Za-z0-9]*$')]
    [string]$Tag = "",      # letters and digits only, added to the run names
    [int]$RaceMinutes = 10,
    [int]$Workers = 1,
    [int]$Slot = -1,        # set internally for each worker
    [switch]$DebugLog
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

if ($Workers -gt 1 -and $Slot -lt 0) {
    # each worker gets its own copy of BizHawk, so save files and config don't clash
    $jobs = foreach ($k in 0..($Workers - 1)) {
        $dir = Join-Path $root "tools\BizHawk_w$k"
        if (-not (Test-Path $dir)) {
            robocopy (Join-Path $root "tools\BizHawk") $dir /E /NFL /NDL /NJH /NJS /NP | Out-Null
        }
        $p = @{} + $PSBoundParameters
        $p.Slot = $k
        $p.DebugLog = [bool]$DebugLog
        foreach ($key in "Out", "Rom", "RunsRoot", "Model") {
            if ($p[$key]) { $p[$key] = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p[$key]) }
        }
        Start-Job -ScriptBlock { param($script, $p) & $script @p } -ArgumentList $PSCommandPath, $p
    }
    try {
        while ($jobs | Where-Object { $_.State -eq "Running" }) {
            $jobs | Receive-Job
            Start-Sleep -Seconds 5
        }
        $jobs | Receive-Job
    } finally {
        $jobs | Stop-Job
        $jobs | Remove-Job -Force
    }
    exit 0
}

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not $Out) { $Out = Join-Path $root "data\processed" }
New-Item -ItemType Directory -Force $Out | Out-Null
$emu = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$tag = ""
if ($Slot -ge 0) {
    $emu = Join-Path $root "tools\BizHawk_w$Slot\EmuHawk.exe"
    $tag = "[w$Slot] "
    $null = Get-Random -SetSeed ([Environment]::TickCount + 7919 * $Slot + $PID)
}
$lua = Join-Path $root "lua\safe.lua"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }
$cupNames = "mushroom", "flower", "star", "special"

$assistant = $null
if ($Driver -eq "sim") {
    if (-not $Model) { $Model = Join-Path $root "models\direction.pt" }
    $simDir = Join-Path $root ("data\live\sim" + [Math]::Max($Slot, 0))
    New-Item -ItemType Directory -Force $simDir | Out-Null
    Remove-Item (Join-Path $simDir "*.txt") -ErrorAction SilentlyContinue
    $env:MK_SIM_DIR = $simDir.Replace("\", "/")
    $env:MK_LISTEN = $Listen
    $assistArgs = @("`"$(Join-Path $root 'python\assist.py')`"", "--live", "`"$simDir`"", "--sim", "--model", "`"$Model`"")
    if ($Mode) { $assistArgs += @("--mode", $Mode) }
    $assistant = Start-Process -FilePath $py -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $simDir "assist_out.log") -RedirectStandardError (Join-Path $simDir "assist_err.log") `
        -ArgumentList $assistArgs
}

try {
    $job = -1
    for ($r = 1; $r -le $Runs; $r++) {
        foreach ($cup in $Cups) {
            $job++
            if ($Slot -ge 0 -and ($job % $Workers) -ne $Slot) { continue }
            $s  = if ($Seed -ge 0) { $Seed + $r - 1 } else { Get-Random -Maximum 1000000 }
            # with -Seed, a random cc and character follow from the seed, so the same -Seed gives the same races
            $engine = if ($CC -ge 0) { $CC } elseif ($Seed -ge 0) { $s % 3 } else { Get-Random -Maximum 3 }
            $ch = if ($Char -ge 0) { $Char } elseif ($Seed -ge 0) { [int][Math]::Floor($s / 3) % 8 } else { Get-Random -Maximum 8 }
            $who = if ($Driver -eq "mix") { Get-Random "bot", "ai" } else { $Driver }
            $run = "{0}{1}{2}_{3}_cc{4}_c{5}" -f $who, $Tag, $s, $cupNames[$cup], $engine, $ch

            $env:MK_CUP = "$cup"; $env:MK_CC = "$engine"; $env:MK_CHAR = "$ch"; $env:MK_SEED = "$s"
            $env:MK_DRIVER = $who; $env:MK_RACES = "$Races"; $env:MK_FRAME_EVERY = "$Every"; $env:MK_RUN_ID = $run
            $env:MK_OUT_ROOT = (Resolve-Path $Out).Path.Replace("\", "/")
            $env:MK_RUNS_ROOT = (Join-Path $root "data\runs").Replace("\", "/")
            if ($RunsRoot) { $env:MK_RUNS_ROOT = $RunsRoot.Replace("\", "/") }
            $env:MK_DEBUG = if ($DebugLog) { "1" } else { "0" }
            $env:MK_RACE_MINUTES = "$RaceMinutes"

            Write-Host ("{0}run {1}/{2}  {3} cup  {4}cc  char {5}  seed {6}  driver {7}" -f $tag, $r, $Runs, $cupNames[$cup], (50 * ($engine + 1)), $ch, $s, $who)
            $env:MK_LUA_MAIN = "bot.lua"
            $env:MK_ERROR_LOG = (Join-Path $root "data\lua_errors.txt").Replace("\", "/")
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $p = Start-Process -FilePath $emu -WorkingDirectory (Split-Path $emu) -PassThru -ArgumentList @(
                "`"$Rom`"", "--lua=`"$lua`"")
            if (-not $p.WaitForExit($TimeoutMin * 60 * 1000)) {
                Write-Host "$tag    TIMEOUT after $TimeoutMin min: closing the emulator and moving on"
                Stop-Process -Id $p.Id -Force
            }
            $made = @(Get-ChildItem $Out -Directory -Filter "*__$($run)_r*")
            foreach ($d in $made) {
                $n = 0; $csv = Join-Path $d.FullName "telemetry.csv"
                if (Test-Path $csv) { $n = (Get-Content $csv | Measure-Object -Line).Lines - 1 }
                Write-Host ("{0}    {1}: {2} frames" -f $tag, $d.Name, $n)
            }
            if ($Driver -eq "sim") {
                # which assistant the simulated player listened to, for python\eval_sim.py
                $usedMode = if ($Mode) { $Mode } else { "stored" }
                $info = @{ tag = $Tag; model = $Model; mode = $usedMode; listen = $Listen } | ConvertTo-Json
                foreach ($d in $made) { $info | Out-File -Encoding utf8 (Join-Path $d.FullName "sim.json") }
            }
            if ($made.Count -gt 0) {
                & $py (Join-Path $root "python\compress_frames.py") @($made | ForEach-Object { $_.FullName })
            }
            $free = (Get-PSDrive (Split-Path (Resolve-Path $Out) -Qualifier).TrimEnd(':')).Free / 1GB
            if ($free -lt $MinFreeGB) {
                Write-Host ("{0}Stopping: only {1:n1} GB free on disk (limit {2} GB)." -f $tag, $free, $MinFreeGB)
                exit 0
            }
            Write-Host ("{0}    done in {1:n0}s" -f $tag, $sw.Elapsed.TotalSeconds)
        }
    }
} finally {
    if ($assistant) { Stop-Process -Id $assistant.Id -Force -ErrorAction SilentlyContinue }
}
