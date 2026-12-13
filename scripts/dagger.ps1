# DAgger with the simulated blind player: the model learns from the screens a blind player
# really gets into (off the line, facing walls), not only from good drivers.
# Each round k:
#   1. builds the dataset (with the sim races of the earlier rounds) and trains models\dagger\round<k>.pt
#   2. the simulated blind player races with it (tag r<k>, the same -Seed every round, so the races are twins)
#   3. eval_sim.py compares every round so far with round 0: finished races, time off the line, walls...
# Round k's races are only trained on from round k+1, so each round is measured on races its model never saw.
# At the end it trains models\dagger\final.pt on everything (copy it to models\direction.pt to use it live).
#
#   .\scripts\dagger.ps1                               3 rounds, 2 runs x 4 cups x 4 races each
#   .\scripts\dagger.ps1 -Rounds 4 -Runs 3 -Workers 4
#   .\scripts\dagger.ps1 -WithTest                     also a --test runs model and eval_cues every round
#   .\scripts\dagger.ps1 -Rounds 3                     again after a crash: finished steps are skipped
# Needs models\direction_test_val.pt with tuned cue settings (train_direction.py --test val, then
# eval_cues.py --sweep and --save), or another checkpoint passed as -DecisionFrom.
param(
    [int]$Rounds = 3,
    [int]$Runs = 2,
    [int]$Workers = 4,
    [int]$Seed = 1000,
    [int[]]$Cups = @(0, 1, 2, 3),
    [int]$Epochs = 10,
    [int]$RaceMinutes = 10,
    [string]$DecisionFrom = "",
    [string]$Rom = "",
    [switch]$WithTest,
    [switch]$NoFinal
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$processed = Join-Path $root "data\processed"
$out = Join-Path $root "models\dagger"
$log = Join-Path $out "rounds.csv"
New-Item -ItemType Directory -Force $out | Out-Null
if (-not $DecisionFrom) { $DecisionFrom = Join-Path $root "models\direction_test_val.pt" }
if (-not (Test-Path $DecisionFrom)) {
    throw "No cue settings at $DecisionFrom. Train with --test val and run eval_cues.py --sweep / --save first, or pass -DecisionFrom."
}
$DecisionFrom = (Resolve-Path $DecisionFrom).Path

function Invoke-Python([string]$script, [string[]]$arguments, [string]$saveTo = "") {
    $file = Join-Path $root "python\$script"
    Write-Host "`n> python $script $($arguments -join ' ')"
    if ($saveTo) { & $py $file @arguments | Tee-Object -FilePath $saveTo } else { & $py $file @arguments }
    if ($LASTEXITCODE -ne 0) { throw "$script failed (exit code $LASTEXITCODE)" }
}

function Get-TagRaces([string]$tag) {
    # the sim race folders recorded with this tag (bot_collect.ps1 writes sim.json in each)
    @(Get-ChildItem $processed -Directory -Filter "*__sim*" -ErrorAction SilentlyContinue | Where-Object {
        $f = Join-Path $_.FullName "sim.json"
        (Test-Path $f) -and ((Get-Content $f -Raw | ConvertFrom-Json).tag -eq $tag)
    })
}

function Update-Model([string]$path, [string]$test) {
    Invoke-Python "build_dataset.py" @()
    Invoke-Python "train_direction.py" @("--test", $test, "--decision-from", $DecisionFrom,
        "--epochs", "$Epochs", "--out", $path)
}

if (-not (Test-Path $log)) { "round,model,tag,races,hours" | Out-File -Encoding utf8 $log }
$tags = @()
for ($k = 0; $k -lt $Rounds; $k++) {
    $tag = "r$k"
    $tags += $tag
    $model = Join-Path $out "round$k.pt"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Write-Host ("`n===== round {0} of {1} =====" -f ($k + 1), $Rounds)

    # 1. the model of this round, trained on everything recorded so far
    if (Test-Path $model) {
        Write-Host "round $k model already trained: $model"
    } else {
        Update-Model $model "none"
        if ($WithTest) {
            # same data without the held-out runs: image accuracy on the fixed bot/AI test races and the sim ones
            $testModel = Join-Path $out "round${k}_test.pt"
            Invoke-Python "train_direction.py" @("--test", "runs", "--decision-from", $DecisionFrom,
                "--epochs", "$Epochs", "--out", $testModel)
            Invoke-Python "eval_cues.py" @($testModel) (Join-Path $out "round${k}_cues.txt")
        }
    }

    # 2. the simulated blind player races with it
    $races = Get-TagRaces $tag
    if ($races.Count -gt 0) {
        Write-Host "round $k races already recorded ($($races.Count)), not collected again (delete them to redo)"
    } else {
        $collect = @{ Driver = "sim"; Model = $model; Tag = $tag; Seed = $Seed; Runs = $Runs; Workers = $Workers
                      Cups = $Cups; RaceMinutes = $RaceMinutes }
        if ($Rom) { $collect.Rom = $Rom }
        & (Join-Path $PSScriptRoot "bot_collect.ps1") @collect
        $races = Get-TagRaces $tag
        if ($races.Count -eq 0) { throw "round ${k}: no sim races were recorded, see data\live\sim*\assist_err.log" }
    }

    # 3. how this round's player does compared with the earlier rounds
    Invoke-Python "eval_sim.py" (@("--tags") + $tags + @("--race-minutes", "$RaceMinutes",
        "--out", (Join-Path $out "sim_races.csv"))) (Join-Path $out "round${k}_sim.txt")
    "$k,$model,$tag,$($races.Count),$([Math]::Round($sw.Elapsed.TotalHours, 2))" | Out-File -Append -Encoding utf8 $log
}

if (-not $NoFinal) {
    # the last round's races are not in any round model yet
    $final = Join-Path $out "final.pt"
    Write-Host "`n===== final model on everything ====="
    Update-Model $final "none"
    Write-Host "`nDone. Live model: $final (copy it to models\direction.pt to use it)."
}
Write-Host "Results per round: $out\round*_sim.txt$(if ($WithTest) { ' and round*_cues.txt' }), log: $log"
