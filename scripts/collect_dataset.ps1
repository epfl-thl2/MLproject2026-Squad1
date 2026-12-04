# Collects training data (our bot and the game AI, picked at random per cup) and builds
# data\dataset\index.csv from everything in data\processed.
#   .\scripts\collect_dataset.ps1
#   .\scripts\collect_dataset.ps1 -Runs 20
param(
    [int]$Runs = 10,
    [int]$Workers = 4,
    [int[]]$Cups = @(0, 1, 2, 3),
    [int]$Races = 4,
    [string]$Out = "",
    [string]$RunsRoot = "",
    [string]$Dataset = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Out) { $Out = Join-Path $root "data\processed" }
if (-not $RunsRoot) { $RunsRoot = Join-Path $root "data\runs" }
if (-not $Dataset) { $Dataset = Join-Path $root "data\dataset" }
$errors = Join-Path $root "data\lua_errors.txt"
$seen = if (Test-Path $errors) { @(Get-Content $errors).Count } else { 0 }
$sw = [Diagnostics.Stopwatch]::StartNew()

& (Join-Path $PSScriptRoot "bot_collect.ps1") -Runs $Runs -Workers $Workers -Cups $Cups -Races $Races `
    -Driver mix -Out $Out -RunsRoot $RunsRoot
Write-Host ("`nCollection finished in {0:n0} min." -f $sw.Elapsed.TotalMinutes)

if (Test-Path $errors) {
    $new = @(Get-Content $errors) | Select-Object -Skip $seen
    if ($new) {
        Write-Host "Lua errors during this collection (see data\lua_errors.txt):"
        $new | ForEach-Object { Write-Host "  $_" }
    }
}

Write-Host "`nBuilding the dataset..."
& (Join-Path $root ".venv\Scripts\python.exe") (Join-Path $root "python\build_dataset.py") `
    --processed $Out --out $Dataset
if ($LASTEXITCODE -ne 0) { throw "build_dataset.py failed" }

Write-Host "`nDone. Training data: $Dataset\index.csv"
Write-Host "Commit the new replay logs in $RunsRoot (small, and the master copy of every race)."
