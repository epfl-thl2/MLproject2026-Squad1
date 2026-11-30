# Extracts every movie in data\movies\<track>\*.bk2 to data\processed\<track>__<movie>\
#   .\scripts\extract_all.ps1 [-Every 4] [-Force]
param(
    [string]$Movies = "",
    [string]$Out = "",
    [int]$Every = 4,
    [string]$Rom = "",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Movies) { $Movies = Join-Path $root "data\movies" }
if (-not $Out)    { $Out    = Join-Path $root "data\processed" }
$emu = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$lua = Join-Path $root "lua\extract.lua"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }

$list = @(Get-ChildItem $Movies -Recurse -Filter *.bk2)
if ($list.Count -eq 0) { Write-Host "No .bk2 movies found under $Movies"; exit 0 }

foreach ($m in $list) {
    $track = $m.Directory.Name
    $dest  = Join-Path $Out ("{0}__{1}" -f $track, $m.BaseName)
    if ((Test-Path (Join-Path $dest "telemetry.csv")) -and -not $Force) {
        Write-Host "skip   $track / $($m.Name) (already extracted)"
        continue
    }
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    New-Item -ItemType Directory -Force (Join-Path $dest "frames") | Out-Null

    @{ track = $track; movie = $m.FullName; frame_every = $Every; fps = 60 } |
        ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $dest "meta.json")

    Write-Host "replay $track / $($m.Name) ..."
    $env:MK_OUT_DIR = (Resolve-Path $dest).Path
    $env:MK_FRAME_EVERY = "$Every"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Start-Process -FilePath $emu -WorkingDirectory (Split-Path $emu) -Wait -ArgumentList @(
        "`"$Rom`"", "--movie=`"$($m.FullName)`"", "--lua=`"$lua`"")
    $rows = 0
    $csv = Join-Path $dest "telemetry.csv"
    if (Test-Path $csv) { $rows = (Get-Content $csv | Measure-Object -Line).Lines - 1 }
    & (Join-Path $root ".venv\Scripts\python.exe") (Join-Path $root "python\compress_frames.py") $dest
    Write-Host ("       {0} frames in {1:n0}s -> {2}" -f $rows, $sw.Elapsed.TotalSeconds, $dest)
}
