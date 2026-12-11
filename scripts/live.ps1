# Starts the game for you to play, with the trained model calling out turns.
#   .\scripts\live.ps1 -Model data\models\<run> [-Quiet]
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [int]$Every = 8,
    [switch]$Quiet,
    [string]$Rom = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py  = Join-Path $root ".venv\Scripts\python.exe"
$emu = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$lua = Join-Path $root "lua\live.lua"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }
$Model = (Resolve-Path $Model).Path
$dir = Join-Path $root "data\live"
New-Item -ItemType Directory -Force $dir | Out-Null
Remove-Item (Join-Path $dir "*") -ErrorAction SilentlyContinue

$env:MK_LIVE_DIR = $dir.Replace("\", "/")
$env:MK_LIVE_EVERY = "$Every"
$game = Start-Process -FilePath $emu -WorkingDirectory (Split-Path $emu) -PassThru -ArgumentList @(
    "`"$Rom`"", "--lua=`"$lua`"")
$pyArgs = @((Join-Path $root "python\live.py"), $Model, "--dir", $dir)
if ($Quiet) { $pyArgs += "--quiet" }
try { & $py @pyArgs }
finally { if (-not $game.HasExited) { Stop-Process -Id $game.Id -Force } }
