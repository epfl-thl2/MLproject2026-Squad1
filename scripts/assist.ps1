# Starts the game with the voice assistant. Close the emulator to stop both.
param(
    [string]$Model = "",
    [string]$Rom = ""
)
$root = Split-Path $PSScriptRoot -Parent
$emu  = Join-Path $root "tools\BizHawk\EmuHawk.exe"
$py   = Join-Path $root ".venv\Scripts\python.exe"
if (-not $Model) { $Model = Join-Path $root "models\direction.pt" }
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }
if (-not (Test-Path $Model)) { throw "No model at $Model. Train one with python\train_direction.py --test none." }

if (-not (Test-Path (Join-Path $root "data\voices\en\LEFT.wav"))) { & $py (Join-Path $root "python\make_voices.py") }
$live = Join-Path $root "data\live"
New-Item -ItemType Directory -Force $live | Out-Null
Remove-Item (Join-Path $live "latest.txt") -ErrorAction SilentlyContinue
$env:MK_LIVE_DIR = $live

$game = Start-Process -FilePath $emu -PassThru -WorkingDirectory (Split-Path $emu) `
    -ArgumentList "`"$Rom`"", "--lua=`"$(Join-Path $root 'lua\assist.lua')`""
$assistant = Start-Process -FilePath $py -PassThru -NoNewWindow `
    -ArgumentList "`"$(Join-Path $root 'python\assist.py')`"", "--live", "`"$live`"", "--model", "`"$Model`""
$game.WaitForExit()
Stop-Process -Id $assistant.Id -ErrorAction SilentlyContinue
