# Starts the game. -Overlay also loads lua\overlay.lua.
param(
    [switch]$Overlay,
    [string]$Rom = ""
)
$root = Split-Path $PSScriptRoot -Parent
$emu  = Join-Path $root "tools\BizHawk\EmuHawk.exe"
if (-not $Rom) { $Rom = (Get-ChildItem $root -Filter *.z64 | Select-Object -First 1).FullName }
if (-not (Test-Path $Rom)) { throw "ROM not found. Pass -Rom <path to .z64>." }

$argList = @("`"$Rom`"")
if ($Overlay) { $argList += "--lua=`"$(Join-Path $root 'lua\overlay.lua')`"" }
Start-Process -FilePath $emu -ArgumentList $argList -WorkingDirectory (Split-Path $emu)
