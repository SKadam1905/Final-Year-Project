<#
The whole sequence unattended, for when other programs must be closed to leave enough memory (Claude Code included):

    powershell -ExecutionPolicy Bypass -File scripts\public_finetune_tonight.ps1

Close VS Code, Claude Code and browsers, plug the laptop in, and start this from a plain PowerShell window. In order,
stopping at the first step that fails:
    1. prepares data\processed\jhu_1024 if it is missing;
    2. runs the full test suite (scripts\test_low_memory.ps1);
    3. runs one real epoch and validation and checks peak commit (public_finetune.ps1 -TestOneEpoch);
    4. only if that passed, starts the overnight run.
Everything is also written to results\public_finetune\tonight.log. In the morning:
    powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1
#>
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "results\public_finetune"
New-Item -ItemType Directory -Force $out | Out-Null
Start-Transcript -Path (Join-Path $out "tonight.log") -Append | Out-Null
Set-Location $root
$python = Join-Path $root "venv\Scripts\python.exe"

function Stop-Here([string]$why) {
    Write-Host "STOPPED: $why"
    Stop-Transcript | Out-Null
    exit 1
}

if (-not (Test-Path "data\processed\jhu_1024\index.csv")) {
    Write-Host "=== 1. Preparing the 1024 px dataset"
    Push-Location backend
    & $python -m ml.prepare_dataset jhu_1024 --workers 2
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -ne 0) { Stop-Here "preparing the dataset failed" }
    & $python scripts\check_jhu_dataset.py --dataset jhu_1024 --skip-raw
    if ($LASTEXITCODE -ne 0) { Stop-Here "the density maps did not pass their check" }
} else {
    Write-Host "=== 1. data\processed\jhu_1024 is already there"
}

Write-Host "=== 2. Full test suite"
& powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test_low_memory.ps1
if ($LASTEXITCODE -ne 0) { Stop-Here "a test file failed, so nothing was trained" }

Write-Host "=== 3. One real epoch and validation"
& powershell -NoProfile -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -TestOneEpoch
if ($LASTEXITCODE -ne 0) { Stop-Here "the memory test did not pass, so the overnight run stays off" }

Write-Host "=== 4. The overnight run"
& powershell -NoProfile -ExecutionPolicy Bypass -File scripts\public_finetune.ps1
if ($LASTEXITCODE -ne 0) { Stop-Here "the overnight run did not start" }
Stop-Transcript | Out-Null
