<#
Fine-tune CSRNet on JHU-CROWD++ overnight, within this laptop's memory limit (Phase 7, step 3).

    powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -TestOneEpoch  # one real epoch; checks memory
    powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1                # the overnight run (or resume it)
    powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1          # progress, best val MAE, crashes
    powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -Stop          # stop (the second line resumes)
    powershell -ExecutionPolicy Bypass -File scripts\public_finetune_tonight.ps1        # all of it unattended

Starts from the published Part A weights (backend\ml\weights\public\csrnet_partA_public.pth), never from scratch,
and scores them first under exactly the same settings: that is the MAE to beat (the log's epoch 0). The result goes
to backend\ml\weights\jhu_ft_best.pth (git-ignored). The live system keeps CSRNET_WEIGHTS from .env.

Settings: images at most 1024 px on their longest side, training and evaluation (data\processed\jhu_1024: python -m
ml.prepare_dataset jhu_1024), batch 8 x 256 px crops, mixed precision, no loader workers, atomic checkpoints. Every
epoch is scored on the same random 200 validation images. The rate starts at 2e-6, a fifth of the from-scratch 1e-5,
and halves after 5 epochs without improvement but never drops below 5e-7: the Part A run stopped improving below about
6e-7. It stops after 20 epochs without a better score, or at 150 epochs. When it has finished, the best checkpoint and
the published weights run once on all of val and test (results\public_finetune\final_eval.csv). The kumbh_eval frames
are never used here. Memory is released before each validation, and an image that still does not fit runs in tiles.

The memory rule: the overnight run starts only after -TestOneEpoch has shown that peak commit stays at least -MarginMb
(1.5 GB) below the limit, with these same settings, and only if as much commit is free as that run needed (the test's
use plus the margin). See results\public_finetune\memory_report.md for why commit, not free RAM or VRAM, is what matters.

It runs hidden, so closing the terminal does not stop it. It resumes by itself after a crash (and stops after 3
identical ones: scripts\train_loop.ps1), and Windows will not sleep while it runs. Keep the laptop plugged in, and leave
the lid open unless closing it is set to "do nothing". After a reboot or a stop, run this script again: it continues
from the last finished epoch.
#>
param(
    [int]$Epochs = 150,
    [int]$EarlyStop = 20,
    [int]$Patience = 5,
    [double]$Lr = 2e-6,
    [double]$MinLr = 5e-7,
    [int]$BatchSize = 8,
    [int]$Crop = 256,
    [int]$MaxSide = 1024,
    [int]$ValSubset = 200,
    [int]$MarginMb = 1500,
    [int]$ExpectedUseMb = 2000,  # what -TestOneEpoch needs before it has measured anything
    [int]$MinSystemDriveFreeMb = 6000,
    [switch]$TestOneEpoch,
    [switch]$Stop,
    [switch]$AllowBattery
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = "jhu_ft"
$outDir = "results\public_finetune"
$out = Join-Path $root $outDir
$pidFile = Join-Path $out "train.pid"
$gateFile = Join-Path $out "memory_gate.json"
$label = "batch $BatchSize, crop $Crop, longest side $MaxSide, validation subset $ValSubset"

function Get-Trainer {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ml\.train_csrnet' -and $_.CommandLine -match "--name $name" }
}

$loopAlive = (Test-Path $pidFile) -and [bool](Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue)
if ($Stop) {
    # The loop first, or it would restart python. A checkpoint is replaced atomically, so stopping is safe.
    if ($loopAlive) { & cmd /c "taskkill /PID $(Get-Content $pidFile) /T /F >nul 2>&1" }
    Get-Trainer | ForEach-Object { & cmd /c "taskkill /PID $($_.ProcessId) /T /F >nul 2>&1" }
    if (Test-Path $pidFile) { Remove-Item $pidFile }
    "stopped: $(Get-Date -Format 'yyyy-MM-dd HH:mm'); run scripts\public_finetune.ps1 to resume" | Set-Content (Join-Path $out "train_status.txt")
    Write-Host "Stopped. Resume with: powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1"
    exit 0
}

if ($loopAlive) { throw "Fine-tuning is already running (loop PID $(Get-Content $pidFile)). Check it with: powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1" }
$data = "..\data\processed\jhu_$MaxSide"
$init = "ml\weights\public\csrnet_partA_public.pth"
if (-not (Test-Path (Join-Path $root "backend\$data\index.csv"))) {
    throw "No processed dataset at $data. Run first: cd backend; ..\venv\Scripts\python.exe -m ml.prepare_dataset jhu_$MaxSide --workers 2"
}
if (-not (Test-Path (Join-Path $root "backend\$init"))) { throw "Published weights not found: backend\$init" }
$demo = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($demo) { throw "The demo backend is using the GPU. Stop it first: powershell -ExecutionPolicy Bypass -File scripts\stop_demo.ps1" }
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
if ($battery -and $battery.BatteryStatus -eq 1 -and -not $AllowBattery) {
    throw "The laptop is on battery ($($battery.EstimatedChargeRemaining)%): plug it in first. Training needs mains power, and the GPU slows down on battery."
}

$os = Get-CimInstance Win32_OperatingSystem
$freeCommitMb = [int]($os.FreeVirtualMemory / 1KB)
$limitMb = [int]($os.TotalVirtualMemorySize / 1KB)
$systemDrive = $env:SystemDrive.TrimEnd(":")
$systemFreeMb = [int]((Get-PSDrive $systemDrive).Free / 1MB)
$pageDrive = (Get-CimInstance Win32_PageFileUsage | Select-Object -First 1).Name.Substring(0, 1)
if (($pageDrive -eq $systemDrive) -and (Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile -and $systemFreeMb -lt $MinSystemDriveFreeMb) {
    throw "Only $systemFreeMb MB free on ${systemDrive}:, and the automatic page file there grows when commit runs short and stays that size until a reboot. It could fill the drive and break other programs. Free space on ${systemDrive}: or restart first."
}
if ($TestOneEpoch) {
    $needMb = $ExpectedUseMb + $MarginMb
} else {
    if (-not (Test-Path $gateFile)) { throw "No memory test yet. Run first: powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -TestOneEpoch" }
    $gate = Get-Content $gateFile -Raw | ConvertFrom-Json
    if (-not $gate.passed) { throw "The memory test failed ($($gate.reason); $($gate.checked)), so the overnight run stays off. Free commit and run -TestOneEpoch again." }
    if ($gate.label -ne $label) { throw "The memory test was for other settings ($($gate.label)). Run -TestOneEpoch again for: $label" }
    $needMb = [int]$gate.run_uses_mb + $MarginMb
}
if ($freeCommitMb -lt $needMb) {
    throw "Only $freeCommitMb MB of commit is free (limit $limitMb MB) and this needs $needMb MB: what the run uses plus the $MarginMb MB margin. Close programs such as Chrome, VS Code and Claude Code, and start this again from a plain PowerShell window."
}

New-Item -ItemType Directory -Force $out | Out-Null
$extra = "--init $init --baseline-val --lr $Lr --min-lr $MinLr --patience $Patience --val-workers 0 --val-max-side $MaxSide --val-subset $ValSubset"
if ($TestOneEpoch) {
    if (Test-Path (Join-Path $root "backend\ml\weights\${name}_last.pth")) {
        throw "A run already exists (backend\ml\weights\${name}_last.pth), so this would measure no full epoch. Move the $name checkpoints and $outDir\train_log.csv away to test again."
    }
    foreach ($old in "memory_log.csv", "memory_gate.json") { if (Test-Path (Join-Path $out $old)) { Remove-Item (Join-Path $out $old) } }
    $runEpochs = 1
    $minFree = 0
} else {
    $extra += " --final-eval ..\$outDir\final_eval.csv"
    $runEpochs = $Epochs
    $minFree = $needMb
}
if (Test-Path (Join-Path $root "backend\ml\weights\${name}_last.pth")) { Write-Host "Resuming from backend\ml\weights\${name}_last.pth" }
$loop = Join-Path $PSScriptRoot "train_loop.ps1"
$arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$loop`" -Epochs $runEpochs -EarlyStop $EarlyStop -BatchSize $BatchSize " +
             "-Crop $Crop -Workers 0 -Data `"$data`" -Name $name -OutDir `"$outDir`" -Extra `"$extra`" -MinFreeCommitMb $minFree -KeepAwake"
$process = Start-Process -FilePath "powershell.exe" -ArgumentList $arguments -WindowStyle Hidden -PassThru
$process.Id | Set-Content $pidFile

if (-not $TestOneEpoch) {
    Write-Host "Fine-tuning started in the background (loop PID $($process.Id); needs $needMb MB of commit, $freeCommitMb MB free)."
    Write-Host "Check it with: powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1"
    exit 0
}

Write-Host "Testing one real epoch and validation with: $label"
Write-Host "Commit before it: $freeCommitMb MB free of $limitMb MB. This takes a few minutes."
$process.WaitForExit()
Remove-Item $pidFile -ErrorAction SilentlyContinue
Write-Host (Get-Content (Join-Path $out "train_status.txt") -Raw).TrimEnd()
Push-Location (Join-Path $root "backend")
& "..\venv\Scripts\python.exe" -m ml.memory_report gate "..\$outDir\memory_log.csv" --margin-mb $MarginMb --out "..\$outDir\memory_gate.json" --label "$label"
$passed = $LASTEXITCODE -eq 0
Pop-Location
if ($passed) {
    Write-Host "Memory test passed. Start the overnight run with: powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1"
    exit 0
}
Write-Host "Memory test FAILED: the overnight run stays off."
exit 1
