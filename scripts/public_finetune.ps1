<#
Fine-tune CSRNet on JHU-CROWD++ overnight, in the background (Phase 7, step 3).

    powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1         # start, or resume after a reboot
    powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1   # progress, best val MAE, time left
    powershell -ExecutionPolicy Bypass -File scripts\public_finetune.ps1 -Stop   # stop (run the first line to resume)

Starts from the published Part A weights (backend\ml\weights\public\csrnet_partA_public.pth), never from
scratch, and scores them on JHU's val split first: that is the MAE to beat. The result goes to
backend\ml\weights\jhu_ft_best.pth (git-ignored). The live system keeps CSRNET_WEIGHTS from .env.

Settings, for an RTX 2050 (4 GB) and 7.6 GB of RAM: batch 8 x 384 px crops with mixed precision, one
training loader worker and none for validation, no pinned memory, atomic checkpoints. The rate starts at
2e-6, a fifth of the from-scratch 1e-5, and halves after 5 epochs without improvement but never drops
below 5e-7: the Part A run stopped improving below about 6e-7. Stops after 20 epochs without a better
validation MAE, or at 150 epochs (204 s per epoch measured: about 8.5 hours). Test data and the kumbh_eval
frames are never used here.

It runs hidden, so closing the terminal does not stop it. It resumes by itself after a crash, and Windows
will not sleep while it runs. Keep the laptop plugged in, and leave the lid open unless closing it is set
to "do nothing". After a reboot or a stop, run this script again: it continues from the last finished epoch.

Memory: training commits about 6 GB (python, the CUDA libraries and the loader worker, measured). It stops
with an out-of-memory error if Windows cannot provide that, which happens when other programs hold the rest
and the page file's drive is too full for it to grow. So it refuses to start without 8 GB of headroom.
An automatic page file on the system drive also grows when training starts (7.5 GB measured), keeps that
size until a reboot, and can fill the drive, so with one the script asks for 10 GB free on that drive. Best
fix: put the page file on another drive, or reboot (it usually shrinks) and close heavy programs. Use
-AllowLowSystemDrive to start anyway.
#>
param(
    [int]$Epochs = 150,
    [int]$EarlyStop = 20,
    [int]$Patience = 5,
    [double]$Lr = 2e-6,
    [double]$MinLr = 5e-7,
    [int]$BatchSize = 8,
    [int]$Crop = 384,
    [switch]$Stop,
    [switch]$AllowBattery,
    [switch]$AllowLowSystemDrive
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = "jhu_ft"
$outDir = "results\public_finetune"
$out = Join-Path $root $outDir
$pidFile = Join-Path $out "train.pid"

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
$data = "..\data\processed\jhu"
$init = "ml\weights\public\csrnet_partA_public.pth"
if (-not (Test-Path (Join-Path $root "backend\$data\index.csv"))) {
    throw "No processed JHU dataset. Run first: cd backend; ..\venv\Scripts\python.exe -m ml.prepare_dataset jhu --workers 2"
}
if (-not (Test-Path (Join-Path $root "backend\$init"))) { throw "Published weights not found: backend\$init" }
$demo = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($demo) { throw "The demo backend is using the GPU. Stop it first: powershell -ExecutionPolicy Bypass -File scripts\stop_demo.ps1" }
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
if ($battery -and $battery.BatteryStatus -eq 1 -and -not $AllowBattery) {
    throw "The laptop is on battery ($($battery.EstimatedChargeRemaining)%): plug it in first. Training all night needs mains power, and the GPU slows down on battery."
}
$os = Get-CimInstance Win32_OperatingSystem
$freeCommitMb = [int]($os.FreeVirtualMemory / 1KB)
$systemDrive = $env:SystemDrive.TrimEnd(":")
$systemFreeMb = [int]((Get-PSDrive $systemDrive).Free / 1MB)
$pageDrive = (Get-CimInstance Win32_PageFileUsage | Select-Object -First 1).Name.Substring(0, 1)
$pageRoomMb = [int]((Get-PSDrive $pageDrive).Free / 1MB)  # the page file can grow into this
$autoOnSystem = ($pageDrive -eq $systemDrive) -and (Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile
if ($autoOnSystem -and $systemFreeMb -lt 10000 -and -not $AllowLowSystemDrive) {
    throw "Only $systemFreeMb MB free on ${systemDrive}:, and the automatic page file there grows when training starts (7.5 GB measured). It would fill the drive and slow or break other programs. Move the page file to another drive, or reboot (it usually shrinks) and close heavy programs. To start anyway: -AllowLowSystemDrive"
}
if ($freeCommitMb + $pageRoomMb -lt 8000) {
    throw "Not enough memory headroom: $freeCommitMb MB of commit free plus $pageRoomMb MB free on ${pageDrive}:; training needs about 6 GB and this script asks for 8 GB. Close Chrome and other heavy programs, or free space on ${pageDrive}:."
}

New-Item -ItemType Directory -Force $out | Out-Null
if (Test-Path (Join-Path $root "backend\ml\weights\${name}_last.pth")) { Write-Host "Resuming from backend\ml\weights\${name}_last.pth" }
$extra = "--init $init --baseline-val --lr $Lr --min-lr $MinLr --patience $Patience --val-workers 0"
$loop = Join-Path $PSScriptRoot "train_loop.ps1"
$arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$loop`" -Epochs $Epochs -EarlyStop $EarlyStop -BatchSize $BatchSize " +
             "-Crop $Crop -Workers 1 -Data `"$data`" -Name $name -OutDir `"$outDir`" -Extra `"$extra`" -KeepAwake"
$process = Start-Process -FilePath "powershell.exe" -ArgumentList $arguments -WindowStyle Hidden -PassThru
$process.Id | Set-Content $pidFile
Write-Host "Fine-tuning started in the background (loop PID $($process.Id))."
Write-Host "Check it with: powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1"
