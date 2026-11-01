<#
Runs CSRNet training until it is finished, resuming after a crash. Started (hidden) by scripts\train_full.ps1
and scripts\public_finetune.ps1; you do not run this yourself.

Each pass runs ml.train_csrnet with --resume whenever backend\ml\weights\<Name>_last.pth exists, appending its
output to <OutDir>\train_stdout.log. Exit code 0 means training finished (all epochs, or early stop); anything
else is a crash: wait 60 s and resume. Restarting cannot cure a crash that keeps recurring, and each one on a
machine out of memory disturbs every other program, so the loop gives up:
    after 3 identical crashes (every kind of out-of-memory error counts as one, see ml.memory_report), or
    after 6 crashes of any kind, in both cases with no epoch finished in between, or
    at once when the trainer exits with code 3 (a settings problem that restarting would only repeat).
Every crash adds a line to <OutDir>\crashes.log: its cause and free RAM, commit and VRAM, as seen by the trainer
at that moment and by this loop after it exited. With -MinFreeCommitMb a pass waits (30 minutes at most) for that
much commit before starting, instead of crashing for lack of it.

<OutDir>\train_status.txt always holds the current state (running / waiting / done / failed). With -KeepAwake
Windows does not sleep while the loop runs (no setting is changed; it ends with the loop).
#>
param(
    [int]$Epochs = 400,
    [int]$EarlyStop = 40,
    [int]$BatchSize = 8,
    [int]$Crop = 384,
    [int]$Workers = 1,
    [string]$Data = "..\data\processed\shanghaitech_a",
    [string]$Name = "parta",      # checkpoint prefix
    [string]$OutDir = "results",  # from the project root: train_log.csv, train_stdout.log, train_status.txt, crashes.log
    [string]$Extra = "",          # more ml.train_csrnet arguments (relative paths: no spaces)
    [switch]$KeepAwake,
    [int]$MaxSameCrash = 3,
    [int]$MaxCrashes = 6,
    [int]$RetryDelayS = 60,
    [int]$MinFreeCommitMb = 0,
    [int]$MemoryWaitS = 1800,
    [string]$Root = "",           # the tests run this loop on a fake project with a fake trainer
    [string]$Python = "..\venv\Scripts\python.exe",
    [string]$Module = "ml.train_csrnet"
)
$root = if ($Root) { $Root } else { Split-Path -Parent $PSScriptRoot }
Set-Location (Join-Path $root "backend")
$status = Join-Path $root "$OutDir\train_status.txt"
$crashLog = Join-Path $root "$OutDir\crashes.log"
$epochLog = Join-Path $root "$OutDir\train_log.csv"
$stdout = "..\$OutDir\train_stdout.log"
$crashFile = "..\$OutDir\last_crash.txt"
$EXIT_DO_NOT_RETRY = 3
$passes = 0
$crashes = 0            # since an epoch last finished
$sameCrash = @{}        # cause -> how many times, since an epoch last finished
$epochsSeen = -1
if ($KeepAwake) {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
}

function Get-FreeCommitMb { [int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1KB) }

function Get-MemoryLine {
    $os = Get-CimInstance Win32_OperatingSystem
    $line = "RAM free $([int]($os.FreePhysicalMemory / 1KB)) MB, commit free $([int]($os.FreeVirtualMemory / 1KB)) of $([int]($os.TotalVirtualMemorySize / 1KB)) MB"
    try {
        $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
        if ($gpu) { $line += ", VRAM used $gpu" }
    } catch { }
    $line
}

function Get-EpochRows { if (Test-Path $epochLog) { (Get-Content $epochLog | Measure-Object -Line).Lines } else { 0 } }

while ($true) {
    $waited = 0
    while ($MinFreeCommitMb -gt 0 -and (Get-FreeCommitMb) -lt $MinFreeCommitMb -and $waited -lt $MemoryWaitS) {
        "waiting: only $(Get-FreeCommitMb) MB of commit free, this run needs $MinFreeCommitMb MB (since $(Get-Date -Format 'HH:mm'), giving up after $([int]($MemoryWaitS / 60)) min)" | Set-Content $status
        Start-Sleep -Seconds 30
        $waited += 30
    }
    if ($MinFreeCommitMb -gt 0 -and (Get-FreeCommitMb) -lt $MinFreeCommitMb) {
        "$(Get-Date -Format 'yyyy-MM-dd HH:mm') | not started: needs $MinFreeCommitMb MB of commit | $(Get-MemoryLine)" | Add-Content $crashLog
        "failed: only $(Get-FreeCommitMb) MB of commit free, this run needs $MinFreeCommitMb MB. Close programs or enlarge the page file, then start it again." | Set-Content $status
        break
    }
    $passes++
    $resume = if (Test-Path "ml\weights\${Name}_last.pth") { "--resume" } else { "" }
    "running: pass $passes started $(Get-Date -Format 'yyyy-MM-dd HH:mm') $resume" | Set-Content $status
    if (Test-Path $crashFile) { Remove-Item $crashFile }
    # cmd /c so the output is appended as plain text (paths here are relative: no spaces).
    cmd /c "$Python -u -m $Module --data $Data --name $Name --epochs $Epochs --early-stop $EarlyStop --batch-size $BatchSize --crop $Crop --workers $Workers --no-pin-memory --log ..\$OutDir\train_log.csv --crash-file $crashFile --memory-log ..\$OutDir\memory_log.csv $Extra $resume >> $stdout 2>&1"
    $code = $LASTEXITCODE
    if ($code -eq 0) {
        $last = (Get-Content $stdout -Tail 2) -join " | "
        "done: finished $(Get-Date -Format 'yyyy-MM-dd HH:mm') | $last" | Set-Content $status
        break
    }
    if ($code -eq $EXIT_DO_NOT_RETRY) {
        "failed: settings problem, not retried; see the end of $OutDir\train_stdout.log" | Set-Content $status
        break
    }

    # What crashed, and how often since the last finished epoch.
    $cause = "exit code $code (the trainer recorded no cause)"
    $atCrash = "no report from the trainer"
    if (Test-Path $crashFile) {
        $report = @(Get-Content $crashFile)
        if ($report.Count -gt 0) { $cause = $report[0] }
        if ($report.Count -gt 1) { $atCrash = $report[1] }
    }
    $rows = Get-EpochRows
    if ($rows -ne $epochsSeen) {
        $epochsSeen = $rows
        $crashes = 0
        $sameCrash = @{}
    }
    $crashes++
    $sameCrash[$cause] = 1 + [int]$sameCrash[$cause]
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') | pass $passes | exit code $code | $cause | at the crash: $atCrash | after it: $(Get-MemoryLine)" | Add-Content $crashLog
    "`n[train_loop] training exited with code $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm'): $cause ($($sameCrash[$cause]) of $MaxSameCrash, $crashes of $MaxCrashes crashes since an epoch finished)`n" | Add-Content $stdout
    if ($sameCrash[$cause] -ge $MaxSameCrash) {
        "failed: the same crash $($sameCrash[$cause]) times with no epoch finished: $cause. See $OutDir\crashes.log" | Set-Content $status
        break
    }
    if ($crashes -ge $MaxCrashes) {
        "failed: $crashes crashes with no epoch finished; last: $cause. See $OutDir\crashes.log" | Set-Content $status
        break
    }
    Start-Sleep -Seconds $RetryDelayS
}
