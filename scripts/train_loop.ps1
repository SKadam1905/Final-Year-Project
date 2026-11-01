<#
Runs CSRNet training until it is finished, resuming after any crash. Started (hidden) by
scripts\train_full.ps1; you do not run this yourself.

Each pass runs ml.train_csrnet with --resume whenever backend\ml\weights\<Name>_last.pth exists,
appending its output to <OutDir>\train_stdout.log. Exit code 0 means training finished (all
epochs, or early stop); anything else is a crash: wait 60 s and resume, at most 20 times.
<OutDir>\train_status.txt always holds the current state (running / done / failed). With -KeepAwake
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
    [string]$OutDir = "results",  # from the project root: train_log.csv, train_stdout.log, train_status.txt
    [string]$Extra = "",          # more ml.train_csrnet arguments (relative paths: no spaces)
    [switch]$KeepAwake
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $root "backend")
$status = Join-Path $root "$OutDir\train_status.txt"
$stdout = "..\$OutDir\train_stdout.log"
$attempts = 0
if ($KeepAwake) {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    [void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
}

while ($true) {
    $resume = if (Test-Path "ml\weights\${Name}_last.pth") { "--resume" } else { "" }
    "running: pass $($attempts + 1) started $(Get-Date -Format 'yyyy-MM-dd HH:mm') $resume" | Set-Content $status
    # cmd /c so the output is appended as plain text (paths here are relative: no spaces).
    cmd /c "..\venv\Scripts\python.exe -u -m ml.train_csrnet --data $Data --name $Name --epochs $Epochs --early-stop $EarlyStop --batch-size $BatchSize --crop $Crop --workers $Workers --no-pin-memory --log ..\$OutDir\train_log.csv $Extra $resume >> $stdout 2>&1"
    $code = $LASTEXITCODE
    if ($code -eq 0) {
        $last = (Get-Content $stdout -Tail 2) -join " | "
        "done: finished $(Get-Date -Format 'yyyy-MM-dd HH:mm') | $last" | Set-Content $status
        break
    }
    $attempts++
    "`n[train_loop] training exited with code $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm'); resuming in 60 s (attempt $attempts of 20)`n" | Add-Content $stdout
    if ($attempts -ge 20) {
        "failed: training crashed $attempts times; see $OutDir\train_stdout.log" | Set-Content $status
        break
    }
    Start-Sleep -Seconds 60
}
