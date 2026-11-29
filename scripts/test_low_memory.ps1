<#
Run the whole backend test suite on a machine short of memory: each test file in its own process, on the CPU, so
memory goes back to Windows between files and one stuck file cannot hold the rest up.

    powershell -ExecutionPolicy Bypass -File scripts\test_low_memory.ps1

Each file's output goes to results\public_finetune\tests\<file>.log. Exit code 0 means every file passed.
#>
param([int]$TimeoutS = 600)
$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root "results\public_finetune\tests"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location (Join-Path $root "backend")
$env:OPENBLAS_NUM_THREADS = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:ALERT_CHANNEL = "console"   # tests never send real alerts
$env:MONGODB_URI = " "           # or write to the real database
$failed = @()
$started = Get-Date
foreach ($file in Get-ChildItem "tests\test_*.py" | Sort-Object Name) {
    $log = Join-Path $logs "$($file.BaseName).log"
    $process = Start-Process -FilePath "..\venv\Scripts\python.exe" -ArgumentList "-m pytest -p no:cacheprovider tests\$($file.Name)" `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $process.Handle  # keeps the exit code readable
    if (-not $process.WaitForExit($TimeoutS * 1000)) {
        & cmd /c "taskkill /PID $($process.Id) /T /F >nul 2>&1"
        Write-Host ("{0,-38} TIMED OUT after {1} s" -f $file.BaseName, $TimeoutS)
        $failed += $file.BaseName
        continue
    }
    $summary = (Get-Content $log -Tail 1)
    # pytest exits with 5 when a file has no tests to run; that is not a failure.
    if ($process.ExitCode -ne 0 -and $process.ExitCode -ne 5) { $failed += $file.BaseName }
    Write-Host ("{0,-38} {1}" -f $file.BaseName, $summary)
    if ((Get-Item "$log.err").Length -eq 0) { Remove-Item "$log.err" }
}
$minutes = ((Get-Date) - $started).TotalMinutes
if ($failed) {
    Write-Host ("FAILED ({0:N1} min): {1}. Logs: results\public_finetune\tests\" -f $minutes, ($failed -join ", "))
    exit 1
}
Write-Host ("All test files passed ({0:N1} min)." -f $minutes)
exit 0
