<#
Progress of the JHU-CROWD++ fine-tuning (scripts\public_finetune.ps1) at a glance.

    powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1

Shows what scripts\check_training.ps1 shows for this run, plus the score to beat (the published weights on
JHU's val split, the log's epoch 0), any crashes, and how much system commit is free. "done:" in the status
means finished.
#>
param([int]$Last = 8)
$outDir = "results\public_finetune"
& (Join-Path $PSScriptRoot "check_training.ps1") -Last $Last -OutDir $outDir -Name "jhu_ft" -MaxEpochs 150 -Patience 20
$log = Join-Path (Split-Path -Parent $PSScriptRoot) "$outDir\train_log.csv"
if (Test-Path $log) {
    $rows = Import-Csv $log | Where-Object { $_.val_mae -ne "nan" }
    $base = $rows | Where-Object { [int]$_.epoch -eq 0 } | Select-Object -First 1
    if ($base) {
        $best = $rows | Sort-Object { [double]$_.val_mae } | Select-Object -First 1
        Write-Host ("To beat: published weights on JHU val, MAE {0:N2} (RMSE {1:N2})" -f [double]$base.val_mae, [double]$base.val_rmse)
        if ([int]$best.epoch -eq 0) {
            Write-Host "So far no epoch has beaten the published weights."
        } else {
            Write-Host ("Best so far is {0:N1}% lower, at epoch {1}." -f (100 * (1 - [double]$best.val_mae / [double]$base.val_mae)), $best.epoch)
        }
    }
}
$crashLog = Join-Path (Split-Path -Parent $PSScriptRoot) "$outDir\crashes.log"
if (Test-Path $crashLog) {
    $crashes = @(Get-Content $crashLog)
    Write-Host "Crashes so far: $($crashes.Count). Last: $($crashes[-1])"
} else {
    Write-Host "Crashes so far: 0"
}
$os = Get-CimInstance Win32_OperatingSystem
Write-Host ("Commit free now: {0} of {1} MB" -f [int]($os.FreeVirtualMemory / 1KB), [int]($os.TotalVirtualMemorySize / 1KB))
$gateFile = Join-Path (Split-Path -Parent $PSScriptRoot) "$outDir\memory_gate.json"
if (Test-Path $gateFile) {
    $gate = Get-Content $gateFile -Raw | ConvertFrom-Json
    Write-Host ("Memory test ({0}): {1}, {2}" -f $gate.checked, $(if ($gate.passed) { "passed" } else { "FAILED" }), $gate.reason)
}
$final = Join-Path (Split-Path -Parent $PSScriptRoot) "$outDir\final_eval.csv"
if (Test-Path $final) {
    Write-Host "Final evaluation (once, on all of val and test):"
    Import-Csv $final | Format-Table model, split, images, mae, rmse, images_tiled -AutoSize | Out-String | Write-Host
}
