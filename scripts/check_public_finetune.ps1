<#
Progress of the JHU-CROWD++ fine-tuning (scripts\public_finetune.ps1) at a glance.

    powershell -ExecutionPolicy Bypass -File scripts\check_public_finetune.ps1

Shows what scripts\check_training.ps1 shows for this run, plus the score to beat: the published weights on
JHU's val split (the log's epoch 0). "done:" in the status means finished.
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
