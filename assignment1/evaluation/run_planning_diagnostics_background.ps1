$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$output = 'experiments/refactor_candidates/X3_leaf_vct/E066_planning_diagnostics'
$log = 'experiments/refactor_candidates/X3_leaf_vct/E066_planning_diagnostics/background.log'
New-Item -ItemType Directory -Force $output | Out-Null

while ($true) {
    python evaluation/run_planning_diagnostics.py --output $output --resume --budget 5 *>> $log
    if (Test-Path "$output/summary.json") {
        $summary = Get-Content "$output/summary.json" -Raw | ConvertFrom-Json
        $interventions = if ($summary.leaf_vct_intervention) { $summary.leaf_vct_intervention.cases } else { 0 }
        if ($summary.feature_cases -ge 32 -and $interventions -ge 38) {
            break
        }
    }
    Start-Sleep -Seconds 15
}
