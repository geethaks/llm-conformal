# PREREG Section 6 pilots: runtime and sanity only (never reported as results).
# Each pilot is resumable; re-running this script skips finished jobs. A failing pilot does not stop the others.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
$py = "C:\ml\.venv\Scripts\python.exe"
$pilots = @(
    @{cfg = "configs\score_c1_eninst.yaml";     run = "pilot_c1_eninst";     cap = 25},
    @{cfg = "configs\score_c4_tinyswallow.yaml"; run = "pilot_c4_tinyswallow"; cap = 25},
    @{cfg = "configs\score_c2_5shot.yaml";      run = "pilot_c2_5shot";      cap = 10},
    @{cfg = "configs\score_c3_7b.yaml";         run = "pilot_c3_7b";         cap = 10}
)
foreach ($p in $pilots) {
    $log = "results\$($p.run)_log.txt"
    "=== $(Get-Date -Format s) START $($p.run)" | Out-File -Append -Encoding utf8 results\pilots_status.txt
    & $py scripts\score.py --config $p.cfg --run $p.run --cap $p.cap *>> $log
    $code = $LASTEXITCODE
    & $py scripts\evaluate_scores.py --run $p.run *> "results\$($p.run)_eval_log.txt"
    "=== $(Get-Date -Format s) END $($p.run) score_exit=$code eval_exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 results\pilots_status.txt
}
"=== $(Get-Date -Format s) ALL DONE" | Out-File -Append -Encoding utf8 results\pilots_status.txt
