# PREREG Section 6 full runs (sizes from the pilot rule in PREREG Section 6), then the conformal
# analysis of each condition. Resumable: re-running skips finished scoring jobs. A failing step does
# not stop the others; see results\conditions_status.txt.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
$py = "C:\ml\.venv\Scripts\python.exe"
$status = "results\conditions_status.txt"

function Step($name, [string[]]$scoreArgs, [string[]]$analysisArgsList) {
    "=== $(Get-Date -Format s) START $name" | Out-File -Append -Encoding utf8 $status
    & $py scripts\score.py @scoreArgs *>> "results\${name}_log.txt"
    $s = $LASTEXITCODE
    $run = $scoreArgs[[array]::IndexOf($scoreArgs, "--run") + 1]
    & $py scripts\evaluate_scores.py --run $run *> "results\${name}_eval_log.txt"
    $e = $LASTEXITCODE
    "=== $(Get-Date -Format s) SCORED $name score_exit=$s eval_exit=$e" | Out-File -Append -Encoding utf8 $status
}

function Analyse($tag, [string[]]$a) {
    & $py scripts\conformal_analysis.py --tag $tag @a *> "results\conformal_${tag}_log.txt"
    "=== $(Get-Date -Format s) ANALYSED $tag exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 $status
}

# C1: English instruction, Japanese items only (English side = full_p4)
Step "c1_eninst" @("--config", "configs\score_c1_eninst.yaml", "--run", "c1_eninst")
Analyse "c1_eninst" @("--run-en", "full_p4", "--run-ja", "c1_eninst")

# C4: TinySwallow-1.5B-Instruct, full
Step "c4_tinyswallow" @("--config", "configs\score_c4_tinyswallow.yaml", "--run", "c4_tinyswallow")
Analyse "c4_tinyswallow" @("--run", "c4_tinyswallow")

# C3: Qwen2.5-7B-Instruct with CPU offload, full
Step "c3_7b" @("--config", "configs\score_c3_7b.yaml", "--run", "c3_7b")
Analyse "c3_7b" @("--run", "c3_7b")

# C2: 5-shot. 1.5B full (6.8 h projected); 3B capped at 50 per subject (full 11.8 h, cap 100 9.0 h > 8 h)
Step "c2_5shot" @("--config", "configs\score_c2_5shot.yaml", "--run", "c2_5shot", "--models", "Qwen/Qwen2.5-1.5B-Instruct")
Analyse "c2_5shot" @("--run", "c2_5shot")
Analyse "c0_on_c2_items" @("--run", "full_p4", "--models", "Qwen2.5-1.5B-Instruct", "--restrict-items", "results/c2_5shot/items.csv")
Step "c2_5shot_cap50" @("--config", "configs\score_c2_5shot.yaml", "--run", "c2_5shot_cap50", "--cap", "50", "--models", "Qwen/Qwen2.5-3B-Instruct")
Analyse "c2_5shot_cap50" @("--run", "c2_5shot_cap50")
Analyse "c0_on_c2cap50_items" @("--run", "full_p4", "--models", "Qwen2.5-3B-Instruct", "--restrict-items", "results/c2_5shot_cap50/items.csv")

"=== $(Get-Date -Format s) ALL DONE" | Out-File -Append -Encoding utf8 $status
