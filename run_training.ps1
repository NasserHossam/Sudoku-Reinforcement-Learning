# Resume every unfinished training run from its newest checkpoint.
# Run this from a normal PowerShell window (not inside the Claude app), so closing the app
# does not stop training:
#   Set-ExecutionPolicy -Scope Process Bypass; .\run_training.ps1
# Each run opens in its own minimized window; its output goes to results\<version>\train_<algo>.log
# Keep the PC awake while it runs (training pauses while the computer sleeps).

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$runs = @(
    @{ version = "v2"; algo = "dqn" },
    @{ version = "v3"; algo = "dqn" },
    @{ version = "v3"; algo = "ppo" },
    @{ version = "v3"; algo = "maskable_ppo" }
)
foreach ($r in $runs) {
    $out = Join-Path $dir "results\$($r.version)\$($r.algo)"
    if (Test-Path (Join-Path $out "model.zip")) { "$($r.version) $($r.algo): already finished"; continue }
    $log = Join-Path $dir "results\$($r.version)\train_$($r.algo).log"
    $cmd = "Set-Location '$dir'; `$env:TF_CPP_MIN_LOG_LEVEL='3'; python -X utf8 train.py --algo $($r.algo) --version $($r.version) --steps 1500000 --threads 2 --resume *>> '$log'"
    Start-Process (Get-Process -Id $PID).Path -ArgumentList "-NoProfile", "-Command", $cmd -WindowStyle Minimized
    "$($r.version) $($r.algo): started (log: $log)"
}
