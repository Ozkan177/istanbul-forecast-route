# Rebuild everything from scratch: data, baselines, deep models, routing regret, ablations, figures.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Options:
#   -SkipDownload   reuse data/raw (the IBB CSVs are ~5 GB)
#   -SkipTraining   reuse outputs/preds and checkpoints of the deep models (GWNet takes hours)
#   -SkipAblations  main results only
# Approximate times on Ryzen 5 7500F + RTX 5060: download 5-20 min, build 10 min,
# baselines 4 min, LSTM 3 min, Graph WaveNet 1.5-3 h, regret 5 min per run, ablations: see LOG.md.

param(
    [switch]$SkipDownload,
    [switch]$SkipTraining,
    [switch]$SkipAblations
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Step([string]$what, [string[]]$argList) {
    Write-Host ">> $what" -ForegroundColor Cyan
    $t0 = Get-Date
    & $py @argList
    if ($LASTEXITCODE -ne 0) { throw "Failed: $what (exit code $LASTEXITCODE)" }
    Write-Host ("   done in {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes)
}

# 1) data
if (-not $SkipDownload) {
    Step "IBB traffic CSVs" @("-m", "ftr.data.download_ibb")
    Step "Open-Meteo weather" @("-m", "ftr.data.download_weather")
}
Step "parquet, EDA, region, tensors" @("-m", "ftr.data.build", "all")
Step "data figures" @("-m", "ftr.data.build", "figures")
Step "tests" @("-m", "pytest", "-q")

# 2) forecasting
Step "baselines" @("-m", "ftr.forecast_eval", "--models", "freeflow", "histavg", "snaive", "lgbm")
if (-not $SkipTraining) {
    Step "LSTM" @("-m", "ftr.train", "--model", "lstm")
    Step "Graph WaveNet" @("-m", "ftr.train", "--model", "gwnet")
}
Step "forecast table" @("-m", "ftr.forecast_eval", "--combine", "lstm", "gwnet")

# 3) routing
Step "road network" @("-m", "ftr.routing.graph")
Step "regret, all methods" @("-m", "ftr.routing.regret", "--methods", "freeflow", "snaive", "histavg", "lgbm", "lstm", "gwnet")
Step "regret, 1 January" @("-m", "ftr.routing.regret", "--methods", "freeflow", "snaive", "histavg", "lgbm", "lstm", "gwnet", "--days", "2025-01-01", "--n", "300", "--out", "regret_jan1")

# 4) ablations
if (-not $SkipAblations) {
    Step "ablations" @("-m", "ftr.ablations")
}

# 5) figures and demo
Step "result figures" @("-m", "ftr.viz.figures")
Step "example route" @("-m", "ftr.viz.routes", "--methods", "freeflow", "histavg", "gwnet")
Step "demo map" @("-m", "ftr.viz.demo")
Write-Host "All done. Tables in outputs\metrics, figures in outputs\figures." -ForegroundColor Green
