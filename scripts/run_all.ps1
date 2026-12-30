# Rebuild everything from scratch: data, baselines, deep models, routing regret, ablations, figures.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Options:
#   -SkipDownload   reuse data/raw (the IBB CSVs are ~5 GB)
#   -SkipTraining   reuse outputs/preds and checkpoints of the deep models (GWNet takes about an hour)
#   -SkipAblations  main results only
#   -PaperDir       folder of the LaTeX paper (not part of the repository); gets the tables and figures
# Approximate times on Ryzen 5 7500F + RTX 5060: download 5-20 min, build 10 min,
# baselines 4 min, LSTM 3 min, Graph WaveNet 50-60 min, regret 5 min per run, ablations: see LOG.md.

param(
    [switch]$SkipDownload,
    [switch]$SkipTraining,
    [switch]$SkipAblations,
    [string]$PaperDir = "paper"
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
    Step "LSTM sweep (lr x hidden)" @("-m", "ftr.sweep")
}
Step "forecast table" @("-m", "ftr.forecast_eval", "--combine", "lstm", "gwnet")

# 3) routing
Step "road network" @("-m", "ftr.routing.graph")
Step "regret, all methods" @("-m", "ftr.routing.regret", "--methods", "freeflow", "snaive", "histavg", "lgbm", "lstm", "gwnet")
Step "regret, 1 January" @("-m", "ftr.routing.regret", "--methods", "freeflow", "snaive", "histavg", "lgbm", "lstm", "gwnet", "--days", "2025-01-01", "--n", "300", "--out", "regret_jan1")
Step "paired bootstrap CIs" @("-m", "ftr.stats")
Step "error vs time since training" @("-m", "ftr.drift")

# 4) ablations: features and horizon on the LSTM, graph and edge-speed method on GWNet.
#    Existing ablation predictions are reused unless -SkipTraining is off and they are missing.
if (-not $SkipAblations) {
    Step "ablations, LSTM" @("-m", "ftr.ablations", "--model", "lstm", "--only", "noholiday", "noweather", "h1day", "h7day")
    Step "ablations, GWNet" @("-m", "ftr.ablations", "--model", "gwnet", "--only", "nograph", "rawspeed")
    Step "ablation CIs, LSTM" @("-m", "ftr.stats", "--reference", "lstm", "--models", "lstm_noholiday", "lstm_noweather", "--regret", "regret_ablation_lstm", "--out", "paired_ci_ablation_lstm")
    Step "ablation CIs, GWNet" @("-m", "ftr.stats", "--reference", "gwnet", "--models", "gwnet_nograph", "--regret", "regret_ablation_gwnet", "--out", "paired_ci_ablation_gwnet")
}

# 5) figures and demo
Step "result figures" @("-m", "ftr.viz.figures")
Step "method schema" @("-m", "ftr.viz.schema")
Step "example route" @("-m", "ftr.viz.routes", "--methods", "freeflow", "histavg", "gwnet")
Step "demo map" @("-m", "ftr.viz.demo")

# 6) paper: LaTeX tables, numbers and figures from the results, then the PDF if main.tex is there
Step "paper numbers and tables" @("-m", "ftr.paper", "--dir", $PaperDir)
if (-not (Test-Path (Join-Path $PaperDir "main.tex"))) {
    Write-Host "   no main.tex in ${PaperDir}: tables and figures written, no PDF built" -ForegroundColor Yellow
} elseif (Get-Command tectonic -ErrorAction SilentlyContinue) {
    Write-Host ">> paper PDF (tectonic)" -ForegroundColor Cyan
    Push-Location $PaperDir
    & tectonic main.tex
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -ne 0) { throw "Failed: tectonic (exit code $code)" }
} else {
    Write-Host "   tectonic not found: build main.tex on Overleaf or install Tectonic" -ForegroundColor Yellow
}
Write-Host "All done. Tables in outputs\metrics, figures in outputs\figures, LaTeX tables in $PaperDir\generated." -ForegroundColor Green
