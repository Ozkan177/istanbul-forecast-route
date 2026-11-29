# Proje icin Python ortamini kurar: .venv, PyTorch (CUDA 12.8), paketler, GPU testi.
# Repo kokunden calistir:  powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

function Get-Python312 {
    # Returns the command to start Python 3.12 as an array, or $null.
    $ErrorActionPreference = "Continue"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            & py -3.12 --version *> $null
            if ($LASTEXITCODE -eq 0) { return ,@("py", "-3.12") }
        } catch { }
    }
    foreach ($cand in @((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
                        "C:\Program Files\Python312\python.exe")) {
        if (Test-Path $cand) { return ,@($cand) }
    }
    return $null
}

function Run([string]$exe, [string[]]$argList, [string]$what) {
    Write-Host ">> $what" -ForegroundColor Cyan
    & $exe @argList
    if ($LASTEXITCODE -ne 0) { throw "Başarısız: $what (çıkış kodu $LASTEXITCODE)" }
}

$py = Get-Python312
if (-not $py) { throw "Python 3.12 bulunamadı. Önce kurulum\setup_windows.ps1 betiğini çalıştır." }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $pyExe = $py[0]
    $pyArgs = @($py | Select-Object -Skip 1)
    Run $pyExe ($pyArgs + @("-m", "venv", ".venv")) ".venv oluşturuluyor"
}
$vpy = Join-Path $root ".venv\Scripts\python.exe"

Run $vpy @("-m", "pip", "install", "--upgrade", "pip") "pip güncelleniyor"
Run $vpy @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu128") "PyTorch (CUDA 12.8) kuruluyor, birkaç GB indirir"
Run $vpy @("-m", "pip", "install", "-r", "requirements.txt") "Proje paketleri kuruluyor"
Run $vpy @("-m", "pip", "install", "-e", ".") "ftr paketi düzenlenebilir modda kuruluyor"

Write-Host ">> Ortam kontrolü" -ForegroundColor Cyan
& $vpy scripts\check_env.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Bazı kontroller başarısız. Çıktıyı Claude Code'a yapıştır, birlikte düzeltelim." -ForegroundColor Yellow
    exit 1
}
Write-Host "Python ortamı hazır." -ForegroundColor Green
