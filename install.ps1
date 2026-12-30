# Baymax ♥ — One-command installer for Windows (PowerShell)
# Licensed under the Apache License 2.0
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "=== Baymax ♥ Installer (Windows) ===" -ForegroundColor Cyan

# 1. Locate Python 3.12+
$Py = $null
foreach ($cand in @("py -3.12", "py -3.13", "python")) {
    try {
        $ver = Invoke-Expression "$cand -c `"import sys; print(1 if sys.version_info >= (3,12) else 0)`"" 2>$null
        if ($ver -eq "1") { $Py = $cand; break }
    } catch {}
}
if (-not $Py) {
    Write-Host "Error: Python 3.12+ is required. Install from https://www.python.org/downloads/ or run: winget install Python.Python.3.12" -ForegroundColor Red
    exit 1
}
Write-Host "Using Python: $Py"

# 2. Create venv & install package
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Invoke-Expression "$Py -m venv `"$Root\.venv`""
}
& $VenvPy -m pip install --upgrade pip | Out-Null
& $VenvPy -m pip install -e $Root
try { & $VenvPy -m pip install --quiet tokenizers | Out-Null } catch {}

# 3. Build native Windows C11 baymax_engine.exe if gcc or cl is installed
$BuildBat = Join-Path $Root "native\baymax_engine\build_windows.bat"
if ((Test-Path $BuildBat) -and ((Get-Command gcc -ErrorAction SilentlyContinue) -or (Get-Command cl -ErrorAction SilentlyContinue))) {
    Write-Host "Building native baymax_engine.exe..."
    Push-Location (Join-Path $Root "native\baymax_engine")
    cmd /c build_windows.bat
    $Exe = Join-Path (Get-Location) "baymax_engine.exe"
    if (Test-Path $Exe) { & $Exe --self-test }
    Pop-Location
} else {
    Write-Host "Note: No C compiler (gcc/cl) found — skipping native baymax_engine.exe build." -ForegroundColor Yellow
}

# 4. Install baymax.cmd launcher
$BinDir = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$Launcher = Join-Path $BinDir "baymax.cmd"
"@echo off`r`n`"$Root\.venv\Scripts\baymax.exe`" %*" | Set-Content -Path $Launcher -Encoding ASCII

$BaymaxExe = Join-Path $Root ".venv\Scripts\baymax.exe"
if (Test-Path $BaymaxExe) {
    Write-Host ""
    & $BaymaxExe hardware
}

Write-Host ""
if ($env:PATH -notlike "*$BinDir*") {
    Write-Host "Add $BinDir to your User PATH so 'baymax' works from any terminal." -ForegroundColor Yellow
}
Write-Host "Done! Run 'baymax' to start (first launch runs the 5-step setup wizard)." -ForegroundColor Green
