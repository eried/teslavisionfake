# One-time Windows setup for tesla-splat.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
# What this does:
#   - finds or helps install Python 3.11/3.12 and FFmpeg
#   - creates .venv and installs PyTorch (CUDA 12.8, required for RTX 50-series) + YOLO
#   - downloads COLMAP, Brush and OpenMVS binaries into tools/

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-Warn($msg) { Write-Host "    WARN: $msg" -ForegroundColor Yellow }
function Write-Ok($msg)   { Write-Host "    $msg" -ForegroundColor Green }

New-Item -ItemType Directory -Force -Path "tools", "input", "logs", "masks\ego" | Out-Null

# --- Helpers ---
function Get-CommandPath($name) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Get-Python {
    foreach ($cand in @("py", "python", "python3")) {
        $p = Get-CommandPath $cand
        if (-not $p) { continue }
        try {
            if ($cand -eq "py") {
                $ver = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $ver) { return @("py", "-3") }
            } else {
                $ver = & $p -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $ver) { return @($p) }
            }
        } catch { }
    }
    return $null
}

function Install-WingetPackage($id, $name) {
    $winget = Get-CommandPath "winget"
    if (-not $winget) {
        Write-Warn "winget not found; please install $name yourself."
        return $false
    }
    Write-Step "Installing $name via winget ($id)"
    & winget install --id $id -e --accept-package-agreements --accept-source-agreements --disable-interactivity
    return $true
}

function Download-Zip($url, $destZip, $extractTo) {
    Write-Host "    Downloading $url"
    # GitHub release assets sometimes reject a missing user-agent.
    Invoke-WebRequest -Uri $url -OutFile $destZip -UseBasicParsing -Headers @{ "User-Agent" = "tesla-splat-setup" }
    if (Test-Path $extractTo) { Remove-Item -Recurse -Force $extractTo }
    New-Item -ItemType Directory -Force -Path $extractTo | Out-Null
    Expand-Archive -Path $destZip -DestinationPath $extractTo -Force
    Remove-Item -Force $destZip
}

# --- Python ---
Write-Step "Looking for Python 3.11 or 3.12 (3.10 is ok; 3.13 may lack some wheels)"
$python = @(Get-Python)
if (-not $python -or $python.Count -eq 0 -or -not $python[0]) {
    Write-Warn "Python not found. Attempting winget install of Python 3.12."
    Install-WingetPackage "Python.Python.3.12" "Python 3.12" | Out-Null
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path", "User")
    $python = @(Get-Python)
}
if (-not $python -or $python.Count -eq 0 -or -not $python[0]) {
    Write-Host "Please install Python 3.12 from https://www.python.org/downloads/windows/" -ForegroundColor Red
    Write-Host "Tick 'Add python.exe to PATH', then re-run this script."
    exit 1
}
$pyVer = & $python[0] @($python | Select-Object -Skip 1) -c "import sys; print('.'.join(map(str, sys.version_info[:2])))"
Write-Ok "Using Python $pyVer ($($python -join ' '))"

# --- FFmpeg ---
Write-Step "Looking for FFmpeg"
$ffmpeg = Get-CommandPath "ffmpeg"
if (-not $ffmpeg) {
    $local = Get-ChildItem -Path "tools" -Recurse -Filter "ffmpeg.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($local) { $ffmpeg = $local.FullName }
}
if (-not $ffmpeg) {
    Write-Warn "FFmpeg not on PATH. Trying winget (Gyan.FFmpeg)."
    Install-WingetPackage "Gyan.FFmpeg" "FFmpeg" | Out-Null
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path", "User")
    $ffmpeg = Get-CommandPath "ffmpeg"
}
if ($ffmpeg) { Write-Ok "FFmpeg: $ffmpeg" } else { Write-Warn "FFmpeg still not found. Install it and re-open the terminal." }

# --- NVIDIA driver hint ---
Write-Step "Checking NVIDIA driver (RTX 50-series needs a recent driver, R570+)"
$smi = Get-CommandPath "nvidia-smi"
if ($smi) {
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} else {
    Write-Warn "nvidia-smi not found. Install the latest Game Ready or Studio driver before training."
}

# --- venv + PyTorch cu128 ---
Write-Step "Creating .venv and installing PyTorch (CUDA 12.8) + YOLO"
if (-not (Test-Path ".venv\\Scripts\\python.exe")) {
    & $python[0] @($python | Select-Object -Skip 1) -m venv .venv
}
$venvPy = Join-Path $PSScriptRoot ".venv\\Scripts\\python.exe"
& $venvPy -m pip install --upgrade pip
# Blackwell (sm_120 / RTX 5070 Ti) needs official cu128 wheels, not cu124/cu126.
& $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $venvPy -m pip install -r requirements.txt

Write-Step "Verifying PyTorch sees the GPU and sm_120"
& $venvPy -c @"
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0), 'capability:', torch.cuda.get_device_capability(0))
    print('arch list:', torch.cuda.get_arch_list())
    caps = torch.cuda.get_arch_list()
    if 'sm_120' not in caps:
        raise SystemExit('This PyTorch build has no sm_120 kernels. Re-run setup and make sure the cu128 wheel was installed.')
else:
    print('GPU not visible yet. A driver update or reboot may be needed. YOLO will fall back to CPU.')
"@

# --- Binary downloads ---
$releases = @{
    colmap = @{
        Url = "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip"
        Dir = "tools\\colmap"
        Need = "COLMAP.bat"
    }
    brush = @{
        Url = "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip"
        Dir = "tools\\brush"
        Need = "brush.exe"
    }
    openmvs = @{
        Url = "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64.zip"
        Dir = "tools\\openmvs"
        Need = "InterfaceCOLMAP.exe"
    }
}

foreach ($name in @("colmap", "brush", "openmvs")) {
    $info = $releases[$name]
    $already = Get-ChildItem -Path $info.Dir -Recurse -Filter $info.Need -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($already) {
        Write-Ok "$name already present: $($already.FullName)"
        continue
    }
    Write-Step "Downloading $name"
    $zip = Join-Path $env:TEMP "$name-tesla-splat.zip"
    Download-Zip $info.Url $zip $info.Dir
    $found = Get-ChildItem -Path $info.Dir -Recurse -Filter $info.Need -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { Write-Ok "$name ready: $($found.FullName)" }
    else { Write-Warn "$name downloaded but $($info.Need) was not found. Check tools\\$name" }
}

Write-Host ""
Write-Host "Setup finished." -ForegroundColor Green
Write-Host "Next:"
Write-Host "  1. Copy a short TeslaCam clip set into the input\\ folder"
Write-Host "  2. Double-click Run.bat  (or:  .\\.venv\\Scripts\\python.exe pipeline.py menu)"
Write-Host ""
Write-Host "Optional: install Jawset Postshot from https://www.jawset.com/ if you want that splat backend."
Write-Host "The first time you run COLMAP, Windows Defender may warn because the official binaries are unsigned."
