# One-click launcher for Image_Creator on Windows.
#
#   Double-click "Start Image Creator.bat" in the project folder, or run:
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1 [-Demo] [-Port 8000] [-NoBrowser]
#
# First run: creates the Python environment, checks your GPU, and (after asking) installs the AI libraries
# and downloads the base model. Every run: starts the API and the worker, signs the browser in and opens it.
# Keep the window open while you use the app; Ctrl+C or closing the window stops everything.
# All downloads, caches and temp files stay inside the project folder (.tmp\ and data\).

param(
    [switch]$Demo,       # run with simulated output (no GPU, no downloads)
    [int]$Port = 8000,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$venv = Join-Path $backend ".venv"
$py = Join-Path $venv "Scripts\python.exe"
$envFile = Join-Path $root ".env"
$dataDir = Join-Path $root "data"
$runFile = Join-Path $dataDir "run\launcher.json"
$minPython = [version]"3.11"

function Write-Step([string]$text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Write-Note([string]$text) { Write-Host "    $text" }
function Write-Warn([string]$text) { Write-Host "    $text" -ForegroundColor Yellow }

function Confirm-Choice([string]$question, [bool]$default = $true) {
    $hint = if ($default) { "[Y/n]" } else { "[y/N]" }
    $answer = (Read-Host "    $question $hint").Trim().ToLower()
    if (-not $answer) { return $default }
    return $answer -in @("y", "yes")
}

function Invoke-Checked([string]$what, [scriptblock]$block) {
    # Native tools write warnings to stderr; under "Stop", Windows PowerShell would treat those as errors.
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $block } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)." }
}

# Keep pip, Hugging Face, torch and temp files inside the project folder.
$cache = Join-Path $root ".tmp"
foreach ($d in "pip", "hf", "torch", "temp") { New-Item -ItemType Directory -Force (Join-Path $cache $d) | Out-Null }
$env:PIP_CACHE_DIR = Join-Path $cache "pip"
$env:HF_HOME = Join-Path $cache "hf"
$env:TORCH_HOME = Join-Path $cache "torch"
$env:TEMP = Join-Path $cache "temp"
$env:TMP = $env:TEMP
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:DO_NOT_TRACK = "1"
$env:PYTHONUTF8 = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

function Find-Python {
    $candidates = @(@("py", "-3.13"), @("py", "-3.12"), @("py", "-3.11"), @("python"), @("py", "-3"))
    foreach ($c in $candidates) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $args_ = @($c | Select-Object -Skip 1) + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
        try { $out = & $c[0] @args_ 2>$null } catch { continue }
        if ($LASTEXITCODE -eq 0 -and $out -and [version]"$out" -ge $minPython) { return , $c }
    }
    return $null
}

function Get-Gpu {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
    # Capture everything first: piping a native command into Select-Object -First stops it early.
    try { $lines = @(& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits) }
    catch { return $null }
    if ($LASTEXITCODE -ne 0 -or $lines.Count -eq 0) { return $null }
    $line = $lines[0]
    $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
    return [pscustomobject]@{ Name = $parts[0]; VramGb = [math]::Round([double]$parts[1] / 1024, 1); Driver = $parts[2] }
}

function Get-EnvRuntime {
    if (-not (Test-Path $envFile)) { return $null }
    $line = Get-Content $envFile | Where-Object { $_ -match '^\s*IMAGE_CREATOR_RUNTIME\s*=' } | Select-Object -Last 1
    if ($line) { return ($line -split "=", 2)[1].Trim() }
    return $null
}

function Set-EnvRuntime([string]$runtime) {
    if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $root ".env.example") $envFile }
    $lines = Get-Content $envFile
    if ($lines -match '^\s*IMAGE_CREATOR_RUNTIME\s*=') {
        $lines = $lines -replace '^\s*IMAGE_CREATOR_RUNTIME\s*=.*$', "IMAGE_CREATOR_RUNTIME=$runtime"
    } else { $lines += "IMAGE_CREATOR_RUNTIME=$runtime" }
    Set-Content -Path $envFile -Value $lines -Encoding ascii
}

function Test-PythonCode([string]$code) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { $out = & $py -c $code 2>$null } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($out | Select-Object -Last 1)
}

function Stop-Previous {
    if (-not (Test-Path $runFile)) { return }
    try { $info = Get-Content $runFile -Raw | ConvertFrom-Json } catch { $info = $null }
    foreach ($id in @($info.api, $info.worker)) {
        if (-not $id) { continue }
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($p -and $p.Name -like "python*") {
            Write-Note "Stopping a previous Image Creator process ($id)."
            Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
        }
    }
    Remove-Item $runFile -Force -ErrorAction SilentlyContinue
}

Write-Host "Image Creator launcher" -ForegroundColor Green
Write-Note "Project folder: $root"
Stop-Previous

# --- 1. Python environment ---------------------------------------------------------------------------------
Write-Step "Checking Python"
if (-not (Test-Path $py)) {
    $base = Find-Python
    if (-not $base) {
        Write-Warn "Python $minPython or newer was not found."
        Write-Warn "Install Python 3.13 from python.org (tick 'Add python.exe to PATH'), then start this again."
        Start-Process "https://www.python.org/downloads/windows/"
        exit 1
    }
    Write-Note "Creating the app's Python environment with: $($base -join ' ')"
    $venvArgs = @($base | Select-Object -Skip 1) + @("-m", "venv", $venv)
    Invoke-Checked "Creating the Python environment" { & $base[0] @venvArgs }
}
$stampFile = Join-Path $venv ".image_creator_installed"
$stamp = (Get-FileHash (Join-Path $backend "pyproject.toml") -Algorithm SHA256).Hash
if (-not (Test-Path $stampFile) -or (Get-Content $stampFile -Raw).Trim() -ne $stamp) {
    Write-Note "Installing the app (first run or after an update)..."
    Invoke-Checked "Upgrading pip" { & $py -m pip install --quiet --upgrade pip }
    # pip prints a harmless setuptools warning for editable installs; only show its output if it fails.
    $pipLog = Join-Path $cache "temp\pip-install.log"
    try { Invoke-Checked "Installing the app" { & $py -m pip install --quiet -e $backend *> $pipLog } }
    catch { Get-Content $pipLog -Tail 30 | ForEach-Object { Write-Warn $_ }; throw }
    Set-Content -Path $stampFile -Value $stamp -Encoding ascii
}
Write-Note "Python environment ready."

# --- 2. Runtime: real GPU or demo -----------------------------------------------------------------------------
Write-Step "Checking your hardware"
$gpu = Get-Gpu
if ($gpu) { Write-Note "GPU: $($gpu.Name), $($gpu.VramGb) GB video memory, driver $($gpu.Driver)" }
else { Write-Note "No NVIDIA GPU found. Image Creator will run in demo mode (simulated images)." }

$runtime = Get-EnvRuntime
if ($Demo) { $runtime = "demo" }
elseif (-not $runtime -or -not (Test-Path $envFile)) {
    $runtime = "demo"
    if ($gpu -and $gpu.VramGb -ge 4) {
        Write-Note ""
        Write-Note "Your GPU can run real image generation and LoRA training (Stable Diffusion 1.5)."
        Write-Note "That needs a one-time download: about 3 GB of AI libraries and a 2.6 GB model."
        if (Confirm-Choice "Set up real generation now? (No = demo mode; you can change it later in .env)") {
            $runtime = "diffusers"
        }
    } elseif ($gpu) {
        Write-Warn "This GPU has less than the 4 GB needed for real generation. Using demo mode."
    }
    Set-EnvRuntime $runtime
}
$env:IMAGE_CREATOR_RUNTIME = $runtime

if ($runtime -eq "diffusers") {
    if (-not $gpu) { Write-Warn ".env asks for real generation but no NVIDIA GPU was found; expect it to be slow or fail." }
    $mlOk = (Test-PythonCode "import torch, diffusers, peft, transformers, accelerate; print('ok')") -eq "ok"
    if (-not $mlOk) {
        $driver = if ($gpu) { [version]($gpu.Driver + ".0") } else { [version]"0.0" }
        $index = if ($driver -ge [version]"570.0") { "cu128" } elseif ($driver -ge [version]"560.0") { "cu126" } else { $null }
        if (-not $index) {
            Write-Warn "Your NVIDIA driver ($($gpu.Driver)) is too old for the current PyTorch. Update it from nvidia.com,"
            Write-Warn "then start this again. Running in demo mode for now."
            $runtime = "demo"
        } else {
            Write-Step "Installing AI libraries (one time, about 3 GB; this can take a while)"
            Invoke-Checked "Installing PyTorch" {
                & $py -m pip install torch --index-url "https://download.pytorch.org/whl/$index"
            }
            Invoke-Checked "Installing diffusers and training libraries" { & $py -m pip install -e "$backend[ml]" }
        }
    }
    if ($runtime -eq "diffusers") {
        $cuda = Test-PythonCode "import torch; print(torch.cuda.is_available())"
        if ($cuda -ne "True") { Write-Warn "PyTorch cannot use the GPU (CUDA not available). Generation will be very slow." }
        $installed = Test-PythonCode "from image_creator.registry import is_installed; print(is_installed('sd15'))"
        if ($installed -ne "True") {
            Write-Step "Downloading the base model (Stable Diffusion 1.5, about 2.6 GB, one time)"
            Write-Note "License: CreativeML OpenRAIL-M. Its use restrictions also apply to images and LoRAs you make."
            Write-Note "Read docs\MODELS.md for the license and the model's limitations."
            & $py -m image_creator.cli models download sd15
            $installed = Test-PythonCode "from image_creator.registry import is_installed; print(is_installed('sd15'))"
            if ($installed -ne "True") {
                Write-Warn "The model is not installed, so this session runs in demo mode. Start again to retry."
                $runtime = "demo"
            }
        }
    }
    $env:IMAGE_CREATOR_RUNTIME = $runtime
}
Write-Note "Mode: $(if ($runtime -eq 'diffusers') { 'real generation on your GPU' } else { 'demo (simulated images)' })"

# --- 3. Web page -----------------------------------------------------------------------------------------------
if (-not (Test-Path (Join-Path $root "frontend\dist\index.html"))) {
    Write-Step "Building the web page (source checkout only)"
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "frontend\dist is missing and Node.js is not installed. Use a release download, or install Node.js 22+."
    }
    Push-Location (Join-Path $root "frontend")
    try {
        Invoke-Checked "npm ci" { npm ci }
        Invoke-Checked "npm run build" { npm run build }
    } finally { Pop-Location }
}

# --- 4. Database and sign-in key -------------------------------------------------------------------------------
Write-Step "Preparing the database"
Invoke-Checked "Database setup" { & $py -m image_creator.cli init-db | Out-Null }
$keyOut = @(& $py -m image_creator.cli keys local)
$key = if ($keyOut.Count) { "$($keyOut[-1])".Trim() } else { "" }
if ($LASTEXITCODE -ne 0 -or -not $key.StartsWith("ic_")) { throw "Could not create the sign-in key." }
Write-Note "Ready."

# --- 5. Start ---------------------------------------------------------------------------------------------------
$busy = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) { throw "Port $Port is already in use by another program. Close it, or start with -Port 8010." }

Write-Step "Starting Image Creator"
$logDir = Join-Path $dataDir "logs"
New-Item -ItemType Directory -Force $logDir, (Split-Path $runFile) | Out-Null
# -NoNewWindow keeps both processes attached to this console: Ctrl+C or closing the window stops them too.
$apiProc = Start-Process -FilePath $py -WorkingDirectory $backend -NoNewWindow -PassThru `
    -ArgumentList "-m", "uvicorn", "image_creator.main:app", "--host", "127.0.0.1", "--port", "$Port" `
    -RedirectStandardOutput (Join-Path $logDir "launcher-api.out.log") -RedirectStandardError (Join-Path $logDir "launcher-api.log")
function Start-Worker {
    $log = Join-Path $logDir "launcher-worker.log"
    if (Test-Path $log) { Copy-Item $log (Join-Path $logDir "launcher-worker.previous.log") -Force }  # keep the crash log
    $proc = Start-Process -FilePath $py -WorkingDirectory $backend -NoNewWindow -PassThru `
        -ArgumentList "-m", "image_creator.worker" `
        -RedirectStandardOutput (Join-Path $logDir "launcher-worker.out.log") -RedirectStandardError $log
    @{ api = $apiProc.Id; worker = $proc.Id } | ConvertTo-Json | Set-Content $runFile -Encoding ascii
    return $proc
}
$workerProc = Start-Worker

try {
    $url = "http://127.0.0.1:$Port"
    $deadline = (Get-Date).AddSeconds(90)
    $up = $false
    while ((Get-Date) -lt $deadline -and -not $apiProc.HasExited) {
        try { Invoke-RestMethod "$url/api/v1/health" -TimeoutSec 2 | Out-Null; $up = $true; break } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $up) {
        Write-Warn "The server did not start. Last lines of data\logs\launcher-api.log:"
        Get-Content (Join-Path $logDir "launcher-api.log") -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Warn $_ }
        throw "Server start failed."
    }

    Write-Host ""
    Write-Host "  Image Creator is running at $url" -ForegroundColor Green
    Write-Host "  Keep this window open while you use it. Press Ctrl+C or close this window to stop." -ForegroundColor Green
    Write-Host "  Logs: data\logs\" -ForegroundColor DarkGray
    # The key goes in the URL fragment, which the browser never sends to the server; the app stores it and
    # removes it from the address bar immediately.
    if (-not $NoBrowser) { Start-Process "$url/#key=$key" }

    # A worker crash (for example the computer running out of memory while loading a model) restarts only the
    # worker: the job it was running is marked failed, and the app stays up. Repeated crashes stop everything.
    $restarts = @()
    while (-not $apiProc.HasExited) {
        Start-Sleep -Seconds 1
        if (-not $workerProc.HasExited) { continue }
        $restarts = @($restarts | Where-Object { $_ -gt (Get-Date).AddMinutes(-10) })
        if ($restarts.Count -ge 3) {
            Write-Warn "The worker keeps stopping. See data\logs\launcher-worker.previous.log."
            Write-Warn "If it ran out of memory, close other heavy programs and start Image Creator again."
            exit 1
        }
        Write-Warn "The worker stopped unexpectedly (log: data\logs\launcher-worker.previous.log). Restarting it..."
        $restarts += Get-Date
        $workerProc = Start-Worker
    }
    Write-Warn "The server stopped unexpectedly. See data\logs\launcher-api.log."
    exit 1
} finally {
    foreach ($p in @($workerProc, $apiProc)) {
        if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    }
    Remove-Item $runFile -Force -ErrorAction SilentlyContinue
    Write-Host "Image Creator stopped."
}
