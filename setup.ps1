# One-time setup. Safe to run again: it skips what is already there.
# Needs Windows 11, an NVIDIA GPU with about 16 GB of free memory, about 20 GB of disk, and uv (https://docs.astral.sh/uv/).
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # the progress bar makes downloads many times slower in Windows PowerShell
Set-Location $PSScriptRoot

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $HOME '.local\bin\uv.exe' }
if (-not (Test-Path $uv)) { throw 'uv is not installed. Install it with: winget install astral-sh.uv   Then open a new terminal and run this again.' }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'No NVIDIA driver found. Speaker needs an NVIDIA GPU.' }
if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll")) { throw 'The Microsoft Visual C++ runtime is missing. Install it with: winget install Microsoft.VCRedist.2015+.x64   Then run this again.' }

Write-Host '1/3 Python packages'
if (-not (Test-Path '.venv')) { & $uv venv --python 3.12 .venv; if ($LASTEXITCODE) { throw 'Could not create the Python environment.' } }
& $uv pip install -q -p .venv\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.lock.txt
if ($LASTEXITCODE) { throw 'Installing the Python packages failed.' }

Write-Host '2/3 llama.cpp'
if (-not ((Test-Path 'runtime\bin\llama-server.exe') -and (Test-Path 'runtime\bin\cublas64_13.dll'))) {
    New-Item -ItemType Directory -Force 'runtime\bin' | Out-Null
    $files = @{
        'llama-b13759-bin-win-cuda-13.5-x64.zip'  = 'ffcb26f303f1f82b21b5a3188fda4d15f9f1eca3924e033c3659e7bd56329d0e'
        'cudart-llama-bin-win-cuda-13.5-x64.zip' = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
    }
    foreach ($name in $files.Keys) {
        $zip = "runtime\$name"
        Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/b13759/$name" -OutFile $zip -UseBasicParsing
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $files[$name]) { Remove-Item $zip; throw "$name does not match its checksum. Run setup again." }
        Expand-Archive $zip 'runtime\bin' -Force
        Remove-Item $zip
    }
}

Write-Host '3/3 Models (about 14 GB the first time)'
$env:HF_HUB_OFFLINE = '0'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONUTF8 = '1'
& .venv\Scripts\python.exe -W ignore -m src.fetch_models
if ($LASTEXITCODE) { throw 'Downloading or loading the models failed. See the message above.' }
