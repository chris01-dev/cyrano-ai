# Starts both llama-servers, the speech models and the web UI, opens the browser, and stops everything on exit.
#   .\run_cyrano.ps1            Ctrl+C (or closing this window) stops it
param([int]$Port = 8780, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'The Python environment is missing. Run .\setup.ps1 first.' }

$env:PYTHONUTF8 = '1'
$env:CYRANO_PORT = $Port
$url = "http://127.0.0.1:$Port"
Write-Host 'Loading four models onto the GPU. This takes about 30 seconds...'
$server = Start-Process $python -ArgumentList '-W', 'ignore', '-m', 'src.server' -NoNewWindow -PassThru
$null = $server.Handle  # keeps the exit code readable
try {
    while ($true) {
        if ($server.HasExited) { throw "Speaker stopped while loading (exit code $($server.ExitCode)). See the message above and logs\llama_*.log" }
        try { $null = Invoke-RestMethod "$url/health" -TimeoutSec 1; break } catch { Start-Sleep -Milliseconds 400 }
    }
    $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    Write-Host "GPU memory in use: $gpu"
    Write-Host 'Press Ctrl+C to stop.'
    if (-not $NoBrowser) { Start-Process $url }
    while (-not $server.HasExited) { Start-Sleep -Milliseconds 300 }
}
finally {
    # Ctrl+C reaches Python too, which saves the session and stops the models itself. This is the safety net.
    for ($i = 0; $i -lt 60 -and -not $server.HasExited; $i++) { Start-Sleep -Milliseconds 200 }
    if (-not $server.HasExited) { & taskkill.exe /PID $server.Id /T /F | Out-Null }
}
