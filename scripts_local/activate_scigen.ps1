# Activate SCIGEN conda env without relying on `conda activate` (Cursor-safe).
# Usage: . .\scripts_local\activate_scigen.ps1

$ScigenEnv = "F:\Users\lzu\anaconda3\envs\scigen"
if (-not (Test-Path "$ScigenEnv\python.exe")) {
    Write-Error "scigen env not found: $ScigenEnv"
    return
}

# Put scigen python/Scripts first on PATH
$env:PATH = "$ScigenEnv;$ScigenEnv\Scripts;$ScigenEnv\Library\bin;" + $env:PATH
$env:CONDA_DEFAULT_ENV = "scigen"
$env:CONDA_PREFIX = $ScigenEnv
$env:VIRTUAL_ENV = $ScigenEnv
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

if (Get-NetTCPConnection -LocalPort 7890 -State Listen -ErrorAction SilentlyContinue) {
    $env:HTTP_PROXY = "http://127.0.0.1:7890"
    $env:HTTPS_PROXY = "http://127.0.0.1:7890"
    $env:ALL_PROXY = "http://127.0.0.1:7890"
    Write-Host "Proxy set to 127.0.0.1:7890"
}

Set-Location "F:\cursor_project\cursor_project\SCIGEN"
Write-Host "Using:" (Get-Command python).Source
python -c "import sys, torch, torch_geometric; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('pyg', torch_geometric.__version__); print(sys.executable)"
