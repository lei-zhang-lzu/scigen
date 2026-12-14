# SCIGEN API 启动脚本（Windows）
# 使用 conda 环境 SCIGEN（兼容旧名 scigen）

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$envName = "SCIGEN"
$py = "F:\Users\lzu\anaconda3\envs\SCIGEN\python.exe"
if (-not (Test-Path $py)) {
  $envName = "scigen"
  $py = "F:\Users\lzu\anaconda3\envs\scigen\python.exe"
}
if (-not (Test-Path $py)) {
  Write-Error "未找到 conda 环境 SCIGEN/scigen，请先: conda create -n SCIGEN python=3.10"
}

$env:SCIGEN_PYTHON = $py
Write-Host "Using $envName -> $py"
Write-Host "Starting SCIGEN API on http://127.0.0.1:8001 ..."
& $py -m uvicorn api.main:app --host 127.0.0.1 --port 8001
