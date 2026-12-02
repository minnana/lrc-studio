param(
    [switch]$InstallExtras
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-WebRuntime([string]$Path) {
    try {
        & $Path -c "import fastapi, uvicorn, requests, multipart" *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$pythonCandidates = @()
$existingVenv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $existingVenv) { $pythonCandidates += $existingVenv }

$doubaoBases = Join-Path $env:LOCALAPPDATA "Doubao\User Data\sandbox_runtime\bases"
if (Test-Path -LiteralPath $doubaoBases) {
    $pythonCandidates += @(Get-ChildItem -LiteralPath $doubaoBases -Filter python.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
}

$pythonCandidates += @(
    "$env:CODEX_PRIMARY_RUNTIME_PYTHON",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "C:\Program Files\WorkBuddy\resources\vendor\python\python.exe",
    "C:\Python311\python.exe",
    "C:\Python312\python.exe",
    "C:\Python313\python.exe"
)

$pythonExe = $null
foreach ($candidate in ($pythonCandidates | Where-Object { $_ } | Select-Object -Unique)) {
    if ((Test-Path -LiteralPath $candidate) -and (Test-WebRuntime $candidate)) {
        $pythonExe = $candidate
        break
    }
}

if (-not $pythonExe) {
    $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonCommand -and (Test-WebRuntime $pythonCommand.Source)) {
        $pythonExe = $pythonCommand.Source
    }
}

if (-not $pythonExe) {
    $bootstrapCandidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
        "C:\Program Files\WorkBuddy\resources\vendor\python\python.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ }
    if (-not $bootstrapCandidates) {
        throw "没有找到可用的 Python。请安装 Python 3.10、3.11、3.12 或 3.13 后重新运行。"
    }
    $bootstrap = $bootstrapCandidates[0]
    if (-not (Test-Path -LiteralPath $existingVenv)) {
        & $bootstrap -m venv .venv
    }
    $pythonExe = $existingVenv
    & $pythonExe -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "网页依赖安装失败。当前网络无法访问 PyPI 时，请先在可联网环境安装 requirements.txt，或使用已安装 FastAPI 的 Python。"
    }
}

Write-Host "使用 Python: $pythonExe"
$portOwner = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if ($portOwner) {
    throw "端口 8765 已被占用。请先关闭已有 LRC Studio/Uvicorn 进程，或修改 run.ps1 中的端口。"
}
if ($InstallExtras) {
    & $pythonExe -m pip install -r requirements-local.txt
    & $pythonExe -m pip install -r requirements-separation.txt
    if ($LASTEXITCODE -ne 0) { Write-Warning "本地 ASR 或 Demucs 安装失败，网页仍会启动。" }
} else {
    Write-Host "未安装本地 ASR 和 Demucs。需要时运行 .\run.ps1 -InstallExtras"
}

& $pythonExe -m uvicorn app:app --host 127.0.0.1 --port 8765
exit $LASTEXITCODE
