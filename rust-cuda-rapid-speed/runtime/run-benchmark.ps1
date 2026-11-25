param(
    [Parameter(Mandatory)] [string] $Python,
    [Parameter(Mandatory)] [string] $LibTorch,
    [Parameter(Mandatory)] [string] $WeightsCache,
    [Parameter(Mandatory)] [string] $Reference,
    [Parameter(Mandatory)] [string] $Receipt,
    [switch] $Offline,
    [switch] $Matrix,
    [string] $StockReference
)
$ErrorActionPreference = 'Stop'
if ($Matrix -and $StockReference) { throw 'Use -Matrix or -StockReference in a single run' }
$env:LIBTORCH = (Resolve-Path -LiteralPath $LibTorch).Path
$env:KRONOS_LIBTORCH_DLL_DIR = Join-Path $env:LIBTORCH 'lib'
$env:PATH = "$env:KRONOS_LIBTORCH_DLL_DIR;$env:PATH"
if (!$env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
}
$env:CUDA_CACHE_PATH = Join-Path $env:CARGO_TARGET_DIR 'cuda-cache'
New-Item -ItemType Directory -Path $env:CUDA_CACHE_PATH -Force | Out-Null
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
& (Join-Path $PSScriptRoot 'inspect-gpu.ps1') -LibTorch $env:LIBTORCH
if ($LASTEXITCODE -ne 0) { throw "GPU/toolchain preflight failed with exit code $LASTEXITCODE" }
if (Test-Path -LiteralPath $Receipt) {
    throw 'Choose a new benchmark receipt path'
}
$build = @('build','--locked','--release','--manifest-path',(Join-Path $PSScriptRoot 'Cargo.toml'))
if ($Offline) { $build += '--offline' }
cargo @build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$binary = Join-Path $env:CARGO_TARGET_DIR 'release\kronos-full-window-bench.exe'
$runArgs = @((Resolve-Path -LiteralPath $Python).Path, (Join-Path $PSScriptRoot 'benchmarks\reference_probe.py'),
             (Resolve-Path -LiteralPath $Reference).Path, (Resolve-Path -LiteralPath $WeightsCache).Path, $Receipt)
if ($Matrix) { $runArgs += '--matrix' }
if ($StockReference) {
    $runArgs += @('--stock-reference', (Resolve-Path -LiteralPath $StockReference).Path)
}
& $binary @runArgs
exit $LASTEXITCODE
