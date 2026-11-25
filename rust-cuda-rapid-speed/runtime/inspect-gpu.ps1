[CmdletBinding()]
param(
    [string] $LibTorch = $env:LIBTORCH,
    [switch] $Json,
    [switch] $IncludeLocalPaths
)
$ErrorActionPreference = 'Stop'

function Probe-Command([string] $Name, [string[]] $CommandArgs) {
    $command = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$command) { return @{ available = $false; detail = 'Not found on PATH' } }
    try {
        $lines = @(& $command.Source @CommandArgs 2>&1)
        if ($LASTEXITCODE -ne 0) { return @{ available = $false; detail = "Exit code $LASTEXITCODE" } }
        return @{ available = $true; detail = (($lines | ForEach-Object { $_.ToString().Trim() }) -join ' | ') }
    } catch {
        return @{ available = $false; detail = $_.Exception.Message }
    }
}

$platform = [System.Runtime.InteropServices.RuntimeInformation]
$windows = $platform::IsOSPlatform([System.Runtime.InteropServices.OSPlatform]::Windows)
$gpus = @()
$gpuError = $null
$smi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($smi) {
    try {
        $raw = @(& $smi.Source '--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version' '--format=csv,noheader,nounits' 2>&1)
        if ($LASTEXITCODE -ne 0) { throw "nvidia-smi exited $LASTEXITCODE" }
        foreach ($line in $raw) {
            $parts = $line.ToString() -split '\s*,\s*', 6
            if ($parts.Count -ne 6) { throw 'Unexpected nvidia-smi response' }
            $cap = $null
            if (![version]::TryParse($parts[2], [ref] $cap)) { throw 'Could not parse GPU compute capability' }
            $total = 0
            $free = 0
            $driver = $null
            if (![long]::TryParse($parts[3], [ref] $total) -or ![long]::TryParse($parts[4], [ref] $free)) { throw 'Could not parse GPU memory' }
            if (![version]::TryParse($parts[5], [ref] $driver)) { throw 'Could not parse NVIDIA driver version' }
            $gpus += [ordered]@{ index = $parts[0]; name = $parts[1]; compute_capability = $parts[2]
                total_mib = $total; free_mib = $free; driver_version = $parts[5]
                cuda13_arch_candidate = ($cap -ge [version]'7.5'); driver_candidate = ($driver -ge [version]'580.0') }
        }
    } catch { $gpuError = $_.Exception.Message }
} else { $gpuError = 'nvidia-smi.exe not found on PATH' }

if (!$LibTorch) {
    foreach ($base in @($env:VIRTUAL_ENV, $env:CONDA_PREFIX)) {
        if (!$base) { continue }
        $candidate = Join-Path $base 'Lib\site-packages\torch'
        if (Test-Path -LiteralPath (Join-Path $candidate 'lib\torch_cuda.dll')) {
            $LibTorch = $candidate
            break
        }
    }
}
$libtorchCheck = [ordered]@{ found = $false; missing = @(); version = $null; version_compatible = $null }
if ($LibTorch) {
    if ($IncludeLocalPaths) { $libtorchCheck['path'] = $LibTorch }
    $required = @('lib\torch_cuda.dll','lib\torch_cpu.dll','lib\c10.dll','lib\nvrtc64_130_0.dll',
                  'include\torch\csrc\api\include\torch\torch.h','include\ATen\ATen.h')
    $libtorchCheck.missing = @($required | Where-Object { !(Test-Path -LiteralPath (Join-Path $LibTorch $_) -PathType Leaf) })
    $libtorchCheck.found = $libtorchCheck.missing.Count -eq 0
    $versionFile = Join-Path $LibTorch 'version.py'
    if (Test-Path -LiteralPath $versionFile -PathType Leaf) {
        $line = Select-String -LiteralPath $versionFile -Pattern '^__version__\s*=\s*["'']([^"'']+)["'']' | Select-Object -First 1
        if ($line) {
            $libtorchCheck.version = $line.Matches[0].Groups[1].Value
            $libtorchCheck.version_compatible = $libtorchCheck.version -eq '2.13.0+cu130'
        }
    }
}
$rustc = Probe-Command 'rustc.exe' @('--version')
$cargo = Probe-Command 'cargo.exe' @('--version')
$nvcc = Probe-Command 'nvcc.exe' @('--version')
$nvccCompatible = $nvcc.available -and $nvcc.detail -match 'release 13\.0(?:,|\s)'
$programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
$vswherePath = if ($programFilesX86) { Join-Path $programFilesX86 'Microsoft Visual Studio\Installer\vswhere.exe' } else { '' }
$msvc = $false
if ($vswherePath -and (Test-Path -LiteralPath $vswherePath)) {
    $install = & $vswherePath -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $msvc = ($LASTEXITCODE -eq 0 -and ![string]::IsNullOrWhiteSpace(($install -join '')))
}
if (!$msvc) { $msvc = $null -ne (Get-Command 'cl.exe' -ErrorAction SilentlyContinue) }

$notes = [System.Collections.Generic.List[string]]::new()
if ($env:CUDA_VISIBLE_DEVICES) {
    $notes.Add('CUDA_VISIBLE_DEVICES is set. nvidia-smi lists physical GPUs; CUDA device 0 uses the first visible device.')
}
$notes.Add('Hardware detection is not forecast parity qualification. Run the included benchmark on each target GPU.')
$notes.Add('A successful local sampler check compares selected draws only and does not establish full-model forecast parity.')
$notes.Add('Free VRAM changes as applications start and stop. The automatic dispatch size is conservative, not an OOM guarantee.')
$notes.Add('The fused sampler is checked against the installed ATen RNG; a mismatch uses ATen sampling.')
if (!$libtorchCheck.found) {
    $notes.Add('Supply -LibTorch or activate a virtual environment containing a compatible CUDA torch installation.')
}
if ($libtorchCheck.found -and $null -eq $libtorchCheck.version) {
    $notes.Add('LibTorch package version could not be read; independently confirm 2.13.0+cu130 before using it.')
}
$result = [ordered]@{
    platform = [ordered]@{ windows = $windows; architecture = $platform::OSArchitecture.ToString()
        cuda_visibility_restricted = ![string]::IsNullOrWhiteSpace($env:CUDA_VISIBLE_DEVICES) }
    gpus = $gpus
    gpu_error = $gpuError
    tools = [ordered]@{ rustc = $rustc; cargo = $cargo; nvcc = $nvcc; nvcc_13_0 = $nvccCompatible; msvc_detected = $msvc }
    libtorch = $libtorchCheck
    notes = $notes.ToArray()
}
if ($Json) { $result | ConvertTo-Json -Depth 7 } else {
    Write-Output 'Kronos GPU and toolchain check'
    if ($gpuError) { Write-Output "GPU check: $gpuError" }
    foreach ($gpu in $gpus) {
        Write-Output ("GPU {0}: {1} | SM {2} | {3}/{4} MiB free | driver {5}" -f $gpu.index,$gpu.name,$gpu.compute_capability,$gpu.free_mib,$gpu.total_mib,$gpu.driver_version)
        if (!$gpu.cuda13_arch_candidate) { Write-Output '  CUDA 13 requires SM 7.5 or newer.' }
        if (!$gpu.driver_candidate) { Write-Output '  CUDA 13 requires an r580 or newer NVIDIA driver.' }
    }
    foreach ($pair in @(@('Rust', $rustc), @('Cargo', $cargo), @('CUDA compiler', $nvcc))) {
        $status = if ($pair[1].available) { $pair[1].detail } else { 'not found' }
        Write-Output ("{0}: {1}" -f $pair[0], $status)
    }
    Write-Output "MSVC build tools detected: $msvc"
    if ($libtorchCheck.found) { Write-Output "LibTorch files found; version: $($libtorchCheck.version)"; if ($IncludeLocalPaths) { Write-Output "LibTorch path: $LibTorch" } }
    elseif ($LibTorch) { Write-Output ("LibTorch missing files: " + ($libtorchCheck.missing -join ', ')) }
    else { Write-Output 'LibTorch: not found' }
    foreach ($note in $notes) { Write-Output "- $note" }
}
if (!$windows -or $gpuError -or !$gpus.Count -or !@($gpus | Where-Object { $_.cuda13_arch_candidate -and $_.driver_candidate }).Count) {
    exit 1
}
if (!$rustc.available -or !$cargo.available -or !$nvccCompatible -or !$msvc -or !$libtorchCheck.found -or $libtorchCheck.version_compatible -eq $false) {
    exit 2
}
exit 0
