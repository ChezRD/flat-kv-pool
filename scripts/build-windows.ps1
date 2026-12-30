<#
.SYNOPSIS
  One-command Windows builder for llama.cpp + Flat KV Pool (--flat-kv-pool).
.EXAMPLE
  .\scripts\build-windows.ps1
  .\scripts\build-windows.ps1 -Arch "86"
  .\scripts\build-windows.ps1 -Arch "75;80;86;89;90"
  .\scripts\build-windows.ps1 -WorkDir "C:\builds\llama-flat-kv"
  .\scripts\build-windows.ps1 -CpuOnly
#>
[CmdletBinding()]
param(
    [string]$Arch = "native",
    [string]$WorkDir = (Join-Path (Get-Location) "llama.cpp-flat-kv"),
    [int]$Jobs = [Environment]::ProcessorCount,
    [switch]$CpuOnly,
    [switch]$Portable
)

$ErrorActionPreference = "Stop"
$PinnedCommit = "d2413cefa0463c8ca4750225398f711067d46bd1"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PatchFile = Join-Path $RepoRoot "patches\flat-kv-pool-b13526.patch"

if (-not (Test-Path $PatchFile)) {
    throw "Patch not found at $PatchFile"
}

# Safety guard: refuse to reset, clean, or overwrite any existing non-empty directory.
if (Test-Path $WorkDir) {
    if (-not (Test-Path $WorkDir -PathType Container)) {
        throw "WorkDir exists and is not a directory: $WorkDir. Pass -WorkDir <new-empty-directory>."
    }
    if ((Get-ChildItem -Force $WorkDir | Measure-Object).Count -gt 0) {
        throw "WorkDir already exists and is not empty: $WorkDir. Refusing to modify, reset, or clean an existing directory. Pass -WorkDir <new-empty-directory> or remove it manually first."
    }
}

Write-Host "==> [1/4] Cloning pinned llama.cpp ($($PinnedCommit.Substring(0,10))) into $WorkDir"
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git $WorkDir
if ($LASTEXITCODE -ne 0) { throw "git clone failed" }

git -C $WorkDir checkout $PinnedCommit
if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }

Write-Host "==> [2/4] Applying Flat KV Pool patch"
git -C $WorkDir apply --check $PatchFile
if ($LASTEXITCODE -ne 0) { throw "git apply --check failed" }
git -C $WorkDir apply $PatchFile
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }

$BuildDir = Join-Path $WorkDir "build"
$CmakeArgs = @(
    "-S", $WorkDir,
    "-B", $BuildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_SERVER=ON",
    "-DLLAMA_BUILD_TESTS=ON",
    "-DLLAMA_BUILD_EXAMPLES=OFF"
)
if ($Portable) {
    $CmakeArgs += @("-DGGML_NATIVE=OFF", "-DLLAMA_OPENSSL=OFF")
}

$Targets = @("llama-server", "llama-cli", "test-flat-kv-pool")
$HasNvcc = $null -ne (Get-Command nvcc -ErrorAction SilentlyContinue)
if ((-not $CpuOnly) -and $HasNvcc) {
    Write-Host "==> [3/4] Configuring CUDA build (arch=$Arch, jobs=$Jobs)"
    $CmakeArgs += @("-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=$Arch")
    $Targets += "test-flat-kv-pool-cuda"
} else {
    Write-Host "==> [3/4] Configuring CPU-only build (no nvcc or -CpuOnly set, jobs=$Jobs)"
    $CmakeArgs += @("-DGGML_CUDA=OFF")
}

cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

cmake --build $BuildDir --config Release --target @Targets -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

Write-Host "==> [4/4] Running Flat KV Pool unit tests"
$TestBin = Join-Path $BuildDir "bin\Release\test-flat-kv-pool.exe"
if (-not (Test-Path $TestBin)) { $TestBin = Join-Path $BuildDir "bin\test-flat-kv-pool.exe" }
if ((-not $CpuOnly) -and $env:CUDA_PATH -and (Test-Path $env:CUDA_PATH)) {
    foreach ($sub in @("bin", "bin\x64", "bin\x86_64")) {
        $cand = Join-Path $env:CUDA_PATH $sub
        if ((Test-Path $cand) -and ($env:PATH -notlike "*$cand*")) {
            $env:PATH = "$cand;$env:PATH"
        }
    }
}
& $TestBin
if ($LASTEXITCODE -ne 0) {
    throw ("CPU unit tests failed (exit code {0} / 0x{1:X8})" -f $LASTEXITCODE, ($LASTEXITCODE -band 0xFFFFFFFF))
}

$CudaTestBin = Join-Path (Split-Path -Parent $TestBin) "test-flat-kv-pool-cuda.exe"
if ((Test-Path $CudaTestBin) -and ($null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue))) {
    nvidia-smi -L 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        & $CudaTestBin
        if ($LASTEXITCODE -ne 0) {
            throw ("CUDA unit tests failed (exit code {0} / 0x{1:X8})" -f $LASTEXITCODE, ($LASTEXITCODE -band 0xFFFFFFFF))
        }
    }
}

$BinDir = Split-Path -Parent $TestBin
Write-Host ""
Write-Host "BUILD COMPLETE! Binaries are in: $BinDir"
Write-Host "Quick Start:"
Write-Host "  $BinDir\llama-server.exe -m <model.gguf> -c 131072 -fa on -ctk q8_0 -ctv q4_0 --flat-kv-pool"
