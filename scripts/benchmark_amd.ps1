<#
.SYNOPSIS
Runs the controlled Rust-FFI Vulkan benchmark (worker::tests::vulkan_c06_benchmark).

.DESCRIPTION
Reuses the existing `vulkan_c06_benchmark` test in `crates/app/src/worker.rs`
without duplicating benchmark logic. Requires Z-Image Turbo models locally.

.PARAMETER Width
Output image width (default: 512).

.PARAMETER Height
Output image height (default: 512).

.PARAMETER ColdRuns
Number of cold-start processes (default: 3).

.PARAMETER WarmRuns
Number of warm runs after 1 warm-up in a single process (default: 3).

.PARAMETER OutDir
Directory for generated benchmark images and logs.

.PARAMETER Profile
Cargo build profile: debug or release (default: release).
#>
[CmdletBinding()]
param(
    [int]$Width = 512,
    [int]$Height = 512,
    [int]$ColdRuns = 3,
    [int]$WarmRuns = 3,
    [string]$OutDir = "",
    [ValidateSet("debug", "release")]
    [string]$Profile = "release"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "target\amd-benchmark"
}
New-Item -ItemType Directory -Force $OutDir | Out-Null

$sdBuildDir = if ($env:SD_CPP_BUILD_DIR) { $env:SD_CPP_BUILD_DIR } else { (Resolve-Path (Join-Path $RepoRoot "..\..\deps\stable-diffusion.cpp\build-vulkan")).Path }
$env:SD_CPP_BUILD_DIR = $sdBuildDir
$sdBin = Join-Path $sdBuildDir "bin"
if ($env:PATH -notlike "*$sdBin*") {
    $env:PATH = "$sdBin;$env:PATH"
}

Push-Location $RepoRoot
try {
    $cargoArgs = @("test", "-p", "app", "--features", "vulkan", "--no-run")
    if ($Profile -eq "release") { $cargoArgs += "--release" }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw "cargo test --no-run failed" }
} finally {
    Pop-Location
}

$testExe = Get-ChildItem (Join-Path $RepoRoot "target\$Profile\deps\app-*.exe") -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $testExe) {
    throw "Test executable not found under target\$Profile\deps\app-*.exe"
}

function Invoke-Bench([string]$Tag, [int]$Runs) {
    $env:ARTMANCER_BENCH_WIDTH = "$Width"
    $env:ARTMANCER_BENCH_HEIGHT = "$Height"
    $env:ARTMANCER_BENCH_RUNS = "$Runs"
    $env:ARTMANCER_BENCH_TAG = $Tag
    $env:ARTMANCER_BENCH_OUT_DIR = $OutDir

    $logFile = Join-Path $OutDir "${Tag}_${Width}x${Height}.log"
    $out = & $testExe "worker::tests::vulkan_c06_benchmark" "--ignored" "--nocapture" 2>&1
    $out | Set-Content -Path $logFile -Encoding UTF8
    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark '$Tag' failed (exit $LASTEXITCODE). See $logFile"
    }
    $results = @()
    foreach ($line in $out) {
        if ($line -match "BENCH_RUN idx=(\d+) load_s=([0-9.]+) gen_s=([0-9.]+) out=(.+)") {
            $results += [PSCustomObject]@{
                Tag = $Tag
                Idx = [int]$Matches[1]
                LoadS = [double]$Matches[2]
                GenS = [double]$Matches[3]
                Out = $Matches[4].Trim()
            }
        }
    }
    return $results
}

$cold = @()
for ($i = 1; $i -le $ColdRuns; $i++) {
    $cold += Invoke-Bench "cold_$i" 1
}
$warmAll = Invoke-Bench "warm" ($WarmRuns + 1)
$warm = $warmAll | Select-Object -Skip 1

Write-Host "`n--- Cold ($ColdRuns runs, ${Width}x${Height}) ---"
$cold | Format-Table -AutoSize
Write-Host "--- Warm ($WarmRuns runs after 1 warm-up, ${Width}x${Height}) ---"
$warm | Format-Table -AutoSize
