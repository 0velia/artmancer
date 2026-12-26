<#
.SYNOPSIS
Reproducible Windows-x64 AMD (Vulkan) release build script for Artmancer.

.DESCRIPTION
Builds the pinned stable-diffusion.cpp Vulkan backend (shared library) and
Artmancer with `--features vulkan` (without CUDA, Python, or ComfyUI).
Optionally stages a portable release directory when `-StageDir` is specified.
Does NOT install system toolchains, drivers, or model weights.

.PARAMETER SdCppDir
Path to the pinned stable-diffusion.cpp checkout (default: ..\..\deps\stable-diffusion.cpp relative to repo root).

.PARAMETER VulkanSdk
Path to Vulkan SDK (default: $env:VULKAN_SDK or C:\VulkanSDK\1.4.370.0).

.PARAMETER RebuildSdCpp
Force reconfigure and rebuild of stable-diffusion.cpp.

.PARAMETER StageDir
Optional directory to stage a portable Windows-x64 release (exe, DLLs, docs, notices).
#>
[CmdletBinding()]
param(
    [string]$SdCppDir = "",
    [string]$VulkanSdk = "",
    [switch]$RebuildSdCpp,
    [string]$StageDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $SdCppDir) {
    $SdCppDir = (Resolve-Path (Join-Path $RepoRoot "..\..\deps\stable-diffusion.cpp")).Path
}
if (-not $VulkanSdk) {
    if ($env:VULKAN_SDK) {
        $VulkanSdk = $env:VULKAN_SDK
    } elseif (Test-Path "C:\VulkanSDK\1.4.370.0") {
        $VulkanSdk = "C:\VulkanSDK\1.4.370.0"
    }
}

$PinnedSdCppCommit = "e41fd98b81da4239be21ed95f81e2702bced258c"
$PinnedGgmlCommit = "26f3353cd91d165d3668419079b8e79e33454747"
$PatchesDir = Join-Path $PSScriptRoot "patches"
$SdPatchPath = Join-Path $PatchesDir "k06_sd_modes.patch"
$SdPatchSha256 = "9633CD57BF9938D80AD3A6FFA43F172A8A16F04BEB0612BCB2F3B963D123FD3A"
$RefPatchPath = Join-Path $PatchesDir "k07_krea2_references.patch"
$RefPatchSha256 = "F926851CFBB0E59562185685CE6FECEB0998E02D4ABCC90AC569D7A97BE381F6"
$GgmlPatchPath = Join-Path $PatchesDir "k06_ggml_combined.patch"
$GgmlPatchSha256 = "546493B06C476E268CA4866E3E6A162AB729FDD73F2FE2501D4918E1FF4CDF22"

function Assert-Command([string]$Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required tool '$Name' not found in PATH. Please install it manually before running this script."
    }
}

Assert-Command "cargo"
Assert-Command "rustc"
Assert-Command "git"

if (-not (Test-Path $SdCppDir)) {
    throw "stable-diffusion.cpp directory not found at: $SdCppDir"
}

$sdCommit = (& git -C $SdCppDir rev-parse HEAD 2>$null).Trim()
if ($sdCommit -ne $PinnedSdCppCommit) {
    Write-Warning "stable-diffusion.cpp HEAD ($sdCommit) differs from pinned commit ($PinnedSdCppCommit)."
}
$ggmlDir = Join-Path $SdCppDir "ggml"
$ggmlCommit = (& git -C $ggmlDir rev-parse HEAD 2>$null).Trim()
if ($ggmlCommit -ne $PinnedGgmlCommit) {
    Write-Warning "ggml HEAD ($ggmlCommit) differs from pinned commit ($PinnedGgmlCommit)."
}

function Ensure-PatchApplied([string]$RepoDir, [string]$PatchFile, [string]$ExpectedSha256, [string]$Label) {
    if (-not (Test-Path $PatchFile)) {
        throw "Required patch file not found: $PatchFile"
    }
    $actualHash = (Get-FileHash $PatchFile -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actualHash -ne $ExpectedSha256) {
        throw "$Label patch SHA-256 mismatch: expected $ExpectedSha256, got $actualHash"
    }
    & git -C $RepoDir apply --check $PatchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[build_amd] Applying $Label patch: $PatchFile"
        & git -C $RepoDir apply $PatchFile
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to apply $Label patch: $PatchFile"
        }
        return
    }
    & git -C $RepoDir apply --reverse --check $PatchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[build_amd] $Label patch already applied."
        return
    }
    throw "$Label working tree ($RepoDir) neither cleanly accepts nor already has patch $PatchFile"
}

Ensure-PatchApplied -RepoDir $SdCppDir -PatchFile $SdPatchPath -ExpectedSha256 $SdPatchSha256 -Label "stable-diffusion.cpp (k06_sd_modes)"
Ensure-PatchApplied -RepoDir $SdCppDir -PatchFile $RefPatchPath -ExpectedSha256 $RefPatchSha256 -Label "stable-diffusion.cpp (k07_krea2_references)"
Ensure-PatchApplied -RepoDir $ggmlDir -PatchFile $GgmlPatchPath -ExpectedSha256 $GgmlPatchSha256 -Label "ggml (k06_ggml_combined)"

$sdBuildDir = Join-Path $SdCppDir "build-vulkan"
$sdLib = Join-Path $sdBuildDir "stable-diffusion.lib"
$sdDll = Join-Path $sdBuildDir "bin\stable-diffusion.dll"

function Find-VcVars64 {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

if ($RebuildSdCpp -or -not (Test-Path $sdLib) -or -not (Test-Path $sdDll)) {
    Assert-Command "cmake"
    Assert-Command "ninja"
    if (-not $VulkanSdk -or -not (Test-Path (Join-Path $VulkanSdk "Bin\glslc.exe"))) {
        throw "Vulkan SDK with Bin\glslc.exe not found (checked: '$VulkanSdk'). Set -VulkanSdk or VULKAN_SDK."
    }
    $vcvars = Find-VcVars64
    if (-not $vcvars) {
        throw "Visual Studio x64 vcvars64.bat not found. Install VS BuildTools (C++ x64)."
    }

    $glslc = Join-Path $VulkanSdk "Bin\glslc.exe"
    Write-Host "[build_amd] Building stable-diffusion.cpp (Vulkan) in $sdBuildDir ..."
    $cmd = "`"$vcvars`" >nul && set `"VULKAN_SDK=$VulkanSdk`" && cmake -S `"$SdCppDir`" -B `"$sdBuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DGGML_OPENMP=OFF -DSD_VULKAN=ON -DSD_BUILD_SHARED_LIBS=ON -DVulkan_GLSLC_EXECUTABLE=`"$glslc`" && cmake --build `"$sdBuildDir`" --parallel"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        throw "stable-diffusion.cpp build failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "[build_amd] Using existing stable-diffusion.cpp build at $sdBuildDir"
}

if (-not (Test-Path $sdLib) -or -not (Test-Path $sdDll)) {
    throw "Expected stable-diffusion.lib and bin\stable-diffusion.dll in $sdBuildDir"
}

$env:SD_CPP_BUILD_DIR = $sdBuildDir
Write-Host "[build_amd] Building Artmancer (release, feature=vulkan) ..."
Push-Location $RepoRoot
try {
    & cargo build --release -p app --features vulkan
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release -p app --features vulkan failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$exePath = Join-Path $RepoRoot "target\release\artmancer.exe"
if (-not (Test-Path $exePath)) {
    throw "Expected release binary not found at $exePath"
}
Write-Host "[build_amd] Built: $exePath"

if ($StageDir) {
    Write-Host "[build_amd] Staging portable release in $StageDir ..."
    New-Item -ItemType Directory -Force $StageDir | Out-Null
    Copy-Item $exePath (Join-Path $StageDir "artmancer.exe") -Force
    Copy-Item $sdDll (Join-Path $StageDir "stable-diffusion.dll") -Force

    # Stage app-local MSVC C++ runtime DLLs from VS Redist (non-debug x64)
    $redistDllNames = @(
        "msvcp140.dll",
        "msvcp140_codecvt_ids.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll"
    )
    $redistRoots = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Redist\MSVC",
        "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Redist\MSVC",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC"
    )
    $foundRedist = @{}
    foreach ($root in $redistRoots) {
        if (Test-Path $root) {
            foreach ($dllName in $redistDllNames) {
                if (-not $foundRedist.ContainsKey($dllName)) {
                    $match = Get-ChildItem $root -Recurse -Filter $dllName -ErrorAction SilentlyContinue |
                        Where-Object { $_.FullName -like "*\x64\*" -and $_.FullName -notlike "*\onecore\*" -and $_.FullName -notlike "*\debug_nonredist\*" } |
                        Select-Object -First 1
                    if ($match) { $foundRedist[$dllName] = $match.FullName }
                }
            }
        }
    }
    foreach ($dllName in $redistDllNames) {
        if ($foundRedist.ContainsKey($dllName)) {
            Copy-Item $foundRedist[$dllName] (Join-Path $StageDir $dllName) -Force
        } else {
            Write-Warning "Redistributable DLL '$dllName' not found in VS Redist; target system will require VC++ 2015-2022 Redistributable (x64)."
        }
    }

    foreach ($doc in @("LICENSE", "README_AMD.md", "TEST_REPORT.md", "THIRD_PARTY_NOTICES.md")) {
        $srcDoc = Join-Path $RepoRoot $doc
        if (Test-Path $srcDoc) {
            Copy-Item $srcDoc (Join-Path $StageDir $doc) -Force
        }
    }
    $archDoc = Join-Path $RepoRoot "docs\VULKAN_ARCHITECTURE.md"
    if (Test-Path $archDoc) {
        Copy-Item $archDoc (Join-Path $StageDir "VULKAN_ARCHITECTURE.md") -Force
    }
    Write-Host "[build_amd] Staging complete: $StageDir"
}
