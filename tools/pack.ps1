# Puts everything that people get into out\Artmancer, and makes a zip of it.
#
#   powershell -ExecutionPolicy Bypass -File tools\pack.ps1 -Cuda "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
#
# Run it after tools\build.ps1. NVIDIA's libraries go along, so that nobody needs the CUDA
# toolkit: its licence lists these four as files that may be passed on with a program.
param([Parameter(Mandatory)][string]$Cuda, [switch]$NoZip)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
$to = "out\Artmancer"
# On GitHub's machines the name is not a person's.
if (-not $env:CI) {
    $bytes = [IO.File]::ReadAllBytes("$PWD\target\release\artmancer.exe")
    # NVIDIA's asserts are stored with two bytes a letter. Without its zeros, both kinds read the same.
    $program = [Text.Encoding]::GetEncoding(28591).GetString($bytes).Replace("`0", "")
    if ($program.IndexOf($env:USERPROFILE, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
        throw "The program has $env:USERPROFILE in it. Build it with tools\build.ps1."
    }
}
if (Test-Path $to) { throw "$to is already there. Move it away first." }
New-Item -ItemType Directory "$to\models", "$to\licences" | Out-Null

Copy-Item "target\release\artmancer.exe" "$to\Artmancer.exe"
Copy-Item "CHANGELOG.md" "$to\What is new.txt"
Copy-Item "docs\put-models-here.txt" "$to\models\Put models here.txt"
$libraries = "cudart64_12.dll", "curand64_10.dll", "cublas64_12.dll", "cublasLt64_12.dll"
foreach ($dll in $libraries) { Copy-Item "$Cuda\bin\$dll" $to }
# The update button (update.rs) fetches the small zip when this mark is still the same.
$sums = ($libraries | ForEach-Object { (Get-FileHash "$to\$_").Hash }) -join ""
$sha = [Security.Cryptography.SHA256]::Create()
$mark = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::ASCII.GetBytes($sums))).Replace("-", "").Substring(0, 8).ToLower()
Set-Content "$to\libraries.txt" @($mark, "Tells the update button which of NVIDIA's libraries are here.") -Encoding ASCII

$licences = @{
    "crates\flash\LICENSE"                                 = "flash-attention"
    "crates\flash\comfy-kitchen-LICENSE.txt"               = "Comfy-Kitchen"
    "crates\flash\cutlass-LICENSE.txt"                     = "CUTLASS"
    "crates\seedvr2\LICENSE"                               = "SeedVR2"
    "crates\kandinsky\LICENSE"                             = "Kandinsky-ImageSR"
    "crates\nvvfx\assets\vfx-sdk-THIRD_PARTY.txt"          = "NVIDIA-VideoEffectsSDK-THIRD_PARTY"
    "crates\krea2\assets\pixaroma-LICENSE.txt"             = "ComfyUI-Pixaroma"
    "crates\krea2\assets\diffusers-LICENSE.txt"            = "Diffusers"
    "crates\krea2\assets\krea2t-enhancer-LICENSE.txt"      = "Krea2T-Enhancer"
    "crates\minimax_h3\assets\fdk-aac-rs-LICENSE.txt"      = "fdk-aac-rs"
    "crates\minimax_h3\assets\fdk-aac-NOTICE.txt"          = "Fraunhofer-FDK-AAC"
    "crates\minimax_h3\assets\openh264-LICENSE.txt"        = "OpenH264"
    "crates\character\character-architect-LICENSE.txt"     = "ComfyUI-CharacterArchitect"
    "docs\rust-packages-licences.txt"                      = "Rust-packages"
}
foreach ($l in $licences.GetEnumerator()) { Copy-Item $l.Key "$to\licences\$($l.Value)-LICENSE.txt" }
Copy-Item "crates\app\assets\*-LICENSE.txt" "$to\licences"
# The toolkit has it as EULA.txt, the single packages from NVIDIA's server as LICENSE.
$nvidia = @("$Cuda\EULA.txt", "$Cuda\LICENSE") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $nvidia) { throw "NVIDIA's licence was not found in $Cuda" }
Copy-Item $nvidia "$to\licences\NVIDIA-CUDA-LICENSE.txt"

if (-not $NoZip) {
    $zip = "out\artmancer-$version-windows.zip"
    # Both go to the release. People take the first, the update button mostly the second.
    # Its name says so and comes after the other in the list. The button looks for -update-MARK.zip.
    $small = "out\for-the-update-button-only-$version-update-$mark.zip"
    $without = $libraries | ForEach-Object { "--exclude"; "Artmancer/$_" }
    foreach ($z in @(@($zip, @()), @($small, $without))) {
        $name, $leave = $z
        if (Test-Path $name) { throw "$name is already there. Move it away first." }
        # Windows' own tar, not one that comes with Git: only this one makes zips.
        & "$env:SystemRoot\System32\tar.exe" -a -c -f $name @leave -C out Artmancer
        if ($LASTEXITCODE) { throw "tar ended with $LASTEXITCODE" }
        "$name  $([math]::Round((Get-Item $name).Length / 1MB)) MB  SHA-256 $((Get-FileHash $name).Hash.ToLower())"
    }
}
Get-ChildItem $to -File | ForEach-Object { "{0,-24}{1,8:N0} MB" -f $_.Name, ($_.Length / 1MB) }
