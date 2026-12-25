# Builds the program for a release, without the folders of whoever builds it.
#
#   powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Cuda "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
#
# Run it in Visual Studio's developer shell (x64). Rust and NVIDIA's compiler write the paths
# of source files into the program, for error messages. A path in the user's folder has the
# user's name in it.
param([Parameter(Mandatory)][string]$Cuda)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)

$cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { "$env:USERPROFILE\.cargo" }
# This separator, unlike a space, may not appear in a path.
$env:CARGO_ENCODED_RUSTFLAGS = "--remap-path-prefix=$cargo=cargo", "--remap-path-prefix=$($PWD.Path)=artmancer" -join [char]0x1f
# The kernels go through Microsoft's compiler. It cuts this off the front of each path.
$env:CL = "/d1trimfile:$env:USERPROFILE\"
$env:CUDA_PATH = $Cuda
$env:CUDA_COMPUTE_CAP = "80" # RTX 30 and 40; CUDA 12.8 or newer also adds RTX 50 (sm_120a)
$env:Path = "$Cuda\bin;$env:Path"
# Cargo does not notice that CL has changed.
cargo clean --release -p candle-kernels -p flash
cargo build --release --locked -p app --features cuda
if ($LASTEXITCODE) { throw "The build failed" }
