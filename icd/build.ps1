# Builds phonegpu_icd.dll and copies it to icd\bin\.
# Compiles in a short folder because Windows' linker fails on paths over 260 characters.

$ErrorActionPreference = 'Stop'
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
if (-not $env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'phonegpu\target' }

Push-Location $PSScriptRoot
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    New-Item -ItemType Directory -Force bin | Out-Null
    Copy-Item (Join-Path $env:CARGO_TARGET_DIR 'release\phonegpu_icd.dll') bin\ -Force
    Write-Host "Built $(Resolve-Path bin\phonegpu_icd.dll)"
} finally {
    Pop-Location
}
