# Invoke in a VS 2022 x64 developer shell on an authorized Windows build machine.
param([Parameter(Mandatory)][string]$DevVersion, [switch]$Prepared, [ValidateRange(1,4)][int]$Jobs=4)
$ErrorActionPreference = 'Stop'
New-Item -Type Directory evidence | Out-Null
function checked {
    $program, $arguments = $args
    & $program @arguments
    if ($LASTEXITCODE) { throw "$program failed ($LASTEXITCODE)" }
}
if (!$env:WindowsSDKVersion -or $env:VCToolsVersion -notlike '14.4*') {
    throw 'VS 2022 v143 tools and an installed Windows SDK are required'
}
$env:RUSTUP_TOOLCHAIN = '1.98.0-x86_64-pc-windows-msvc'
$env:PYTHONUTF8 = '1'
$env:SOURCE_DATE_EPOCH = '1704067200'
$env:CARGO_BUILD_JOBS = [string]$Jobs
if ($Prepared) {
    if (!(Test-Path -LiteralPath $env:RUNNER_TEMP -PathType Container)) { throw 'Missing temporary build directory' }
    checked python -m pip check
    checked python -c "import sys; assert sys.prefix != sys.base_prefix"
    checked python -c "from importlib.metadata import version; from packaging.requirements import Requirement; assert all(version(r.name) in r.specifier for r in map(Requirement,open('tools/build-requirements.txt').read().splitlines()) if not r.marker or r.marker.evaluate())"
} else {
    checked rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal
    checked python -m pip install -r tools/build-requirements.txt
}
@("SDK $env:WindowsSDKVersion","VC $env:VCToolsVersion", (rustc -vV), (cargo -V), (maturin -V), (python -V), (python -m pip freeze)) | Out-File -Encoding utf8 evidence/versions.txt
foreach ($dest in 'dist','repeat') {
    $env:CARGO_TARGET_DIR = Join-Path $env:RUNNER_TEMP "cargo-$dest"
    if ($Prepared -and (Test-Path $env:CARGO_TARGET_DIR)) { throw "Target directory not fresh" }
    if (Test-Path $dest) { throw "Refusing to mix artifacts in $dest" }
    checked python tools/native_wheels.py --dev $DevVersion --out $dest
}
checked python -m twine check 'dist/*.whl'
checked python tools/inspect_windows_set.py dist evidence --compare repeat --target msvc
$native = Get-ChildItem dist/*abi3*.whl
checked python -m zipfile -e $native.FullName inspection
dumpbin /dependents inspection/occular/occular_decode.pyd | Out-File -Encoding utf8 evidence/pe.txt
if ($LASTEXITCODE) { throw 'dumpbin failed' }
