# Release developer shell, repository root. Keep raw diagnostics in build/.
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Power,
    [string]$Python = 'python',
    [switch]$ReduceOnly,
    [string]$Revision
)
$ErrorActionPreference = 'Stop'
if (!$Revision) {
    if ($ReduceOnly) {throw 'Set -Revision to the measured revision'}
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) {throw 'Cannot determine revision'}
}
$out = 'build/m84'
New-Item -ItemType Directory -Force -Path $out | Out-Null
if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py
    if ($LASTEXITCODE) {throw 'Failed to prepare prefix fixtures'}
    & $Python benchmarks/native/m8_inputs.py --rolling
    if ($LASTEXITCODE) {throw 'Failed to prepare rolling fixtures'}
    $ids = (Get-ChildItem build/m82/*.safetensors).BaseName
    if ($ids.Count -ne 12) {throw 'Expected 12 recordings'}
    foreach ($mode in 'int8','bf16') {
        $extra = @()
        if ($mode -eq 'int8') {$extra = @('--rolling')}
        & .\build\native\release\orpheus-gemm.exe "build/piano-$mode.safetensors" 24 6 @extra @ids |
            Set-Content -Encoding ascii "$out/$mode.jsonl"
        if ($LASTEXITCODE) {throw "GEMM benchmark failed for $mode"}
    }
}
& $Python benchmarks/native/m84_score.py --revision $Revision --driver $Driver --power $Power |
    Set-Content -Encoding ascii "$out/m84.jsonl"
if ($LASTEXITCODE) {throw 'M8.4 audit failed'}
