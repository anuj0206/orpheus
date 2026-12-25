# Release developer shell, repository root. Keep raw diagnostics in build/.
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Power,
    [string]$Python = 'python',
    [switch]$ReduceOnly,
    [switch]$Control,
    [switch]$Paired,
    [string]$Revision
)
$ErrorActionPreference = 'Stop'
if (!$Revision) {
    if ($ReduceOnly) {throw 'Set -Revision to the measured revision'}
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) {throw 'Cannot determine revision'}
}
$out = 'build/m84'
$modes = @('int8','bf16')
$report = 'm84'
$audit = @()
if ($Control -and $Paired) {throw 'Run -Paired and -Control separately'}
if ($Control) {
    $modes = @('int8')
    $report = 'm84-control'
    $audit = @('--control')
} elseif ($Paired) {
    $modes = @('int8')
    $report = 'm84-paired'
    $audit = @('--paired')
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py
    if ($LASTEXITCODE) {throw 'Failed to prepare prefix fixtures'}
    & $Python benchmarks/native/m8_inputs.py --rolling
    if ($LASTEXITCODE) {throw 'Failed to prepare rolling fixtures'}
    $ids = (Get-ChildItem build/m82/*.safetensors).BaseName
    if ($ids.Count -ne 12) {throw 'Expected 12 recordings'}
    foreach ($mode in $modes) {
        $source = if ($Control) {'without-cutlass'} else {$mode}
        $extra = @()
        if ($mode -eq 'int8') {$extra = @('--rolling')}
        if ($Paired) {
            $source = 'paired'
            $extra = @('--paired')
        }
        & .\build\native\release\orpheus-gemm.exe "build/piano-$mode.safetensors" 24 6 @extra @ids |
            Set-Content -Encoding ascii "$out/$source.jsonl"
        if ($LASTEXITCODE) {throw "GEMM benchmark failed for $mode"}
    }
}
& $Python benchmarks/native/m84_score.py --revision $Revision --driver $Driver --power $Power @audit |
    Set-Content -Encoding ascii "$out/$report.jsonl"
if ($LASTEXITCODE) {throw 'M8.4 audit failed'}
