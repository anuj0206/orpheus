# Run from the repository root in a Release developer shell.
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Power,
    [string]$Python = "python",
    [switch]$Traces,
    [switch]$ReduceOnly,
    [string]$Revision
)
$ErrorActionPreference = "Stop"
if (!$Revision) {
    if ($ReduceOnly) {throw "Provide the measured -Revision"}
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) {throw "Unable to identify revision"}
}
$out = 'build/hardware'
if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py
    if ($LASTEXITCODE) {throw "Unable to prepare validation recordings"}
    New-Item -ItemType Directory -Path $out -Force | Out-Null
    $ids = (Get-ChildItem build/m8/prefix-*-100.safetensors).BaseName -replace '^prefix-(.+)-100$', '$1'
    if ($ids.Count -ne 12) {throw "Expected 12 recordings"}
    $exe = 'build/native/release/orpheus-pipeline.exe'
    foreach ($mode in 'int8','bf16') {
        $model = "build/piano-$mode.safetensors"
        & $exe $model full hardware live 4 @ids | Set-Content -Encoding ascii "$out/$mode-live.jsonl"
        if ($LASTEXITCODE) {throw "Live hardware profile failed"}
        & $exe $model full hardware offline 4 short-0 long-1 | Set-Content -Encoding ascii "$out/$mode-offline.jsonl"
        if ($LASTEXITCODE) {throw "Offline hardware profile failed"}
    }
    if ($Traces) {
        foreach ($key in 'prefix-1159-100','long-1') {
            $base = "$out/trace-$key"
            & nsys.exe profile --force-overwrite=true --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $exe build/piano-int8.safetensors full production-trace $key | Set-Content -Encoding ascii "$base.log"
            if ($LASTEXITCODE) {throw "Profile failed for $key"}
            & nsys.exe export --type=sqlite --force-overwrite=true -o "$base.sqlite" "$base.nsys-rep" | Set-Content -Encoding ascii "$base.export"
            if ($LASTEXITCODE) {throw "Export failed for $key"}
        }
    }
}
$extra = @()
if ($Traces) {$extra = @('--traces')}
& $Python benchmarks/native/hardware_score.py --revision $Revision --power $Power --driver $Driver @extra |
    Set-Content -Encoding ascii "$out/hardware.jsonl"
if ($LASTEXITCODE) {throw 'Hardware profile audit failed'}
