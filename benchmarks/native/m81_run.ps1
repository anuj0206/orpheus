# Run in a Release developer shell with the local fixtures and ncu.exe on PATH.
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Power,
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Device,
    [string]$Python = 'python',
    [string]$Revision
)
$ErrorActionPreference = 'Stop'
if (!$Revision) {
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) { throw "Cannot identify revision" }
}
New-Item -ItemType Directory -Force build/m81 | Out-Null
$exe='build/native/release/orpheus-tiled.exe'
$ids=(Get-ChildItem build/m6/*.safetensors | Where-Object {$_.BaseName -match '^[0-9]+$'}).BaseName
$prefixes=(Get-ChildItem build/m8/prefix-*.safetensors).BaseName
function Write-TiledResult([string]$name,[string[]]$items) {
    & $exe @items | Set-Content -Encoding ascii "build/m81/$name.jsonl"
    if ($LASTEXITCODE) { throw "Run failed for $name" }
    Write-Output "$name done"
}

if ($ids.Count -ne 12 -or $prefixes.Count -ne 24) { throw "Expected 12 M6 windows and 24 M8 prefixes" }
Write-TiledResult 'kernel' (@('kernel','8')+$ids)
foreach ($mode in 'int8','bf16') {
    $model="build/piano-$mode.safetensors"
    Write-TiledResult "$mode-audit" (@($model,'1')+$ids)
    Write-TiledResult "$mode-controls" @($model,'7','short-0','long-1')
    Write-TiledResult "$mode-prefix" (@($model,'3')+$prefixes)
}
Write-TiledResult 'int8-normal' (@('build/piano-int8.safetensors','3','--normal')+$prefixes)

$metrics="gpu__time_duration.sum,sm__inst_executed_pipe_tensor.sum,sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,dram__bytes_read.sum,launch__registers_per_thread"
& ncu.exe --clock-control none --cache-control none --kernel-name 'regex:attention_kernel|simt_attention|tensor_attention|ordered_rows' --launch-skip 10 --launch-count 5 --metrics $metrics --page raw --csv --log-file 'build/m81/counters.csv' $exe kernel 1 1159 | Set-Content -Encoding ascii build/m81/nsight.jsonl
if ($LASTEXITCODE) {Get-Content build/m81/counters.csv -Tail 3; throw "Nsight Compute failed"}
& $Python benchmarks/native/m81_score.py --revision $Revision --driver $Driver --power $Power --runtime $Runtime --device $Device |
    Set-Content -Encoding ascii build/m81/m81.jsonl
if ($LASTEXITCODE) { throw "M8.1 result audit failed" }
