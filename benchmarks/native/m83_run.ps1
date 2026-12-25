# Release developer PowerShell at the project root with the local M7 files.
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
    if ($LASTEXITCODE) {throw 'Cannot identify revision'}
}
$out = 'build/m83'
New-Item -ItemType Directory -Force -Path $out | Out-Null
function Invoke-CausalStudy([string]$name, [string]$tool, [string[]]$options) {
    & "build/native/release/orpheus-$tool.exe" @options | Set-Content -Encoding ascii "$out/$name.jsonl"
    if ($LASTEXITCODE) {throw "Failed $name"}
    Write-Output "$name finished"
}
if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py
    if ($LASTEXITCODE) {throw 'Failed to prepare prefix fixtures'}
    & $Python benchmarks/native/m8_inputs.py --rolling
    if ($LASTEXITCODE) {throw 'Failed to prepare rolling fixtures'}
    $ids = (Get-ChildItem build/m82/*.safetensors).BaseName
    $clips = (Get-ChildItem build/experiment3/*.wav).FullName
    if ($ids.Count -ne 12 -or $clips.Count -ne 12) {throw 'Expected 12 recordings'}
    foreach ($p in 'int8','bf16') {
        Invoke-CausalStudy "live-$p" pipeline (@("build/piano-$p.safetensors",'full','causal','ROTC',60,100)+$ids)
    }
    foreach ($action in 'ordered-files','ordered-self-files') {
        Invoke-CausalStudy $action pipeline (@('build/piano-int8.safetensors','full',$action)+$clips)
    }
    Invoke-CausalStudy 'shapes' tiled @('causal',20,'shapes')
    foreach ($p in 'int8','bf16') {
        Invoke-CausalStudy "kernel-$p" tiled (@('causal',8,"build/piano-$p.safetensors")+$ids)
        Invoke-CausalStudy "audit-$p" tiled (@('causal',1,"build/piano-$p.safetensors")+$ids)
    }
    foreach ($p in 'int8','bf16') {
        foreach ($k in 'T','C') {
            Invoke-CausalStudy "feedback-$p-$k" pipeline (@("build/piano-$p.safetensors",'full','feedback',$k,60,100)+$ids)
        }
    }
}
& $Python benchmarks/native/m83_score.py --revision $Revision --driver $Driver --power $Power |
    Set-Content -Encoding ascii "$out/m83.jsonl"
if ($LASTEXITCODE) {throw 'M8.3 audit failed'}
