# Run in a Release developer shell, from the project root. Outputs stay local.
param(
    [Parameter(Mandatory)][string]$Driver,
    [Parameter(Mandatory)][string]$Power,
    [string]$Python = 'python',
    [string]$Nsight = 'nsys.exe',
    [switch]$Profile,
    [switch]$ReduceOnly,
    [string]$Revision
)
$ErrorActionPreference = 'Stop'
if (!$Revision) {
    if ($ReduceOnly) { throw "Supply the measured -Revision" }
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) { throw "Cannot identify revision" }
}
if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py --rolling
    if ($LASTEXITCODE) { throw "Failed to prepare rolling PCM" }
}
$exe="build/native/release/orpheus-pipeline.exe"
$model="build/piano-int8.safetensors"
$out="build/m82"
$ids=(Get-ChildItem build/m82/*.safetensors).BaseName
if ($ids.Count -ne 12) {throw "expected 12 recordings" }
function Invoke-UpdateStudy([string]$run,[string[]]$options) {
 & $exe $model full @options | Set-Content -Encoding ascii "$out/$run.jsonl"
 if ($LASTEXITCODE) { throw "Failed $run" }
 Write-Output "$run done"
}
if (!$ReduceOnly) {
    foreach ($lag in 100,150) {
     Invoke-UpdateStudy "screen-$lag" (@("screen","RABCD","20","$lag")+$ids)
    }
    foreach ($lag in 100,150) {
     Invoke-UpdateStudy "check-$lag" (@("screen","RA","60","$lag")+$ids)
    }
    foreach ($lag in 100,150) {
     Invoke-UpdateStudy "frozen-$lag" (@("frozen","BCD","60","$lag")+$ids)
    }
    foreach ($lag in 100,150) {
     Invoke-UpdateStudy "profile-$lag" (@("profile","A","60","$lag")+$ids)
    }
    foreach ($lag in 100,150) {
     Invoke-UpdateStudy "paced-$lag" (@("paced","A","60","$lag")+$ids)
    }
    $clips=(Get-ChildItem build/experiment3/*.wav).FullName
    Invoke-UpdateStudy "ordered-files" (@("ordered-files")+$clips)
    if ($Profile) {
        foreach ($id in "1159","951","87") {
         $p="$out/trace-$id"
         & $Nsight profile --force-overwrite=true --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o $p $exe $model full capture A 1 150 $id | Set-Content -Encoding ascii "$p.log"
         if ($LASTEXITCODE) { throw "trace failed $id" }
         & $Nsight export --type=sqlite --force-overwrite=true -o "$p.sqlite" "$p.nsys-rep" | Set-Content -Encoding ascii "$p.export"
         if ($LASTEXITCODE) {throw "export failed $id"}
         Write-Output "$id traced"
        }
    }
}
$options = @('--revision',$Revision,'--driver',$Driver,'--power',$Power)
if ($Profile) { $options += '--traces' }
& $Python benchmarks/native/m82_score.py @options | Set-Content -Encoding ascii "$out/m82.jsonl"
if ($LASTEXITCODE) { throw "M8.2 audit failed" }
