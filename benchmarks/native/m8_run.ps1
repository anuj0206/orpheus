# Run from the repository root after building Release. See m8.md for prerequisites.
param(
    [Parameter(Mandatory)][string]$Power,
    [Parameter(Mandatory)][string]$Driver,
    [string]$Python = "python",
    [switch]$Profile,
    [switch]$ReduceOnly,
    [string]$Revision
)
$ErrorActionPreference = "Stop"
if (!$Revision) {
    if ($ReduceOnly) { throw "Supply -Revision for the measured executable" }
    $Revision = git rev-parse --short HEAD
    if ($LASTEXITCODE) { throw "Cannot identify revision" }
}
$exe='build/native/release/orpheus-pipeline.exe'
$model='build/piano-int8.safetensors'
$out='build/m8'
function Write-OrpheusProfile([string]$key,[string[]]$runArgs) {
   & $exe @runArgs | Set-Content -Encoding ascii "$out/$key.jsonl"
   if ($LASTEXITCODE) { throw "Native run failed for $key" }
   Write-Output "$key done"
}

if (!$ReduceOnly) {
    & $Python benchmarks/native/m8_inputs.py
    if ($LASTEXITCODE) { throw "Prefix preparation failed" }
    $clips=(Get-ChildItem build/experiment3/*.wav).FullName
    $prefixes=(Get-ChildItem build/m8/prefix-*.safetensors).BaseName
    if ($clips.Count -ne 12 -or $prefixes.Count -ne 24) { throw 'Expected 12 clips and 24 prefixes' }
    Write-OrpheusProfile 'windows' @($model,'full','bench','9','4096','short-0','long-1','silence-0')
    Write-OrpheusProfile 'files' (@($model,'full','files')+$clips)
    Write-OrpheusProfile 'prefix16' (@($model,'full','bench','4','16')+$prefixes)
    Write-OrpheusProfile 'prefix1' (@($model,'full','bench','3','1')+$prefixes)
    Write-OrpheusProfile 'bf16' @('build/piano-bf16.safetensors','full','bench','5','4096','short-0','long-1')
    foreach ($r in 0..2) {
      foreach ($i in 0..2) {
        $policy=@('full','eager','lazy')[($i+$r)%3]
        Write-OrpheusProfile "start-$policy-$r" @($model,$policy,'startup')
      }
    }
    Write-OrpheusProfile 'prefix4096' (@($model,'full','bench','2','4096')+$prefixes)
    Write-OrpheusProfile 'audit' (@($model,'full','audit')+$prefixes)
}

$options = @('--revision', $Revision, '--driver', $Driver, '--power', $Power)
if ($Profile) {
    if (!$ReduceOnly) {
        foreach ($key in @('prefix-1159-100','long-1','short-0')) {
          $budget=4096
          if ($key.StartsWith("prefix")) { $budget=16 }
          $p="$out/trace-$key"
          & nsys.exe profile --force-overwrite=true --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o "$p" $exe $model full trace 1 $budget $key | Set-Content -Encoding ascii "$p.log"
          if ($LASTEXITCODE) {throw "Profile failed: $key"}
          & nsys.exe export --type=sqlite --force-overwrite=true -o "$p.sqlite" "$p.nsys-rep" | Set-Content -Encoding ascii "$p.export"
          if ($LASTEXITCODE) {throw "Export failed: $key"}
          Write-Output "$key done"
        }
        $metrics="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,launch__waves_per_multiprocessor,launch__registers_per_thread"
        & ncu.exe --profile-from-start off --graph-profiling node --clock-control none --cache-control none --kernel-name regex:attention_kernel --launch-count 18 --metrics $metrics --page raw --csv --log-file "$out/attention.csv" $exe $model full trace 1 16 prefix-1159-100 | Set-Content -Encoding ascii "$out/attention.log"
        if ($LASTEXITCODE){Get-Content "$out/attention.csv" -Last 3; throw "counter profiling failed"}
    }
    & $Python benchmarks/native/m8_systems.py | Set-Content -Encoding ascii "$out/m8-systems.jsonl"
    if ($LASTEXITCODE) { throw "Trace audit failed" }
    $options += '--counters'
}
& $Python benchmarks/native/m8_summary.py @options | Set-Content -Encoding ascii "$out/m8-timing.jsonl"
if ($LASTEXITCODE) { throw "Timing audit failed" }
