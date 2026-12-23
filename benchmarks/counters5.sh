#!/usr/bin/env bash
set -euo pipefail
out=build/experiment5
mkdir -p "$out"
ncu=${NCU:-/usr/local/cuda/bin/ncu}
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,sm__inst_executed_pipe_tensor_v2.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
"$ncu" --profile-from-start off --graph-profiling node --cache-control none --clock-control none \
  -k 'regex:^triton_(per|red)_fused_(mm|bmm)_(1|3|5|10|12|16|17)$' -c 7 \
  --metrics "$metrics" -f -o "$out/decoder" python benchmarks/profile4.py --capture
"$ncu" -i "$out/decoder.ncu-rep" --csv --page raw --print-units base > "$out/counters.csv"
