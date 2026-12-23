#!/usr/bin/env bash
set -euo pipefail
for mode in int8 int4; do
    base=build/experiment6/$mode
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
      -o "$base" python benchmarks/run6.py --trace "$mode" >"$base.log" 2>&1
    nsys export --type sqlite --force-overwrite=true -o "$base.sqlite" "$base.nsys-rep" >>"$base.log" 2>&1
done
