#!/usr/bin/env bash
set -eu
mkdir -p build/experiment4
kind=${1:-node}
fixture=${2:-long-1}
base=build/experiment4/$fixture-$kind
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace="$kind" \
  --force-overwrite=true -o "$base" python benchmarks/profile4.py --fixture "$fixture" --capture
nsys export --type sqlite --force-overwrite=true -o "$base.sqlite" "$base.nsys-rep"
