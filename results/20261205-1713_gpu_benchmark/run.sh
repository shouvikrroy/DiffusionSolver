#!/usr/bin/env bash
# Benchmark runner used for this results folder (started inside tmux session "bench").
set -u
cd "$(dirname "$0")/../.."
R=results/20261205-1713_gpu_benchmark
export LD_LIBRARY_PATH=

step() {  # step <name> <outfile> <cmd...>
  local name=$1 out=$2; shift 2
  echo "[$(date -Is)] START $name" >> $R/progress.log
  ( time "$@" ) > "$R/$out" 2>&1
  local rc=$?
  echo "[$(date -Is)] END $name rc=$rc" >> $R/progress.log
  return $rc
}

step tests tests.txt julia --project=. -e 'using Pkg; Pkg.test()' \
  || { echo "[$(date -Is)] ABORT: tests failed" >> $R/progress.log; exit 1; }
step gpu_check gpu_check.txt julia --project=@gpu benchmark/gpu_check.jl
step sweep sweep_log.txt julia --project=@gpu benchmark/sweep.jl cuda $R/sweep.csv 3
echo "[$(date -Is)] ALL DONE" >> $R/progress.log
