#!/usr/bin/env bash
# Job 001: verify the build on this machine, then a full GPU benchmark sweep.
# Run by tools/job_runner.sh from the repo root; results go to $OUT.

echo "== 1. CPU test suite =="
julia --project=. -e 'using Pkg; Pkg.test()' > "$OUT/tests.txt" 2>&1
echo "tests exit code: $?"
grep -A3 "Test Summary" "$OUT/tests.txt"

echo "== 2. CPU vs GPU agreement, FV and Q1 =="
julia --project=@gpu benchmark/gpu_check.jl > "$OUT/gpu_check.txt" 2>&1
echo "gpu_check exit code: $?"
grep -E "OK|MISMATCH" "$OUT/gpu_check.txt"

echo "== 3. Benchmark sweep: FV/Q1 x 2D/3D x Float32/Float64 x 5 sizes, 3 passes =="
julia --project=@gpu benchmark/sweep.jl cuda "$OUT/sweep.csv" 3
echo "sweep exit code: $?"
