# Performance Primer

Grounded in measured numbers.

## Bottleneck

Per tick (UKF+NMPC h=6): 21 UKF solves, 3360 NMPC solves (160×). 4h run ≈162k solves. Each `advance` allocates two `Dict`s + `remake` → ~325k allocs/run. Allocation, not parallelism, is the bottleneck.

## Allocation / Type stability

Hoist invariant maps, reuse buffers (`advance!`), use `SVector{10}`. Measure with `@benchmark advance($model,$x,1.0,0.0,0.0,5.0)`.

Parametric structs (`Config{N<:AbstractNoiseModel}`) avoid boxing; diagnose with `@code_warntype` / `JET.jl`.

## Parallelism

`BatchParallel` (whole simulation, ms–s) scales linearly; `InnerParallel` (one sigma point, ~10µs) helps modestly. `ParallelismPolicy` rejects nested threading.

## GPUs

10-state ODE (~100 FLOPs) is smaller than kernel launch; no GPU path. Requires allocation-free rewrite first.

## Workflow

`@benchmark` → `Profile` → fix allocs → `@code_warntype` → parallelize coarsely → re-measure. Guarded by `test/test_performance.jl`.
