# src/simulation/parallelism.jl
#
# Where parallelism goes, and — just as importantly — where it must not.
#
# ─────────────────────────────────────────────────────────────────────────
# WHERE THE TIME ACTUALLY GOES
#
# Measured by call counting, per `simulate` tick with UKF + NMPC(horizon=6):
#
#     UKF sigma-point propagation :      21 advance() calls
#     NMPC finite-difference solve :   3,360 advance() calls   (160x more)
#
# A 4-hour demo run is ~162,000 ODE solves; a 20-patient trial ~3.2 million.
#
# Two consequences that should shape any optimization work:
#
#   1. The NMPC inner solve dominates everything else by two orders of
#      magnitude. Parallelizing the UKF is nearly irrelevant by comparison.
#   2. Each `advance` allocates two `Dict{Any,Float64}` and calls `remake`,
#      so a single run performs ~325,000 dictionary allocations. THIS, not
#      a lack of threads, is the first thing to fix.
#
#      WHY ALLOCATION BEATS THREADING AS A TARGET, briefly: "allocation"
#      means asking the runtime for heap memory. Julia frees it later via
#      garbage collection, which periodically pauses the program to find
#      unreachable objects. Doing that 325,000 times per run costs in three
#      ways — the allocation itself, GC pauses, and cache misses, because
#      freshly allocated objects land scattered in memory and modern CPUs
#      are ~100x faster than main memory. Threading an allocation-bound
#      loop does not help much: the threads end up contending for the
#      allocator instead of doing arithmetic, so you convert a CPU problem
#      into a memory-bandwidth problem. Profile and de-allocate first.
#
# See docs/src/performance_primer.md for the full explanation, written for
# control engineers rather than systems programmers.
#
# So: profile and de-allocate `advance` first, parallelize second. The
# machinery below exists so that the second step is ready when the first
# is done, not because threads are the current bottleneck.
# ─────────────────────────────────────────────────────────────────────────

"""
    ParallelismPolicy

Chooses the ONE level at which work is parallelized.

    batch :: Bool — thread across `BatchRun`s (across patients/configs)
    inner :: Bool — thread within a run (sigma points, particles)

BOTH CANNOT BE TRUE, and the constructor rejects it.

WHY: Julia starts a FIXED pool of threads (`julia -t 8` gives eight).
`Threads.@threads` hands loop iterations to that pool. If an outer loop
has already claimed all eight and each iteration starts its own threaded
loop, the inner loops have no free threads to take. You get either
serialization or *oversubscription* — more runnable tasks than physical
cores, so the operating system timeslices between them, paying for context
switches without gaining throughput. `EnsembleThreads` inside
`Threads.@threads` has the same problem. Nested threading reliably loses
to either level used alone, which is why this is an error rather than a
warning.

Choosing between them is a granularity question. The governing rule for
any parallelism is that each unit of work must be substantially larger
than the cost of dispatching it — roughly 1-5 microseconds for a thread.
Below that you spend more time coordinating than computing:

  - **Batch-level** (`BatchParallel`) is almost always right for a
    cohort. Each unit of work is a whole simulation — thousands of ODE
    solves — so thread overhead is negligible and scaling is near-linear
    up to the number of runs.
  - **Inner-level** (`InnerParallel`) is for a SINGLE long run, or a
    particle filter with enough particles to matter. Each unit is one
    short ODE solve, so overhead is a much larger fraction and scaling is
    correspondingly worse.

When in doubt with more than a handful of runs, use batch.
"""
struct ParallelismPolicy
    batch::Bool
    inner::Bool

    function ParallelismPolicy(batch::Bool, inner::Bool)
        batch && inner && throw(ArgumentError(
            "batch and inner parallelism cannot both be enabled: nested threading " *
            "oversubscribes a single fixed thread pool and is typically slower than " *
            "either level alone. Pick the coarser level (batch) unless you are running " *
            "one long simulation."))
        return new(batch, inner)
    end
end

"""
    SerialExecution()

No parallelism anywhere. The default, and the right choice while
debugging — a threaded failure is much harder to read.
"""
SerialExecution() = ParallelismPolicy(false, false)

"""
    BatchParallel()

Thread across runs. The right choice for an in-silico trial or a tuning
sweep, where each unit of work is a whole simulation.
"""
BatchParallel() = ParallelismPolicy(true, false)

"""
    InnerParallel()

Thread within a run, across sigma points or particles. For a single long
simulation, or a particle filter with enough particles that per-tick
propagation dominates.
"""
InnerParallel() = ParallelismPolicy(false, true)

"""
    ensemble_algorithm(policy::ParallelismPolicy)

The SciML `EnsembleAlgorithm` implied by a policy, for use in
`propagate_ensemble`. `EnsembleThreads()` under inner parallelism,
`EnsembleSerial()` otherwise — including under batch parallelism, which
is exactly the nesting guard doing its job.
"""
ensemble_algorithm(policy::ParallelismPolicy) =
    policy.inner ? EnsembleThreads() : EnsembleSerial()

# ─────────────────────────────────────────────────────────────────────────
# ON GPU ACCELERATION — why there is none, and what would have to change
#
# Short version: GPU would make this SLOWER today, and adding a `use_gpu`
# flag would be worse than useless because it would look like an
# optimization while costing time.
#
# The reasons are structural, not a matter of effort:
#
#   1. **The problem is far too small per kernel launch.** Hovorka is a
#      10-state ODE integrated over a 5-minute tick — on the order of
#      100 RHS evaluations on 10 floats. A CUDA kernel launch costs
#      roughly 5-10 microseconds, which exceeds the entire cost of the
#      solve it would be launching.
#
#      The concept that matters here is ARITHMETIC INTENSITY: how many
#      floating-point operations you perform per byte of data moved. A GPU
#      is thousands of simple cores behind a bus with real latency, so it
#      wins only when there is far more arithmetic than data movement. A
#      dense 1000x1000 matrix multiply does ~1e9 operations on ~1e6
#      numbers — excellent. A 10-state ODE step does ~100 operations on 10
#      numbers — the data movement costs more than the math.
#
#   2. **`advance` is allocation-based and cannot run in a GPU kernel.**
#      It builds `Dict{Any,Float64}` parameter maps and calls `remake`.
#      GPU kernels require no heap allocation, no dynamic dispatch, and
#      concrete isbits parameters. This is not a small fix — it is a
#      rewrite of the model interface around StaticArrays and a
#      GPU-compatible right-hand side.
#
#   3. **The dominant cost is an optimizer, not an ODE.** NMPC accounts
#      for ~160x more `advance` calls than the UKF, and those calls are
#      SEQUENTIALLY DEPENDENT — each finite-difference gradient step needs
#      the previous iterate. Optim's LBFGS is inherently serial and CPU
#      bound. Even a perfect GPU ODE solver would leave this untouched.
#
# WHEN IT WOULD BECOME WORTH IT. `DiffEqGPU.jl`'s `EnsembleGPUKernel` is
# genuinely fast for exactly this class of small ODE — but it needs
# THOUSANDS of independent trajectories per launch to amortize the
# overhead. Two plausible futures reach that scale:
#
#   - A particle filter at 10^4+ particles (currently the default is far
#     below that, and the bootstrap filter would likely be replaced before
#     it grew that large).
#   - An in-silico trial with 10^3+ virtual patients run open-loop, or
#     with a controller cheap enough to inline into a kernel — which NMPC
#     is not, but a PID would be.
#
# The prerequisite for either is the same: rewrite `advance` to be
# allocation-free over StaticArrays with an isbits parameter tuple. That
# is worth doing for CPU performance regardless (see the allocation note
# at the top of this file), and it is what would make a GPU path possible
# afterwards. Doing it in that order means the CPU work pays for itself
# even if the GPU path is never built.
# ─────────────────────────────────────────────────────────────────────────
