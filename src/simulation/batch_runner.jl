# src/simulation/batch_runner.jl
#
# Batch execution: run one configuration across many patients (an
# in-silico trial), or many configurations against one patient (a tuning
# sweep). Both reduce to "build a simulate call per combination and
# collect the traces", which is what `run_batch` does.
#
# PARALLELISM: thread across runs with `policy = BatchParallel()`. This is
# the coarse-grained level and almost always the right one for a cohort —
# each unit of work is a whole simulation, so thread overhead is
# negligible. It is safe because each `BatchRun` carries its own seed, so
# results cannot depend on execution order.
#
# `Distributed.pmap` for multi-process execution is NOT implemented. It
# would be the next step for a cluster, and the per-run seeding makes it
# equally safe, but it needs worker setup and serialization decisions that
# belong to whoever runs it.

"""
    BatchRun

One unit of work: everything `simulate` needs for a single run, plus the
seed and label that make it reproducible and identifiable afterwards.

Bundling these is what lets a batch be described as data rather than as a
loop body, which in turn is what makes sweeps and trials the same
machinery.
"""
struct BatchRun
    patient::Patient
    disturbance_profile::DisturbanceProfile
    controller::AbstractController
    controller_state::Any
    estimator::AbstractEstimator
    estimator_state::Any
    seed::UInt32
    label::String
end

"""
    run_batch(model, sensor, actuator, runs, tspan, dt; on_error=:collect) -> Vector

Executes each `BatchRun` and returns the traces in the same order.

`on_error` controls what happens when a single run throws — which will
happen in any realistic trial, because some parameter draws produce
states where the model misbehaves, and losing an entire overnight sweep to
one bad patient is a poor trade:

  - `:collect` (default) — store the exception in place of the trace and
    keep going. The result vector is `Union{SimulationTrace,Exception}`.
  - `:throw` — fail immediately, which is what you want while debugging.

Each run gets `MersenneTwister(run.seed)`, so a run is reproducible in
isolation and independent of batch order or of which other runs executed.

`policy = BatchParallel()` runs across threads (start Julia with
`-t auto`). This is safe here specifically BECAUSE each run carries its
own seed: results do not depend on execution order, so a threaded batch
and a serial batch produce byte-identical output. That property would be
lost the moment any run drew from a shared RNG, which is why the seed
lives on `BatchRun` rather than being derived at execution time.

Batch threading forces each individual run to serial internally — see the
nesting note in `ParallelismPolicy`. `results[i]` is written by exactly one
task, so the shared write is race-free without locking.
"""
function run_batch(model::AbstractModel, sensor::SensorModel, actuator::ActuatorModel,
                   runs::Vector{BatchRun}, tspan::Tuple{Float64,Float64}, dt::Float64;
                   on_error::Symbol = :collect,
                   policy::ParallelismPolicy = SerialExecution())
    on_error in (:collect, :throw) || throw(ArgumentError(
        "on_error must be :collect or :throw, got $on_error"))
    results = Vector{Any}(undef, length(runs))

    # If this level threads, each individual run must NOT: nesting
    # `EnsembleThreads` inside `Threads.@threads` oversubscribes one fixed
    # thread pool. `ParallelismPolicy` already forbids constructing a both-
    # true policy, so this is only re-deriving the inner policy, not
    # second-guessing the caller.
    inner_policy = policy.batch ? SerialExecution() : policy

    function execute(i)
        r = runs[i]
        try
            results[i] = simulate(model, r.controller, r.controller_state,
                                   sensor, actuator, r.estimator, r.estimator_state,
                                   r.patient, r.disturbance_profile, tspan, dt;
                                   rng = MersenneTwister(r.seed), policy = inner_policy,
                                   label = r.label)
        catch err
            on_error === :throw && rethrow()
            results[i] = err
        end
        return nothing
    end

    if policy.batch
        Threads.@threads for i in eachindex(runs)
            execute(i)
        end
    else
        for i in eachindex(runs)
            execute(i)
        end
    end
    return results
end

"""
    compare_controllers(model, sensor, actuator, controllers, build_estimator,
                        scenarios, tspan, dt; policy = SerialExecution(), kwargs...)
        -> Dict{String,Vector}

Runs every controller against every scenario, keyed by controller label.

The comparison that makes this worth a dedicated function rather than a
hand-rolled loop: every controller sees the **same scenarios with the same
seeds**, so differences in the resulting metrics are attributable to the
controller rather than to which noise realization it happened to draw.
Building the runs ad hoc makes it easy to lose that property silently.

`controllers` maps a label to an `AbstractController`.
`build_estimator()` is called fresh per run, since estimator state is
mutated through the run and must not be shared between them.
"""
function compare_controllers(model::AbstractModel, sensor::SensorModel,
                             actuator::ActuatorModel,
                             controllers::Dict{String,<:AbstractController},
                             build_estimator,
                             scenarios::Vector{<:NamedTuple},
                             tspan::Tuple{Float64,Float64}, dt::Float64;
                             policy::ParallelismPolicy = SerialExecution(),
                             on_error::Symbol = :collect)
    out = Dict{String,Vector}()
    for (label, controller) in controllers
        runs = [BatchRun(sc.patient, sc.profile, controller, build_estimator(),
                          sc.seed, "$(label) | $(sc.label)") for sc in scenarios]
        out[label] = run_batch(model, sensor, actuator, runs, tspan, dt;
                                on_error = on_error, policy = policy)
    end
    return out
end

"""
    successful_traces(results) -> Vector{SimulationTrace}

Filters a `run_batch` result down to the runs that completed. Pairs with
`failed_runs` so a partial batch is still usable without silently
pretending the failures did not happen.
"""
successful_traces(results::Vector) = SimulationTrace[r for r in results if r isa SimulationTrace]

"""
    failed_runs(results) -> Vector{Tuple{Int,Exception}}

Indices and exceptions for the runs that threw, so failures can be
inspected rather than discovered as a silently shorter result vector.
"""
failed_runs(results::Vector) =
    [(i, r) for (i, r) in enumerate(results) if r isa Exception]

"""
    aggregate_metrics(traces, metric_fns) -> Dict{Symbol,Vector{Float64}}

Applies each named metric across every trace, giving one vector per
metric — the shape population summaries and CVGA-style plots want.

`metric_fns` maps a name to a one-argument closure, e.g.
`Dict(:TIR => t -> time_in_range(t, 3.9, 10.0))`.
"""
function aggregate_metrics(traces::Vector{SimulationTrace},
                            metric_fns::Dict{Symbol,<:Function})
    return Dict{Symbol,Vector{Float64}}(
        name => [fn(tr) for tr in traces] for (name, fn) in metric_fns)
end

"""
    evaluate_config(model, sensor, actuator, runs, tspan, dt, objective; kwargs...) -> Float64

Collapses a whole batch to ONE scalar: run every scenario, score each with
`objective`, return the mean. This is the function an automated tuner
calls — the config → score map that Nelder-Mead, simulated annealing, or a
Bayesian optimizer needs.

Failed runs are penalized with `failure_penalty` rather than skipped.
Skipping them would make a configuration that crashes on hard scenarios
score BETTER than one that merely handles them badly, which inverts the
thing being optimized.

For common random numbers across candidate configurations, keep each
`BatchRun`'s `seed` fixed while varying only the controller/estimator
being tuned — the noise realization is then identical across candidates
and the comparison is not dominated by sampling variance.
"""
function evaluate_config(model::AbstractModel, sensor::SensorModel, actuator::ActuatorModel,
                         runs::Vector{BatchRun}, tspan::Tuple{Float64,Float64}, dt::Float64,
                         objective::AbstractObjectiveFunction;
                         failure_penalty::Float64 = 1e6,
                         policy::ParallelismPolicy = SerialExecution(), metric_kwargs...)
    results = run_batch(model, sensor, actuator, runs, tspan, dt;
                         on_error = :collect, policy = policy)
    scores = Float64[]
    for r in results
        if r isa SimulationTrace
            push!(scores, objective(trace_metrics(r; metric_kwargs...)))
        else
            push!(scores, failure_penalty)
        end
    end
    return isempty(scores) ? failure_penalty : sum(scores) / length(scores)
end

# ─────────────────────────────────────────────────────────────────────────
# Initial-state constructors.
#
# A tuning loop rebuilds the controller every iteration, and each rebuild
# needs a matching fresh internal state whose SHAPE depends on the config
# (an `NMPCState`'s length is the horizon). Without these, every caller
# has to know which state type pairs with which controller and how to size
# it — which is exactly the coupling the config/internal_state split exists
# to avoid.
# ─────────────────────────────────────────────────────────────────────────

"""
    initial_state(controller::AbstractController)

Fresh internal state matching a controller's configuration.
"""
function initial_state end

initial_state(c::NMPCController) = NMPCState(c.horizon)
initial_state(c::TubeMPCController) = TubeMPCState(c.horizon)
initial_state(c::SMPCController) = SMPCState(c.horizon)
initial_state(::APIDController) = APIDState()
initial_state(c::MPCController) = MPCState(c.horizon)
# NEW CONTROLLERS MUST BE REGISTERED HERE OR THEY CANNOT BE BATCH-RUN.
# LinearMPCController and DualController were added without a method, so
# both were silently unusable from `run_batch`, `evaluate_config` and
# therefore `autotune` — the failure was a MethodError deep inside the
# tuner rather than anything pointing at the omission. This list is the
# coupling between a controller and the batch path; see the parity test in
# test/test_tuning.jl, which now asserts every AbstractController subtype
# has a method.
initial_state(c::LinearMPCController) = LinearMPCState(c.horizon)
initial_state(c::ZoneMPCController) = ZoneMPCState(c.horizon)
initial_state(c::DualController) =
    DualControlState(initial_state(c.inner), length(state_names(c.model)))

"""
    initial_state(estimator::AbstractEstimator, x0, P0; rng = Random.default_rng())

Fresh estimator state seeded with a prior mean `x0` and covariance `P0`.

`rng` is used only by the particle filter, which must sample an initial
cloud; the others ignore it. Accepting it uniformly means a caller can
construct any estimator's state without branching on which one it has.
"""
initial_state(::HorizonEstimator, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = HorizonEstimatorState(copy(x0))

initial_state(::UKFConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = UKFState(copy(x0), copy(P0))

initial_state(::EKFConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = EKFState(copy(x0), copy(P0))

initial_state(::KalmanConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = KalmanState(copy(x0), copy(P0))

initial_state(e::ParticleFilterConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) =
    ParticleFilterState(x0, P0, e.n_particles, rng)

initial_state(::MHEConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = MHEState(copy(x0))

initial_state(::FIEConfig, x0::Vector{Float64}, P0::Matrix{Float64};
              rng::AbstractRNG = Random.default_rng()) = FIEState(copy(x0))

# `estimator_model` USED TO BE DEFINED HERE, byte-identical to
# `component_model` in InsulinGlucoseControl.jl — same body, same fallback,
# same docstring intent, two names in two files. One was exported and the
# other was not, so which one a caller found depended on where they looked.
# Consolidated onto `component_model` (2026-08-03): it is the exported name
# and the general one, since controllers hold internal models too.

"""
    BatchRun(patient, profile, controller, estimator, seed, label; x0 = nothing, P0 = nothing, rng = ...)

Convenience constructor that builds both internal states via
`initial_state`, so a caller assembling a sweep does not have to.

`x0` defaults to the patient's own initial state.

`P0` defaults to `scaled_covariance(model, 0.1)` — 10% relative uncertainty
per state — NOT to the identity. An identity default is what made every
autotuning evaluation return `failure_penalty`: on a state spanning several
orders of magnitude it drives a sigma-point filter outside the model's valid
range and the covariance stops being positive definite, so the optimizer saw
"these gains are bad" rather than "the harness is broken". If the model
declares no `state_scales`, this errors rather than guessing.
"""
function BatchRun(patient::Patient, profile::DisturbanceProfile,
                   controller::AbstractController, estimator::AbstractEstimator,
                   seed::Integer, label::AbstractString;
                   x0::Union{Nothing,Vector{Float64}} = nothing,
                   P0::Union{Nothing,Matrix{Float64}} = nothing,
                   rng::AbstractRNG = Random.default_rng())
    x_init = x0 === nothing ? copy(patient.initial_state) : x0
    # DEFAULT P0 IS SCALED PER STATE, NOT ISOTROPIC.
    #
    # This was `Matrix(1.0*I, n, n)`, and it silently broke every batch run
    # against a model whose states span orders of magnitude: the UKF turns P
    # into sigma points it evaluates the model at, so an isotropic P probes
    # the insulin-action states ~3000x outside their physical range and the
    # covariance loses positive-definiteness within a few ticks. Every
    # autotuning evaluation came back as `failure_penalty`, which reads as
    # "these gains are bad" rather than "the harness is broken" — the worst
    # possible failure mode for an optimizer.
    #
    # Same defect had already been fixed in test_smoke.jl and
    # mvp_example.jl; this was the third copy. See `scaled_covariance` and
    # `HOVORKA_STATE_SCALES`.
    P_init = if P0 !== nothing
        P0
    else
        m = component_model(estimator)
        sc = m === nothing ? Dict{Symbol,Float64}() : state_scales(m)
        isempty(sc) && throw(ArgumentError(
            "BatchRun needs an initial covariance P0. The estimator's model declares no " *
            "state_scales, so one cannot be built, and an identity matrix is NOT a safe " *
            "fallback — on a state spanning several orders of magnitude it drives a " *
            "sigma-point filter out of the model's valid range and the covariance stops " *
            "being positive definite. Pass P0 explicitly, or declare state_scales for " *
            "$(m === nothing ? "the model" : typeof(m))."))
        scaled_covariance(m, 0.1)
    end
    return BatchRun(patient, profile, controller, initial_state(controller),
                     estimator, initial_state(estimator, x_init, P_init; rng = rng),
                     UInt32(seed), String(label))
end
