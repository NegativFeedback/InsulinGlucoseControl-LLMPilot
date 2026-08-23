# src/simulation/tuning.jl
#
# Automated tuning: search a controller/estimator parameter vector against
# a batch of scenarios scored by an objective function.
#
# GRADIENT-FREE BY DESIGN. Differentiating a tuning objective with respect
# to an MPC's own weights means differentiating through the argmin of the
# controller's inner optimization — a bilevel problem. Naive finite
# differences across it are both expensive (each evaluation is a full
# simulation containing hundreds of inner solves) and noisy (the inner
# solver's termination tolerance shows up as jitter in the outer
# objective). Every method here is derivative-free for that reason.
#
# No new dependency: Optim.jl is already used by the MPC family and ships
# Nelder-Mead, simulated annealing, and particle swarm.

"""
    TuningScenario

One scenario in a tuning batch: a patient, their disturbance profile, a
fixed random seed, and a label.

THE SEED IS THE POINT. Holding it fixed while the tuned parameters vary
gives common random numbers — every candidate sees the identical noise
realization, so differences in score reflect the parameters rather than
sampling luck. Without this, a gradient-free optimizer spends most of its
budget chasing noise. (This works because the number and order of random
draws in `simulate` depends only on time and sample period, never on
controller output.)
"""
struct TuningScenario
    patient::Patient
    profile::DisturbanceProfile
    seed::UInt32
    label::String
end

TuningScenario(patient::Patient, profile::DisturbanceProfile, seed::Integer,
               label::AbstractString = "scenario") =
    TuningScenario(patient, profile, UInt32(seed), String(label))

"""
    tuning_objective(build, model, sensor, actuator, scenarios, tspan, dt, objective;
                     failure_penalty = 1e6, metric_kwargs...) -> Function

Builds the `params -> score` map an optimizer needs.

`build(params)` must return a `(controller, estimator)` pair. Everything
else — constructing matching internal states, running every scenario,
scoring, averaging — is handled here.

Failed runs are penalized rather than skipped, because skipping would let
a configuration that crashes on hard scenarios outscore one that merely
handles them badly.

# Example
```julia
build(p) = (NMPCController(model, 6, 5.0, 6.0; Q_cost = p[1], R_cost = p[2]),
            UKFConfig(model, sensor, Q, R))

cost = tuning_objective(build, model, sensor, actuator, scenarios,
                        (0.0, 240.0), 5.0,
                        LinearWeightedObjective(Dict(:out_of_range => 1.0,
                                                     :time_below => 10.0)))
result = tune(cost, [1.0, 0.01]; lower = [0.0, 0.0], upper = [10.0, 1.0])
```
"""
function tuning_objective(build, model::AbstractModel, sensor::SensorModel,
                          actuator::ActuatorModel, scenarios::Vector{TuningScenario},
                          tspan::Tuple{Float64,Float64}, dt::Float64,
                          objective::AbstractObjectiveFunction;
                          failure_penalty::Float64 = 1e6,
                          policy::ParallelismPolicy = SerialExecution(),
                          metric_kwargs...)
    return function (params)
        controller, estimator = build(params)
        runs = [BatchRun(s.patient, s.profile, controller, estimator, s.seed, s.label)
                for s in scenarios]
        return evaluate_config(model, sensor, actuator, runs, tspan, dt, objective;
                                failure_penalty = failure_penalty, policy = policy,
                                metric_kwargs...)
    end
end

"""
    TuningResult

    params     :: Vector{Float64} — best parameters found
    score      :: Float64         — objective value at those parameters
    method     :: Symbol
    iterations :: Int
    converged  :: Bool
    raw        :: Any             — the underlying Optim result, for inspection
"""
struct TuningResult
    params::Vector{Float64}
    score::Float64
    # BASELINE = the objective at the STARTING parameters, evaluated before
    # optimisation. Added 2026-08-04 because a tuned gain is only usable if
    # it beat what it replaced, and without this the comparison had to be
    # reconstructed by hand at each call site (or, more often, skipped).
    # `TunedEntry` refuses to register an entry whose score is worse.
    baseline_score::Float64
    method::Symbol
    iterations::Int
    converged::Bool
    raw::Any
end

"""
    tune(cost, x0; method = :nelder_mead, lower = nothing, upper = nothing,
         iterations = 200, kwargs...) -> TuningResult

Minimizes `cost` over a parameter vector, starting from `x0`.

Methods, in the order worth trying:

  - `:nelder_mead` — cheapest to get working, no tuning-of-the-tuner.
    The right first attempt for a handful of continuous weights.
  - `:simulated_annealing` — when the surface turns out multimodal, which
    is likely given the hypo/hyper asymmetry in any sensible objective.
  - `:particle_swarm` — parallel-friendly and natively box-constrained;
    more evaluations, better global coverage.

BOUNDS ARE ENFORCED BY PENALTY, not by projection, for `:nelder_mead` and
`:simulated_annealing` (Optim's `Fminbox` requires a gradient-based inner
method, which is exactly what is unavailable here). A candidate outside
the box returns `failure_penalty` scaled by how far outside it is, so the
optimizer is pushed back rather than wandering across a flat forbidden
region. `:particle_swarm` uses Optim's native bounds instead.

Not implemented here: Bayesian optimization. It is the right next step
once each evaluation is expensive enough that sample efficiency beats
iteration count, and it aligns with the Bayesian experimental-design
cluster in the bibliography — but it needs a new dependency
(Surrogates.jl or Hyperopt.jl), which is a decision rather than a detail.
"""
function tune(cost, x0::Vector{Float64}; method::Symbol = :nelder_mead,
              lower::Union{Nothing,Vector{Float64}} = nothing,
              upper::Union{Nothing,Vector{Float64}} = nothing,
              iterations::Int = 200, out_of_bounds_penalty::Float64 = 1e6, kwargs...)
    method in (:nelder_mead, :simulated_annealing, :particle_swarm) || throw(ArgumentError(
        "method must be :nelder_mead, :simulated_annealing, or :particle_swarm; got $method"))

    bounded_cost = _penalized(cost, lower, upper, out_of_bounds_penalty)
    # Evaluate at the starting point BEFORE optimising, so the result knows
    # what it improved on. One extra evaluation, and it is the difference
    # between "the tuner returned numbers" and "the tuner found something".
    baseline = bounded_cost(copy(x0))
    opts = Optim.Options(iterations = iterations)

    result = if method === :nelder_mead
        Optim.optimize(bounded_cost, x0, Optim.NelderMead(), opts)
    elseif method === :simulated_annealing
        Optim.optimize(bounded_cost, x0, Optim.SimulatedAnnealing(), opts)
    else
        lo = lower === nothing ? fill(-Inf, length(x0)) : lower
        hi = upper === nothing ? fill(Inf, length(x0)) : upper
        Optim.optimize(cost, x0, Optim.ParticleSwarm(lower = lo, upper = hi), opts)
    end

    return TuningResult(Optim.minimizer(result), Optim.minimum(result), baseline,
                         method, Optim.iterations(result), Optim.converged(result),
                         result)
end

"""
    _penalized(cost, lower, upper, penalty) -> Function

Wraps `cost` so out-of-box parameters return a penalty that GROWS with the
violation, rather than a flat constant. A flat penalty gives the optimizer
no gradient of any kind to follow back into the feasible region, which
with a simplex method can strand the whole simplex outside the box.
"""
function _penalized(cost, lower, upper, penalty::Float64)
    (lower === nothing && upper === nothing) && return cost
    return function (params)
        violation = 0.0
        if lower !== nothing
            violation += sum(max.(lower .- params, 0.0))
        end
        if upper !== nothing
            violation += sum(max.(params .- upper, 0.0))
        end
        violation > 0 && return penalty * (1.0 + violation)
        return cost(params)
    end
end

# ═════════════════════════════════════════════════════════════════════
# AUTOTUNING — the user-facing entry point
# ═════════════════════════════════════════════════════════════════════

"""
    tuning_scenarios(patient, n_runs; profile, seeds, meal_jitter, rng) -> Vector{TuningScenario}

`n_runs` scenarios differing only in their RANDOM SEED, so a score averages
over sensor-noise realizations rather than one lucky draw.

Seeds are FIXED across the whole tuning run (derived from `rng` once, not
redrawn per evaluation) — this is the common-random-numbers argument in
`TuningScenario`'s docstring. Redrawing per evaluation would mean two
parameter vectors are scored on different noise, and a gradient-free
optimizer then spends its budget chasing sampling luck.

`meal_jitter` optionally perturbs meal size per scenario, so tuning does not
overfit one meal. Off by default: it makes scenarios differ in a SECOND way,
which is sometimes what you want and sometimes confounding.
"""
function tuning_scenarios(patient::Patient, n_runs::Int;
                           profile::DisturbanceProfile,
                           meal_jitter::Float64 = 0.0,
                   include_estimator::Bool = false,
                           rng::AbstractRNG = MersenneTwister(0))
    n_runs >= 1 || throw(ArgumentError("n_runs must be >= 1, got $n_runs"))
    seeds = rand(rng, UInt32, n_runs)
    return map(1:n_runs) do i
        prof = if meal_jitter == 0
            profile
        else
            # BUG FIXED 2026-08-07 — THIRD instance of this slot confusion.
            # `MealSignal`'s two-argument form is (carb_mass, start_time), so
            # passing `m.duration` there DISCARDED each meal's actual start
            # time and replaced it with its duration — every jittered meal
            # fired at t = 15 min. Identical to the bugs fixed in
            # `ohio_meals` and `capability_demo.jl`.
            #
            # NEVER EXECUTED: `meal_jitter` defaults to 0.0 and no caller
            # passes otherwise, so the committed default gains are NOT
            # affected — they took the `meal_jitter == 0` branch, which
            # returns the profile unchanged. Same class as `ColoredNoise`:
            # wrong code that nothing reached.
            #
            # Jitter now perturbs the MASS and preserves start_time and
            # duration, which is what "meal jitter" was meant to mean.
            DisturbanceProfile([MealSignal(m.carb_mass * (1 + meal_jitter * (2rand(rng) - 1)),
                                            m.start_time; duration = m.duration)
                                for m in profile.meals])
        end
        TuningScenario(patient, prof, seeds[i], "run$i")
    end
end

"""
    TUNING_METHODS

The optimizers `tune` accepts. Listed as a constant so a caller can offer
the choice without hardcoding the names, and so an unknown method fails
with the list rather than a bare error.
"""
# ── LITERATURE GAP, RECORDED 2026-08-07 ──────────────────────────────
# Full argument and citations: tex/main.tex [TEX:tuning]
#
# All three methods below are DERIVATIVE-FREE and SAMPLE-INEFFICIENT.
# Nelder-Mead, simulated annealing and particle swarm are designed for
# objectives that are cheap to evaluate many times. Ours is not: one
# evaluation is a full closed-loop simulation, and a 24 h NMPC run is ~0.1 s
# of pure compute before any batching over seeds or scenarios.
#
# The MPC-tuning literature is unambiguous about the right tool in that
# regime, and this package is not using it:
#
#   BAYESIAN OPTIMISATION builds a surrogate of the objective and spends
#   each expensive evaluation where it most reduces uncertainty. It is the
#   standard approach for performance-driven MPC tuning —
#   `sorourifarDataDriven2021` (data-driven MPC tuning under uncertainty
#   with constrained BO), `kudvaEfficient2024` (high-dimensional
#   performance-based tuning), `hoangMultiObjective2024` (multi-objective BO
#   over sparse subspaces), `puigjanerPerformanceDriven2025`,
#   `paulsonBayesian2025`. `garrigaModel2010` reviews the field.
#
#   DIFFERENTIABLE TUNING goes the other way and differentiates THROUGH the
#   controller — `chengDiffTune2024`, `taoDiffTuneMPC2024`. This is more
#   available here than it might look: the NMPC rollout is already
#   differentiated by ForwardDiff for the control gradient, and the plant is
#   fixed-step RK4 specifically so that derivative is well defined
#   (tex/main.tex, Numerical solvers). The obstacle is differentiating the
#   SOLVE, not the simulation.
#
#   The same applies to the ESTIMATOR side, which this package tunes not at
#   all: `yanSelftuning2024` (self-tuning MHE), `wangDifferentiable2022`
#   (differentiable MHE), `nejatbakhshesfahaniMultiObjective` (Bayesian
#   co-optimisation of parameterised MHE). The composable MHE's arrival cost
#   and window length are exactly such parameters, and both are currently
#   set by hand.
#
# NOT IMPLEMENTED. Adding BO means a surrogate-model dependency and a
# decision about the acquisition function, both of which are design choices
# rather than mechanical work. Recorded here so the committed default gains
# are read for what they are: the output of a sample-inefficient search over
# a small budget, not a converged optimum.
"""    TUNING_METHODS

Optimisers `autotune` accepts. All three are derivative-free and
sample-inefficient; see the block below on why that is the wrong family
for an objective this expensive.
"""
const TUNING_METHODS = (:nelder_mead, :simulated_annealing, :particle_swarm)

"""
    autotune(; model, sensor, actuator, patient, profile, build, x0, weights,
             n_runs, method, tspan, dt, lower, upper, iterations,
             stage_costs, target, source, rng, policy) -> TuningResult or Vector

One call from "here is what I want" to a tuned parameter vector.

  `build(params [, stage_cost])` -> `(controller, estimator)`
  `x0`        starting point for the gains
  `weights`   `Dict{Symbol,Float64}` over ANY metric `trace_metrics`
              returns — see `available_metrics(model)` for the vocabulary
  `n_runs`    how many seeded scenarios each candidate is scored over
  `method`    one of `TUNING_METHODS`

Minimizes, so a metric where more is better should carry a negative weight
or be referenced by its inverted name (`:out_of_range` rather than `:TIR`).

## Weights are validated against the metric vocabulary

A weight whose key no metric produces is an ArgumentError, not a silent
no-op. `LinearWeightedObjective` sums over its own keys, so a typo'd metric
name would otherwise contribute nothing and the objective would look like
it was working.

## Stage costs as a tuning parameter

`stage_costs` optionally takes a VECTOR of `AbstractStageCost`s. When given,
`autotune` runs the continuous tune ONCE PER STAGE COST and returns a vector
of results sorted best-first, rather than folding the choice into `x0`.

That is deliberate. Every method in `TUNING_METHODS` assumes a continuous
domain. Encoding a categorical choice as a continuous coordinate — round it
to an index — creates flat plateaus with discontinuities at the boundaries,
which is close to the worst case for a simplex method: Nelder-Mead
collapses onto a plateau and reports convergence having explored one
category. An outer loop costs `length(stage_costs)` times as many
evaluations and gives an interpretable answer ("this cost with these gains
beat that cost with those") instead of a number that has to be decoded.

Fold it into the vector only when the categorical set is large enough that
the outer sweep is unaffordable — at which point the honest move is a
mixed-integer or Bayesian optimizer, not an encoding trick.
"""
function autotune(; model::AbstractModel, sensor::SensorModel, actuator::ActuatorModel,
                   patient::Patient, profile::DisturbanceProfile,
                   build, x0::Vector{Float64}, weights::Dict{Symbol,Float64},
                   n_runs::Int = 4, method::Symbol = :nelder_mead,
                   tspan::Tuple{Float64,Float64} = (0.0, 1440.0), dt::Float64 = 5.0,
                   lower::Union{Nothing,Vector{Float64}} = nothing,
                   upper::Union{Nothing,Vector{Float64}} = nothing,
                   iterations::Int = 100,
                   stage_costs::Union{Nothing,Vector{<:AbstractStageCost}} = nothing,
                   target::Union{Real,Nothing} = nothing,
                   source::Symbol = :y,
                   meal_jitter::Float64 = 0.0,
                   include_estimator::Bool = false,
                   rng::AbstractRNG = MersenneTwister(0),
                   policy::ParallelismPolicy = SerialExecution(),
                   # FULL-STATE OBJECTIVE WEIGHTS, forwarded to
                   # `trace_metrics` -> `estimator_report`. Needed for
                   # `:est_weighted_state_rmse` to mean anything: without it
                   # the metric is computed against the model's uniform
                   # default no matter what the caller intended, and every
                   # weighting scores identically. Keyed by state name, so
                   # it composes across models.
                   state_weights::Union{Nothing,AbstractDict} = nothing,
                   failure_penalty::Float64 = 1e6)
    method in TUNING_METHODS || throw(ArgumentError(
        "method must be one of $TUNING_METHODS; got :$method"))
    is_simulator_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not simulator-capable, so it cannot be the plant."))

    vocab = Set(available_metrics(model; include_estimator = include_estimator))
    unknown = setdiff(keys(weights), vocab)
    isempty(unknown) || throw(ArgumentError("""
        weights reference metric(s) $(collect(unknown)) that no metric produces. A weight on
        a name nothing computes contributes silently nothing, so this is rejected rather
        than ignored. Available: $(sort(collect(vocab)))"""))
    isempty(weights) && throw(ArgumentError("`weights` is empty — nothing to optimize."))

    scenarios = tuning_scenarios(patient, n_runs; profile = profile,
                                  meal_jitter = meal_jitter, rng = rng)
    objective = LinearWeightedObjective(weights)

    run_one(mk) = begin
        cost = tuning_objective(mk, model, sensor, actuator, scenarios, tspan, dt,
                                 objective; failure_penalty = failure_penalty,
                                 policy = policy, target = target, source = source,
                                 include_estimator = include_estimator,
                                 state_weights = state_weights)
        tune(cost, copy(x0); method = method, lower = lower, upper = upper,
             iterations = iterations)
    end

    stage_costs === nothing && return run_one(build)

    isempty(stage_costs) && throw(ArgumentError("`stage_costs` is empty"))
    results = [run_one(p -> build(p, sc)) for sc in stage_costs]
    order = sortperm([r.score for r in results])
    return results[order]
end

# ── META-TUNING: WHICH STATES SHOULD THE ESTIMATOR OBJECTIVE WEIGHT? ─────
#
# `:est_weighted_state_rmse` needs a weighting, and which states matter is
# normally a judgement call. This makes it an EXPERIMENT instead: sample
# weightings, tune the estimator against each, and score the result by
# CLOSED-LOOP CONTROL performance. The weighting that produces the best
# control is the answer, and it is measured rather than asserted.
#
# WHY THE OUTER SCORE IS CONTROL, NOT ESTIMATION. Scoring the outer loop on
# estimation error would be circular — it would reward whichever weighting
# names the states that were already easiest to estimate. Control
# performance is measured against TRUE glucose, so a filter cannot score
# well by being confidently wrong in a self-consistent way.
#
# COST. Outer samples x inner tuning iterations x scenarios x simulations.
# This is the most expensive thing in the package by a wide margin. Budget
# with `n_samples` and `inner_iterations` before running it, and prefer one
# scenario until the shape of the result is known.

"""
    random_state_weights(model, rng; concentration = 1.0) -> Dict{Symbol,Float64}

A random weighting over `state_names(model)`, drawn from a symmetric
Dirichlet and normalised to sum to 1.

Derived from the model's own state names, so it composes across models with
different state counts and orderings — nothing here knows how many states
there are. `concentration < 1` favours weightings concentrated on a few
states; `> 1` favours near-uniform ones. The default of 1 is uniform over
the simplex, which is the right prior when the question is exactly "which
states matter".
"""
function random_state_weights(model::AbstractModel, rng::AbstractRNG;
                               concentration::Real = 1.0,
                               locked::AbstractDict = Dict{Symbol,Float64}())
    names = state_names(model)
    known = Set(names)
    for k in keys(locked)
        k in known || throw(ArgumentError(
            "locked names a state :$k that $(typeof(model)) does not have; " *
            "it has $(sort(collect(known))). Silently ignoring it would " *
            "search a different weighting than the one written."))
    end
    fixed = isempty(locked) ? 0.0 : sum(Float64(v) for v in values(locked))
    (fixed >= 0 && fixed <= 1) || throw(ArgumentError(
        "locked weights sum to $fixed; must lie in [0, 1] so the remainder " *
        "can be distributed over the free states"))

    out = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in locked)
    free = [n for n in names if !haskey(out, n)]
    isempty(free) && return out

    # Dirichlet via normalised Gammas, so no extra dependency. The free
    # states share whatever mass the locked ones left.
    rem = 1.0 - fixed
    g = [Gamma_(concentration, rng) for _ in free]
    s = sum(g)
    if s > 0
        for (i, n) in enumerate(free); out[n] = rem * g[i] / s; end
    else
        for n in free; out[n] = rem / length(free); end
    end
    return out
end

# Marsaglia-Tsang gamma sampler, enough for shape > 0. Inline rather than a
# Distributions.jl dependency for one call site.
function Gamma_(α::Real, rng::AbstractRNG)
    α < 1 && return Gamma_(α + 1, rng) * rand(rng)^(1 / α)
    d = α - 1 / 3; c = 1 / sqrt(9d)
    while true
        x = randn(rng); v = (1 + c * x)^3
        v <= 0 && continue
        u = rand(rng)
        if log(u) < 0.5 * x^2 + d - d * v + d * log(v)
            return d * v
        end
    end
end

"""
    meta_tune_state_weights(; model, sensor, actuator, patient, profile,
                              build, x0, control_weights, n_samples = 6, ...)

Search over ESTIMATOR OBJECTIVE WEIGHTINGS, scoring each by closed-loop
control performance after tuning the estimator against it.

Returns a `Vector{NamedTuple}` sorted best-first, each carrying the
`weights` sampled, the `params` the inner tune found, the outer
`control_score`, and the `baseline` score of the untuned configuration.

`build(params)` returns `(controller, estimator)` exactly as `autotune`
expects — so the estimator's tunable parameters, including MHE's arrival
weight, are whatever the caller chooses to expose. Nothing here assumes a
particular estimator or a particular number of states.

`control_weights` is the OUTER objective, over control metrics only
(`:out_of_range`, `:iae`, ...). Weighting an `est_` metric here would make
the search circular; that is rejected rather than silently allowed.
"""
function meta_tune_state_weights(; model::AbstractModel, sensor::SensorModel,
                                   actuator::ActuatorModel, patient::Patient,
                                   profile::DisturbanceProfile,
                                   build, x0::Vector{Float64},
                                   control_weights::Dict{Symbol,Float64},
                                   n_samples::Int = 6,
                                   inner_iterations::Int = 20,
                                   concentration::Real = 1.0,
                                   # States whose weight is FIXED across the
                                   # search, named by the caller. Use when the
                                   # control-relevant states are known and only
                                   # the remainder is in question.
                                   locked::AbstractDict = Dict{Symbol,Float64}(),
                                   tspan::Tuple{Float64,Float64} = (0.0, 1440.0),
                                   dt::Float64 = 5.0,
                                   lower::Union{Nothing,Vector{Float64}} = nothing,
                                   upper::Union{Nothing,Vector{Float64}} = nothing,
                                   rng::AbstractRNG = MersenneTwister(0),
                                   verbose::Bool = true)
    any(k -> startswith(String(k), "est_"), keys(control_weights)) && throw(ArgumentError(
        "control_weights must score CONTROL only; got $(collect(keys(control_weights))). " *
        "Weighting an est_ metric in the outer objective makes the search circular — it " *
        "would reward the weighting that names the easiest-to-estimate states."))

    outer = LinearWeightedObjective(control_weights)
    scen = [TuningScenario(patient, profile, 0, "meta")]
    score_of(params) = tuning_objective(build, model, sensor, actuator, scen,
                                        tspan, dt, outer;
                                        include_estimator = false)(params)
    baseline = score_of(x0)
    verbose && @info "meta-tune baseline (untuned)" baseline n_samples

    out = NamedTuple[]
    for i in 1:n_samples
        w = random_state_weights(model, rng; concentration = concentration,
                                  locked = locked)
        tuned = try
            autotune(; model = model, sensor = sensor, actuator = actuator,
                      patient = patient, profile = profile, build = build, x0 = x0,
                      weights = Dict(:est_weighted_state_rmse => 1.0),
                      include_estimator = true, state_weights = w,
                      iterations = inner_iterations, tspan = tspan, dt = dt,
                      lower = lower, upper = upper, rng = rng)
        catch err
            verbose && @warn "inner tune failed; sample recorded as skipped" i exception =
                first(sprint(showerror, err), 120)
            continue
        end
        p = hasproperty(tuned, :params) ? tuned.params : tuned
        cs = score_of(p)
        push!(out, (weights = w, params = p, control_score = cs, baseline = baseline))
        verbose && @info "meta-tune sample" i control_score = cs vs_baseline = cs / baseline
    end
    sort!(out; by = r -> r.control_score)
    return out
end
