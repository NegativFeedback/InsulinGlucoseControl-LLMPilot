# src/metrics/estimator_metrics.jl
#
# ESTIMATOR performance, kept separate from control performance.
#
# A control metric answers "did glucose stay where we wanted"; these answer
# "did the filter know where the state was". They are independent: a
# controller can hold glucose beautifully on a filter that is badly wrong
# about the insulin-action states, and for THIS project that distinction is
# the whole point — dual control probes to improve STATE ESTIMATION, so the
# quantity being optimized lives here, not in control_metrics.jl.
#
# Only defined for simulated traces. Real patient data has no ground truth,
# which is precisely why `trace.x === nothing` there.
#
# ── FILTER CONSISTENCY (NEES) ────────────────────────────────────────
#
# NEES — normalized estimation error squared, (x-x̂)ᵀ P⁻¹ (x-x̂) — tests
# whether a filter's covariance is HONEST rather than merely small. Without
# it a confidently-wrong filter scores identically to a correctly-uncertain
# one, which for dual control is the distinction that matters most: probing
# is worth its cost only if it reduces posterior uncertainty.
#
# It was uncomputable until `SimulationTrace` gained a covariance series
# (2026-08-03). It is still OPTIONAL, because MHE and FIE carry no
# covariance and real data carries neither — `nees_available` reports which
# case a given trace is in rather than returning a misleading number.

"""
    _estimator_series(trace) -> (x, x̂, names, scales)

Ground truth, estimate, state names and per-state scales, or an error
explaining which is missing. Every function below needs the same four
things and the same three failure messages.
"""
function _estimator_series(trace::SimulationTrace)
    trace.x === nothing && throw(ArgumentError(
        "estimator metrics need ground truth, but trace.x is nothing. This is normal for " *
        "real patient data — there is no truth to compare against — and means these " *
        "metrics are undefined rather than zero."))
    trace.x̂ === nothing && throw(ArgumentError(
        "estimator metrics need estimates, but trace.x̂ is nothing (run without an estimator)."))
    size(trace.x) == size(trace.x̂) || throw(DimensionMismatch(
        "trace.x is $(size(trace.x)) but trace.x̂ is $(size(trace.x̂))"))
    names = trace.model === nothing ? [Symbol("x", i) for i in 1:size(trace.x, 1)] :
            state_names(trace.model)
    sc = trace.model === nothing ? Dict{Symbol,Float64}() : state_scales(trace.model)
    w = isempty(sc) ? ones(length(names)) : [sc[s] for s in names]
    return trace.x, trace.x̂, names, w
end

"""
    state_errors(trace; scaled = true) -> Matrix{Float64}

`x̂ - x`, one row per state and one column per tick.

`scaled = true` divides each row by that state's `state_scales` entry, which
is what makes an aggregate over states meaningful at all: Hovorka's `Q1` is
order 1e2 and `x1` order 1e-3, so an unscaled norm is a report on `Q1` alone
and would call a filter accurate while it was wrong about every insulin
state.
"""
function state_errors(trace::SimulationTrace; scaled::Bool = true)
    x, x̂, _, w = _estimator_series(trace)
    e = x̂ .- x
    return scaled ? e ./ w : e
end

"""
    state_rmse(trace; scaled = true) -> Dict{Symbol,Float64}

Per-state RMSE over the run. Reported per state rather than only in
aggregate because "the filter is accurate" is rarely true uniformly — the
interesting result is usually which states it tracks and which it does not.
"""
function state_rmse(trace::SimulationTrace; scaled::Bool = true)
    _, _, names, _ = _estimator_series(trace)
    e = state_errors(trace; scaled = scaled)
    return Dict(names[i] => sqrt(sum(abs2, @view e[i, :]) / size(e, 2))
                for i in eachindex(names))
end

"""
    state_bias(trace; scaled = true) -> Dict{Symbol,Float64}

Per-state mean error. Separated from RMSE because they fail differently: a
filter with large RMSE and near-zero bias is noisy, one with small RMSE and
persistent bias is systematically wrong, and only the second indicates a
model mismatch the estimator cannot correct.
"""
function state_bias(trace::SimulationTrace; scaled::Bool = true)
    _, _, names, _ = _estimator_series(trace)
    e = state_errors(trace; scaled = scaled)
    return Dict(names[i] => sum(@view e[i, :]) / size(e, 2) for i in eachindex(names))
end

"""
    aggregate_error(trace; scaled = true) -> Vector{Float64}

Scaled 2-norm of the state error at each tick — the single time series the
convergence metrics below are defined on.
"""
function aggregate_error(trace::SimulationTrace; scaled::Bool = true)
    e = state_errors(trace; scaled = scaled)
    return [sqrt(sum(abs2, @view e[:, k])) for k in axes(e, 2)]
end

"""
    convergence_time(trace; tol = 0.1, hold = 3) -> Float64

Time until the scaled aggregate error falls below `tol` AND STAYS below it
for `hold` consecutive samples. `Inf` if that never happens.

The hold requirement is what distinguishes convergence from a trajectory
that merely crosses the threshold on its way past. Without it, a filter
oscillating across `tol` scores as converging at its first crossing.

`tol` is in SCALED units: 0.1 means "every state within 10% of its own
magnitude, in aggregate". A threshold in raw units would mean something
different for every state.
"""
function convergence_time(trace::SimulationTrace; tol::Real = 0.1, hold::Int = 3)
    err = aggregate_error(trace)
    n = length(err)
    n == 0 && return Inf
    for k in 1:n
        if all(err[j] <= tol for j in k:min(n, k + hold - 1))
            (k + hold - 1) <= n || break
            return trace.t[k] - trace.t[1]
        end
    end
    return Inf
end

"""
    observable_rmse(trace, observable) -> Float64

RMSE of an OBSERVABLE derived from the estimate against the same observable
derived from truth — e.g. how well the filter knows glucose, as opposed to
how well it knows the state vector.

Distinct from `state_rmse` and usually more favourable: glucose is directly
measured, so a filter can track it well while being wrong about everything
the sensor does not see. Comparing the two is how that shows up.
"""
function observable_rmse(trace::SimulationTrace, observable::Symbol;
                          estimate_model::Union{Nothing,AbstractModel} = nothing,
                          estimate_observable::Union{Nothing,Symbol} = nothing)
    x, x̂, _, _ = _estimator_series(trace)
    trace.model === nothing && throw(ArgumentError(
        "observable_rmse needs the model to derive :$observable from the state matrix."))
    m = trace.model
    # THE ESTIMATE MAY LIVE IN A DIFFERENT STATE SPACE THAN THE TRUTH.
    #
    # A bridged estimator runs on a DESIGN model (Bergman, 3 states) while
    # the plant is something else (Hovorka, 10). Deriving both series
    # through `trace.model` then evaluates a 3-vector in a 10-state model —
    # a dimension error at best, and silently wrong if the shapes happen to
    # be compatible.
    #
    # So the estimate is evaluated through ITS OWN model when one is given,
    # and the two observables are reconciled in units before differencing.
    # This is the only estimator metric that CAN cross state spaces:
    # `state_errors` computes `x̂ .- x` and is undefined when the vectors
    # are not the same quantity, which is why it has no such option.
    me = estimate_model === nothing ? m : estimate_model
    oe = estimate_observable === nothing ?
         (estimate_model === nothing ? observable : glucose_observable(me)) :
         estimate_observable
    us_t, us_e = unit_system(m), unit_system(me)
    d = [convert_value(us_e, us_t, observable_value(me, oe, @view x̂[:, k]);
                        kind = :glucose) -
         observable_value(m, observable, @view x[:, k]) for k in axes(x, 2)]
    return sqrt(sum(abs2, d) / length(d))
end

"""
    # NEES chi-squared consistency test: tex/main.tex [TEX:nees]
    nees(trace; jitter = 1e-9) -> Union{Vector{Float64},Nothing}

Normalized estimation error squared per tick, or `nothing` if the trace
carries no covariance.

For a CONSISTENT filter, `E[NEES] = n` (the state dimension): the error is
as large as the covariance claims. Persistently above `n` means the filter
is OVERCONFIDENT — its covariance is too small for the errors it is
actually making, which is the failure mode that makes an estimator
dangerous rather than merely inaccurate. Persistently below means it is
conservative, wasteful but safe.

`jitter` regularizes the covariance before inversion; a filter can produce
a numerically singular `P`, and that is a result worth surviving to report
rather than an error to raise.
"""
function nees(trace::SimulationTrace; jitter::Real = 1e-9)
    trace.P === nothing && return nothing
    x, x̂, _, _ = _estimator_series(trace)
    n = size(x, 1)
    k = min(length(trace.P), size(x, 2))
    out = Vector{Float64}(undef, k)
    for j in 1:k
        e = @view(x̂[:, j]) .- @view(x[:, j])
        P = Symmetric(Matrix(trace.P[j]) + jitter * LinearAlgebra.I)
        out[j] = try
            dot(e, P \ e)
        catch
            NaN
        end
    end
    return out
end

"""
    estimator_report(trace; tol, hold, observable) -> Dict{Symbol,Any}

Every estimator metric in one call, mirroring `metrics_report`.

Carries `:n_states` and `:scaled` for the same reason `metrics_report`
carries `:units`: an RMSE is unreadable without knowing what it is relative
to. `:nees` is deliberately absent and `:nees_available => false` is present
instead, so its absence is a stated fact rather than an oversight — see the
file header.
"""
function estimator_report(trace::SimulationTrace;
                           tol::Real = 0.1, hold::Int = 3,
                           observable::Union{Symbol,Nothing} = nothing,
                           # Full-state objective weights. `nothing` means
                           # `state_importance(trace.model)`, which is uniform
                           # unless a model overrides it. See the FULL-STATE
                           # section at the end of this file for why the
                           # aggregate alone is not a usable tuning target.
                           state_weights::Union{Nothing,AbstractDict} = nothing)
    _, _, names, _ = _estimator_series(trace)
    err = aggregate_error(trace)
    rmse = state_rmse(trace)
    bias = state_bias(trace)
    obs = observable === nothing ?
          (trace.model === nothing ? nothing :
           (isempty(keys(trace.y)) ? nothing : first(keys(trace.y)))) : observable

    rep = Dict{Symbol,Any}(
        :n_states => length(names), :scaled => true,
        :n_samples => length(err),
        :convergence_time => convergence_time(trace; tol = tol, hold = hold),
        :convergence_tol => Float64(tol),
        :mean_aggregate_error => isempty(err) ? NaN : sum(err) / length(err),
        :final_aggregate_error => isempty(err) ? NaN : err[end],
        :peak_aggregate_error => isempty(err) ? NaN : maximum(err),
        :rmse_by_state => rmse,
        :bias_by_state => bias,
        :worst_state => isempty(rmse) ? nothing : argmax(rmse),
        :worst_state_rmse => isempty(rmse) ? NaN : maximum(values(rmse)),
        # Full-state objective: scores states the sensor cannot correct,
        # which `:mean_aggregate_error` is nearly blind to (one-off 3.1).
        :weighted_state_rmse => weighted_state_rmse(trace; weights = state_weights),
        :nees_available => trace.P !== nothing,
    )
    # Filter consistency, when the estimator carried a covariance at all.
    nv = nees(trace)
    if nv !== nothing
        finite = filter(isfinite, nv)
        rep[:nees_mean] = isempty(finite) ? NaN : sum(finite) / length(finite)
        rep[:nees_final] = isempty(nv) ? NaN : nv[end]
        # E[NEES] = n for a consistent filter, so this ratio is the reading:
        # >1 overconfident, <1 conservative, ~1 consistent.
        rep[:nees_ratio] = isempty(finite) ? NaN :
            (sum(finite) / length(finite)) / length(names)
    end
    obs === nothing || (rep[:observable_rmse] = observable_rmse(trace, obs);
                        rep[:observable] = obs)
    return rep
end

# ── FULL-STATE ESTIMATION OBJECTIVE ──────────────────────────────────────
#
# WHY THIS EXISTS. The estimator tuning objective was
# `:est_mean_aggregate_error`, and one-off 3.1 measured that statistic as
# nearly blind to whether a filter uses its measurements at all: on Hovorka
# the EKF improves `Q1` FIFTEENFOLD over an open-loop prior while the
# aggregate moves from 0.399 to 0.386 — a 3.4% change. The aggregate is a
# mean over states, `scaled` normalises each by `state_scales`, and what
# survives is RELATIVE error: ~22% on `x1` and ~0.7% on `Q1`. So the states
# the sensor cannot correct set the number, and a filter that ignores its
# measurements entirely scores within 3% of one that does not.
#
# Tuning against that cannot distinguish the two. These functions let the
# objective say WHICH states matter and by how much.
#
# THIS USES GROUND TRUTH, DELIBERATELY. `state_rmse` compares `trace.xh`
# against `trace.x`, which a deployed filter never has. That is acceptable
# for OFFLINE tuning — the tuned Q/R are then used online without it — but
# it means a weighting built on these metrics is not reproducible on real
# patient data. The realistic objective (`:est_observable_rmse`, which uses
# only what the sensor saw) is retained unchanged for that reason; pick
# deliberately rather than by default.

"""
    state_importance(model) -> Dict{Symbol,Float64}

Per-state weights for `weighted_state_rmse`, defaulting to **uniform**.

Uniform is a placeholder, not a recommendation: which states matter is a
modelling judgement. Hovorka's `x1`/`x2`/`x3` drive insulin action and are
what a dual-control probe would target, while `s1`/`s2` are absorption
depots that only matter through their effect on plasma insulin. Override
per model to express that.
"""
state_importance(model::AbstractModel) =
    Dict(s => 1.0 for s in state_names(model))
state_importance(::Nothing) = Dict{Symbol,Float64}()

"""
    weighted_state_rmse(trace; weights = nothing, scaled = true) -> Float64

Importance-weighted RMS of per-state RMSE across **all** states, observed
and unobserved alike.

    sqrt( Σ wᵢ · rmseᵢ² / Σ wᵢ )

`weights` defaults to `state_importance(trace.model)`. States absent from
`weights` are given 0 — so a partial dict scores exactly the named states
and nothing else, which is the usual way to target a subset.

Quadratic in the per-state error rather than linear, so it penalises one
badly-estimated state more than several mildly-wrong ones. That is the
behaviour wanted here: MHE's failure mode is a single state off by 289x
while the rest are fine, and a linear mean would dilute it.
"""
function weighted_state_rmse(trace::SimulationTrace;
                              weights::Union{Nothing,AbstractDict} = nothing,
                              scaled::Bool = true)
    rmse = state_rmse(trace; scaled = scaled)
    w = weights === nothing ? state_importance(trace.model) : weights
    num = 0.0; den = 0.0
    for (k, r) in rmse
        wi = Float64(get(w, k, 0.0))
        wi == 0.0 && continue
        isfinite(r) || return NaN
        num += wi * r^2
        den += wi
    end
    return den == 0.0 ? NaN : sqrt(num / den)
end

"""
    state_weights(model, pairs) -> Dict{Symbol,Float64}

Build a validated importance map for `model` from `state => weight` pairs.

**Every name is checked against `state_names(model)` and an unknown one
throws.** Without that check a typo weights `0.0` silently, and the tuner
optimises an objective that omits the state you meant to target — the same
silent-zero shape as the meal channel that matched a literal `:D_g` and
gave two models no disturbance at all.

States not named are weighted `0.0`, so this targets a SUBSET by
construction:

    state_weights(hovorka, :Q1 => 3.0, :x3 => 1.0)

Keyed by name, never by position, so a weighting written for one model
composes onto another with a different state count or ordering — the names
that exist are used and the rest throw rather than silently shifting.
"""
function state_weights(model::AbstractModel, pairs::Pair{Symbol,<:Real}...)
    known = Set(state_names(model))
    out = Dict{Symbol,Float64}()
    for (k, v) in pairs
        k in known || throw(ArgumentError(
            "$(typeof(model)) has no state :$k; it has $(sort(collect(known))). " *
            "An unknown name would weight 0.0 silently and quietly drop the " *
            "state from the tuning objective."))
        out[k] = Float64(v)
    end
    isempty(out) && throw(ArgumentError(
        "no states named; a weighting that selects nothing scores NaN"))
    return out
end

"""
    state_importance(model, estimator) -> Dict{Symbol,Float64}

Per-(model, estimator) importance, so a filter that is expected to inform
different states can be scored differently on the same model.

Falls back to `state_importance(model)`. Add methods to specialise, e.g.

    state_importance(m::HovorkaModel, ::MHEConfig) =
        state_weights(m, :Q1 => 3.0, :Q2 => 2.0, :x1 => 1.0)

Dispatch rather than a registry table, so a new model or estimator carries
its own weighting without editing a central list — the same reason the
model/estimator interfaces elsewhere in this package are methods rather
than dictionary entries.
"""
state_importance(model::AbstractModel, ::Any) = state_importance(model)
