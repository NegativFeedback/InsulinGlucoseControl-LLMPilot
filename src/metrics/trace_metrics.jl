# src/metrics/trace_metrics.jl
#
# The bridge from a SimulationTrace to the metrics dict that objectives
# consume. Split out of the old metrics/objective_functions.jl: the
# objective algebra moved to src/objectives/ so it could be included early
# enough for MPC to use, and this part cannot follow it — it depends on
# SimulationTrace and on control_metrics.jl, both of which are defined
# late.
#
# Include AFTER metrics/control_metrics.jl.

"""
    numeric_metrics(report::Dict{Symbol,Any}) -> Dict{Symbol,Float64}

The numeric entries of a `metrics_report` — what an objective can actually
weight.

`metrics_report` deliberately carries non-numeric context (`:units`,
`:source`, `:band`) so a reader cannot misread the numbers. An objective
cannot multiply a symbol by a weight, so that context is dropped HERE
rather than being left out of the report, which would make the report less
honest in order to make this function simpler.

Non-finite values are dropped too. `rise_time` returns `Inf` when the
target is never reached — meaningful to a reader, poison to an optimizer:
one `Inf` makes every parameter vector score identically and the search
surface goes flat.
"""
function numeric_metrics(report::Dict{Symbol,Any})
    out = Dict{Symbol,Float64}()
    for (k, v) in report
        v isa Real || continue
        isfinite(v) || continue
        out[k] = Float64(v)
    end
    return out
end

"""
    trace_metrics(trace; target=nothing, source=:y, band=nothing, kwargs...)
        -> Dict{Symbol,Float64}

Every numeric metric this package computes, ready to be weighted by an
`AbstractObjectiveFunction`.

## What changed and why

This used to return FOUR metrics with `lo = 3.9`, `hi = 10.0`,
`target = 6.0` baked into the signature. Two real problems:

  * a tuning objective could only ever weight those four, so the rest of
    the metric suite was unreachable from the thing that most needed it;
  * those thresholds are mmol/L, silently wrong for the mg/dL models
    (Bergman, the UVA/Padova approximation) — plausible numbers rather
    than an error.

Both are fixed by delegating to `metrics_report`, which resolves units and
the default band from the trace's own model.

## The badness convention

Objectives MINIMIZE, so metrics where "more is better" are emitted in
inverted form as well. `:TIR` appears as-is AND as
`:out_of_range = 1 - TIR`; weight whichever reads more naturally. Both are
present because `-1.0` on `:TIR` and `+1.0` on `:out_of_range` express the
same preference, and forcing a sign convention on the caller is how sign
errors happen.
"""
function trace_metrics(trace::SimulationTrace;
                        target::Union{Real,Nothing} = nothing,
                        source::Symbol = :y,
                        band::Union{Tuple{<:Real,<:Real},Nothing} = nothing,
                        include_estimator::Bool = false,
                        # Per-(model, estimator) full-state weights, forwarded
                        # to `estimator_report`. `nothing` means the model's
                        # own `state_importance`. Never a positional list:
                        # weights are keyed by STATE NAME, so they compose
                        # across models with different state counts and
                        # orders. See estimator_metrics.jl.
                        state_weights::Union{Nothing,AbstractDict} = nothing,
                        kwargs...)
    rep = metrics_report(trace; target = target, source = source, band = band, kwargs...)
    m = numeric_metrics(rep)
    # ESTIMATOR METRICS ARE OPT-IN AND PREFIXED.
    #
    # Tuning an ESTIMATOR against control metrics alone is not possible:
    # `autotune`'s vocabulary was `trace_metrics` only, so a weight on
    # estimator RMSE was rejected as an unknown metric and there was no way
    # to express "tune the filter". Merging them in unconditionally is the
    # wrong fix — it would double the vocabulary for every controller tune
    # and silently change what an existing weight set optimises.
    #
    # The `est_` prefix is not cosmetic: `estimator_report` and
    # `metrics_report` both emit e.g. `:rmse`-shaped names, and an
    # unprefixed merge would let one silently overwrite the other.
    if include_estimator
        for (k, v) in estimator_metrics_numeric(trace; state_weights = state_weights)
            m[k] = v
        end
    end
    haskey(m, :TIR) && (m[:out_of_range] = 1.0 - m[:TIR])
    haskey(m, :TAR) && (m[:time_above] = m[:TAR])
    haskey(m, :TBR) && (m[:time_below] = m[:TBR])
    # Overshoot below target is not overshoot; clamp so an undershooting run
    # cannot earn credit for it.
    haskey(m, :overshoot) && (m[:overshoot] = max(m[:overshoot], 0.0))
    return m
end

"""
    estimator_metrics_numeric(trace) -> Dict{Symbol,Float64}

The numeric entries of `estimator_report`, prefixed `est_`, or an empty
dict when the trace carries no ground truth.

Returns empty rather than throwing for a real-data trace: a tuning run
over a mixed set of scenarios should not abort because one of them has no
`x` to compare against. The absence shows up as a missing metric, which
`LinearWeightedObjective` already handles.
"""
function estimator_metrics_numeric(trace::SimulationTrace;
                                    state_weights::Union{Nothing,AbstractDict} = nothing)
    out = Dict{Symbol,Float64}()
    (trace.x === nothing || trace.x̂ === nothing) && return out
    rep = try
        estimator_report(trace; state_weights = state_weights)
    catch
        return out
    end
    # A NON-CONVERGING FILTER MUST BE PENALISED, NOT DROPPED.
    #
    # `convergence_time` returns `Inf` when the scaled aggregate error never
    # settles, which the `isfinite` filter below then removes from the dict
    # entirely. That had two bad consequences and no good one: an objective
    # weighting `:est_convergence_time` threw a `KeyError` and lost the
    # whole tuning combination (this is what killed `kalman/hovorka`), and
    # had the objective instead tolerated the gap, a filter that never
    # converged would have scored as though the term did not apply — better
    # than one that converged slowly.
    #
    # Substituting the RUN DURATION says the honest thing: convergence did
    # not happen within the window observed. It is a LOWER BOUND on the true
    # convergence time, not an estimate of it, and it orders correctly
    # against every filter that did converge.
    #
    # Only `convergence_time` is treated this way. The other metrics are
    # errors and variances where non-finite means "undefined", not "very
    # large", and substituting a bound there would invent data.
    duration = length(trace.t) >= 2 ? Float64(trace.t[end] - trace.t[1]) : 0.0
    for (k, v) in rep
        v isa Real || continue
        if isfinite(v)
            out[Symbol("est_", k)] = Float64(v)
        elseif k === :convergence_time && v == Inf && duration > 0
            out[:est_convergence_time] = duration
        end
    end
    return out
end

"""
    available_metrics(model = nothing) -> Vector{Symbol}

Every metric name an objective may weight, for a given model's units.

Exposed so a caller can discover the vocabulary rather than guess at
symbols: `LinearWeightedObjective` silently ignores a weight whose key is
absent, so a typo'd metric name is a weight that quietly does nothing —
the failure mode this function exists to prevent.
"""
function available_metrics(model::Union{AbstractModel,Nothing} = nothing;
                            include_estimator::Bool = false)
    t = collect(0.0:5.0:60.0)
    mmol = model === nothing || glucose_units(model) === :mmoll
    g = fill(mmol ? 6.0 : 110.0, length(t))
    z = zeros(length(t))
    # THE PROBE'S OBSERVABLE MUST BE THE MODEL'S OWN. This built
    # `Dict(:G_t => g)` while accepting any `model`, so on Bergman or
    # UVA/Padova the probe carried a series named for a different model.
    # That matters more than it looks: this function defines the metric
    # VOCABULARY that `autotune` validates a weighting against, so a metric
    # that reads the model's glucose observable would be absent from the
    # list and a legitimate objective would be refused as referencing an
    # unknown metric.
    gkey = model === nothing ? :G_t :
           (try glucose_observable(model) catch; :G_t end)
    probe = SimulationTrace(t, Dict(gkey => g), nothing, nothing,
                             Dict(:u => z), Dict(:u => z), Dict(:u => z),
                             "probe", :synthetic, model)
    names = collect(keys(trace_metrics(probe)))
    # The probe trace has no ground truth, so the estimator names must be
    # listed rather than derived. Kept in sync with `estimator_report`.
    # `:weighted_state_rmse` and `:worst_state_rmse` are the FULL-STATE
    # objectives. Both were computed by `estimator_report` and reached
    # `numeric_metrics` via the `est_` prefix loop, but were absent from
    # THIS list — so `autotune` rejected an objective weighting them as an
    # unknown metric. Registered-but-not-wired, the same gap that has
    # appeared elsewhere in this package; a metric is only usable when it
    # is in both places.
    include_estimator && append!(names, Symbol.("est_", (
        :mean_aggregate_error, :final_aggregate_error, :convergence_time,
        :observable_rmse, :nees_mean, :nees_final, :nees_ratio,
        :weighted_state_rmse, :worst_state_rmse)))
    return sort!(names)
end
