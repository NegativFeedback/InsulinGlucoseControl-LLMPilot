# src/api/simulate_api.jl
#
# Running a closed-loop simulation through the API, and reading the result
# back out.
#
# ═════════════════════════════════════════════════════════════════════════
# THE DESIGN QUESTION THIS FILE ANSWERS
#
# Everything before this point was construction: build a model, build a
# controller, hand back a handle. `simulate` is different because it
# PRODUCES DATA — a trajectory of ten states over hundreds of ticks, plus
# sensor readings, plus per-channel inputs — and that has to reach a C
# caller somehow.
#
# Three options, and the choice matters:
#
#   1. Caller pre-allocates every buffer and `simulate` fills them. Needs
#      the caller to know the trajectory length and state count BEFORE the
#      run, and needs one more buffer argument for each new series a trace
#      ever grows. Rejected: the argument list is unbounded.
#   2. Write to a file and return a path. Cross-platform path handling,
#      cleanup responsibility, and a serialisation format to agree on.
#      Rejected as more machinery than the problem needs.
#   3. RETURN A TRACE HANDLE, and provide accessors that fill a caller
#      buffer one named series at a time. Chosen.
#
# Option 3 matches the handle discipline the rest of the C surface already
# uses, keeps `igc_simulate`'s signature fixed as traces gain fields, and
# lets a caller ask for the length first and allocate exactly once. The
# cost is that a trace occupies memory until released, which is the same
# contract models already have.
#
# ═════════════════════════════════════════════════════════════════════════
# WHAT THE CALLER DOES NOT HAVE TO SUPPLY
#
# Controller and estimator INTERNAL STATES are constructed here via the
# existing `initial_state` generics, not passed in. `NMPCState(horizon)`
# and `UKFState(x0, P0)` are bookkeeping — a warm start and a covariance —
# and exposing them across a language boundary would mean registering types
# whose only purpose is to be handed straight back. A caller supplies the
# initial STATE VECTOR and a prior scale; everything else is derived.
#
# This is also why adding a controller does not change `igc_simulate`: if
# it has an `initial_state` method, it works here.

"""
    api_simulate(model, controller, estimator, sensor, actuator;
                 x0, meal_carbs, meal_times, meal_durations,
                 tspan, dt, seed, p0_scale, label) -> SimulationTrace

Run a closed-loop simulation from already-constructed components.

Meals are given as three parallel vectors rather than a
`DisturbanceProfile`, because parallel numeric arrays cross a C boundary
without a construction step while a vector of structs does not. They are
assembled into a profile here, so the Julia and foreign paths build the
same object.

`p0_scale` sets the estimator's initial covariance via
`scaled_covariance(model, p0_scale)` — NOT an identity matrix. An isotropic
prior breaks sigma-point filters on this model family, since the state
vector spans five orders of magnitude; that failure is documented at
`scaled_covariance` and is the reason a scale is taken rather than a
matrix.
"""
function api_simulate(model::AbstractModel, controller::AbstractController,
                       estimator::AbstractEstimator, sensor::SensorModel,
                       actuator::ActuatorModel;
                       x0::Vector{Float64},
                       meal_carbs::Vector{Float64} = Float64[],
                       meal_times::Vector{Float64} = Float64[],
                       meal_durations::Vector{Float64} = Float64[],
                       tspan::Tuple{Float64,Float64} = (0.0, 1440.0),
                       dt::Float64 = 5.0,
                       seed::Union{Integer,Nothing} = nothing,
                       p0_scale::Float64 = 0.1,
                       patient_id::AbstractString = "api",
                       label::AbstractString = "api-simulation")
    n = length(state_names(model))
    length(x0) == n || throw(ValidationError(:x0,
        "initial state has $(length(x0)) entries, model has $n states"))
    length(meal_carbs) == length(meal_times) || throw(ValidationError(:meals,
        "meal_carbs has $(length(meal_carbs)) entries, meal_times has $(length(meal_times))"))
    isempty(meal_durations) || length(meal_durations) == length(meal_carbs) ||
        throw(ValidationError(:meals,
            "meal_durations has $(length(meal_durations)) entries, expected " *
            "$(length(meal_carbs)) or 0"))
    tspan[2] > tspan[1] || throw(ValidationError(:tspan,
        "tspan must be increasing, got $tspan"))
    dt > 0 || throw(ValidationError(:dt, "dt must be positive, got $dt"))

    meals = [MealSignal(meal_carbs[i], meal_times[i];
                        duration = isempty(meal_durations) ? 15.0 : meal_durations[i])
             for i in eachindex(meal_carbs)]
    profile = DisturbanceProfile(meals)
    patient = Patient(patient_id, NamedTuple(), copy(x0), :synthetic)

    P0 = scaled_covariance(model, p0_scale)
    cstate = initial_state(controller)
    estate = initial_state(estimator, copy(x0), P0)
    rng = seed === nothing ? Random.default_rng() : MersenneTwister(UInt32(seed))

    return simulate(model, controller, cstate, sensor, actuator, estimator, estate,
                     patient, profile, tspan, dt; rng = rng, label = String(label),
                     patient_params_policy = :off)
end

"""
    api_trace_series(trace, name) -> Vector{Float64}

One named series from a trace, for marshalling out.

Recognised names: `"t"`; any observable recorded in `trace.y`; `"u:<chan>"`
for a delivered input channel; and `"x:<state>"` for a true-state row.

Named rather than indexed for the same reason `igc_observable` takes a
name: index ordering is what a cross-language caller gets wrong, and the
state storage order here is not the order the equations are written in.
"""
function api_trace_series(trace::SimulationTrace, name::AbstractString)
    nm = String(name)
    nm == "t" && return copy(trace.t)
    if startswith(nm, "u:")
        chan = Symbol(nm[3:end])
        trace.u_actual === nothing && throw(ValidationError(:series,
            "trace has no input record"))
        haskey(trace.u_actual, chan) || throw(ValidationError(:series,
            "no input channel :$chan; trace has $(collect(keys(trace.u_actual)))"))
        return copy(trace.u_actual[chan])
    end
    # COMMANDED and REPORTED inputs, alongside delivered. All three are
    # needed to see ACTUATOR ERROR from outside: commanded - actual is the
    # delivery discrepancy, and a caller that can only read `u:` cannot
    # compute it. Same reason the estimate and covariance are exposed below.
    for (pfx, fld, what) in (("uc:", trace.u_commanded, "commanded"),
                             ("ur:", trace.u_reported,  "reported"))
        if startswith(nm, pfx)
            chan = Symbol(nm[length(pfx)+1:end])
            fld === nothing && throw(ValidationError(:series,
                "trace has no $what input record"))
            haskey(fld, chan) || throw(ValidationError(:series,
                "no $what channel :$chan; trace has $(collect(keys(fld)))"))
            return copy(fld[chan])
        end
    end
    if startswith(nm, "x:")
        trace.x === nothing && throw(ValidationError(:series,
            "trace carries no true state (real data has none)"))
        trace.model === nothing && throw(ValidationError(:series,
            "trace carries no model, so state names are unknown"))
        sname = Symbol(nm[3:end])
        i = findfirst(==(sname), state_names(trace.model))
        i === nothing && throw(ValidationError(:series,
            "no state :$sname; model has $(state_names(trace.model))"))
        return copy(trace.x[i, :])
    end
    # ESTIMATED STATE. Without this the entire estimator side is invisible
    # to a foreign caller -- no estimation error, no reconstruction of an
    # estimate-vs-truth plot. For a package whose subject is state
    # estimation that is the one series it can least afford to withhold.
    if startswith(nm, "xh:")
        trace.x̂ === nothing && throw(ValidationError(:series,
            "trace carries no estimate (run had no estimator)"))
        trace.model === nothing && throw(ValidationError(:series,
            "trace carries no model, so state names are unknown"))
        sname = Symbol(nm[4:end])
        i = findfirst(==(sname), state_names(trace.model))
        i === nothing && throw(ValidationError(:series,
            "no state :$sname; model has $(state_names(trace.model))"))
        return copy(trace.x̂[i, :])
    end
    # PER-STATE VARIANCE, the diagonal of P at each tick. The full matrix is
    # not a "series"; the diagonal is what an uncertainty band is drawn
    # from, and is what a caller reconstructing a plot actually needs.
    # `igc_trace_covariance` returns the full matrix for one tick.
    if startswith(nm, "P:")
        trace.P === nothing && throw(ValidationError(:series,
            "trace carries no covariance (estimator records none, or none ran)"))
        trace.model === nothing && throw(ValidationError(:series,
            "trace carries no model, so state names are unknown"))
        sname = Symbol(nm[3:end])
        i = findfirst(==(sname), state_names(trace.model))
        i === nothing && throw(ValidationError(:series,
            "no state :$sname; model has $(state_names(trace.model))"))
        return [Float64(P[i, i]) for P in trace.P]
    end
    sym = Symbol(nm)
    haskey(trace.y, sym) || throw(ValidationError(:series,
        "no series \"$nm\"; trace has observables $(collect(keys(trace.y))), " *
        "plus \"t\", \"u:<ch>\", \"uc:<ch>\", \"ur:<ch>\", \"x:<state>\", " *
        "\"xh:<state>\" and \"P:<state>\""))
    return copy(trace.y[sym])
end

"""
    api_trace_series_names(trace) -> Vector{String}

Every name `api_trace_series` will accept for this trace. Introspection, so
a foreign caller can discover what a run produced instead of guessing.
"""
function api_trace_series_names(trace::SimulationTrace)
    out = ["t"]
    append!(out, String.(keys(trace.y)))
    trace.u_actual    === nothing || append!(out, ["u:"  * String(k) for k in keys(trace.u_actual)])
    trace.u_commanded === nothing || append!(out, ["uc:" * String(k) for k in keys(trace.u_commanded)])
    trace.u_reported  === nothing || append!(out, ["ur:" * String(k) for k in keys(trace.u_reported)])
    if trace.model !== nothing
        sn = state_names(trace.model)
        trace.x === nothing || append!(out, ["x:"  * String(s) for s in sn])
        trace.x̂ === nothing || append!(out, ["xh:" * String(s) for s in sn])
        trace.P === nothing || append!(out, ["P:"  * String(s) for s in sn])
    end
    return out
end

"""
    api_trace_metric(trace, name; target) -> Float64

One numeric metric by name. `api_metric_names(trace)` lists what is
available; the vocabulary is whatever `metrics_report` produces for this
trace's model and units, so it adapts rather than being hardcoded.
"""
function api_trace_metric(trace::SimulationTrace, name::AbstractString;
                           target::Union{Real,Nothing} = nothing)
    rep = metrics_report(trace; target = target)
    sym = Symbol(name)
    haskey(rep, sym) || throw(ValidationError(:metric,
        "no metric \"$name\"; available: $(sort([String(k) for (k,v) in rep if v isa Real]))"))
    v = rep[sym]
    v isa Real || throw(ValidationError(:metric,
        "\"$name\" is context, not a number (value: $v)"))
    return Float64(v)
end

"""    api_metric_names(trace) -> Vector{String}"""
api_metric_names(trace::SimulationTrace) =
    sort([String(k) for (k, v) in metrics_report(trace; target = nothing) if v isa Real])
