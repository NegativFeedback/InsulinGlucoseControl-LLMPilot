# src/disturbances/exogenous_profile.jl
#
# Driver signals for SENSOR error that are not plant states.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS IS SEPARATE FROM `DisturbanceProfile`
#
# `DisturbanceProfile` carries what happens to the PATIENT — meals,
# exercise — and feeds the plant's own disturbance inputs. This carries
# what happens to the SENSOR — temperature, compression from lying on the
# site, motion — and feeds `ExogenousCoupledError`. They are different
# things that happen to different objects, and merging them would give
# every existing `DisturbanceProfile` construction site a field it does not
# use while blurring the distinction the coupling type exists to express.
#
# The three-layer disturbance pipeline (event log -> signal -> model-
# specific translation) is deliberately untouched.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTED AS DEAD CODE UNTIL 2026-08-07
#
# `ExogenousCoupledError` and `apply_coupling` were written, exported and
# documented, and `measure` already threaded an `exogenous` argument. But
# `simulate` passed `NamedTuple()` — an empty one — at the only call site,
# so the coupling function received nothing and the whole path was
# unreachable in a real run. The type looked available and was not.

"""
    ExogenousSignal

One named driver, sampled by linear interpolation between knots.

    name   :: Symbol
    times  :: Vector{Float64}   — minutes, ascending
    values :: Vector{Float64}

Linear interpolation rather than zero-order hold because these are
physical quantities that vary continuously — temperature does not step.
Outside the knot range the endpoint value is held, so a signal defined for
part of a run is constant elsewhere rather than extrapolating to nonsense.
"""
struct ExogenousSignal
    name::Symbol
    times::Vector{Float64}
    values::Vector{Float64}
    function ExogenousSignal(name::Symbol, times::AbstractVector{<:Real},
                              values::AbstractVector{<:Real})
        length(times) == length(values) || throw(DimensionMismatch(
            "$(length(times)) times but $(length(values)) values for :$name"))
        isempty(times) && throw(ArgumentError("signal :$name has no knots"))
        issorted(times) || throw(ArgumentError("times for :$name must be ascending"))
        new(name, collect(Float64, times), collect(Float64, values))
    end
end

"""Constant signal — one knot, held everywhere."""
ExogenousSignal(name::Symbol, value::Real) =
    ExogenousSignal(name, [0.0], [Float64(value)])

"""
    signal_value(s::ExogenousSignal, t) -> Float64

Interpolated value at `t`, endpoint-held outside the knot range.
"""
function signal_value(s::ExogenousSignal, t::Real)
    tf = Float64(t)
    tf <= s.times[1]   && return s.values[1]
    tf >= s.times[end] && return s.values[end]
    i = searchsortedlast(s.times, tf)
    t0, t1 = s.times[i], s.times[i+1]
    v0, v1 = s.values[i], s.values[i+1]
    t1 == t0 && return v0
    return v0 + (v1 - v0) * (tf - t0) / (t1 - t0)
end

"""
    ExogenousProfile(signals...)

Named driver signals for a run. Passed to `simulate` alongside the
`DisturbanceProfile`; `measure` evaluates it each tick and hands the
result to `apply_coupling`.

An empty profile is the default and reproduces the previous behaviour
exactly, since `ExogenousCoupledError` was already receiving nothing.
"""
struct ExogenousProfile
    signals::Dict{Symbol,ExogenousSignal}
end
ExogenousProfile() = ExogenousProfile(Dict{Symbol,ExogenousSignal}())
ExogenousProfile(sigs::ExogenousSignal...) =
    ExogenousProfile(Dict(s.name => s for s in sigs))

"""
    exogenous_values(p::ExogenousProfile, t) -> NamedTuple

All driver values at `t`, in the shape `coupling_fn` expects.

A NamedTuple rather than a Dict because `coupling_fn` is written by the
caller as `ex -> f(ex.temperature)`, and property access reads better than
indexing for something that is conceptually a record of named quantities.
"""
function exogenous_values(p::ExogenousProfile, t::Real)
    isempty(p.signals) && return NamedTuple()
    ks = Tuple(sort!(collect(keys(p.signals))))
    return NamedTuple{ks}(Tuple(signal_value(p.signals[k], t) for k in ks))
end

"""
    validate_exogenous(sensor::SensorModel, p::ExogenousProfile)

Check that every driver a sensor's couplings DECLARE is actually supplied.

A coupling naming `:temperature` against a profile that has no such signal
would otherwise fail inside `coupling_fn` with an `UndefPropertyError` from
deep in the measurement path, at simulation time, for every tick. Checking
up front names the missing signal and the channel that wanted it.
"""
function validate_exogenous(sensor::SensorModel, p::ExogenousProfile)
    for (sym, cfg) in sensor.configs
        cfg.coupling isa ExogenousCoupledError || continue
        for v in cfg.coupling.exogenous_vars
            haskey(p.signals, v) || throw(ArgumentError(
                "sensor channel :$sym declares exogenous driver :$v, but the " *
                "ExogenousProfile supplies $(sort(collect(keys(p.signals)))). " *
                "Add an ExogenousSignal(:$v, ...) or drop it from the coupling."))
        end
    end
    return nothing
end
