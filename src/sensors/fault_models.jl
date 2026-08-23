# src/sensors/fault_models.jl — sensor/actuator fault models.

""" NoFault — no fault, always reports/delivers. """
struct NoFault <: AbstractFaultModel end

""" DropoutFault — intermittent loss with probability dropout_prob. """
struct DropoutFault <: AbstractFaultModel
    dropout_prob::Float64

    # INNER CONSTRUCTOR, and it must be inner. This validation was written
    # as an OUTER `DropoutFault(p::Real)` and was therefore UNREACHABLE for
    # the commonest call form: Julia auto-generates an inner
    # `DropoutFault(::Float64)`, which is MORE SPECIFIC than `::Real` for a
    # float literal, so `DropoutFault(1.5)` bypassed the check and built a
    # fault with a 150% dropout probability. `DropoutFault(1)` — an Int —
    # did validate, so the bug was invisible to any test that passed an
    # integer. Found 2026-08-07 by a test asserting the bound was enforced.
    #
    # An inner constructor cannot be bypassed: defining one suppresses the
    # auto-generated pair entirely.
    function DropoutFault(dropout_prob::Real)
        0 <= dropout_prob <= 1 || throw(ArgumentError(
            "dropout_prob must be in [0,1], got $dropout_prob"))
        new(Float64(dropout_prob))
    end
end

""" DriftFault — slow bias at drift_rate per unit time. """
struct DriftFault <: AbstractFaultModel
    drift_rate::Float64
    reset_on_calibration::Bool
end

DriftFault(drift_rate::Real; reset_on_calibration::Bool = true) =
    DriftFault(Float64(drift_rate), reset_on_calibration)

""" DriftState — accumulated bias for DriftFault. """
struct DriftState
    accumulated_bias::Float64
end

DriftState() = DriftState(0.0)

""" apply_fault(fault,value,state,ctx) -> (value_or_nothing, new_state). """
apply_fault(::NoFault, value::Float64, state, ctx::TickContext) = (value, state)

apply_fault(f::DropoutFault, value::Float64, state, ctx::TickContext) =
    (rand(ctx.rng) < f.dropout_prob ? nothing : value, state)

function apply_fault(f::DriftFault, value::Float64, state::DriftState, ctx::TickContext)
    bias = state.accumulated_bias + f.drift_rate * ctx.dt
    return (value + bias, DriftState(bias))
end


""" TruncateFault — force signal to zero with probability. """
struct TruncateFault <: AbstractFaultModel
    probability::Float64
    function TruncateFault(; probability::Real = 1.0)
        0 <= probability <= 1 || throw(ArgumentError(
            "probability must be in [0, 1], got $probability"))
        new(Float64(probability))
    end
end
TruncateFault(p::Real) = TruncateFault(; probability = p)

""" OffsetFault — constant offset in signal units. """
struct OffsetFault <: AbstractFaultModel
    offset::Float64
    OffsetFault(offset::Real) = isfinite(offset) ?
        new(Float64(offset)) :
        throw(ArgumentError("offset must be finite, got $offset"))
end

# The taxonomy is deliberately signal-agnostic: `apply_fault` takes a bare
# value, so the same three faults apply to a sensor reading, an actuator's
# physical delivery, or any other scalar channel. That generality is the
# part worth having -- our faults were sensor-only until this.
apply_fault(f::TruncateFault, value::Float64, state, ctx::TickContext) =
    (rand(ctx.rng) < f.probability ? 0.0 : value, state)

apply_fault(f::OffsetFault, value::Float64, state, ctx::TickContext) =
    (value + f.offset, state)

""" initial_fault_state(f) — initial state for fault model. """
initial_fault_state(::NoFault) = nothing
initial_fault_state(::DropoutFault) = nothing
initial_fault_state(::DriftFault) = DriftState(0.0)
initial_fault_state(::TruncateFault) = nothing
initial_fault_state(::OffsetFault) = nothing
