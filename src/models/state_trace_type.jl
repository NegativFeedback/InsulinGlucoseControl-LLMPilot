# src/models/state_trace_type.jl -- the TYPE, in the core.
#
# Split from state_trace.jl 2026-08-21. The struct and the dimension check
# need no ModelingToolkit; only the two functions that BUILD a trace from a
# compiled system do, and those stayed in ext/IGCSymbolicExt.jl.
#
# PARAMETERISED ON THE EQUATION TYPE. `eliminated_defs` holds Symbolics
# `Equation`s, which is the one thing here that would have dragged MTK into
# the core. `E` keeps the type information without naming the type: the
# extension instantiates ModelStateTrace{Equation}, and the core never has
# to know what an Equation is.
#
# The type lives here because a type defined in an extension is not
# reachable as `InsulinGlucoseControl.ModelStateTrace` -- which is exactly
# how the suite failed: `UndefVarError: ModelStateTrace not defined`.

"""
    ModelStateTrace{E}

State identity across `structural_simplify`: which states survived, which
were eliminated, and the equations recovering the eliminated ones.

Parameterised on the equation type so the core holds the type without naming
Symbolics' `Equation`; the symbolic extension instantiates
`ModelStateTrace{Equation}`.
"""
struct ModelStateTrace{E}
    pre_simplify_states::Vector{Symbol}
    post_simplify_states::Vector{Symbol}
    eliminated_states::Vector{Symbol}
    eliminated_defs::Dict{Symbol,E}
    n_states::Int
end

function assert_dimensionality(trace::ModelStateTrace, initial_state::AbstractVector, patient_id)
    length(initial_state) == trace.n_states || throw(DimensionMismatch(
        "patient $(patient_id): initial_state has $(length(initial_state)) entries, " *
        "but this model's traced post-simplification state count is $(trace.n_states) " *
        "($(trace.post_simplify_states)). Every patient sharing this model must match " *
        "its traced dimensionality exactly."))
    return nothing
end
