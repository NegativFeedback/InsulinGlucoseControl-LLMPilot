# src/disturbances/disturbance_channels.jl
#
# The mechanism that makes disturbance_models/ (gut_compartments.jl,
# exercise_model.jl) usable WITHOUT touching a base model's own
# equations: a DisturbanceChannel runs in PARALLEL to the base plant
# model and writes its output directly into a user-specified state,
# bypassing the base model's own structural input pathway entirely.
#
# Concrete example: Hovorka's built-in path is
#     D_g -> G1 -> G2 -> U_g -> Q1
# A more sophisticated external gut model, wrapped as a channel targeting
# `:Q1` directly, means the meal signal never touches D_g/G1/G2/U_g at
# all for that simulation run — the channel's own (possibly
# multi-compartment) internal dynamics run independently, and only its
# final output value reaches the base model, at the one state the user
# designated.
#
# Model-agnostic and NOT part of any model's own equations: which state
# receives the write is a per-channel construction-time argument (target
# state passed to `simulate` alongside — or via — a Vector of channels),
# validated against `state_names(model)` at construction, the same
# pattern `SensorModel`/`ActuatorModel` use for their own targets.

"""
    DisturbanceChannel{C}

    config       :: C      — whatever the channel wraps: a simple signal
                             (MealSignal/ExerciseSignal from
                             disturbance_signals.jl) or a full standalone
                             sub-model with its own internal dynamics (a
                             more sophisticated gut/exercise model)
    target_state :: Symbol — which state of the BASE model receives the
                             write; validated against `state_names(model)`
                             at construction

`C` is deliberately left generic (not constrained to `AbstractModel` or
`AbstractDisturbanceSignal`) since a channel's own internal dynamics — if
it's a full sub-model rather than a bare signal — haven't been designed
yet; whatever that turns out to be should still fit through this same
`(config, target_state)` shape.
"""
struct DisturbanceChannel{C}
    config::C
    target_state::Symbol
end

function DisturbanceChannel(model::AbstractModel, config::C, target_state::Symbol) where {C}
    target_state in state_names(model) || throw(ArgumentError(
        "target_state $(target_state) is not in state_names(model) — either a typo, " *
        "or that state was eliminated by structural_simplify and is not a true ODE state."))
    DisturbanceChannel{C}(config, target_state)
end

"""
    DisturbanceChannelState

internal_state half of the contract — whatever dynamic memory the
channel's own config needs between ticks (e.g. a full parallel gut
sub-model's own compartment states, if it has any). Parameterized over
`M` rather than annotated `::Any` — same fix applied to `SensorState`/
`ActuatorState`. `Nothing` (a concrete type) is a valid instantiation for
a bare signal with no memory of its own (e.g. a pure function of `t`).
"""
struct DisturbanceChannelState{M}
    memory::M
end

# step_disturbance(channel::DisturbanceChannel, state::DisturbanceChannelState, t)
#     -> (value::Float64, new_state::DisturbanceChannelState)
# STUB — see the docstring on step_disturbance in InsulinGlucoseControl.jl
# for the additive-vs-override question this depends on, not yet decided.
