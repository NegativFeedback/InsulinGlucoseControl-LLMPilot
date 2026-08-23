# src/control/design_bridge.jl
#
# Running a controller or estimator whose DESIGN model differs from the
# PLANT.
#
# The design/plant split and the three mismatches a bridge must close:
#   tex/main.tex [TEX:design-bridge]
#
# ═════════════════════════════════════════════════════════════════════════
# THE POINT OF THE CAPABILITY SPLIT, WHICH THIS FILE MAKES USABLE
#
# `is_simulator_capable` and `is_design_capable` are separate traits so that
# a model can be a CONTROLLER-DESIGN ARTIFACT without being a plausible
# ground truth. Bergman is the canonical case: too simple to be a plant,
# entirely reasonable as the internal model a controller predicts with.
# Design/plant mismatch is the realistic situation — a controller never has
# the patient's true physiology — and it is the situation this package is
# ultimately about.
#
# Controllers and estimators have always CONSTRUCTED on a design model:
# `NMPCController(baked_bergman(), 6, 5.0, 6.0)` works. What did not work
# was running one against a different plant, which failed with
#
#     KeyError: key :U_i_b not found
#
# because nothing reconciled the two models' vocabularies.
#
# ═════════════════════════════════════════════════════════════════════════
# THREE MISMATCHES, AND THE THIRD IS THE DANGEROUS ONE
#
#                    Hovorka    Bergman    UVA/Padova
#   control input    :U_i       :U_i_b     :U_i_u
#   disturbance      :D_g       :D_g_b     :D_g_u
#   glucose obs.     :G_t       :G         :G_u
#   GLUCOSE UNITS    mmol/L     mg/dL      mg/dL
#
# The first two produce a `KeyError` — loud, immediate, harmless. The third
# produces NOTHING: a Bergman-design controller with `target_glucose = 6.0`
# against an mmol/L plant is targeting 6.0 mg/dL, which is profound
# hypoglycaemia, delivered confidently. A bridge that mapped only names
# would be worse than no bridge, because it would make the silent failure
# reachable while looking like it had solved the problem.
#
# So unit conversion is not optional here and is not a keyword. It is
# applied on every crossing, in both directions, using the `UnitSystem` each
# model already declares.

"""
    DesignPlantBridge(design, plant; control, disturbance, observable)

Reconcile a controller's or estimator's DESIGN model with a different
PLANT: map channel and observable names, and convert glucose units on every
crossing.

Mappings are inferred from the two models' own metadata when they are
unambiguous — a single control input on each side maps to the other, and
`glucose_observable` gives the observable on each. Supply them explicitly
for multi-channel models, where inference would be a guess.

# WHAT CROSSES, AND IN WHICH DIRECTION

    plant -> design   a measurement: the design model's estimator or
                      controller reads a plant observable, converted into
                      the design model's units
    design -> plant   an input: the design model's control action, mapped
                      onto the plant's channel

# IT REFUSES RATHER THAN GUESSING

A missing mapping on a multi-channel model throws, naming the channels on
both sides. Silently pairing the first of each would produce a loop that
runs and is wrong, which is the failure this whole file exists to prevent.
"""
struct DesignPlantBridge{D<:AbstractModel, P<:AbstractModel}
    design::D
    plant::P
    control::Dict{Symbol,Symbol}       # design channel -> plant channel
    disturbance::Dict{Symbol,Symbol}   # design channel -> plant channel
    observable::Pair{Symbol,Symbol}    # design obs     => plant obs
    design_units::UnitSystem
    plant_units::UnitSystem
end

function DesignPlantBridge(design::AbstractModel, plant::AbstractModel;
                            control::Union{Nothing,AbstractDict} = nothing,
                            disturbance::Union{Nothing,AbstractDict} = nothing,
                            observable::Union{Nothing,Pair} = nothing)
    is_design_capable(design) || throw(ArgumentError(
        "$(nameof(typeof(design))) is not design-capable, so it cannot be a " *
        "controller's or estimator's internal model."))
    is_simulator_capable(plant) || throw(ArgumentError(
        "$(nameof(typeof(plant))) is not simulator-capable, so it cannot be " *
        "the plant. The design model is the one allowed to be simple."))

    ctrl = control === nothing ?
        _infer_map(control_input_names(design), control_input_names(plant), "control input") :
        Dict{Symbol,Symbol}(control)
    dist = disturbance === nothing ?
        _infer_map(disturbance_input_names(design), disturbance_input_names(plant),
                    "disturbance input") :
        Dict{Symbol,Symbol}(disturbance)
    # `Pair(::Pair)` is not a method, so the supplied pair is used as-is
    # after coercing its element types. Caught by the test that a bad
    # observable throws ArgumentError: it threw MethodError instead.
    obs = observable === nothing ?
        (glucose_observable(design) => glucose_observable(plant)) :
        (Symbol(first(observable)) => Symbol(last(observable)))

    obs[1] in observable_names(design) || throw(ArgumentError(
        "design model has no observable :$(obs[1]); it has $(observable_names(design))"))
    obs[2] in observable_names(plant) || throw(ArgumentError(
        "plant has no observable :$(obs[2]); it has $(observable_names(plant))"))

    return DesignPlantBridge(design, plant, ctrl, dist, obs,
                              unit_system(design), unit_system(plant))
end

"""
    _infer_map(from, to, what) -> Dict

Pair two channel lists when the pairing is unambiguous — i.e. exactly one
on each side. Anything else refuses, naming both lists.

SINGLE-CHANNEL INFERENCE IS SAFE; anything more is a guess. Two models with
two channels each could correspond either way round, and choosing by
position would silently swap insulin and glucagon on a dual-hormone model.
"""
function _infer_map(from::Vector{Symbol}, to::Vector{Symbol}, what::AbstractString)
    length(from) == length(to) == 1 && return Dict(from[1] => to[1])
    isempty(from) && isempty(to) && return Dict{Symbol,Symbol}()
    throw(ArgumentError(
        "cannot infer the $what mapping: design has $from, plant has $to. " *
        "Inference is only safe for a single channel on each side; pass the " *
        "mapping explicitly. Pairing by position would silently swap " *
        "channels on a multi-hormone model."))
end

"""
    to_design(bridge, value; kind = :glucose) -> Float64

A plant-side value in the DESIGN model's units. Used for measurements
flowing into an estimator or controller built on the design model.
"""
to_design(b::DesignPlantBridge, value::Real; kind::Symbol = :glucose, dt = nothing) =
    convert_value(b.plant_units, b.design_units, value; kind = kind, dt = dt)

"""
    to_plant(bridge, value; kind = :insulin) -> Float64

A design-side value in the PLANT's units. Used for control actions flowing
out to the actuator.
"""
to_plant(b::DesignPlantBridge, value::Real; kind::Symbol = :insulin, dt = nothing) =
    convert_value(b.design_units, b.plant_units, value; kind = kind, dt = dt)

"""
    bridge_reading(bridge, y::SensorReading) -> SensorReading

Translate a plant-side sensor reading into the design model's vocabulary:
the observable is renamed and its value converted.

Channels the bridge does not map are DROPPED rather than passed through
unconverted — a value in the wrong units under a name the design model
happens to recognise is the exact silent failure this file exists to
prevent.
"""
function bridge_reading(b::DesignPlantBridge, y::SensorReading)
    d_obs, p_obs = b.observable
    vals = Dict{Symbol,Float64}()
    haskey(y.values, p_obs) &&
        (vals[d_obs] = to_design(b, y.values[p_obs]; kind = :glucose))
    fresh = p_obs in y.fresh ? [d_obs] : Symbol[]
    dropped = p_obs in y.dropped ? [d_obs] : Symbol[]
    return SensorReading(vals, fresh, dropped)
end

"""
    bridge_command(bridge, u::Real, dt) -> Dict{Symbol,Float64}

Translate a design-side control action into the plant's channel and units,
as the `Dict` the actuator expects.

`dt` is threaded through because an insulin conversion between a quantity
and a rate needs it; it is unused when both sides are rates, and passing it
always is cheaper than making the caller reason about when it matters.
"""
function bridge_command(b::DesignPlantBridge, u::Real, dt::Real)
    isempty(b.control) && throw(ArgumentError(
        "bridge has no control mapping, so a command cannot be routed"))
    d_ch = first(keys(b.control))
    return Dict(b.control[d_ch] => to_plant(b, u; kind = :insulin, dt = dt))
end

"""
    bridge_summary(bridge) -> String

Human-readable description of what the bridge maps and converts. Intended
for a run's report: an experiment using a design/plant pair should say so,
and should say which units were crossed.
"""
function bridge_summary(b::DesignPlantBridge)
    gd, gp = unit_label(b.design_units.glucose), unit_label(b.plant_units.glucose)
    conv = gd == gp ? "no glucose conversion" : "glucose $gp -> $gd inbound, $gd -> $gp outbound"
    return string(nameof(typeof(b.design)), " (design, ", gd, ") over ",
                  nameof(typeof(b.plant)), " (plant, ", gp, "); ",
                  "control ", b.control, ", observable ", b.observable, "; ", conv)
end

# ─────────────────────────────────────────────────────────────────────────
# Presenting a design-space component to a plant-space loop

"""
    BridgedController(bridge, inner)

Wrap a controller built on a DESIGN model so it can be dropped into a loop
running a different PLANT.

# WHY A WRAPPER AND NOT A BRIDGED `simulate`

The alternative was a second simulation loop that knew about bridges. That
would have duplicated the backbone — the one piece of this package
everything else is written against — and left two loops to keep in step.

A wrapper needs none of that: it presents a plant-space interface, converts
at its own boundary, and the existing `simulate` runs unchanged. It is the
same shape as `OffsetFreeController` and `RunToRunController`, which also
wrap a controller and adjust what crosses.

The consequence worth stating: a bridged controller IS a controller.
Everything that composes with a controller — the run-to-run outer loop, the
offset-free wrapper, the batch runner, the tuner — composes with this one
without knowing a bridge exists.
"""
struct BridgedController{B<:DesignPlantBridge, C<:AbstractController} <: AbstractController
    bridge::B
    inner::C
end

"""State passthrough: the inner controller's own state, unchanged."""
struct BridgedControllerState{S}
    inner::S
end

initial_state(c::BridgedController) = BridgedControllerState(initial_state(c.inner))

# The loop asks what this controller regulates and gets the PLANT's name for
# it, because that is the vocabulary the loop speaks.
controller_observable(c::BridgedController) = c.bridge.observable[2]

function step_control(c::BridgedController, state::BridgedControllerState,
                       est::AbstractEstimator, x, x̂::Vector{Float64},
                       y, ctx::TickContext)
    # IN: the plant's reading, renamed and converted into design units.
    y_d = y isa SensorReading ? bridge_reading(c.bridge, y) : y
    # x̂ is left ALONE. It is already in the design model's state space,
    # because the estimator paired with this controller is a design-space
    # estimator — see BridgedEstimator. Converting it here would convert
    # twice.
    u_d, inner = step_control(c.inner, state.inner, est, x, x̂, y_d, ctx)
    # OUT: the design model's action, in the plant's units.
    u_p = to_plant(c.bridge, u_d; kind = :insulin, dt = ctx.dt)
    return u_p, BridgedControllerState(inner)
end

"""
    BridgedEstimator(bridge, inner)

Wrap an estimator built on a DESIGN model so it can consume PLANT-side
measurements.

The estimate it returns is in the DESIGN model's state space, which is what
a design-space controller expects and is why the two are wrapped
separately rather than as one object: the state vectors genuinely differ in
length and meaning, and pretending otherwise would be the same error as
pretending the units match.
"""
struct BridgedEstimator{B<:DesignPlantBridge, E<:AbstractEstimator} <: AbstractEstimator
    bridge::B
    inner::E
    # THE INITIAL BELIEF, IN DESIGN-MODEL STATE SPACE.
    #
    # It has to live here because it CANNOT BE DERIVED from the plant's
    # initial state: the two models have different state vectors of
    # different lengths meaning different things. Hovorka's ten states do
    # not map onto Bergman's three.
    #
    # The batch runner and the tuner construct estimator states themselves
    # and pass the PLANT's x0. A bridged estimator must ignore it and use
    # this instead. Without that, every batch evaluation failed on a
    # dimension mismatch and the tuner returned `failure_penalty` for every
    # candidate -- reporting convergence at its starting point, which is a
    # recorded recurring defect in this codebase and was exactly what
    # happened here.
    x0_design::Vector{Float64}
end
BridgedEstimator(bridge::DesignPlantBridge, inner::AbstractEstimator) =
    BridgedEstimator(bridge, inner, nominal_state(bridge.design))

estimator_model(e::BridgedEstimator) = e.bridge.design

function step_estimator(e::BridgedEstimator, state, u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    y_d = bridge_reading(e.bridge, y)
    # The reported input arrives on the PLANT's channel and must be renamed
    # and converted before a design-space filter can use it: a filter fed
    # mU/min under a channel name it does not recognise silently sees zero
    # input, and would attribute all the resulting glucose motion to
    # process noise.
    u_d = Dict{Symbol,Float64}()
    for (d_ch, p_ch) in e.bridge.control
        haskey(u_reported, p_ch) || continue
        u_d[d_ch] = to_design(e.bridge, u_reported[p_ch]; kind = :insulin, dt = ctx.dt)
    end
    return step_estimator(e.inner, state, u_d, y_d, ctx)
end

# THE MODEL ACCESSOR IS PART OF THE WRAPPER CONTRACT, and omitting it is
# not a compile error — it is an `ArgumentError` deep inside the batch
# runner saying it cannot build a covariance. `component_model` is how the
# runner and the tuner ask "what state space does this thing work in?", and
# for both wrappers the answer is the DESIGN model: that is where the
# estimate lives and where `state_scales` must come from.
#
# Found by tuning a bridged controller, which failed with "BatchRun needs
# an initial covariance P0" — a message that is accurate and says nothing
# about the actual cause. Anything wrapping a controller or estimator here
# must define this.
component_model(c::BridgedController) = c.bridge.design
component_model(e::BridgedEstimator)  = e.bridge.design

# `initial_state` likewise: the batch runner constructs estimator states
# for itself, and a wrapper that does not forward this is unusable there
# even though it works fine in a hand-written loop. The state belongs to
# the INNER estimator — the wrapper adds no state of its own, only
# translation.
# The plant-side `x0` handed in by the batch runner is DISCARDED, and that
# is the point: it is in the wrong state space. `P0` is kept, because it
# was built from `component_model(e)`, which is the design model.
initial_state(e::BridgedEstimator, ::Vector{Float64}, P0::Matrix{Float64}; kwargs...) =
    initial_state(e.inner, e.x0_design, P0; kwargs...)
initial_state(e::BridgedEstimator) = initial_state(e.inner)
