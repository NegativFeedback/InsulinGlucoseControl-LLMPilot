module InsulinGlucoseControl

using LinearAlgebra, Unitful, Random
using Dates   # OhioT1DM timestamps — see patients/ohiot1dm_io.jl
# NO OrdinaryDiffEq HERE. ODEProblem/remake/solve/Tsit5 live in the solver
# extension (ext/IGCSolverExt.jl); the core integrates with the fixed-step
# RK4Integrator so the compiled library carries no solver stack.
# Ensemble algorithm types come from SciMLBase and are NOT re-exported by
# OrdinaryDiffEq in the current SciML package split. Imported explicitly
# because the failure mode is invisible at precompile time: they appear
# only as DEFAULT ARGUMENT VALUES (`ensemble_alg = EnsembleSerial()`),
# which are evaluated per call, so the package precompiles cleanly and
# then throws UndefVarError on the first simulate().
using SciMLBase: EnsembleSerial, EnsembleThreads, EnsembleProblem
using Optim, ForwardDiff  # NMPC single-shooting solve — see control/nmpc.jl
import LBFGSB            # box-constrained solver; see MPC_SOLVERS in control/mpc_common.jl

# DELIBERATELY NOT DEPENDENCIES AT ALL.
#
#   ControlSystems — REMOVED from [deps] 2026-08-04, flagged by
#   Aqua.test_stale_deps. It had been declared for "planned but unwritten"
#   linear design work while the code actively avoided it: `baked_model.jl`
#   names `linearize_model` specifically to dodge the collision with
#   `ControlSystems.linearize`. A declared-but-never-loaded dep costs every
#   installer a resolve and precompile of the whole control-systems stack,
#   which matters on a machine where memory is the binding constraint. Add
#   it back next to the `using` that needs it, not before.
#   CSV, DataFrames — NOT dependencies. patients/ohiot1dm_io.jl parses the
#   XML directly, and simulation/ope.jl duck-types column access
#   (propertynames/getproperty), which DataFrame, NamedTuple and CSV.File
#   all satisfy, so a DataFrames pipeline works without the dep.
#   Distributions   — richer noise/patient-population sampling
# None are used anywhere in src/ (verified by grep and by Aqua), and
# `using` them imports a large number of names for no benefit: it slows
# load and creates avoidable collision risk. ControlSystems in particular
# occupies a lot of control-theory namespace that overlaps this package's
# own metric names (`overshoot`, `rise_time`, `settling_time`). Add the
# `using` back next to the code that actually needs it.

# ─────────────────────────────────────────────────────────────────────────
# Unified information-flow contract
#
# Every model, estimator, controller, and sensor follows the SAME calling
# shape, split into four pieces instead of two:
#
#     config          — fixed, reusable across ticks/patients
#                        (gains, σ, patient_params, sample_period, ...)
#     internal_state  — whatever dynamic memory THIS instance needs
#                        between calls — explicit, never hidden inside
#                        `config`. Stateless components use `Nothing`.
#     input           — the information flowing in this tick (x, y, x̂, u, t)
#     output          — what flows out
#
#     (output, new_internal_state) = step(config, internal_state, input, t)
#
# This is what makes sensor sample-and-hold "a consequence, not a special
# case": a SensorModel's internal_state carries (last_sample_time,
# last_value, noise_process_state); if the tick falls between samples it
# just returns the stored last_value and passes internal_state through
# unchanged — the backbone never needs to know about sampling periods.
# The same shape covers APID's integral/derivative accumulators and
# ColoredNoise's autoregressive error state. Stateless and stateful
# variants of the same category are drop-in replacements for each other
# precisely because the SIGNATURE never changes shape — only whether
# internal_state is Nothing or something real.
#
# "Use fixed datatypes wherever possible" is satisfied per-component, not
# globally: each category gets its own concrete internal_state type
# (APIDState, SensorState, ...) rather than a shared generic container —
# the INTERFACE is uniform, the DATA doesn't have to be.
#
# There's a third, even-more-fixed tier above config for models
# specifically: model-STRUCTURAL data (e.g. ModelStateTrace — see
# models/state_trace.jl) that's shared across every patient using that
# model and never varies per patient or per tick, unlike patient_params
# (fixed per simulation run, varies per patient) or internal_state
# (varies per tick).
# ─────────────────────────────────────────────────────────────────────────

"""
    AbstractModel

Supertype for glucose-insulin plant models (Hovorka, Bergman, UVA/Padova).
A concrete model is expected to be callable as `model(x, u_actual, d, t)`
returning `ẋ` — note `u_actual`, the PHYSICALLY delivered input, never a
controller's raw commanded output and never the actuator's REPORTED
value either; the plant reacts to physical truth, not to what was
commanded or to what a pump merely reports delivering (see
`AbstractEstimator`/`ActuatorModel` for the full actual-vs-reported
split) — and to expose enough symbolic/state metadata that a
`SensorModel` can be constructed against it WITHOUT the sensor
architecture hardcoding state names or indices. See
`src/models/hovorka.jl` for the reference case (an MTK ODESystem, where
states are named symbolic variables) and `state_names(::AbstractModel)`
below.

A model also splits its structural inputs into two disjoint sets, via
`control_input_names`/`disturbance_input_names` (concrete per model —
see hovorka.jl): CONTROL inputs are what `ActuatorModel` validates channel
configs against (actuatable, e.g. Hovorka's `U_i`); DISTURBANCE inputs are
not actuator-mediated at all (e.g. Hovorka's `D_g`, a meal) and belong to
a `DisturbanceProfile`/disturbance signal instead (see src/disturbances/
and src/models/disturbance_models/).
"""
abstract type AbstractModel end

"""
    state_names(m::AbstractModel) -> Vector{Symbol}

The model's true state variables, by symbol — the generic accessor every
sensor/actuator/disturbance-channel validation is built against (never a
hardcoded index or count). Concrete per model — see `hovorka.jl`, which
returns `m.trace.post_simplify_states` (the post-`structural_simplify`
state vector; any state eliminated as algebraic is absent, which is the
"unless the model demands it" exception to never hardcoding
observability). This function had been referenced from other docstrings
without ever being declared here — a real gap caught in review, not a
deliberate stub; fixed by this declaration matching
`control_input_names`/`disturbance_input_names`'s treatment below.
"""
function state_names end

"""
    control_input_names(m::AbstractModel) -> Vector{Symbol}

Which of a model's structural inputs are controller-actuated channels,
validated against by `ActuatorModel`. Concrete per model — see
`hovorka.jl` for Hovorka's `[:U_i]`.
"""
function control_input_names end

"""
    disturbance_input_names(m::AbstractModel) -> Vector{Symbol}

Which of a model's structural inputs are disturbances rather than
actuator-mediated control channels (e.g. Hovorka's meal input `D_g`).
Concrete per model.
"""
function disturbance_input_names end

"""
    is_simulator_capable(m::AbstractModel) -> Bool
    is_design_capable(m::AbstractModel) -> Bool

CAPABILITY TRAITS, not a type hierarchy. A model can hold BOTH roles at
once — Hovorka is expected to be usable as ground truth (highest
achievable physiological fidelity, identifiability not required) AND as
a controller/estimator's internal belief model (a role it may in fact
suit better, if it's already a simplification relative to full patient
physiology). An earlier draft made these disjoint abstract supertypes
(`SimulatorModel <: AbstractModel`, `DesignModel <: AbstractModel`),
which was wrong on two counts: it forced exclusivity when a model can
legitimately serve both roles, and Julia doesn't let one concrete type
subtype two abstract types anyway. Traits (ordinary dispatched functions)
are the correct tool here, mirroring how `assert_dimensionality` already
validates at construction time rather than encoding everything in a type
signature.

Default (no method defined for a given model type): both `false` — a
model must explicitly declare what it can do; silently assuming
"probably fine either way" is exactly the kind of decision that
shouldn't be made without you. See `hovorka.jl` for a concrete example
declaring both `true`.

Estimators require `is_design_capable(model)` at construction (an
INCLUSIVE OR against simulator-capability — dual-role models pass, a
model that is ONLY simulator-capable does not); see
`src/estimation/estimator_common.jl`. A controller/OED tool with its own
internal model (NMPC, `FIMTracker`) is expected to check the same trait
once implemented.
"""
is_simulator_capable(::AbstractModel) = false

"""
    is_design_capable(m::AbstractModel) -> Bool

Whether `m` may serve as a controller's or estimator's internal model. See
`is_simulator_capable` above for the full rationale — the two traits are
independent, and a model may declare both.

Asserted by `validate_qr_dims` at estimator construction and by the MPC
constructors, so a simulator-only model cannot silently be used as a
prediction model.
"""
is_design_capable(::AbstractModel) = false

"""
    AbstractEstimator

Supertype for state estimators: EKF, UKF, ParticleFilter, FIE, MHE.
NOTE: Fisher Information is NOT an estimator (see oed_fim.jl under
dual_control/) — it's an experiment-design tool used to select which
probing signals go into the dual-control waveform library, and has no
place in this hierarchy.

Input contract: an estimator consumes `u_reported` — what the actuator
REPORTS delivering (`ActuatorModel`'s `report_actuation` output; see
actuators/actuator_model.jl) — together with sensor feedback `y`. It
NEVER consumes `u_actual` (the physical ground truth the model itself
reacts to) or `u_commanded` (the controller's raw output) directly: a
real estimator, running in a real system, only ever has access to what
its own hardware/firmware reports, never to physical ground truth. (This
corrects an earlier looser `u_delivered` framing — "delivered" conflated
two genuinely distinct values; `u_actual` feeds the model, `u_reported`
feeds the estimator.) See `step_estimator` below for the exact signature.

Output contract: an estimator produces `x̂`, a state estimate that is a
GENERAL output of the tick — not owned by, or scoped to, any one
controller. Whichever controller is active may use `x̂` (per
`step_control`'s dispatch), but so may DualController's internal FIM
tracker, logging, or batch analysis. `x̂` is produced once per tick by
`step_estimator` and handed to whoever wants it, not computed inside
controller dispatch.

Tuning: every concrete estimator config carries Q (process noise
covariance) and R (measurement noise covariance), dimensioned against the
paired model/sensor via `validate_qr_dims`
(src/estimation/estimator_common.jl) — Q is n_states × n_states from
`state_names(model)`, R is n_sensed × n_sensed from however many states
the paired `SensorModel` actually senses (a subset of the model's states,
in general). Beyond Q/R, each estimator TYPE has its own structural
parameter, dimensioned/validated the same way: particle count for
`ParticleFilterConfig`, chunk size for `FIEConfig`, horizon length for
`MHEConfig`. The `model` field of every estimator config is typed
`M<:AbstractModel` broadly (NOT constrained to a disjoint subtype —
Julia can't express "either role, or both" as a type bound anyway), but
`validate_qr_dims` asserts `is_design_capable(model)` at construction —
an estimator is always reasoning over something design-capable, whether
that's a dedicated reduced model or a dual-role model like Hovorka.
"""
abstract type AbstractEstimator end

"""
    AbstractController

Supertype for control laws: APIDController, NMPCController,
TubeMPCController, sMPCController, and (as a distinct category)
DualController. A controller acts on EITHER a raw sensor measurement `y`
(naive control) OR an estimator's belief `x̂` (controller/estimator pair)
— see `step_control` dispatch below for exactly which one it receives
and why. `x̂` itself is NOT computed by controller dispatch — it's
produced once per tick by `step_estimator` (see `AbstractEstimator`) as a
general output, and simply handed to whichever controller wants it.
"""
abstract type AbstractController end

"""
    AbstractNoiseModel

Supertype for sensor error statistics: white/Gaussian, correlated/colored
(e.g. AR(1)), etc. Lives in src/sensors/noise_models.jl.
"""
abstract type AbstractNoiseModel end

"""
    AbstractStateCoupling

Supertype describing WHETHER and HOW a sensor's error is coupled to
something: nothing (uncoupled), the true state value itself
(state-correlated error), or an unmodeled exogenous driver (ambient
temperature, humidity) that is NOT part of the plant model's state vector.
Lives in src/sensors/sensor_model.jl.
"""
abstract type AbstractStateCoupling end

"""
    AbstractFaultModel

Supertype for sensor fault modes.

`NoFault`, `DropoutFault` and `DriftFault` are implemented and WIRED into
`measure` (2026-08-07) — this docstring previously said only `NoFault`
existed, which was true when written and stale for a day afterwards.
A dropout holds the previous value, is omitted from `fresh`, and is
recorded in `SensorReading.dropped`; drift accumulates a bias through
`DriftState`. Calibration error is still absent: `DriftFault` carries a
`reset_on_calibration` flag that marks intent only, because no calibration
EVENT mechanism exists and when calibration occurs is a scenario-design
question rather than a modelling one.
"""
abstract type AbstractFaultModel end

"""
    Patient

Pure data — no behavior. Holds per-individual model parameters and initial
condition; does NOT own a constructed model instance (models stay
stateless/reusable across a batch of patients) and does NOT own a
disturbance profile (kept as a separate struct so synthetic and
OhioT1DM-sourced patients share the same shape).

    id            :: String
    model_params  :: P<:NamedTuple  — parameterized rather than a bare NamedTuple
                                      annotation, for the same reason as
                                      HovorkaModel.patient_params (see hovorka.jl)
    initial_state :: Vector{Float64}
    source        :: Symbol   # :ohiot1dm or :synthetic

## `id` was `Union{String,Symbol}` until 2026-08-04

The old rationale was that "a 2-way `Union` field is handled efficiently
by Julia's union-splitting optimization". True, but it answers a question
nobody was asking: the Julia manual's objection to unions of unrelated
types (Style Guide §38.6, "often a sign that some design could be
cleaner") is about design clarity, not speed.

The union bought nothing. EVERY use of `id` in `src/` interpolates it into
a message — `check_patient_params`' warning and
`assert_dimensionality`'s error. It is never a `Dict` key, never
dispatched on, and no code anywhere branches on which member it holds. The
only thing the union encoded was that some callers typed a colon and some
did not.

Worse, it duplicated information. If the two members had meant anything, it
would have been "synthetic" vs "from a file" — and that is exactly what
`source` already says explicitly. The same fact in two places, once
declared and once implicit in a type, is the smell §38.6 points at.

NOT parameterized as `Patient{I,P}`. The manual recommends parameters for a
field whose type genuinely varies, and `id`'s does not — a type parameter
no method dispatches on complicates every signature mentioning `Patient`
and buys nothing for a field that is only ever rendered as text.
`model_params` stays parameterized because ITS type is load-bearing.

Callers are unaffected: the outer constructor below accepts `Symbol` and
`AbstractString` alike, so `Patient(:smoke, ...)` still works. This follows
the pattern `MealSignal` already uses — concrete fields, permissive outer
constructor.
"""
struct Patient{P<:NamedTuple}
    id::String
    model_params::P
    initial_state::Vector{Float64}
    source::Symbol
end

"""
    Patient(id, model_params, initial_state, source) -> Patient

Normalizing constructor. `id` may be a `Symbol` or any `AbstractString`;
`String(::Symbol)` is exact and lossless, so `:ope` and `"ope"` produce
identical patients. `initial_state` may be any real vector and is
collected to `Vector{Float64}`.
"""
Patient(id::Union{AbstractString,Symbol}, model_params::P,
        initial_state::AbstractVector{<:Real}, source::Symbol) where {P<:NamedTuple} =
    Patient{P}(String(id), model_params, collect(Float64, initial_state), source)

# ─────────────────────────────────────────────────────────────────────────
# Generic simulation entry point
#
# ARCHITECTURAL DECISION (open for discussion): `estimator` is an optional
# kwarg, defaulting to `nothing`. Multiple dispatch on `step_control`'s
# (controller, estimator) argument pair — not an if/else — decides whether
# the controller acts on raw sensor output `y` (naive) or the estimator's
# corrected belief `x̂` (paired). DualController ignores the `estimator`
# kwarg entirely since it carries its own internal estimator as a field.
# ─────────────────────────────────────────────────────────────────────────

"""
    TickContext{F,R<:AbstractRNG}

Everything about the CURRENT INTERVAL that every per-tick function needs,
bundled into one argument instead of appended one-at-a-time to five
different signatures.

    t          :: Float64        — START of the interval this call covers
    dt         :: Float64        — interval length
    d_forecast :: F              — closure `time -> disturbance rate`
    rng        :: R              — seedable RNG, so runs are reproducible

WHY THIS EXISTS: the originally documented signatures
(`step_estimator(est, state, u_reported, y, t)`,
`step_control(c, state, est, x, x̂, y, t)`) turned out not to carry enough
information to implement anything real — a UKF can't propagate sigma
points without `dt`, and an MPC can't roll a horizon without a
disturbance forecast. Appending arguments per-implementation caused the
"unified contract" to fragment: UKF grew to 7 args, NMPC to 8, and the
four remaining estimator stubs still documented the un-implementable
5-arg form. Bundling into `TickContext` means a future estimator or
controller never forces another signature change, and fixes two other
problems for free:

  - **Disturbance lag.** `t` is the interval START, so an estimator
    predicting across `[t_prev, t_prev+dt]` receives a context with
    `t = t_prev` and gets the disturbance that actually acted over that
    interval via `d_forecast(ctx.t)`. Previously the insulin input was
    correctly lagged but the meal input was not — a silent one-tick
    misattribution right where meal onset stresses the estimator most.
  - **Reproducibility.** `rng` travels with the context, so
    `sample_noise` no longer draws from the global RNG and two runs with
    the same seed produce identical traces.
  - **Execution policy.** `ensemble_alg` (a SciML `EnsembleAlgorithm`)
    travels the same way, so whether sigma-point and particle propagation
    runs serially or threaded is a property of the RUN rather than of the
    estimator's configuration. Two runs of an identical `UKFConfig` can
    differ in threading, which is what makes the nesting guard in
    `ParallelismPolicy` enforceable.
"""
struct TickContext{F,R<:AbstractRNG,E}
    t::Float64
    dt::Float64
    d_forecast::F
    rng::R
    ensemble_alg::E
end

TickContext(t::Real, dt::Real, d_forecast; rng::AbstractRNG = Random.default_rng(),
            ensemble_alg = EnsembleSerial()) =
    TickContext(Float64(t), Float64(dt), d_forecast, rng, ensemble_alg)

"""
    simulate(model, controller, controller_state, sensor, actuator,
             estimator, estimator_state, patient, disturbance_profile,
             tspan, dt; rng=Random.default_rng(), label="simulation")
        -> SimulationTrace

Generic simulation loop. See `src/simulation/backbone.jl` for the
implementation, the resolved tick ordering, and what remains scoped out
(`DisturbanceChannel`, naive control, multi-channel actuation).
"""
function simulate end

"""
    step_control(controller, controller_state, estimator, x, x̂, y, ctx::TickContext)
        -> (u, new_controller_state)

Dispatch point deciding what information a controller acts on, following
the unified (config, internal_state, input, ctx) -> (output, new_state)
contract — `controller` is config, `controller_state` is internal_state
(`Nothing` for stateless controllers, e.g. `APIDState` for APID):

- naive control — NO estimator (`estimator === nothing`). Acts on raw
  sensor measurement `y` only — i.e. only states with an actual sensor,
  uncorrected. Never touches true state `x`; `x` exists in this signature
  only because the dispatch needs to distinguish itself from the paired
  case, not because naive control may read it.

- controller/estimator pair — acts on the estimator's corrected belief
  `x̂`, which may include states not directly measured by `y`.

- DualController overrides this to ignore the external estimator/x̂
  entirely and act on `y` plus its own internal estimator/FIM tracker.

Concrete methods live alongside their respective controller definitions.
"""
function step_control end

"""
    advance(model::AbstractModel, x, u_actual, d, t, dt) -> x_next

NEW GENERIC FUNCTION (added during MVP implementation, not part of the
original design discussion): advances the true state by one control tick
`[t, t+dt]` given zero-order-hold `u_actual`/disturbance values held
constant over the interval. Distinct from the `model(x, u_actual, d, t)
-> ẋ` functor contract `AbstractModel`'s docstring describes (a raw
derivative) — `advance` is the actual per-tick integration primitive
`simulate()`, UKF sigma-point propagation, and NMPC's rollout all use.
For an MTK-based model this is naturally implemented via `remake`+`solve`
on a cached template `ODEProblem` (see `models/hovorka.jl`) rather than
manually integrating a bare derivative function. See `HovorkaModel`'s
implementation and its docstring for why this function exists.
"""
function advance end

"""
    advance(model, x, u::Real, d::Real, t, dt) -> x_next

SINGLE-CHANNEL CONVENIENCE FORM. Forwards to the vector method with
one-element inputs, after checking the model actually has exactly one
control and one disturbance input.

This exists so call sites that predate the vector contract keep working and
so interactive use stays terse. It is NOT the contract — the vector form is.
The assertion is what stops it being silently wrong on a multi-input model:
without it, `advance(m, x, 0.02, 0.0, t, dt)` on a two-channel model would
have to guess which channel `0.02` meant.
"""
function advance(model::AbstractModel, x::AbstractVector{<:Real}, u::Real, d::Real,
                  t::Real, dt::Real)
    nc = length(control_input_names(model))
    nd = length(disturbance_input_names(model))
    (nc == 1 && nd == 1) || throw(ArgumentError(
        "scalar advance() is single-channel only, but $(typeof(model)) has $nc control " *
        "input(s) $(control_input_names(model)) and $nd disturbance input(s) " *
        "$(disturbance_input_names(model)). Pass vectors ordered per those lists."))
    return advance(model, x, Float64[u], Float64[d], t, dt)
end

"""
    input_vector(names, values::AbstractDict) -> Vector{Float64}

Collects a name-keyed input mapping into the positional order `names`
demands — normally `control_input_names(model)` or
`disturbance_input_names(model)`.

The ordering discipline mirrors the one already used for states: values
travel positionally for speed, and every conversion between named and
positional goes through the model's own name list rather than a literal. A
missing key is an error rather than a zero, since silently defaulting an
un-driven channel to zero is indistinguishable from a wiring mistake.
"""
function input_vector(names::AbstractVector{Symbol}, values::AbstractDict{Symbol,<:Real})
    out = Vector{Float64}(undef, length(names))
    @inbounds for (i, s) in pairs(names)
        haskey(values, s) || throw(KeyError(s))
        out[i] = Float64(values[s])
    end
    return out
end

"""
    nonnegative_states(m::AbstractModel) -> Vector{Symbol}

Which of a model's states are physically incapable of being negative —
masses, concentrations, depot contents. Default is EMPTY, meaning "this
model declares nothing", so no model is silently assumed to have a domain
it never stated.

Consumed by `check_state_domain`, which `advance` calls on its result. See
that function for why the check exists at all.
"""
nonnegative_states(::AbstractModel) = Symbol[]

"""
    component_model(c) -> Union{AbstractModel,Nothing}

The internal model a controller or estimator predicts with, or `nothing`
for one that holds none (APID's naive dispatch reads the sensor directly).

EXTENSIBLE BY DISPATCH, not by field name. The `hasproperty` form this
replaced worked only for components that happened to spell the field
`model`: a third-party controller storing its design model as
`design_model` or `internal` silently reported `nothing` and lost the
model-consistency check, with no error to trace. The generic fallback
below returns `nothing` for anything that does not opt in, and any type —
including one this package never sees — opts in with a one-line method:

    InsulinGlucoseControl.component_model(c::MyController) = c.design_model

The `.model` convenience method is kept because every component in this
package does use that name, so the common case stays zero-boilerplate.
"""
component_model(::Any) = nothing
component_model(c::Union{AbstractController,AbstractEstimator}) =
    hasproperty(c, :model) ? getproperty(c, :model) : nothing

"""
    source_model(m) -> AbstractModel

The model a `LinearizedModel` was derived FROM, or `m` itself otherwise.

Needed because a linearization is a different object from its source but
describes the same plant, and a consistency check that ignored that would
flag every legitimate linear-controller pairing.
"""
source_model(m::AbstractModel) = m

"""
    check_model_consistency(plant, controller, estimator, policy)

Whether the controller's and estimator's internal models agree with each
other and with the plant. `policy` is `:off` (default), `:warn` or
`:error`.

## Why this is OPTIONAL rather than enforced

A plant/design-model mismatch is not a bug here — it is the normal
condition for this project. Dual control exists because the internal model's
state is uncertain, and comparing a controller against a deliberately
imperfect internal model is a legitimate experiment. Enforcing agreement
would forbid the thing being studied.

But an UNINTENDED mismatch is invisible and does real damage: the sweep
paired `NMPCController` (nonlinear model) with `KalmanConfig` (a
linearization of it) and reported the row alongside `NMPC + UKF` as though
only the filter had changed, when the filter AND its model had. That is a
confounded comparison presented as a controlled one.

So: off by default, available when a run is meant to be controlled.
Comparison is by CONCRETE MODEL TYPE. Two `BakedModel`s of Hovorka agree
even as separate instances; a `LinearizedModel` of that same plant does NOT,
because it is a different representation of the dynamics — which is exactly
the difference that made the `NMPC + KF` sweep row a confounded comparison.
The message distinguishes "different representation of the same plant" from
"different model entirely", since those warrant different responses.
"""
function check_model_consistency(plant::AbstractModel, controller, estimator,
                                  policy::Symbol = :off)
    policy === :off && return nothing
    policy in (:off, :warn, :error) || throw(ArgumentError(
        "model_consistency must be :off, :warn or :error; got :$policy"))

    # Compare the ACTUAL type, not the resolved source. A LinearizedModel of
    # the plant shares its source but is a different REPRESENTATION of the
    # dynamics, and that difference is precisely what confounded the sweep:
    # `NMPC + KF` ran a nonlinear controller against a linearized estimator
    # and was reported beside `NMPC + UKF` as though only the filter changed.
    # Resolving through `source_model` here would call that pair consistent
    # and defeat the purpose. The source is used only to enrich the message.
    entries = Tuple{String,Any,Any}[]
    for (role, comp) in (("controller", controller), ("estimator", estimator))
        m = component_model(comp)
        m === nothing && continue
        push!(entries, (role, typeof(m), typeof(source_model(m))))
    end
    isempty(entries) && return nothing

    plant_t = typeof(plant)
    bad = [(r, t, st) for (r, t, st) in entries if t !== plant_t]
    isempty(bad) && return nothing

    detail = join(map(bad) do (r, t, st)
        st === plant_t ? "$r uses $(nameof(t)), a different REPRESENTATION of the same plant" :
                         "$r uses $(nameof(t)), a different model entirely"
    end, "; ")

    msg = "model mismatch: plant is $(nameof(plant_t)), but $detail. This may be " *
          "deliberate — predicting with a different model than the plant is the normal " *
          "condition for dual control — but a comparison across configurations is not " *
          "controlled unless the mismatch is held fixed. Pass model_consistency = :off " *
          "to silence."
    policy === :error ? throw(ArgumentError(msg)) : @warn msg
    return nothing
end

"""
    state_scales(m::AbstractModel) -> Dict{Symbol,Float64}

Order-of-magnitude physiological size of each state, in that state's own
units. Empty by default — a model must declare its scales rather than have
a guess made for it.

## Why this is a first-class accessor rather than a per-model constant

A covariance is only meaningful RELATIVE to the size of what it describes.
Hovorka's states span five orders of magnitude (`Q1` ~ 1e2 mmol, `x1` ~ 1e-3
min⁻¹), so an isotropic `P₀ = I` asserts 1% uncertainty about one and 1000x
the value itself about another. The UKF turns `P` into state vectors it
evaluates the model at, so that is not a cosmetic mis-statement: it probes
`x1` about 3000x outside its physical range, and the resulting garbage
destroys the covariance. See `scaled_covariance`.

Declared in `MODEL_REGISTRY`, emitted into the baked artifact, and reachable
through this accessor on BOTH model paths — the live symbolic one and the
generated one — so nothing has to know which it is holding.
"""
state_scales(::AbstractModel) = Dict{Symbol,Float64}()

"""
    glucose_units(m::AbstractModel) -> Symbol

`:mmoll` or `:mgdl`. Declared per model in `MODEL_REGISTRY`.

NOT a labelling convenience. The consensus TIR band (3.9-10.0 vs 70-180),
the GMI regression, and the Kovatchev risk transform are each defined for
ONE unit system, so a metric evaluated against the wrong one returns a
plausible number that is wrong — the worst failure mode available. Metrics
that care resolve this from the trace's model rather than assuming.

Defaults to `:mmoll` only because every model in the registry that predates
this accessor was mmol/L; a new model must declare its own.
"""
glucose_units(::AbstractModel) = :mmoll

"""
    scaled_covariance(model, fraction) -> Matrix{Float64}

Diagonal covariance expressing `fraction` RELATIVE uncertainty in every
state: `diag((fraction · scale)²)`, ordered per `state_names(model)`.

`fraction = 0.1` means "10% unsure about each state", which is a statement
that survives a change of units and of model. Ordering comes from
`state_names` rather than being written out positionally, so this cannot
silently transpose.

Errors rather than defaulting if the model declares no scales: silently
falling back to an identity matrix is precisely the failure this exists to
prevent.
"""
function scaled_covariance(model::AbstractModel, fraction::Real)
    sc = state_scales(model)
    isempty(sc) && throw(ArgumentError(
        "model $(typeof(model)) declares no state_scales, so a scaled covariance cannot be " *
        "built. Add them to its MODEL_REGISTRY entry and regenerate. Refusing to fall back " *
        "to an identity matrix: an unscaled covariance is what makes a UKF diverge."))
    names = state_names(model)
    s = map(names) do n
        haskey(sc, n) || throw(ArgumentError("no state_scale for :$n on $(typeof(model))"))
        sc[n]
    end
    return Matrix(LinearAlgebra.Diagonal((Float64(fraction) .* s) .^ 2))
end

"""
    check_state_domain(model, x, t; atol = 1e-8) -> x

Validates a TRUE PLANT state vector and throws a `DomainError` naming the
offending state, rather than letting a non-physical vector travel on.

WHY THIS EXISTS. Under an aggressive controller the Hovorka state `Q1`
(accessible glucose mass) can be driven through zero and go negative;
nothing noticed. The vector then reached the UKF, which propagated sigma
points from it, lost positive-definiteness of the covariance, and died in a
Cholesky factorization inside `step_estimator` — several layers and one
component away from the cause, with an error message naming neither `Q1`
nor the controller.

WHERE IT IS CALLED, AND WHY NOT IN `advance`. This is called by `simulate`
on the true state only. Putting it inside `advance` was tried first and was
wrong, because `advance` serves two semantically different roles that the
rest of the architecture does not distinguish:

  1. propagating the TRUE state — a non-physical result is a real error;
  2. propagating a HYPOTHETICAL state — UKF sigma points, MPC rollouts.

A sigma point at `x1 = -3.16` is not "the state went negative", it is the
filter expressing uncertainty: with `α = 1`, `κ = 0`, `n = 10` and `P₀ = I`
the points sit at `x̂ ± √10` per coordinate, so any state starting at zero
has a negative sigma point on tick one. Likewise an MPC rollout that leaves
the domain should SCORE BADLY, not raise through the optimizer's gradient
evaluation. Checking inside `advance` broke both.

That distinction is worth noting on its own: the model's validity domain and
the estimator's uncertainty representation are in genuine tension, and a UKF
has no way to respect a hard state constraint. This is concrete support for
the note in FEATURES.md that MHE is the dual-control-endgame estimator
BECAUSE it handles constraints on estimated states.

`atol` exists because a strict `< 0` test on adaptive-solver output is too
brittle to be useful: the first run of this check rejected
`G2 = -2.05e-10`, which is integration round-off, not a physical violation.
Only a violation exceeding `atol` counts.

## Two tiers, with DIFFERENT severity — and why

  * `isfinite` is checked for EVERY model and ALWAYS throws. NaN/Inf is not
    a state any component can use; letting it through only moves the failure
    somewhere less informative.
  * Non-negativity is checked only for states a model declares via
    `nonnegative_states`, and its severity is set by `on_violation`, default
    `:warn`.

Non-negativity WARNS rather than throws because of a decision about model
fidelity (2026-08-01): Hovorka's `EGP0*BW*(1 - x3)` term is unbounded as
published — once `x3 > 1`, which happens at `I_t ≈ 19.2 mU/L` with
`S_IE = 0.052`, endogenous glucose production becomes a glucose SINK, and
since it is the only term in `D(Q1)` not proportional to `Q1` it is the only
one that can push `Q1` through zero. That is being reproduced FAITHFULLY, not
corrected — a realistic model would carry a glycogen state, and that would be
a separate extended model rather than an edit to this one.

So a negative `Q1` here is not a bug to be caught; it is the published model
leaving the region where its results mean anything. Throwing would make the
faithful model unrunnable. Warning marks the boundary — which is exactly the
information you want before quoting a number from a trajectory — while
leaving the run to continue.

`on_violation`:
  * `:warn`   — warn ONCE per run and continue (default)
  * `:error`  — throw `DomainError`; use when a run must not leave the domain
  * `:ignore` — skip the non-negativity check entirely

The warning fires once, not once per tick, and says so: a trajectory that
leaves the physical domain essentially never returns, so the first crossing
is the whole message. (This is deliberately unlike a `maxlog` on a repeating
condition, which hides a RATE — see the note in src/control/mpc_common.jl.)

This validates rather than repairs — it never clamps. Clamping would silently
change the trajectory and turn a faithful model into a modified one without
saying so.
"""
function check_state_domain(model::AbstractModel, x::AbstractVector{<:Real}, t::Real;
                             atol::Real = 1e-8, on_violation::Symbol = :warn)
    names = state_names(model)
    @inbounds for i in eachindex(x)
        isfinite(x[i]) || throw(DomainError(x[i],
            "state $(get(names, i, i)) is $(x[i]) at t = $t. A non-finite state means the " *
            "integration diverged or hit a singularity; the vector is not usable and is " *
            "rejected here rather than passed to an estimator or controller."))
    end
    on_violation === :ignore && return x
    on_violation in (:warn, :error) || throw(ArgumentError(
        "on_violation must be :warn, :error or :ignore, got :$on_violation"))

    neg = nonnegative_states(model)
    isempty(neg) && return x
    @inbounds for i in eachindex(x)
        s = get(names, i, nothing)
        (s === nothing || !(s in neg) || x[i] >= -atol) && continue

        msg = "state $s = $(x[i]) at t = $t, but $s is declared non-negative by " *
              "nonnegative_states($(typeof(model))), and the violation exceeds atol = " *
              "$atol so it is not integration round-off. The trajectory has left the " *
              "region where this model's results are physically meaningful. For Hovorka " *
              "this is EXPECTED under sustained high insulin — its EGP term is unbounded " *
              "as published and is reproduced faithfully — so it is reported, not " *
              "corrected. Values from here on should not be quoted."
        if on_violation === :error
            throw(DomainError(x[i], msg))
        else
            @warn msg maxlog = 1 _id = :igc_state_domain state = s value = x[i] time = t
            return x   # one report per run; the condition persists by nature
        end
    end
    return x
end

"""
    propagate_ensemble(model, states, u_actual, d, t, dt; ensemble_alg = EnsembleSerial())
        -> Vector{Vector{Float64}}

Advances MANY initial states through the same interval under the same
input, returning one propagated state per input state.

This is exactly the shape SciML's `EnsembleProblem` exists for — identical
problem, varied initial condition — and it is where the UKF's sigma points
and the particle filter's cloud actually live. Building one problem and
varying `u0` across trajectories also amortizes the parameter-map
construction that `advance` repeats on every single call.

NOT used for batch runs across patients. A closed-loop simulation is a
tick loop with control and estimation interleaved between short solves —
it is not an `ODEProblem`, and forcing it into `EnsembleProblem` would be
cargo-culting the abstraction. Batch-level parallelism is plain threading;
see `ParallelismPolicy`.

The default falls back to repeated `advance` calls, so a model that
implements only `advance` still works, just without the amortization.
"""
function propagate_ensemble end

propagate_ensemble(model::AbstractModel, states::Vector{Vector{Float64}},
                   u_actual::AbstractVector{<:Real}, d::AbstractVector{<:Real},
                   t::Real, dt::Real; ensemble_alg = EnsembleSerial()) =
    [advance(model, x, u_actual, d, t, dt) for x in states]

# Single-channel convenience, matching `advance`'s shim.
propagate_ensemble(model::AbstractModel, states::Vector{Vector{Float64}},
                   u_actual::Real, d::Real, t::Real, dt::Real;
                   ensemble_alg = EnsembleSerial()) =
    propagate_ensemble(model, states, Float64[u_actual], Float64[d], t, dt;
                       ensemble_alg = ensemble_alg)

"""
    observable_names(m::AbstractModel) -> Vector{Symbol}

NEW GENERIC FUNCTION (added during MVP implementation): true states
(`state_names`) PLUS any variable eliminated by `structural_simplify` as
algebraic but symbolically recoverable (a model's `trace.eliminated_defs`,
if it has one) — e.g. Hovorka's `G_t = Q1/VG`. `SensorModel`'s
construction-time validation uses THIS, not `state_names`, because a
sensor may measure a derived quantity (a concentration) rather than a
literal integrated state (a mass) — but `state_names` itself must stay
exactly the true state vector, since estimator Q-matrix sizing
(`validate_qr_dims`) depends on its length. Default falls back to
`state_names` (no eliminated variables recoverable) for any model that
doesn't override this.
"""
function observable_names end

"""
    observable_value(model::AbstractModel, sym::Symbol, x) -> Float64

NEW GENERIC FUNCTION (added alongside `observable_names` during MVP
implementation): resolves the true numeric value of an observable
(either a literal true state, or an eliminated-but-recoverable variable
like Hovorka's `G_t`) from the current state vector `x`. `measure` uses
this to get the value a sensor's noise/coupling then gets applied to.
"""
function observable_value end

"""
    measure(sensor, sensor_states, model, x, ctx::TickContext, exogenous)
        -> (y, new_sensor_states)

Maps true state `x` to a `SensorReading`, applying each configured state's
sampling period, noise model, and (optional) state- or exogenous-coupled
error. Sample-and-hold lives entirely inside `SensorState` — the
simulation loop calls this every tick and never inspects a sample period
itself. Noise draws use `ctx.rng`, so runs are reproducible.

The returned `SensorReading` carries `values` (sample-and-hold output,
always fully populated, so controllers and logging are unaffected) AND
`fresh` (which states produced a NEW sample this tick, in `sensed_names`
order). Staleness was previously invisible to callers by construction,
which meant every estimator re-ran its measurement update against held
values whenever `sample_period > dt` — repeatedly conditioning on one
observation as though it were independent. `fresh` is what lets
`step_estimator` run predict-only instead. See src/sensors/sensor_model.jl.
"""
function measure end

"""
    deliver(actuator, actuator_states, u_commanded, ctx::TickContext) -> (u_actual, new_actuator_states)

Maps a controller's raw commanded output to what is PHYSICALLY delivered,
per channel — the delivery-side mirror of `measure`. Feeds the plant
model's dynamics. STUB — see src/actuators/actuator_model.jl for the
config structs; identity passthrough is the only behavior once wired up,
since delivery_fn/delivery_fault bodies aren't implemented yet.
"""
function deliver end

"""
    report_actuation(actuator, actuator_states, u_actual, ctx::TickContext) -> (u_reported, new_actuator_states)

Maps physically-delivered input to what the actuator/pump REPORTS
delivering, per channel — feeds `step_estimator`, mirroring how `measure`
maps true state `x` to sensor report `y`. STUB — see
src/actuators/actuator_model.jl; identity passthrough (u_reported ==
u_actual) is the only behavior once wired up, since reporting_noise/
reporting_coupling bodies aren't implemented yet.
"""
function report_actuation end

"""
    step_estimator(estimator, estimator_state, u_reported, y, ctx::TickContext)
        -> (x̂, new_estimator_state)

Produces `x̂` from `u_reported` — what the actuator REPORTS delivering
(`report_actuation`'s output), never `u_actual` (physical ground truth,
which feeds the model) or `u_commanded` (the controller's raw output) —
together with sensor feedback `y`. `x̂` is a general tick output — not
scoped to any one controller; whichever controller is active may consume
it via `step_control`'s dispatch, but so may DualController's internal
FIM tracker, logging, or batch analysis. Only UKF has a real body so far;
EKF/ParticleFilter/FIE/MHE remain stubs (their Q/R and per-type CONFIG is
implemented — see each estimator file).

RESOLVED — the predict step covers the PREVIOUS interval. `ctx.t` is that
interval's START, and `u_reported` is what was actually applied across
it, so `ctx.d_forecast(ctx.t)` yields the disturbance that acted over the
same interval. Insulin and meal inputs are therefore consistently lagged;
an earlier version lagged insulin correctly but read the meal rate at the
NEXT interval's start, misattributing meal onset by one tick.

Full tick ordering: `measure` at `t` -> `step_estimator` predicts across
`[t−dt, t]` (using the previous `u_reported`) and updates with the fresh
`y` -> `step_control` computes `u_commanded` from that `x̂` ->
`deliver` produces `u_actual` -> `report_actuation` produces
`u_reported`, stored for the next tick -> `u_actual` advances true state
`x` across `[t, t+dt]`.
"""
function step_estimator end

"""
    belief_mean(estimator_state) -> Vector{Float64}

Extracts an estimator state's point estimate, so `simulate` doesn't have
to reach into a concrete field. WHY THIS EXISTS: `simulate` previously
read `estimator_state.x̂` directly, which only `UKFState`/`EKFState` have
— `ParticleFilterState` holds `particles`/`weights`, and `FIEState`/
`MHEState` hold input/measurement histories. The signature claimed
`AbstractEstimator` genericity the body didn't have. Each estimator state
type now supplies its own method instead.
"""
function belief_mean end

"""
    step_disturbance(channel::DisturbanceChannel, channel_state, t) -> (value, new_channel_state)

A disturbance channel is a PARALLEL process — potentially a full
standalone sub-model with its own internal dynamics (e.g. a more
sophisticated gut-absorption model than Hovorka's built-in G1/G2) —
that runs alongside the base plant model and writes its output directly
into a user-specified state of the base model, bypassing the base
model's own structural input pathway entirely (e.g. writing straight
into `Q1` instead of going through Hovorka's `D_g` -> `G1` -> `G2` ->
`U_g` chain). See `src/disturbances/disturbance_channels.jl` for
`DisturbanceChannel`. Model-agnostic: which state receives the write is
specified per-channel at construction (validated against
`state_names(model)`, mirroring `SensorModel`/`ActuatorModel`), not
baked into any model's own equations — usable with Hovorka or any other
model without the model needing a disturbance hook.

STUB — not yet implemented. NOT YET DECIDED, flagging rather than
guessing: whether a channel's `value` is ADDED to the target state's
derivative (a forcing term, alongside whatever the base model's own
dynamics compute for that state) or DIRECTLY OVERRIDES the target
state's value at that tick (replacing whatever the base model computed).
This is a real semantic difference — additive composes with the base
model's own dynamics for that state, override replaces them outright —
and changes what "bypassing the built-in gut model" actually means
mechanically. See open questions in README.
"""
function step_disturbance end

# NOTE: HovorkaModel / BergmanModel / UVAPadovaModel are NOT exported --
# they are defined in ext/IGCSymbolicExt.jl and a core export would name
# something that does not exist without ModelingToolkit (Aqua flags it as
# an undefined export). Use `symbolic_model(:hovorka, params)`.
export AbstractModel, is_simulator_capable, is_design_capable,
       state_names, control_input_names, disturbance_input_names,
       observable_names, observable_value, advance,
       nonnegative_states, state_scales, scaled_covariance, check_state_domain,
       glucose_units, to_mgdl, to_mmoll,
       component_model, controller_observable, glucose_observable,
       glucose_state, check_basal_scale, insulin_units, insulin_unit,
       MealUnit, MmolGlucose, MgGlucose, meal_unit, meal_units, meal_amount,
       GLUCOSE_MOLAR_MASS,
       PmolPerKgPerMin, PMOL_PER_MILLIUNIT,
       glucose_target_band, GLUCOSE_TARGET_BAND_MMOL,
       glucose_target, GLUCOSE_TARGET_MMOL,
       # Composable MPC (control/composable_mpc.jl)
       # Composable horizon estimation (estimation/composable_mhe.jl)
       # Registry-driven API (api/registry.jl)
       api_simulate, api_trace_series, api_trace_series_names,
       api_trace_metric, api_metric_names,
       APIParam, APIEntry, API_REGISTRY, register_api!, api_kinds, api_names,
       api_entry, api_params, api_construct,
       HorizonEstimator, HorizonEstimatorState,
       AbstractWindowPolicy, FixedHorizon, FullInformation, trim_window!,
       AbstractArrivalCost, FixedArrival, FilteringArrival, SmoothingArrival,
       arrival_weight, propagate_arrival, arrival_matrix,
       AbstractStateConstraint, Unconstrained, NonnegativeStates,
       BoxConstraint, constraint_bounds,
       MPCController, MPCState, AbstractPrediction, NominalPrediction,
       ScenarioPrediction, ScheduledPrediction, predict_trajectories,
       prepare_prediction!,
       AbstractPathCost, NoPathCost, TightenedBand, path_cost,
       AbstractTerminalCost, NoTerminal, QuadraticTerminal, add_terminal,
       AUDIENCE, audience, audience_summary,
       TruncateFault, OffsetFault,
       GlucoseUnit, MmolPerL, MgPerDl, InsulinUnit, MilliUnitsPerMin,
       UnitsPerMin, InternationalUnits, UnitSystem, unit_system, glucose_unit,
       unit_symbol, unit_label, convert_value, same_units,
       DesignPlantBridge, to_design, to_plant, bridge_reading, bridge_command,
       bridge_summary, BridgedController, BridgedControllerState,
       BridgedEstimator,
       AbstractMissingModel, VisentinCircadianModel, RoyParkerExerciseModel,
       JacobsExerciseModel, DeichmannExerciseModel, KanderianMVPModel,
       UVAPadovaFullModel, OpenAPSController, missing_model_error,
       AbstractRunToRunLaw, IntegralRunToRun, DailySummary, update_settings,
       RunToRunController, RunToRunState, settings, rebuild_inner,
       TwinReplayResult, twin_and_replay, synthetic_datasets, tier_rank,
       MCMCTwinning, log_prior, log_likelihood, log_posterior, gelman_rubin,
       effective_sample_size,
       AbstractMissingArchitecture, SlidingModeController, FuzzyLogicController, HInfinityController, ReinforcementLearningController,
       ParticleMCMC, GymEnvironment, DigitalTwinReplay,
       PublishedVirtualCohort,
       AbstractIOBModel, LinearIOB, ExponentialIOB, BiexponentialIOB,
       iob_fraction, iob, current_iob,
       MealAnnouncement, AnnouncementProfile, announced_carbs,
       BasalBolusController, BasalBolusState, default_therapy,
       tuned_or, tuned_qr,
       AbstractDisturbanceModel, OutputDisturbance, InputDisturbance,
       OffsetFreeController, OffsetFreeState, disturbance_rank_ok,
       retarget, retarget_controller,
       source_model, check_model_consistency,
       # input_vector is part of the generic-input contract: anyone writing an
       # estimator or controller against control_input_names needs it to turn a
       # name-keyed actuation dict into the positional vector `advance` wants.
       input_vector,
       AbstractEstimator, AbstractController, AbstractNoiseModel,
       AbstractStateCoupling, AbstractFaultModel, Patient, simulate,
       OhioRecord, parse_ohio_xml, parse_ohio_timestamp, parse_attributes,
       ohio_glucose_series, ohio_meals, ohio_trace, ohio_patient,
       ohio_insulin_series, ohio_time_origin,
       load_ohio_patient, validate_ohio_record,
       OHIO_2018_PATIENTS, OHIO_2020_PATIENTS, OHIO_KNOWN_BLOCKS,
       AbstractCohortGenerator, ParameterSpec, sample_parameter, sample_params,
       HovorkaWilinskaCohort, default_hovorka_specs,
       BootstrapCohort, CopulaCohort, DallaManCohort,
       is_admissible, generate_cohort, cohort_summary,
       step_control, measure, deliver, report_actuation, step_estimator,
       step_disturbance, TickContext, belief_mean, sample_noise,
       ascii_field_aliases, resolve_ascii_kwarg, propagate_ensemble,
       ParallelismPolicy, SerialExecution, BatchParallel, InnerParallel,
       ensemble_algorithm,
       apply_coupling, sensed_names, channel_names, var_symbol,
       # models
       ModelStateTrace, trace_states, assert_dimensionality,
       build_patient_problem, effective_patient_params, check_patient_params,
       # sensors
       NoNoise, GaussianNoise, ColoredNoise, ColoredNoiseState,
       apply_delivery, initial_delivery_state, RateLimitedDelivery, RateLimitState,
       TransportDelayDelivery, TransportDelayState,
       ExogenousSignal, ExogenousProfile, signal_value, exogenous_values,
       validate_exogenous,
       DropoutFault, DriftFault, DriftState, apply_fault, initial_fault_state,
       has_dropout,
       initial_noise_state, initial_sensor_states,
       Uncoupled, StateCorrelatedError, ExogenousCoupledError,
       ModelSpec, MODEL_REGISTRY, registry_model, registry_state_names, bakeable,

       LinearMPCController, LinearMPCState, operating_points, MPC_SOLVERS,
       ProbeWaveform, WaveformLibrary, random_waveform_library,
       # signal_design.jl — input design for STATE estimation (Phi_0 = I),
       # as distinct from oed_fim.jl's parameter design (S_0 = 0).
       AbstractProbeSignal, render, probe_params, with_params,
       MultisineSignal, schroeder_phases, log_frequency_grid,
       model_time_constants, PRBSSignal, ChirpSignal, PulseTrainSignal,
       SignalConstraints, sample_signal,
       state_transition_rollout, state_information, target_information,
       e_optimality, t_optimality, unobservability_index,
       ProbeDesign, probe_objective, design_probe, information_report,
       designed_waveform_library,
       ProbeSpec, default_probe_spec,
       signal_library, signal_libraries_available,
       passthrough_waveform, library_options, probe_amplitude,
       PASSTHROUGH_LABEL, InformationValue, information_reward,
       output_deviation_cost, select_probe,
       AbstractProbeReward, ProbeContext, probe_reward,
       ValueOfInformationReward, FisherInformationReward,
       sensitivity_rollout, fisher_information, d_optimality, a_optimality,
       DualController, DualControlState, probe_summary,
       LinearizedModel, OperatingPoint, build_linearization, select_point,
       default_operating_points, glucose_operating_points, equilibrium_basal,
       nominal_state, nearest_scaled_point,
       continuous_rhs,
       KalmanConfig, KalmanState,
       GainSchedule, scheduled_point, schedule_indices, SCHEDULE_MODES,
       blend_weights, blended_affine, discretize_affine, scheduled_dynamics,
       equilibrium_residual, is_equilibrium, find_equilibrium, equilibrium_report,
       MODEL_FIDELITIES, fidelity,
       BakedModel, BakedIntegrator, SolverIntegrator, RK4Integrator,
       baked_hovorka, baked_bergman, baked_uva_padova,
       baked_models_available, BAKED_ARTIFACT_DIR,
       param_vector, linearize_model, parameter_jacobian, discrete_jacobian,
       ValidationError, validate_state_vector, validate_timestep,
       validate_insulin_rate, validate_disturbance_rate, validate_horizon,
       validate_covariance, validate_model_capability,
       api_advance, api_observable, api_linearize, api_discrete_jacobian,
       api_parameter_jacobian, api_state_names, api_observable_names,
       StateSensorConfig, SensorModel, SensorState, SensorReading,
       has_fresh, fresh_indices,
       # actuators
       ChannelActuatorConfig, ActuatorModel, ActuatorState,
       IdentityDelivery, QuantizedDelivery,
       # fault models (shared by sensors and actuators)
       NoFault,
       # disturbances
       AbstractDisturbanceSignal, MealSignal, ExerciseSignal, disturbance_rate,
       DisturbanceChannel, DisturbanceChannelState,
       DisturbanceProfile, meal_rate,
       # estimation
       validate_qr_dims, assert_design_capable,
       numerical_jacobian, measurement_map, sample_process_noise,
       gaussian_loglik, systematic_resample,
       EKFConfig, EKFState, UKFConfig, UKFState,
       AugmentedEKFConfig, AugmentedEKFState, augmented_for_offset_free, belief_disturbance,
       ParticleFilterConfig, ParticleFilterState,
       FIEConfig, FIEState, MHEConfig, MHEState,
       # control
       APIDController, APIDState,
       AbstractAdaptationLaw, NoAdaptation, MITRuleAdaptation, adapt_gains,
       LyapunovAdaptation, ZoneGainScheduling, ExtremumSeekingAdaptation, NMPCController, NMPCState,
       LQRController, LQRState, ZoneMPCController, ZoneMPCState,
       TubeMPCController, TubeMPCState, SMPCController, SMPCState,
       identity_scenario, rollout_states, solve_box_mpc, warm_start,
       tracking_stage_cost,
       AbstractStageCost, QuadraticTracking, AsymmetricQuadratic, ZoneCost,
       RiskSpaceCost,
       # dual control
       DualController,
       # simulation
       SimulationTrace, BatchRun, run_batch, successful_traces, failed_runs,
       TunedEntry, TUNED_DEFAULTS, tuned_defaults, register_tuned!, tuned_summary,
       model_key,
       aggregate_metrics, evaluate_config, initial_state, compare_controllers,
       # Off-policy evaluation / control counterfactual (simulation/ope.jl)
       # System identification (sysid/) — STUB: no fitting algorithm implemented
       AbstractSysIDMethod, SysIDProblem, SysIDResult, identify,
       IdentifiabilityReport, identifiability, parameter_names,
       # Structural analysis (analysis/) — reachability, observability,
       # identifiability. Every method carries its citation; see
       # ANALYSIS_REFERENCES and docs/src/refs.bib.
       RankAnalysis, ANALYSIS_REFERENCES, analysis_reference, numerical_rank,
       spectral_gap, scale_vector,
       input_jacobian, controllability_matrix, observability_matrix, is_hurwitz,
       controllability_gramian, observability_gramian, finite_horizon_gramian,
       pbh_analysis, staircase_subspace, reachability, lie_bracket, accessibility,
       measurement_jacobian, observability, lie_derivatives, lie_observability,
       MAX_RELIABLE_LIE_ORDER, empirical_observability_gramian,
       symbolic_lie_observability, MAX_SYMBOLIC_EXPR_CHARS,
       identifiable_parameter_names, structural_identifiability,
       AbstractUnimplementedAnalysis, GlobalStructuralIdentifiability,
       TaylorSeriesIdentifiability, ProbabilisticLocalObservability, analyze,
       # SINDy (sysid/sindy.jl)
       SINDy, SINDyResult, sindy, sindy_report, sindy_equations, stlsq,
       AbstractLibrary, PolynomialLibrary, FourierLibrary, CustomLibrary,
       CompositeLibrary, library_terms, evaluate_library,
       AbstractDerivative, FiniteDifference, SavitzkyGolay,
       TotalVariationDerivative, estimate_derivatives, hankel_embedding,
       SINDyEnsembleResult, ensemble_sindy, stable_terms, ensemble_report,
       PredictionErrorMethod, MaximumLikelihood, BayesianPosterior,
       JointStateAugmentation, SubspaceIdentification,
       # Standardised scenarios (simulation/scenarios.jl)
       ConsistencyResult, filter_nees, calibrate_process_noise, calibrate_initial_covariance, consistency_report,
       StandardScenario, STANDARD_SCENARIOS, FASTING_STATE_MMOL, GLUCOSE_FASTING_MMOL, MEAL_50G_MMOL, STRESS_MEAL_PROFILE,
       SCENARIO_PROVENANCES, scenario_provenance_warning,
       scenario, scenario_names, resolve,
       SimulationInputs, prepare_from_scenario, prepare_from_table, prepare_from_states,
       run_canonical, simulate_evolution,
       LoggedDataset, logged_dataset, behavior_trace, OPE_VALIDITY_TIERS,
       ope_validity, ope_coverage, convert_glucose_units, AbstractOPEEstimator,
       ModelBasedCounterfactual, ImportanceSampling, DoublyRobust,
       OPEResult, evaluate_policy, compare_policies, ope_report,
       TuningScenario, tuning_objective, tune, TuningResult,
       report_markdown, write_report, print_report,
       # metrics
       overshoot, time_above_range, time_below_range, time_in_range,
       rise_time, settling_time,
       time_below_range_level1, time_below_range_level2,
       time_above_range_level1, time_above_range_level2,
       mean_glucose, coefficient_of_variation, gmi, consensus_summary,
       TIR_LOWER, TIR_UPPER, TBR_LEVEL2, TAR_LEVEL2,
       AbstractObjectiveFunction, LinearWeightedObjective,
       AsymmetricPenaltyObjective, ProductObjective, ChebyshevObjective,
       FittedObjective, trace_metrics,
       # control heuristics
       risk, low_risk, high_risk, lbgi, hbgi, risk_symmetrization,
       glucose_sd, mage, conga, j_index, m_value,
       iae, ise, itae, auc_above, auc_below, total_insulin,
       metrics_report, trace_glucose_units, MGDL_PER_MMOL_GLUCOSE,
       gri, gri_zones, GRI_W_VERY_LOW, GRI_W_LOW, GRI_W_VERY_HIGH, GRI_W_HIGH,
       estimator_metrics_numeric,
       numeric_metrics, available_metrics,
       state_errors, state_rmse, state_bias, aggregate_error,
       # Full-state tuning objective. Keyed by state NAME so a weighting
       # composes across models with different state counts and orders.
       weighted_state_rmse, state_importance, state_weights,
       convergence_time, observable_rmse, estimator_report, nees,
       belief_covariance,
       # Soft-dependency accessors for the symbolic path (ext/IGCSymbolicExt).
       symbolic_model, symbolic_available, registry_construct, registry_system,
       autotune, tuning_scenarios, TUNING_METHODS,
       risk_stage_cost, mmol_to_mgdl, mgdl_to_mmol,
       # visualization
       plot_glucose_trace, plot_control_input, plot_estimate_vs_true, plot_trace, axis_labels,
       plottable, provenance_style, plot_records, plot_estimator_states,
       observed_states,
       plot_comparison, plot_cvga, CVGA_MIN_BREAKS, CVGA_MAX_BREAKS

# ─────────────────────────────────────────────────────────────────────────
# Include order matters. Julia evaluates TYPE ANNOTATIONS in a signature at
# include time (function BODIES are lazy), so any file whose signatures
# mention `SimulationTrace`, `AbstractObjectiveFunction`, `SensorModel`,
# etc. must be included after the file defining that type. That is why
# trace.jl / control_metrics.jl / objective_functions.jl sit ahead of
# kovatchev_risk.jl and batch_runner.jl rather than in category order.
# ─────────────────────────────────────────────────────────────────────────

# Objective algebra first: depends on nothing but Dict{Symbol,Float64}, and
# MUST precede control/ so MPC stage costs can reference
# AbstractObjectiveFunction. Consumers are tuning, batch, reporting AND
# control — see src/objectives/objective_functions.jl for why it is not
# filed under any one of them.
include("objectives/objective_functions.jl")
include("objectives/stage_costs.jl")      # AbstractStageCost — injected into every MPC

include("models/state_trace_type.jl")   # the TYPE; builders are in the symbolic ext
# The three MTK model definitions are NOT included here. They need
# ModelingToolkit, so they load from ext/IGCSymbolicExt.jl and register
# themselves via register_symbolic!. See models/model_registry.jl.
include("models/design_models/reduced_models.jl")
include("models/disturbance_models/gut_compartments.jl")
include("models/disturbance_models/exercise_model.jl")

# Registry LAST among models: it references every model type defined above.
# One declarative list consumed by gen/, the ordering snapshot, and the
# tests — so adding a model does not mean editing four other places.
include("models/model_registry.jl")

include("sensors/noise_models.jl")
include("sensors/fault_models.jl")
include("sensors/sensor_model.jl")

include("actuators/actuator_model.jl")

include("disturbances/disturbance_signals.jl")
include("disturbances/disturbance_channels.jl")
include("disturbances/exogenous_profile.jl")  # sensor-side driver signals

include("estimation/estimator_common.jl")
include("models/baked_model.jl")   # needs numerical_jacobian for discrete_jacobian(:fd)
# Pregenerated artifacts, AFTER BakedModel/BakedIntegrator exist since the
# constructors below reference both. Guarded: a checkout that has never run
# gen/generate.jl still loads, which it must, because the generator itself
# does `using InsulinGlucoseControl` to reach the symbolic system.
include("models/baked_loader.jl")
include("models/missing_models.jl")  # named, cited, deliberately unimplemented
# Linearization is a SUBTOOL, after BakedModel (it uses linearize_model /
# param_vector) and before any controller or estimator that consumes it.
include("models/linearization.jl")
include("estimation/ekf.jl")
include("estimation/kalman.jl")
include("estimation/ukf.jl")
include("estimation/particle_filter.jl")
include("estimation/augmented_ekf.jl")  # joint (x,d) — see docs/design/augmented_disturbance_estimator.md
include("estimation/mhe.jl")   # defines _horizon_objective, shared with FIE
include("estimation/fie.jl")
include("estimation/composable_mhe.jl")  # window x arrival x constraint

include("units/unit_system.jl")     # unit systems; design_bridge needs it
include("control/mpc_common.jl")   # shared rollout/solve, before the MPC variants
include("control/missing_architectures.jl")  # cited, deliberately unimplemented
include("control/basal_bolus.jl")  # the clinical baseline; see its header
include("control/run_to_run.jl")   # day-to-day therapy adjustment
include("control/apid.jl")
include("control/nmpc.jl")
include("control/linear_mpc.jl")
include("control/lqr.jl")       # discrete LQR on LinearizedModel
include("control/zone_mpc.jl")  # zone MPC on LinearizedModel
include("control/tube_mpc.jl")
include("control/smpc.jl")
include("control/composable_mpc.jl")  # swappable prediction x path-cost MPC
include("control/design_bridge.jl")  # design model != plant
include("control/offset_free.jl")     # integrating disturbance; needs the MPC types above

include("dual_control/oed_fim.jl")
include("dual_control/waveform_library.jl")
include("dual_control/minmax_selection.jl")
# AFTER oed_fim (reuses d_/a_optimality) and waveform_library
# (builds a WaveformLibrary of designed probes).
include("dual_control/signal_design.jl")
# AFTER signal_design (artifacts call ProbeWaveform/WaveformLibrary).
include("dual_control/signal_library_loader.jl")
include("dual_control/dual_controller.jl")

include("patients/disturbance_profile.jl")
include("patients/ohiot1dm_io.jl")
include("patients/synthetic_cohort.jl")

include("simulation/trace.jl")          # SimulationTrace, needed by everything below
include("ascii_aliases.jl")             # after every Unicode-field type is defined
include("metrics/control_metrics.jl")    # _glucose_series, used by kovatchev_risk
include("metrics/trace_metrics.jl")
include("metrics/estimator_metrics.jl")      # SimulationTrace -> metrics dict; needs control_metrics

include("control_heuristics/kovatchev_risk.jl")

include("simulation/parallelism.jl")
include("simulation/backbone.jl")
include("simulation/scenarios.jl")   # standardised test conditions
include("simulation/scenario_runner.jl")  # canonical prepare/run helpers
include("estimation/consistency_calibration.jl")  # needs scenarios + simulate
include("simulation/batch_runner.jl")
include("simulation/tuned_defaults.jl")   # per-model tuned gains registry
# Generated by scripts/tune_matrix.jl and COMMITTED, so this include is
# unconditional.
#
# It was `isfile(...) && include(...)` until 2026-08-04, which is a trap:
# `isfile` runs at PRECOMPILE time, so a package precompiled before the
# file existed caches the skip and keeps skipping it after the file
# appears. The registry then reads as empty with no error anywhere — the
# tuning ran, the file was written, and nothing loaded it. Julia tracks
# dependencies on files it DID include; a file it declined to include is
# invisible to that mechanism.
#
# An empty generated file is committed when no tune has been run, so the
# unconditional include is always satisfiable.
include("simulation/tuned_values.jl")
include("simulation/ope.jl")            # off-policy evaluation; needs simulate + trace_metrics
include("analysis/analysis_common.jl")  # RankAnalysis + ANALYSIS_REFERENCES
# MOVED to ext/IGCSymbolicExt.jl (analysis -> IGCSymbolicExt)
# MOVED to ext/IGCSymbolicExt.jl (analysis -> IGCSymbolicExt)
include("sysid/system_identification.jl")  # STUB: interface + identifiability only
# MOVED to ext/IGCSymbolicExt.jl (analysis -> IGCSymbolicExt)
include("sysid/sindy.jl")                # SINDy: sparse identification of dynamics
include("sysid/mcmc.jl")                 # Bayesian twinning; sampler choice in its header
include("simulation/twin_replay.jl")     # twin -> replay orchestration
include("simulation/tuning.jl")

# plotting.jl is NOT included here -- it needs Plots, so it loads from
# ext/IGCPlotsExt.jl. reporting.jl below is the text-only half.
include("simulation/reporting.jl")   # TEXT only; reporting_plots.jl holds the Plots half   # needs both metrics/ and visualization/
include("api/simulate_api.jl")  # closed-loop runs + trace read-back

# ── user-facing API surface ──────────────────────────────────────────
# Last, because both routes sit on top of everything else. Validation is
# shared; only marshalling and error handling differ per route. See
# src/api/validation.jl for why the split is by responsibility rather than
# by route.
include("api/validation.jl")   # THE shared checks — both routes call these
include("api/audience.jl")    # who each exported function is for
include("api/registry.jl")     # registry-driven construction; see its header
include("api/native.jl")       # Julia / Python (via juliacall)
include("api/c_abi.jl")        # C / MATLAB: marshalling + error codes


# ─────────────────────────────────────────────────────────────────────────
# Populate the API registry. LAST, because every registered type must
# already be defined. Called at module scope rather than in `__init__` so
# the registry is baked into the precompiled image — an `__init__` would
# rebuild it on every load for no benefit, and would make the registry
# invisible to anything inspecting the module without loading it.
_register_builtin_api!()
_register_io_api!()

end # module InsulinGlucoseControl
