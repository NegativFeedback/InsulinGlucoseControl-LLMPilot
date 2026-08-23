# src/control/apid.jl
#
# PID control on glucose error, with an adaptation hook that is
# deliberately left unimplemented (see below).

"""
    AbstractAdaptationLaw

How an `APIDController` updates its gains online. `adapt_gains(law, gains,
state, e, dt, u_max) -> (Kp, Ki, Kd)`.

A type rather than a flag because the alternatives are genuinely different
controllers, not settings of one.
"""
abstract type AbstractAdaptationLaw end

"""
    NoAdaptation()

Fixed gains. The DEFAULT, and exactly the behaviour APID had when
`adapt_rate` was ignored — so this change is additive and prior results
stand.
"""
struct NoAdaptation <: AbstractAdaptationLaw end

# Returns the three GAINS, not the four-tuple it is handed — `gains` carries
# adapt_rate as its fourth element and every law must return the same shape.
# Returning `gains` verbatim here made NoAdaptation's arity differ from
# MITRuleAdaptation's, which destructuring in `_apid_law` would have hit.
"""
    adapt_gains(law, gains, state, error, dt, u_max) -> (Kp, Ki, Kd)

Apply an adaptation law to the current PID gains, returning the updated
triple. Dispatched on `law`, so adding an adaptation rule needs no change
to `APIDController`.

The tuple carries `adapt_rate` as its fourth element and every law returns
the same shape, which is what lets the controller stay agnostic to which
law it holds.
"""
adapt_gains(::NoAdaptation, gains, state, e, dt, u_max) = (gains[1], gains[2], gains[3])

"""
    MITRuleAdaptation(; kp_bounds, ki_bounds, kd_bounds)

The classic MIT rule: gradient descent on ½e², so each gain moves in
proportion to `adapt_rate` times the error and the term that gain
multiplies.

    Kp += γ·e²            (Kp multiplies e)
    Ki += γ·e·∫e          (Ki multiplies the integral)
    Kd += γ·e·ė           (Kd multiplies the derivative)

## What this is and is not

The MIT rule has NO stability guarantee — it is a gradient heuristic, and
it is well known to go unstable under large adaptation rates or persistent
disturbance. A meal is a persistent disturbance. So gains are CLAMPED to
explicit bounds; without them `Kp += γ·e²` grows monotonically for as long
as the error keeps a sign, which for an unresolved post-meal excursion is
the entire run.

The sensitivity `∂e/∂θ` is approximated by the term each gain multiplies,
which assumes the plant gain's sign is constant and known. For
insulin-only actuation that holds (more insulin lowers glucose), which is
why the rule is usable here at all — see the sign-convention note above.

Bounds default to non-negative and unbounded above only because a sensible
ceiling is patient- and unit-specific; set them.
"""
struct MITRuleAdaptation <: AbstractAdaptationLaw
    kp_bounds::Tuple{Float64,Float64}
    ki_bounds::Tuple{Float64,Float64}
    kd_bounds::Tuple{Float64,Float64}
end

MITRuleAdaptation(; kp_bounds = (0.0, Inf), ki_bounds = (0.0, Inf),
                   kd_bounds = (0.0, Inf)) =
    MITRuleAdaptation(Tuple{Float64,Float64}(kp_bounds),
                       Tuple{Float64,Float64}(ki_bounds),
                       Tuple{Float64,Float64}(kd_bounds))

function adapt_gains(law::MITRuleAdaptation, gains, state, e, dt, u_max)
    Kp, Ki, Kd, γ = gains
    γ == 0 && return (Kp, Ki, Kd)
    deriv = state.initialized ? (e - state.prev_error) / dt : 0.0
    Kp2 = clamp(Kp + γ * e * e * dt,                    law.kp_bounds...)
    Ki2 = clamp(Ki + γ * e * state.integral_accum * dt, law.ki_bounds...)
    Kd2 = clamp(Kd + γ * e * deriv * dt,                law.kd_bounds...)
    return (Kp2, Ki2, Kd2)
end

for (T, why) in ((:LyapunovAdaptation,
                  "a Lyapunov function for the closed loop, which requires committing to a " *
                  "plant structure the controller does not currently assume — that is the " *
                  "point of it, since it is what buys the stability guarantee the MIT rule lacks"),
                 (:ZoneGainScheduling,
                  "glucose zone boundaries and a gain set per zone, plus a switching rule " *
                  "with hysteresis — see GainSchedule in models/linearization.jl, which " *
                  "already solves the switching half"),
                 (:ExtremumSeekingAdaptation,
                  "a dither signal and a demodulation/averaging timescale separated from " *
                  "the plant's, per caoExtremum2017; on a plant with hours-long insulin " *
                  "dynamics that separation is the hard part"))
    @eval begin
        # DOCSTRING ATTACHED INSIDE THE @eval, not written above the loop.
        # These three types are metaprogrammed, so there is no textual
        # definition for a docstring to sit above — Aqua's
        # `undocumented_names` flagged all three and no amount of editing
        # around the loop could fix it. `@doc` inside the generated block is
        # the only place the binding exists.
        @doc """
            $($T)()

        DECLARED STUB adaptation law for `APIDController`. `adapt_gains`
        refuses rather than silently behaving like `NoAdaptation`, which
        would make a comparison between adaptation laws vacuous.

        Needs: $($why).
        """
        struct $T <: AbstractAdaptationLaw end
        function adapt_gains(::$T, gains, state, e, dt, u_max)
            throw(ArgumentError($("$(T) is a STUB. It needs " * why * ". Implement " *
                "`adapt_gains` for it, or use MITRuleAdaptation / NoAdaptation.")))
        end
    end
end

"""
    APIDController{M<:AbstractModel,L<:AbstractAdaptationLaw} <: AbstractController

    model          :: M       — used to extract G_t from a state estimate in the PAIRED case
    Kp, Ki, Kd     :: Float64 — base gains
    adapt_rate     :: Float64 — RESERVED; see the adaptation note below. Currently unused.
    target_glucose :: Float64 — setpoint, same units as G_t (mmol/L)
    dt             :: Float64 — expected tick spacing, checked against ctx.dt
    u_max          :: Float64 — output clamp upper bound (lower bound fixed at 0)

ERROR SIGN CONVENTION: `e = G − target`, and the gains are applied
POSITIVELY, so a glucose reading above target produces positive insulin.
This is inverted relative to the textbook `e = setpoint − measurement`
convention; with insulin as the only actuator the plant gain is negative,
so one of the two sign flips has to happen somewhere and doing it here
keeps the gains themselves positive and readable.

ADAPTATION IS PLUGGABLE, and the DEFAULT IS STILL NONE.

`adapt_rate` used to be stored and ignored, so the "A" in APID named
nothing — the controller was a fixed-gain PID wearing an adaptive label.
The hook is now real: `law::AbstractAdaptationLaw` selects the update, and
`NoAdaptation()` (the default) reproduces the previous behaviour exactly,
so nothing measured before this change is invalidated.

The LAW REMAINS YOUR CHOICE. Picking one changes what the controller *is*,
not just how it is coded, so only `MITRuleAdaptation` is implemented — the
classic gradient rule, and the least presumptuous thing to offer.
Lyapunov-based, zone gain-scheduling and extremum seeking
(`caoExtremum2017`) are declared and throw with what they would need,
rather than being silently approximated by the one that is written.
"""
struct APIDController{M<:AbstractModel,L<:AbstractAdaptationLaw} <: AbstractController
    model::M
    Kp::Float64
    Ki::Float64
    Kd::Float64
    adapt_rate::Float64
    # PARAMETERISED, NOT ABSTRACT. This was `law::AbstractAdaptationLaw`,
    # the one abstract-typed field left among the controllers and
    # estimators. It happened not to cost anything measurable because
    # `NoAdaptation` is a singleton, so `step_control` still inferred and
    # allocated 928 bytes -- but that is a property of the default, not of
    # the design. A law carrying state would have boxed on every tick, and
    # the field would have made it un-inferable exactly when it started to
    # matter. Composition is by type parameter everywhere else here.
    law::L
    target_glucose::Float64
    dt::Float64
    u_max::Float64
    observable::Symbol
end

"""
    APIDController(model, target_glucose, dt; Kp, Ki, Kd, ...)

Gains default to the TUNED values for this model when the registry has an
entry, and to the literal fallbacks otherwise. This three-argument form is
the intended call: `scripts/tune_matrix.jl` produced gains for this model
and, until 2026-08-09, nothing used them.

`tuned_defaults(:apid, model)` reports whether a gain came from tuning or
from the fallback, so a run can state its provenance.
"""
APIDController(model::AbstractModel, target_glucose::Real, dt::Real;
                Kp::Real = tuned_or(:apid, model, :Kp, 0.05),
                Ki::Real = tuned_or(:apid, model, :Ki, 1e-4),
                Kd::Real = tuned_or(:apid, model, :Kd, 0.5), kwargs...) =
    APIDController(model, Kp, Ki, Kd, target_glucose, dt; kwargs...)

function APIDController(model::M, Kp::Real, Ki::Real, Kd::Real, target_glucose::Real, dt::Real;
                         adapt_rate::Real = 0.0, u_max::Real = 100.0,
                         law::AbstractAdaptationLaw = NoAdaptation(),
                         observable::Union{Symbol,Nothing} = nothing) where {M<:AbstractModel}
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    observable in observable_names(model) || throw(ArgumentError(
        "model $(typeof(model)) has no observable :$observable; it has $(observable_names(model))"))
    APIDController{M,typeof(law)}(model, Float64(Kp), Float64(Ki), Float64(Kd),
                      Float64(adapt_rate), law,
                       Float64(target_glucose), Float64(dt), Float64(u_max), observable)
end

"""
    APIDState()

    integral_accum :: Float64 — accumulated error · dt
    prev_error     :: Float64 — previous tick's error, for the derivative term
    initialized    :: Bool    — false until the first call, so the first
                                derivative term is 0 rather than a spurious
                                spike from differencing against a fabricated zero
    Kp, Ki, Kd     :: Float64 — CURRENT gains; NaN until the first tick, at
                                which point they are seeded from the controller

PID memory, plus the CURRENT gains — which an adaptation law mutates.

Gains live in the STATE, not only in the config, because under adaptation
they change per tick. The config holds the STARTING gains and the law; the
state holds where they are now. Keeping them in the config would make a
controller stateful in a field labelled as fixed, which is the distinction
this package draws everywhere else.
"""
struct APIDState
    integral_accum::Float64
    prev_error::Float64
    initialized::Bool
    Kp::Float64
    Ki::Float64
    Kd::Float64
end

APIDState() = APIDState(0.0, 0.0, false, NaN, NaN, NaN)
APIDState(i::Real, p::Real, init::Bool) = APIDState(i, p, init, NaN, NaN, NaN)

"""
    _apid_law(c, state, g, dt) -> (u, new_state)

Shared PID computation for both the naive and paired dispatches.

Integral windup is handled by conditional integration: the accumulator
only advances when the unclamped output is within the actuator's range,
which prevents the integral term from charging up while the actuator is
already saturated. With a one-sided actuator (insulin can only be
non-negative) this matters more than usual — a long stretch below target
would otherwise build a large negative reservoir that then delays the
response to a subsequent rise.
"""
function _apid_law(c::APIDController, state::APIDState, g::Float64, dt::Float64)
    e = g - c.target_glucose
    derivative = state.initialized ? (e - state.prev_error) / dt : 0.0

    # Gains come from the STATE once running; the config supplies them only
    # on the first tick. NaN marks "not yet initialized" so a fresh
    # APIDState() picks up whatever the controller was constructed with.
    Kp = isnan(state.Kp) ? c.Kp : state.Kp
    Ki = isnan(state.Ki) ? c.Ki : state.Ki
    Kd = isnan(state.Kd) ? c.Kd : state.Kd

    u_unclamped = Kp * e + Ki * state.integral_accum + Kd * derivative
    u = clamp(u_unclamped, 0.0, c.u_max)

    accum = (u_unclamped == u) ? state.integral_accum + e * dt : state.integral_accum

    # ADAPT AFTER acting, on the pre-update integral, so the gains used this
    # tick are the ones the error was actually produced by.
    Kp2, Ki2, Kd2 = adapt_gains(c.law, (Kp, Ki, Kd, c.adapt_rate), state, e, dt, c.u_max)
    return u, APIDState(accum, e, true, Kp2, Ki2, Kd2)
end

_apid_check_dt(c::APIDController, ctx::TickContext) =
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "APIDController.dt = $(c.dt) does not match ctx.dt = $(ctx.dt); the integral and " *
        "derivative terms would be scaled against the wrong interval."))

"""
    step_control(c::APIDController, state, ::Nothing, x, x̂, y, ctx) -> (u, new_state)

NAIVE dispatch — no estimator. Acts on the raw sensor reading `y[:G_t]`,
uncorrected. Never touches true state `x`.
"""
function step_control(c::APIDController, state::APIDState, ::Nothing,
                       x, x̂, y::SensorReading, ctx::TickContext)
    _apid_check_dt(c, ctx)
    haskey(y, c.observable) || throw(ArgumentError(
        "naive APID requires a :$(c.observable) sensor reading; got $(collect(keys(y)))"))
    return _apid_law(c, state, y[c.observable], ctx.dt)
end

"""
    step_control(c::APIDController, state, e::AbstractEstimator, x, x̂, y, ctx) -> (u, new_state)

PAIRED dispatch — acts on the estimator's belief, reading G_t out of the
state estimate via `observable_value` rather than the raw measurement.
"""
function step_control(c::APIDController, state::APIDState, e::AbstractEstimator,
                       x, x̂::Vector{Float64}, y, ctx::TickContext)
    _apid_check_dt(c, ctx)
    return _apid_law(c, state, observable_value(c.model, c.observable, x̂), ctx.dt)
end
