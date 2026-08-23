# src/actuators/actuator_model.jl
#
# Commanded vs delivered vs reported:  tex/main.tex [TEX:commanded-delivered-reported]
#
# Delivery-side mirror of sensors/sensor_model.jl. Sits structurally
# between a controller's OUTPUT (u_commanded — what it decided) and TWO
# distinct downstream values:
#
#   u_actual   — what is PHYSICALLY delivered (feeds the plant model's
#                own dynamics — the model reacts to physical truth)
#   u_reported — what the actuator/pump REPORTS delivering (feeds the
#                estimator and any other real-world-facing consumer,
#                since a real system never has ground-truth access to
#                u_actual — only to what its own hardware/firmware logs)
#
# This is the exact same true-value/observed-value split as the plant's
# x (true state) vs. a sensor's y (report) — reporting error is
# structurally identical to sensing error, so `reporting_noise`/
# `reporting_coupling` below reuse AbstractNoiseModel/AbstractStateCoupling
# rather than inventing a parallel hierarchy.
#
# Keyed by arbitrary channel symbol (e.g. :insulin for Hovorka's U_i) so
# this generalizes to additional control channels (a future :glucagon,
# for a dual-hormone system) without hardcoding "insulin" anywhere here.
# ── LITERATURE ───────────────────────────────────────────────────────
# The commanded -> actual -> reported split implemented here currently has
# no supporting literature in refs.bib. It should: the width of the
# commanded/actual gap is an empirical quantity, not a modelling choice.
#
# In refs.bib:
#   [@wilinskaInsulin2005b]  insulin kinetics for continuous and bolus
#                            delivery — the absorption MODEL downstream of
#                            this actuator
#
# In refs.bib (imported):
#   [@Variability]               the standard review of insulin absorption
#                                and action variability; gives intra-
#                                subject CVs (~34% on GIR AUC in T1D) that
#                                directly parameterise how wide the
#                                commanded-vs-actual gap should be
#   [@heinemannVariability2008]  follow-up: does the variability matter
#   [@heiseLower2004]            variability by insulin analogue
#   [@gradelFactors2018]         absorption-site factors driving it
#
# WARNING on [@Variability]: that is Heinemann 2002, but it imported as a
# bare @misc with no author, no year, no journal and no DOI — only a
# title and a UMass Lowell proxy URL, which will not resolve for anyone
# outside the institution. The citekey is auto-generated junk of the same
# class as [@Parameter]/[@Parametera]. It renders as an unusable citation
# as-is. Fix the entry in Zotero (Diabetes Technol Ther 4(5):673-682,
# doi:10.1089/152091502320798312) before this is cited in anything
# submitted — it is the source of the ~34% intra-subject CV figure that
# sets the commanded-vs-actual width, so it will be cited.

"""
    ChannelActuatorConfig

Per-channel actuator CONFIG — one per control-input channel.
Parameterized over all four fields below rather than annotated with
their abstract supertypes (`Function`, `AbstractFaultModel`,
`AbstractNoiseModel`, `AbstractStateCoupling`) directly — same reasoning
as `StateSensorConfig` in sensors/sensor_model.jl: an abstract-typed
struct field is a type-instability regardless of which abstract type is
involved, `Function` included (it's itself an abstract supertype of
every distinct closure/method type).

    channel            :: Symbol             — must match one of control_input_names(model)
    delivery_fn        :: Fn                  — commanded -> actual (physical delivery).
                                                 `IdentityDelivery()` by default;
                                                 `QuantizedDelivery(inc)` models discrete pump
                                                 increments. Rate limits and transport delay need
                                                 state and are not yet expressible — see the note
                                                 above `ActuatorModel`.
    delivery_fault     :: Flt<:AbstractFaultModel  — faults on the PHYSICAL delivery itself
                                                 (occlusion, reservoir depletion). NoFault only
                                                 for now, same architect-for-not-build treatment
                                                 as sensors.
    reporting_noise    :: N<:AbstractNoiseModel  — error between u_actual and u_reported (e.g.
                                                 logging/rounding error in what the pump reports)
    reporting_coupling :: C<:AbstractStateCoupling — whether/how reporting error depends on the
                                                 actual delivered value or an exogenous driver —
                                                 same abstractions sensors use for the same reason.
"""
struct ChannelActuatorConfig{Fn, Flt<:AbstractFaultModel, N<:AbstractNoiseModel, C<:AbstractStateCoupling}
    channel::Symbol
    delivery_fn::Fn
    delivery_fault::Flt
    reporting_noise::N
    reporting_coupling::C
end

ChannelActuatorConfig(channel::Symbol;
                       delivery_fn = IdentityDelivery(),
                       delivery_fault::AbstractFaultModel = NoFault(),
                       reporting_noise::AbstractNoiseModel = NoNoise(),
                       reporting_coupling::AbstractStateCoupling = Uncoupled()) =
    ChannelActuatorConfig(channel, delivery_fn, delivery_fault, reporting_noise, reporting_coupling)

"""
    IdentityDelivery()

Commanded insulin is delivered exactly. The default, and the right model
when actuator fidelity is not what you are studying.
"""
struct IdentityDelivery end

(::IdentityDelivery)(u_commanded::Real) = Float64(u_commanded)

# ─────────────────────────────────────────────────────────────────────────
# STATEFUL DELIVERY
#
# The contract is now `apply_delivery(fn, u, state, ctx) -> (u, new_state)`,
# matching the config/internal_state split every other component follows.
#
# BACKWARD COMPATIBLE BY DISPATCH, not by a flag. The generic fallback
# below calls any callable as `fn(u)` and passes its state through
# untouched, so `IdentityDelivery`, `QuantizedDelivery` and every
# hand-written `u -> 0.9u` at a call site keep working with no edit. Only
# models that NEED state define their own method.
#
# Why this was flagged rather than made for a long time: it alters a public
# interface. What made it safe to do now is that the fallback means no
# existing caller can observe the change — verified by the actuator tests,
# which construct delivery functions in the old style and are untouched.

"""
    apply_delivery(fn, u_commanded, state, ctx) -> (u_actual, new_state)

Apply a delivery model. The generic fallback treats `fn` as stateless.
"""
apply_delivery(fn, u_commanded::Real, state, ctx) =
    (Float64(fn(u_commanded)), state)

"""
    RateLimitedDelivery(max_rate_change)

Slew-rate limit: delivery cannot change by more than `max_rate_change`
mU/min per minute of tick.

A real pump cannot step its rate arbitrarily, and a controller that
commands a step gets a ramp. This is the actuator counterpart of the
saturation already captured by `u_commanded - u_actual`, and it is the
reason that difference is worth recording: with a slew limit the two
diverge for reasons that have nothing to do with hitting a bound.

Needs the PREVIOUS delivered value, which is what the state carries.
"""
struct RateLimitedDelivery
    max_rate_change::Float64
    function RateLimitedDelivery(max_rate_change::Real)
        max_rate_change > 0 || throw(ArgumentError(
            "max_rate_change must be positive, got $max_rate_change"))
        new(Float64(max_rate_change))
    end
end

"""State for `RateLimitedDelivery`: the last delivered rate."""
struct RateLimitState
    last_u::Float64
end
RateLimitState() = RateLimitState(0.0)

function apply_delivery(f::RateLimitedDelivery, u_commanded::Real,
                         state::RateLimitState, ctx)
    Δmax = f.max_rate_change * ctx.dt
    u = clamp(Float64(u_commanded), state.last_u - Δmax, state.last_u + Δmax)
    # Clamped to non-negative AFTER the slew limit: a slew limit must not be
    # able to produce negative delivery on the way down, since the pump
    # cannot remove insulin.
    u = max(u, 0.0)
    return (u, RateLimitState(u))
end

"""
    TransportDelayDelivery(delay_minutes)

Pure transport delay: what is delivered now is what was commanded
`delay_minutes` ago.

Distinct from the SUBCUTANEOUS absorption delay already in the plant
(`s1`, `s2`), which is physiological. This is the delay between a command
and insulin leaving the pump — tubing, priming, the device's own control
loop — and it is invisible to the model because the model starts at the
depot.

Implemented as a ring buffer of past commands, held in the state. The
delay is rounded to whole ticks at first use; a fractional-tick delay
would need interpolation between buffered commands, which is a modelling
choice rather than an implementation detail and is refused rather than
silently rounded away.
"""
struct TransportDelayDelivery
    delay_minutes::Float64
    function TransportDelayDelivery(delay_minutes::Real)
        delay_minutes >= 0 || throw(ArgumentError(
            "delay_minutes must be >= 0, got $delay_minutes"))
        new(Float64(delay_minutes))
    end
end

"""State for `TransportDelayDelivery`: fixed-capacity ring buffer, O(1) per tick.

`buf` is length `n` (0 → no delay); `pos` is the next write index
(1-based); `filled` counts how many slots have been written since reset.
On each tick we write the new command and return the value `n` steps ago,
or 0.0 while the pipeline fills. No per-tick `copy`/`popfirst!` — the
buffer is mutated in place and re-wrapped via the new state.

For `n==0` the state is empty and `pending` is unused.
"""
struct TransportDelayState
    buf::Vector{Float64}
    pos::Int
    filled::Int
end
TransportDelayState() = TransportDelayState(Float64[], 1, 0)
TransportDelayState(pending::Vector{Float64}) =
    # Legacy constructor for tests that build `TransportDelayState([1.0,2.0])`
    # — interpret the vector as already-queued commands, oldest first.
    let n = length(pending), buf = copy(pending)
        TransportDelayState(buf, 1, n)
    end

function apply_delivery(f::TransportDelayDelivery, u_commanded::Real,
                         state::TransportDelayState, ctx)
    n_ticks = f.delay_minutes / ctx.dt
    isapprox(n_ticks, round(n_ticks); atol = 1e-9) || throw(ArgumentError(
        "delay $(f.delay_minutes) min is not a whole number of dt=$(ctx.dt) " *
        "ticks ($(n_ticks)). A fractional delay needs interpolation between " *
        "buffered commands, which is a modelling choice — pick a delay that " *
        "divides dt, or implement the interpolation deliberately."))
    n = Int(round(n_ticks))
    n == 0 && return (Float64(u_commanded), state)
    # Ensure buffer is the right capacity (first call after construction or
    # after a dt change). `filled` tracks fill level so short histories
    # constructed via the legacy Vector ctor still work.
    buf = length(state.buf) == n ? state.buf :
          length(state.buf) < n  ? vcat(zeros(n - length(state.buf)), state.buf) :
                                   state.buf[1:n]
    # If we had to resize a legacy pending vector, preserve its FIFO order
    # by rotating `buf` so that `pos` still points at the oldest entry.
    # The legacy ctor stored oldest-first at index 1, which is already `pos==1`.
    pos = state.pos
    filled = state.filled
    # Clamp pos into 1:n after a resize of a truncated legacy buffer
    pos = ((pos - 1) % n) + 1

    # Deliver the value that was written n ticks ago, or 0.0 while filling
    u_out = filled < n ? 0.0 : buf[pos]
    # Overwrite that slot with the new command (in place, O(1))
    buf[pos] = Float64(u_commanded)
    pos_next = pos % n + 1
    filled_next = min(filled + 1, n)
    return (Float64(u_out), TransportDelayState(buf, pos_next, filled_next))
end

"""
    initial_delivery_state(fn)

Starting internal state for a delivery model, mirroring
`initial_noise_state` and `initial_fault_state`. The absence of exactly
this function is what left `ColoredNoise` unexecuted for months.
"""
initial_delivery_state(::Any) = nothing
initial_delivery_state(::RateLimitedDelivery) = RateLimitState()
initial_delivery_state(::TransportDelayDelivery) = TransportDelayState()

"""
    QuantizedDelivery(increment)

Rounds the commanded dose down to a multiple of `increment`.

Real insulin pumps deliver in discrete steps — commonly 0.05 or 0.1 U —
rather than continuously, so a controller asking for 0.237 U gets 0.20 U
with a 0.05 increment. Rounding DOWN rather than to nearest is the
conservative choice for insulin specifically: over-delivery causes
hypoglycemia, which is the more dangerous direction. That asymmetry is a
clinical judgement, so if you want nearest-rounding it belongs to you to
change.

`zieglerAccuracy2020` in the bibliography measures actual delivery
accuracy across pump systems, if you want to ground the increment in
hardware rather than picking a round number.

# Example
```julia
ChannelActuatorConfig(:U_i; delivery_fn = QuantizedDelivery(0.05))
```
"""
struct QuantizedDelivery
    increment::Float64

    # INNER CONSTRUCTOR, for the same reason as `DropoutFault` — and the
    # consequence here is worse. Written as an OUTER `QuantizedDelivery(::Real)`,
    # the validation was bypassed by any Float64 literal, because Julia's
    # auto-generated inner `QuantizedDelivery(::Float64)` is more specific.
    # `QuantizedDelivery(0.0)` therefore constructed successfully, and the
    # call operator below then computes `floor(u / 0.0) * 0.0` = `Inf * 0.0`
    # = **NaN**: every delivered insulin value silently became NaN, with the
    # first sign of trouble appearing several layers downstream in the
    # plant's state-domain check.
    #
    # Found 2026-08-07 by the same sweep that found the DropoutFault case,
    # after a test caught that one. Two instances of one pattern.
    function QuantizedDelivery(increment::Real)
        increment > 0 || throw(ArgumentError(
            "increment must be positive, got $increment — a zero or negative " *
            "increment makes the quantiser return NaN for every input"))
        return new(Float64(increment))
    end
end

(q::QuantizedDelivery)(u_commanded::Real) = floor(Float64(u_commanded) / q.increment) * q.increment

# STATEFUL DELIVERY MODELS ARE NOT IMPLEMENTED, and cannot be under the
# current contract. Rate limiting (a slew constraint on how fast delivery
# can change) and transport delay both need the PREVIOUS delivered value,
# but `delivery_fn` is called as `f(u_commanded)` with no state.
#
# `ActuatorState.delivery_state` exists precisely to carry that, but using
# it means changing the delivery contract from `u -> u` to
# `(u, state) -> (u, state)` — the same config/internal_state split every
# other component already follows. That is a small, mechanical change, but
# it alters a public interface, so it is flagged rather than made.

"""
    ActuatorModel

Collection of per-channel actuator configs, constructed against a
specific `AbstractModel` so channel names are validated at construction
time against `control_input_names(model)` — the same validation pattern
`SensorModel` uses against `state_names(model)`.
"""
struct ActuatorModel
    configs::Dict{Symbol,ChannelActuatorConfig}
    channel_names::Vector{Symbol}
end

"""
    channel_names(actuator::ActuatorModel) -> Vector{Symbol}

Canonical ordering of actuated channels, fixed at construction — the
actuator-side counterpart to `sensed_names(::SensorModel)`, and for the
same reason (deterministic iteration, so RNG consumption and any future
vector-valued input ordering don't depend on `Dict` iteration order).
"""
channel_names(actuator::ActuatorModel) = actuator.channel_names

function ActuatorModel(model::AbstractModel, configs::Vector{<:ChannelActuatorConfig})
    valid = Set(control_input_names(model))
    for c in configs
        c.channel in valid || throw(ArgumentError(
            "channel $(c.channel) is not in control_input_names(model) — either a " *
            "typo, or that input is a DISTURBANCE (see disturbance_input_names) " *
            "rather than a controller-actuated channel."))
    end
    names = [c.channel for c in configs]
    length(unique(names)) == length(names) || throw(ArgumentError(
        "duplicate actuated channel in configs: $names"))
    ActuatorModel(Dict(c.channel => c for c in configs), names)
end

"""
    ActuatorState

internal_state half of ActuatorModel's contract, mirroring `SensorState`,
split into the same two stages as the config:

    delivery_state  :: D — memory for delivery_fn/delivery_fault (commanded -> actual)
    reporting_state :: R — memory for reporting_noise/reporting_coupling (actual -> reported)

Parameterized over `D`/`R` rather than annotated `::Any` — same fix as
`SensorState.noise_state`. Identity delivery + `NoNoise` reporting need
no memory, so `Nothing` in both fields (a concrete type) is a valid
instantiation for now, distinct from an `Any`-typed field that could hold
`Nothing` OR anything else without the compiler ever knowing which.
"""
struct ActuatorState{D, R}
    delivery_state::D
    reporting_state::R
end

"""
    deliver(actuator::ActuatorModel, states::AbstractDict{Symbol,<:ActuatorState},
            u_commanded::Dict{Symbol,Float64}, ctx::TickContext) -> (u_actual, new_states)

Commanded -> actual (physical delivery). MVP implements only the
identity/`NoFault` case (`delivery_fn` applied directly, no fault
simulation) — rate limits/quantization/occlusion are all deferred, per
`FEATURES.md`.
"""
# AbstractDict{Symbol,<:ActuatorState} for the same type-invariance
# reason documented on `measure` in sensors/sensor_model.jl.
function deliver(actuator::ActuatorModel, states::AbstractDict{Symbol,<:ActuatorState},
                  u_commanded::Dict{Symbol,Float64}, ctx::TickContext)
    u_actual = Dict{Symbol,Float64}()
    new_states = Dict{Symbol,ActuatorState}()
    for channel in channel_names(actuator)
        cfg = actuator.configs[channel]
        st = states[channel]
        u, new_delivery_state = apply_delivery(cfg.delivery_fn, u_commanded[channel],
                                                st.delivery_state, ctx)
        # PHYSICAL DELIVERY FAULT, applied AFTER the delivery model.
        #
        # The `delivery_fault` slot existed and was never read: a channel
        # configured with a TruncateFault delivered its full commanded rate.
        # Verified 2026-08-09 and fixed here. Order matters — the fault acts
        # on what the pump would physically have delivered, so a rate limit
        # or transport delay applies first and the occlusion then acts on the
        # result, not on the raw command.
        #
        # This is the DELIVERED value, not the reported one: the plant sees
        # this, and the estimator sees `reporting_*`. An occluded pump that
        # still reports normal delivery is exactly the commanded/delivered/
        # reported split this package models, and it is now expressible.
        u, new_fault_state = apply_fault(cfg.delivery_fault, u,
                                          new_delivery_state isa Nothing ?
                                              st.delivery_state : new_delivery_state,
                                          ctx)
        u_actual[channel] = u
        new_states[channel] = ActuatorState(new_delivery_state, st.reporting_state)
    end
    return u_actual, new_states
end

"""
    report_actuation(actuator::ActuatorModel, states::AbstractDict{Symbol,<:ActuatorState},
                      u_actual::Dict{Symbol,Float64}, ctx::TickContext) -> (u_reported, new_states)

Actual -> reported (what the pump logs). Mirrors `measure`'s true-value ->
report mapping, reusing the same `sample_noise`/`apply_coupling` machinery
since reporting error is structurally identical to sensing error. MVP
config is `NoNoise`/`Uncoupled`, i.e. `u_reported == u_actual`.
"""
function report_actuation(actuator::ActuatorModel, states::AbstractDict{Symbol,<:ActuatorState},
                           u_actual::Dict{Symbol,Float64}, ctx::TickContext)
    u_reported = Dict{Symbol,Float64}()
    new_states = Dict{Symbol,ActuatorState}()
    for channel in channel_names(actuator)
        cfg = actuator.configs[channel]
        st = states[channel]
        Δerror, new_noise_state = sample_noise(cfg.reporting_noise, st.reporting_state, ctx)
        coupled = apply_coupling(cfg.reporting_coupling, u_actual[channel], NamedTuple())
        u_reported[channel] = coupled + Δerror
        new_states[channel] = ActuatorState(st.delivery_state, new_noise_state)
    end
    return u_reported, new_states
end
