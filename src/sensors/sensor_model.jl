# src/sensors/sensor_model.jl
#
# Sensor architecture, built to satisfy three explicit requirements:
#   1. which states are observable is NEVER hardcoded — a SensorModel is
#      constructed by naming states (as symbols), checked at runtime
#      against whatever the model instance actually exposes via
#      `state_names(model)` (see models/hovorka.jl). The one exception is
#      structural: if a model's `structural_simplify` eliminates a
#      variable as algebraic, it's not in `state_names` at all and no
#      SensorModel can be built against it — that's the model "demanding"
#      the restriction, not this file hardcoding one.
#   2. per-state sample period, error model, and error-coupling are each
#      independently configurable.
#   3. sensor error can be uncoupled, coupled to the sensed state's own
#      true value, OR coupled to something explicitly NOT part of the
#      plant model's state vector (ambient temperature, humidity, etc.).
# ── LITERATURE ───────────────────────────────────────────────────────
# The structure implemented here — a coupling from true to measured value
# plus a separate noise process — is exactly the decomposition the CGM
# error-model literature uses. Breton & Kovatchev's model is BG-to-IG
# diffusion (a StateCoupledError) plus autoregressive noise (ColoredNoise),
# i.e. this file's abstractions with published parameter values attached.
# Use these to replace the placeholder noise magnitudes in
# scripts/mvp_example.jl with defensible ones.
#
# In refs.bib (imported):
#   [@bretonAnalysis2008a]       the canonical CGM error model, and the
#                                one inside the FDA-accepted UVA/Padova
#                                simulator. Start here.
#   [@facchinettiModeling2014]   successor model, error decomposed into
#                                components. NOTE: refs.bib now holds this
#                                twice — facchinettiModeling2014 and
#                                ...2014a, identical DOI and field set.
#                                Cite the unsuffixed one and dedupe in
#                                Zotero; the pair came in with this import.
#   [@facchinettiModel2015]      identification for Dexcom G4-generation
#                                devices
#   [@vettorettiDevelopment2019] factory-calibrated 10-day sensor, i.e.
#                                modern G6-class hardware — use this if
#                                current devices are being represented
#   [@lunnFitting2011]           Hovorka co-authored; forcing functions
#                                with CGM data

"""
    Uncoupled <: AbstractStateCoupling

Sensor error has no dependence on the true state value or any exogenous
driver — it's pure noise per the state's `AbstractNoiseModel`.
"""
struct Uncoupled <: AbstractStateCoupling end

"""
    StateCorrelatedError <: AbstractStateCoupling

Sensor error magnitude/bias depends on the TRUE VALUE of the state being
sensed (e.g. CGM error that grows at glucose extremes). `coupling_fn`
takes the true state value and returns an additional error contribution
(added to, or otherwise combined with, the base noise draw — the
combination rule is left to the eventual `measure` implementation).
Parameterized over `F` (the concrete type of whatever callable is passed)
rather than annotated `::Function` — `Function` is itself an abstract
supertype, so a bare `::Function` field is a type-instability of the
same kind as `::Any`; every closure/function in Julia has its own
concrete type, and parameterizing lets the struct pick that up.

    coupling_fn(state_value) -> Δerror
"""
struct StateCorrelatedError{F} <: AbstractStateCoupling
    coupling_fn::F
end

"""
    ExogenousCoupledError <: AbstractStateCoupling

Sensor error depends on one or more drivers that are explicitly NOT part
of the plant model's own state vector — ambient temperature, humidity,
etc. `exogenous_vars` names which unmodeled drivers this sensor's error
depends on; `coupling_fn` maps their values (as a NamedTuple keyed by
those names) to an error contribution. Where these exogenous values
actually come from at simulation time (a fixed profile? a random
process? user-supplied trace?) is unresolved — flagged here rather than
guessed at. Parameterized over `F`, same reasoning as `StateCorrelatedError`.

    coupling_fn(exogenous::NamedTuple) -> Δerror
"""
struct ExogenousCoupledError{F} <: AbstractStateCoupling
    exogenous_vars::Vector{Symbol}
    coupling_fn::F
end

"""
    apply_coupling(coupling, true_value, exogenous) -> Float64

Applies a coupling's error contribution on top of a true value.
`Uncoupled` passes through unchanged; the other two add their
`coupling_fn`'s contribution.

Defined here, alongside the `AbstractStateCoupling` types themselves,
rather than as a private helper inside `measure` — `report_actuation`
(actuators/actuator_model.jl) reuses the identical logic for the
actual→reported mapping, since reporting error and sensing error are
structurally the same thing. It was previously a `_`-prefixed local in
sensor_model.jl that actuator_model.jl reached across for, which worked
only by include-order accident.
"""
apply_coupling(::Uncoupled, true_value, exogenous) = true_value
apply_coupling(c::StateCorrelatedError, true_value, exogenous) = true_value + c.coupling_fn(true_value)
apply_coupling(c::ExogenousCoupledError, true_value, exogenous) = true_value + c.coupling_fn(exogenous)

"""
    StateSensorConfig

Full per-state sensor specification — one of these per sensed state,
composing the three orthogonal concerns (timing, noise statistics,
coupling) plus a fault mode. Parameterized over `N`/`C`/`F` rather than
annotated with the abstract `AbstractNoiseModel`/`AbstractStateCoupling`/
`AbstractFaultModel` supertypes directly — an abstract-typed struct field
is a classic Julia type-instability (the compiler can't specialize
storage or downstream dispatch on it), so each concrete combination of
noise/coupling/fault becomes its own concrete `StateSensorConfig{N,C,F}`
instantiation instead. A `Vector` holding several *different* concrete
instantiations together will still have an abstract eltype (unavoidable
when genuinely heterogeneous configs are collected) — that's a property
of the collection, not a regression in any single config's own fields.

    state           :: Symbol              — must match a name in state_names(model)
    sample_period   :: Float64             — units consistent with the model's time unit (minutes, for Hovorka)
    noise_model     :: N<:AbstractNoiseModel  — NoNoise / GaussianNoise / ColoredNoise
    coupling        :: C<:AbstractStateCoupling — Uncoupled / StateCorrelatedError / ExogenousCoupledError
    fault_model     :: F<:AbstractFaultModel  — NoFault for now
"""
struct StateSensorConfig{N<:AbstractNoiseModel, C<:AbstractStateCoupling, F<:AbstractFaultModel}
    state::Symbol
    sample_period::Float64
    noise_model::N
    coupling::C
    fault_model::F
end

StateSensorConfig(state::Symbol, sample_period::Real;
                   noise_model::AbstractNoiseModel = NoNoise(),
                   coupling::AbstractStateCoupling = Uncoupled(),
                   fault_model::AbstractFaultModel = NoFault()) =
    StateSensorConfig(state, Float64(sample_period), noise_model, coupling, fault_model)

"""
    SensorModel

Collection of per-state sensor configs for one model instance. Constructed
against a specific `AbstractModel` so state names can be validated at
construction time rather than failing silently at simulate-time.

OPEN QUESTION (flagged in our discussion, not resolved): sample-and-hold
scheduling — whether a `SensorModel` returns a "stale" `y` between ticks
internally, or whether the simulation backbone owns multi-rate scheduling
explicitly (relevant to dual control, where probing/passthrough timing
matters). Nothing below implements either option yet.
"""
struct SensorModel
    configs::Dict{Symbol,StateSensorConfig}
    sensed_names::Vector{Symbol}
end

"""
    sensed_names(sensor::SensorModel) -> Vector{Symbol}

The CANONICAL ORDERING of sensed states, fixed at construction (the order
the configs were passed in).

WHY THIS EXISTS (was a latent bug): `R`'s row/column ordering is fixed
when an estimator config is built, but the UKF previously recovered its
measurement ordering with `collect(keys(y))` — and `Dict` iteration order
is unspecified. With one sensor the two trivially agree; with two or more
they can silently transpose relative to each other, giving a
wrong-but-plausible filter with no error raised. Everything that indexes
`R` or builds a measurement vector now goes through this ordering.
"""
sensed_names(sensor::SensorModel) = sensor.sensed_names

function SensorModel(model::AbstractModel, configs::Vector{<:StateSensorConfig})
    valid = Set(observable_names(model))
    for c in configs
        c.state in valid || throw(ArgumentError(
            "state $(c.state) is not in observable_names(model) — either a typo, " *
            "or that state was eliminated by structural_simplify with no recoverable " *
            "defining expression for this model."))
    end
    names = [c.state for c in configs]
    length(unique(names)) == length(names) || throw(ArgumentError(
        "duplicate sensed state in configs: $names"))
    SensorModel(Dict(c.state => c for c in configs), names)
end

"""
    SensorState

The internal_state half of SensorModel's contract (config = SensorModel
itself; state = this, per state symbol). Holds exactly what's needed for
sample-and-hold to fall out as a CONSEQUENCE of `measure`'s signature
rather than a case the simulation backbone has to know about:

    last_sample_time :: Float64        — when this state was last actually sampled
    last_value        :: Float64        — the value returned at that sample
    noise_state       :: S              — whatever the configured AbstractNoiseModel's
                                          own internal_state is (Nothing, or e.g.
                                          ColoredNoiseState). Parameterized over `S`
                                          rather than annotated `::Any` — `Any` is the
                                          same type-instability as an abstract field
                                          type, just at the extreme end; `Nothing` and
                                          `ColoredNoiseState` are both concrete, so a
                                          parameterized field lets either be stored
                                          without boxing, unlike last_sample_time/
                                          last_value which are always concrete
                                          Float64s regardless of config and don't
                                          need parameterizing.

`measure`'s logic (IMPLEMENTED): if `t - last_sample_time <
sample_period`, return `(last_value, unchanged SensorState)` — no new draw,
no coupling evaluation, nothing computed. Otherwise draw fresh noise
(threading `noise_state` through `sample_noise`), apply the state's
`coupling`, and return the new value alongside an updated `SensorState`.
The backbone calls this every tick regardless; staleness is invisible to
it by construction.
"""
struct SensorState{S,F}
    last_sample_time::Float64
    last_value::Float64
    noise_state::S
    fault_state::F
end

# THREE-ARGUMENT FORM RETAINED. Every existing call site builds a
# SensorState without a fault state; defaulting it to `nothing` means the
# fault field could be added without touching them, and a sensor with
# `NoFault` genuinely has no fault state to carry.
SensorState(t::Float64, v::Float64, ns) = SensorState(t, v, ns, nothing)

"""
    measure(sensor::SensorModel, states::AbstractDict{Symbol,<:SensorState}, model::AbstractModel,
            x::Vector{Float64}, ctx::TickContext, exogenous)
        -> (reading::SensorReading, new_states::Dict{Symbol,SensorState})

Per configured state: if `ctx.t - last_sample_time < sample_period`,
return the stored `last_value` unchanged (sample-and-hold, falling out of
`SensorState` rather than needing backbone-level scheduling awareness) and
DO NOT list it in `reading.fresh`.
Otherwise resolve the observable's true value (`observable_value`), apply
`coupling` (state-correlated / exogenous / uncoupled), draw fresh noise
(`sample_noise`, threading both `noise_state` and `ctx.rng`), and return
`value + Δerror` alongside an updated `SensorState`.

Iterates in `sensed_names(sensor)` order so results are deterministic
given a seeded `ctx.rng` — `Dict` iteration order is unspecified, so
iterating `configs` directly would scramble which state consumes which
random draw between runs.

`exogenous` is passed to `ExogenousCoupledError`'s `coupling_fn` verbatim;
where its values come from is still an open design question, so the MVP
caller passes `NamedTuple()`.
"""
struct SensorReading
    values::Dict{Symbol,Float64}
    fresh::Vector{Symbol}
    dropped::Vector{Symbol}
end

# ── `dropped` ADDED 2026-08-07, ADDITIVELY ───────────────────────────
#
# A sensor fault that drops a sample returns the HELD value and omits the
# channel from `fresh`, so every existing consumer — estimators skipping
# their update, `fresh_indices` selecting rows of R — behaves correctly
# with no changes. That much reuses the sample-and-hold machinery that
# already existed.
#
# `dropped` exists because without it a dropout is INDISTINGUISHABLE from
# ordinary staleness in the trace, and "what fraction of samples did the
# sensor lose?" becomes unanswerable after the fact. That is a question a
# sensor-reliability study has to be able to ask.
#
# Two-argument form retained so existing construction sites are unaffected.
SensorReading(values::Dict{Symbol,Float64}, fresh::Vector{Symbol}) =
    SensorReading(values, fresh, Symbol[])

"""
    has_dropout(r::SensorReading) -> Bool

True when at least one channel was dropped by a fault this tick. Distinct
from `!has_fresh(r)`, which is also true for ordinary sample-and-hold.
"""
has_dropout(r::SensorReading) = !isempty(r.dropped)

"""
    has_fresh(r::SensorReading) -> Bool

True when at least one configured state produced a NEW sample this tick.
`false` means every value in `r.values` is a held one, and an estimator
must run predict-only — see `SensorReading`.
"""
has_fresh(r::SensorReading) = !isempty(r.fresh)

Base.getindex(r::SensorReading, sym::Symbol) = r.values[sym]
Base.get(r::SensorReading, sym::Symbol, default) = get(r.values, sym, default)
Base.haskey(r::SensorReading, sym::Symbol) = haskey(r.values, sym)

# NOTE the `AbstractDict{Symbol,<:SensorState}` rather than
# `Dict{Symbol,SensorState}`. Julia type parameters are INVARIANT:
# `Dict{Symbol,SensorState{Nothing}}` is NOT a subtype of
# `Dict{Symbol,SensorState}`, so the tighter annotation silently rejected
# the dict that `Dict(sym => SensorState(...) for ...)` actually infers —
# which is also the FASTER one, since its value type is concrete. The
# backbone only worked because it annotates its dict explicitly. Callers
# should not have to know that.
function measure(sensor::SensorModel, states::AbstractDict{Symbol,<:SensorState}, model::AbstractModel,
                  x::Vector{Float64}, ctx::TickContext, exogenous)
    values = Dict{Symbol,Float64}()
    fresh = Symbol[]
    dropped = Symbol[]
    new_states = Dict{Symbol,SensorState}()
    for sym in sensed_names(sensor)
        cfg = sensor.configs[sym]
        st = states[sym]
        if ctx.t - st.last_sample_time < cfg.sample_period
            values[sym] = st.last_value
            new_states[sym] = st
            continue
        end
        true_value = observable_value(model, sym, x)
        coupled_value = apply_coupling(cfg.coupling, true_value, exogenous)
        Δerror, new_noise_state = sample_noise(cfg.noise_model, st.noise_state, ctx)
        measured = coupled_value + Δerror

        # FAULT APPLIES LAST, and the order is a physical claim rather than
        # convenience. Coupling perturbs the TRUE signal (compression,
        # temperature acting on the tissue); noise and faults are properties
        # of the TRANSDUCER, acting on whatever reached it. A calibration
        # drift biases the number the device reports, and a dropout
        # suppresses that number — neither reaches back and changes the
        # physiology it was measuring.
        faulted, new_fault_state = apply_fault(cfg.fault_model, measured,
                                                st.fault_state, ctx)

        if faulted === nothing
            # DROPOUT. Hold the previous value and do NOT mark it fresh, so
            # the estimator's existing staleness handling declines to update
            # on it. Recorded in `dropped` so it stays distinguishable from
            # ordinary sample-and-hold.
            values[sym] = st.last_value
            push!(dropped, sym)
            # `last_sample_time` is NOT advanced: a dropped sample is not a
            # sample, so the next tick is still eligible to try again rather
            # than waiting a full period from a reading that never happened.
            new_states[sym] = SensorState(st.last_sample_time, st.last_value,
                                           new_noise_state, new_fault_state)
        else
            values[sym] = faulted
            push!(fresh, sym)
            new_states[sym] = SensorState(ctx.t, faulted, new_noise_state,
                                           new_fault_state)
        end
    end
    return SensorReading(values, fresh, dropped), new_states
end

"""
    fresh_indices(sensor::SensorModel, r::SensorReading) -> Vector{Int}

Positions of `r.fresh` within `sensed_names(sensor)`, i.e. which rows and
columns of a full-size `R` the freshly-sampled subset corresponds to.
Ascending, because `measure` builds `r.fresh` in `sensed_names` order.
"""
fresh_indices(sensor::SensorModel, r::SensorReading) =
    Int[findfirst(==(s), sensed_names(sensor)) for s in r.fresh]


"""
    initial_sensor_states(sensor::SensorModel) -> Dict{Symbol,SensorState}

Correctly-initialized per-channel sensor state, including each channel's
NOISE state.

Use this instead of building `SensorState(-Inf, 0.0, nothing)` by hand.
That idiom is what broke `ColoredNoise`: it hardcodes "this noise model has
no memory", which is true for `NoNoise` and `GaussianNoise` and false for
every stateful model — and the failure is a MethodError at the first
`measure`, far from the construction that caused it.

`last_sample_time = -Inf` so the first tick always samples rather than
returning a held value that was never measured.
"""
initial_sensor_states(sensor::SensorModel) =
    Dict{Symbol,SensorState}(
        sym => SensorState(-Inf, 0.0, initial_noise_state(cfg.noise_model),
                            initial_fault_state(cfg.fault_model))
        for (sym, cfg) in sensor.configs)
