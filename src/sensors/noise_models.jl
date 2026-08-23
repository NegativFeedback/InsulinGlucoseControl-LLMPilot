# src/sensors/noise_models.jl
#
# Noise statistics for sensor error, kept separate from WHAT the error is
# coupled to (state-correlated vs. exogenous vs. uncoupled — see
# sensor_model.jl's AbstractStateCoupling) and separate from sensor FAULTS
# (dropout/drift — see fault_models.jl). A given StateSensorConfig composes
# one of each of these three orthogonal concerns.
# ── LITERATURE ───────────────────────────────────────────────────────
# The AR/ARMA structure that ColoredNoise exists to represent comes from
# the CGM error literature; see sensors/sensor_model.jl for the full list.
# Shortest path to defensible parameters: [@bretonAnalysis2008a] for the
# AR(1)-plus-diffusion form, [@vettorettiDevelopment2019] for a modern
# factory-calibrated sensor. Both are now in refs.bib.

"""
    NoNoise <: AbstractNoiseModel

No stochastic error — sensor reads the coupling-adjusted value exactly.
Useful as a baseline/debugging config.
"""
struct NoNoise <: AbstractNoiseModel end

"""
    GaussianNoise <: AbstractNoiseModel

White (i.i.d.) Gaussian sensor error, `σ` in the sensed state's own units.
Draws are independent across sampling ticks.
"""
struct GaussianNoise <: AbstractNoiseModel
    σ::Float64
end

"""
    ColoredNoise <: AbstractNoiseModel

Correlated/colored sensor error, e.g. an AR(1)/Ornstein-Uhlenbeck process
`error_t = ρ·error_{t-1} + w_t` with standard deviation `σ` and
correlation (relaxation) time `correlation_time` (which determines ρ).
This is the realistic case for CGM error, which is NOT well-modeled as
white noise. `σ`/`correlation_time` are fixed CONFIG; the previous error
draw is dynamic memory and does NOT live here — see `ColoredNoiseState`
below, per the unified config/internal_state contract in
InsulinGlucoseControl.jl.

Candidate literature for parameterizing this, named concretely rather
than left as a vague "CGM error model" gesture (verify exact venue/year
against the Zotero bibliography before citing formally — recalled from
memory, not searched):

  - Breton & Kovatchev, "Analysis, modeling, and simulation of the
    accuracy of continuous glucose sensors," J Diabetes Sci Technol,
    ~2008. The commonly-cited origin of the AR(1)-plus-calibration-error
    CGM noise model; the UVA/Padova simulator's own sensor model is built
    on this line of work.
  - Facchinetti, Sparacino & Cobelli, "Modeling the error of continuous
    glucose monitoring sensor data," J Diabetes Sci Technol, ~2010.
    Proposes an AR(1) error model plus a separate calibration-error
    component — the calibration-error piece is conceptually what
    `DriftFault` (fault_models.jl, not yet implemented) is anticipating,
    not something `ColoredNoise` alone should try to capture.
  - Vettoretti et al. (more recent; exact citation not recalled with
    confidence) extend this toward sensor behavior over full wear-time
    (warm-up period, sensitivity drift over a ~10-day wear cycle) — worth
    a look if wear-time-dependent fidelity ever matters more than a
    fixed-statistics model.

MODELING BOUNDARY, worth deciding explicitly before implementing: the
interstitial-vs-plasma glucose physiological lag is arguably already
represented inside Hovorka's own state structure (however `G_t` is
derived from the model's compartments) — `ColoredNoise` here should
represent the SENSOR's own electronic/measurement error on top of
whatever "true" value the model already provides, not re-introduce the
same physiological lag a second time. Not resolved here; flagging so
it isn't double-counted when `sample_noise` is implemented.
"""
struct ColoredNoise <: AbstractNoiseModel
    σ::Float64
    correlation_time::Float64
end

"""
    ColoredNoiseState

The dynamic memory `ColoredNoise` needs between ticks — just the previous
error draw. `NoNoise` and `GaussianNoise` have no memory, so their
internal_state is `Nothing`; only `ColoredNoise` needs a concrete state
type. This is what "fixed datatypes wherever possible, only where
possible" means at the noise-model granularity.
"""
struct ColoredNoiseState
    prev_error::Float64
end

"""
    sample_noise(config::AbstractNoiseModel, state, ctx::TickContext) -> (Δerror, new_state)

Draws a fresh error contribution and threads internal_state, per the
unified config/internal_state contract. Dispatches on the CONFIG type;
`state`'s type is whatever that config's own internal_state is
(`Nothing` for `NoNoise`/`GaussianNoise`, `ColoredNoiseState` for
`ColoredNoise`). Draws come from `ctx.rng`, not the global RNG, so a
seeded run is reproducible.
"""
function sample_noise end

sample_noise(::NoNoise, ::Nothing, ctx::TickContext) = (0.0, nothing)
sample_noise(c::GaussianNoise, ::Nothing, ctx::TickContext) = (c.σ * randn(ctx.rng), nothing)

function sample_noise(c::ColoredNoise, s::ColoredNoiseState, ctx::TickContext)
    # AR(1) discretization of an Ornstein-Uhlenbeck process:
    #   ρ = exp(-dt/τ),  error_t = ρ·error_{t-1} + σ·sqrt(1-ρ²)·w_t
    # so the stationary standard deviation is σ regardless of dt.
    # Now that `ctx` carries `dt`, ρ is computed properly — an earlier
    # version used `correlation_time` directly AS ρ because the signature
    # had no dt available, which made the correlation structure depend on
    # tick spacing in a way the config didn't express.
    ρ = exp(-ctx.dt / c.correlation_time)
    new_error = ρ * s.prev_error + c.σ * sqrt(max(1 - ρ^2, 0.0)) * randn(ctx.rng)
    return (new_error, ColoredNoiseState(new_error))
end


"""
    initial_noise_state(model::AbstractNoiseModel)

The internal state a noise model needs on tick zero. `nothing` for
memoryless models; a real object for models with memory.

## Why this exists

`ColoredNoise` is autoregressive — carrying the previous error IS the model
— and `sample_noise(::ColoredNoise, ::ColoredNoiseState, ctx)` was written
correctly. But every call site built `SensorState(-Inf, 0.0, nothing)` by
hand, so a `ColoredNoise` sensor was handed `nothing` and died with a
MethodError. The only non-white noise model in the package could not be
used at all, and nothing noticed because nothing tested it.

Hand-constructing the initial state at each call site is what made that
possible. This function is the single place that knows, and
`initial_sensor_states` is the single place that calls it.
"""
initial_noise_state(::NoNoise) = nothing
initial_noise_state(::GaussianNoise) = nothing
initial_noise_state(::ColoredNoise) = ColoredNoiseState(0.0)
