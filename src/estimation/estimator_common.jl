# src/estimation/estimator_common.jl
#
# Why P0 must be scaled per state:  tex/main.tex [TEX:scaled-covariance]
#
# Shared across every estimator type: (1) the model must be design-capable
# — checked via a TRAIT, not a type constraint, since a model can hold
# both the simulator and design roles at once (see is_simulator_capable/
# is_design_capable in InsulinGlucoseControl.jl) and Julia can't express
# "either role, or both" as a `<:` bound; and (2) Q (process noise
# covariance) and R (measurement noise covariance) are only valid at
# fixed dimensions derived from the model and sensor they're paired with.
# Both checks happen once here rather than duplicated in every *Config
# constructor.

"""
    assert_design_capable(model::AbstractModel)

Hard check, not a type constraint: throws unless `is_design_capable(model)`
is `true`. An earlier draft tried to enforce this via a disjoint
`DesignModel` supertype — that broke the "Hovorka can be both roles"
requirement, since Julia doesn't allow one concrete type to subtype two
abstract types. This is the corrected version: an ordinary runtime
assertion, called from `validate_qr_dims` below.
"""
function assert_design_capable(model::AbstractModel)
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable (is_design_capable returned false) — " *
        "estimators must operate on a design-capable model (dedicated reduced model, or a " *
        "dual-role model like Hovorka), never a simulator-only model."))
    return nothing
end

"""
    validate_qr_dims(model::AbstractModel, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64})

First asserts `is_design_capable(model)` via `assert_design_capable`
(inclusive OR against simulator-capability — a dual-role model like
Hovorka passes; a model that is ONLY simulator-capable does not).

Then: Q must be `n × n` where `n = length(state_names(model))` — the
model's true (post-simplification) state count, model-agnostic since it
goes through `state_names` rather than any model-specific field.

R must be `m × m` where `m = length(sensor.configs)` — the number of
states THIS SensorModel actually senses, which can be a strict subset of
the model's states (e.g. Hovorka has 10 states but a CGM-only
SensorModel senses just `G_t`). R's dimensionality is therefore a
property of the sensor pairing, not the model alone — the same estimator
config paired with a richer sensor set needs a differently-shaped R.
"""
function validate_qr_dims(model::AbstractModel, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64})
    assert_design_capable(model)
    n = length(state_names(model))
    size(Q) == (n, n) || throw(DimensionMismatch(
        "Q is $(size(Q)) but model has $(n) states ($(state_names(model))) — Q must be $(n)×$(n)."))
    m = length(sensor.configs)
    size(R) == (m, m) || throw(DimensionMismatch(
        "R is $(size(R)) but sensor senses $(m) states ($(collect(keys(sensor.configs)))) — R must be $(m)×$(m)."))
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────
# Shared numerical helpers for the estimator family.
# ─────────────────────────────────────────────────────────────────────────

"""
    numerical_jacobian(f, x::Vector{Float64}; step=1e-6) -> Matrix{Float64}

Central-difference Jacobian of `f: R^n -> R^m`, returned `m × n`.

DELIBERATELY finite-difference rather than ForwardDiff, even though
ForwardDiff is already a dependency: the functions differentiated here
(`advance`, and measurement maps built on it) go through
`remake`/`solve` on an MTK problem, and Dual-number propagation through an
adaptive ODE solve is a known area of SciML friction that could not be
verified without a runtime. Central differences always work; they are just
slower and less accurate. Swapping in ForwardDiff is a contained change
once the pipeline is confirmed running.

`step` is absolute, not relative — states here span very different
magnitudes (glucose masses vs. dimensionless insulin action), so a single
relative step is not obviously better. Tune per-model if the EKF behaves
badly.
"""
function numerical_jacobian(f, x::Vector{Float64}; step::Float64 = 1e-6)
    f0 = f(x)
    m, n = length(f0), length(x)
    J = Matrix{Float64}(undef, m, n)
    for j in 1:n
        xp = copy(x); xm = copy(x)
        xp[j] += step
        xm[j] -= step
        J[:, j] = (f(xp) .- f(xm)) ./ (2step)
    end
    return J
end

"""
    measurement_map(model, sensor) -> Function

Builds `h(x) -> Vector{Float64}`, the map from a state vector to the
predicted sensor readings, ordered by `sensed_names(sensor)` so it always
matches the ordering `R` was built against.
"""
measurement_map(model::AbstractModel, sensor::SensorModel) =
    x -> [observable_value(model, sym, x) for sym in sensed_names(sensor)]

"""
    sample_process_noise(Q::Matrix{Float64}, rng) -> Vector{Float64}

Zero-mean Gaussian draw with covariance `Q`, via a Cholesky factor.
Used by the particle filter. A small diagonal jitter is added before
factorizing because a `Q` with zero rows (a state modeled as noiseless)
is otherwise not positive definite and would throw.
"""
function sample_process_noise(Q::Matrix{Float64}, rng::AbstractRNG)
    n = size(Q, 1)
    L = cholesky(Symmetric(Q + 1e-12 * LinearAlgebra.I)).L
    return L * randn(rng, n)
end

"""
    gaussian_loglik(residual::Vector{Float64}, R::Matrix{Float64}) -> Float64

Log of the unnormalized Gaussian likelihood `-0.5 · rᵀ R⁻¹ r`. The
normalizing constant is omitted because every use here is a *relative*
weight comparison, where a shared constant cancels.
"""
gaussian_loglik(residual::Vector{Float64}, R::Matrix{Float64}) =
    -0.5 * dot(residual, Symmetric(R) \ residual)


"""
    belief_covariance(state) -> Union{Matrix{Float64},Nothing}

The estimator's covariance, or `nothing` for estimators that do not carry
one. Mirrors `belief_mean`, and returns `nothing` rather than throwing
because "this filter has no covariance" is a normal fact about MHE and FIE,
not an error.

## Why this exists

`SimulationTrace` recorded `x̂` but never `P`, so nothing downstream could
tell a CONFIDENTLY WRONG filter from a CORRECTLY UNCERTAIN one — NEES, the
standard consistency test, was uncomputable. That matters most for dual
control, which probes specifically to reduce posterior uncertainty: the
quantity being optimized was the one quantity not recorded.

Deliberately a nullable accessor rather than a required interface method.
Requiring every estimator to produce a covariance would force MHE and FIE
to invent one.
"""
belief_covariance(::Any) = nothing

"""
    tuned_qr(component::Symbol, model, sensor; q_fallback = 0.01, r_fallback = 0.01)
        -> (Q, R)

Process and measurement covariances built from the TUNED noise scales for
this component and model, falling back to the given fractions.

# WHY THIS EXISTS

`UKFConfig(model, sensor, Q, R)` required two matrices, so the shortest
correct call to construct an estimator was four arguments, two of which the
caller had to build with `scaled_covariance` first — and the tuned scales
sitting in the registry were used by nobody. This makes
`UKFConfig(model, sensor)` the intended call and routes it through the
values that were actually tuned.

BUILT WITH `scaled_covariance`, NOT `I`. The per-state scaling is not
optional here: Hovorka's states span `Q1 ~ 1e2` to `x1 ~ 1e-3`, and an
isotropic covariance makes a sigma-point filter throw. That defect appeared
four separate times in this codebase before the scaled constructor existed,
which is why this helper cannot be written any other way.
"""
function tuned_qr(component::Symbol, model::AbstractModel, sensor::SensorModel;
                   q_fallback::Real = 0.01, r_fallback::Real = 0.01)
    q = tuned_or(component, model, :Q_scale, q_fallback)
    r = tuned_or(component, model, :R_scale, r_fallback)
    Q = scaled_covariance(model, q)
    nr = length(sensed_names(sensor))
    R = Matrix{Float64}(r * LinearAlgebra.I, nr, nr)
    return (Q, R)
end
