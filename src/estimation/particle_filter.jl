# src/estimation/particle_filter.jl
#
# Bootstrap particle filter (sequential importance resampling): propagate
# each particle through the full nonlinear model with sampled process
# noise, weight by measurement likelihood, resample when the effective
# sample size degrades.
#
# Like the UKF and unlike the EKF, this forms no Jacobian and makes no
# Gaussian assumption about the posterior — it is the strongest of the
# three on the "operates against the true nonlinear structure" argument,
# at the highest computational cost (n_particles ODE solves per tick).
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@doucetTutorial]      tutorial on particle filtering and smoothing —
#                          the standard reference for the resampling
#                          schemes and degeneracy diagnostics this
#                          implementation will need
#   [@bayardImplicit2010]  particle filtering used inside a dual control
#                          scheme; relevant given dual_control/ is where
#                          this estimator is ultimately headed

"""
    ParticleFilterConfig{M<:AbstractModel} <: AbstractEstimator

    model        :: M                — model particles are propagated through
    sensor       :: SensorModel      — canonical measurement ordering (matches R)
    Q            :: Matrix{Float64}  — process noise covariance
    R            :: Matrix{Float64}  — measurement noise covariance
    n_particles  :: Int              — particle count
    ess_fraction :: Float64          — resample when ESS < ess_fraction · n_particles
"""
struct ParticleFilterConfig{M<:AbstractModel} <: AbstractEstimator
    model::M
    sensor::SensorModel
    Q::Matrix{Float64}
    R::Matrix{Float64}
    n_particles::Int
    ess_fraction::Float64
end

function ParticleFilterConfig(model::M, sensor::SensorModel, Q::Matrix{Float64},
                               R::Matrix{Float64}, n_particles::Int;
                               ess_fraction::Float64 = 0.5) where {M<:AbstractModel}
    validate_qr_dims(model, sensor, Q, R)
    n_particles > 0 || throw(ArgumentError("n_particles must be positive, got $(n_particles)"))
    0 < ess_fraction <= 1 || throw(ArgumentError("ess_fraction must be in (0,1], got $(ess_fraction)"))
    ParticleFilterConfig{M}(model, sensor, Q, R, n_particles, ess_fraction)
end

"""
    ParticleFilterState

    particles :: Matrix{Float64} — n_states × n_particles
    weights   :: Vector{Float64} — length n_particles, normalized
"""
struct ParticleFilterState
    particles::Matrix{Float64}
    weights::Vector{Float64}
end

"""
    ParticleFilterState(x₀, P₀, n_particles, rng)

Initializes a cloud by drawing `n_particles` samples around `x₀` with
covariance `P₀`, and uniform weights.
"""
function ParticleFilterState(x0::Vector{Float64}, P0::Matrix{Float64},
                              n_particles::Int, rng::AbstractRNG)
    particles = Matrix{Float64}(undef, length(x0), n_particles)
    for i in 1:n_particles
        particles[:, i] = x0 .+ sample_process_noise(P0, rng)
    end
    return ParticleFilterState(particles, fill(1.0 / n_particles, n_particles))
end

belief_mean(s::ParticleFilterState) = s.particles * s.weights ./ sum(s.weights)

"""
    belief_covariance(s::ParticleFilterState)

SAMPLE covariance of the particle cloud. Unlike the Kalman family this is
an estimate from a finite sample, not a propagated quantity, so it is
noisier and degrades as the cloud degenerates — which is exactly when a
particle filter is in trouble and worth watching.
"""
function belief_covariance(s::ParticleFilterState)
    X = s.particles
    n = size(X, 2)
    n < 2 && return nothing
    μ = sum(X, dims = 2) ./ n
    D = X .- μ
    return Matrix((D * D') ./ (n - 1))
end

"""
    systematic_resample(weights, rng) -> Vector{Int}

Systematic resampling: one uniform draw, then evenly-spaced strata.
Chosen over multinomial resampling because it has strictly lower variance
for the same cost, which is the standard recommendation.
"""
function systematic_resample(weights::Vector{Float64}, rng::AbstractRNG)
    n = length(weights)
    positions = (rand(rng) .+ collect(0:n-1)) ./ n
    cumulative = cumsum(weights)
    cumulative[end] = 1.0            # guard against round-off leaving < 1
    indices = Vector{Int}(undef, n)
    i, j = 1, 1
    while i <= n
        if positions[i] < cumulative[j]
            indices[i] = j
            i += 1
        else
            j = min(j + 1, n)
        end
    end
    return indices
end

"""
    step_estimator(cfg::ParticleFilterConfig, state::ParticleFilterState, u_reported, y, ctx)
        -> (x̂, new_state::ParticleFilterState)

Bootstrap filter step. `x̂` is the weighted mean of the cloud — a single
general-purpose point estimate, since that is what `step_control` and any
downstream consumer expects. The full cloud stays in `new_state`, so
nothing is lost for consumers that want the distribution.

Weights are computed in log space and shifted by their maximum before
exponentiating; this is the standard guard against every weight
underflowing to zero when the likelihood is sharp, which silently
produces `NaN` on normalization.

Resamples only when the effective sample size falls below
`ess_fraction · n_particles`, rather than every tick — resampling always
would discard information and accelerate particle impoverishment.
"""
function step_estimator(cfg::ParticleFilterConfig, state::ParticleFilterState,
                         u_reported::Dict{Symbol,Float64}, y::SensorReading,
                         ctx::TickContext)
    u_prev = input_vector(control_input_names(cfg.model), u_reported)
    d_prev = ctx.d_forecast(ctx.t)
    h = measurement_map(cfg.model, cfg.sensor)
    fresh = has_fresh(y)
    ridx = fresh ? fresh_indices(cfg.sensor, y) : Int[]
    R = fresh ? cfg.R[ridx, ridx] : cfg.R
    y_actual = [y[sym] for sym in y.fresh]

    n_states, n_p = size(state.particles)

    # Deterministic part first, through the ensemble path so the cloud can
    # be propagated in parallel and the parameter map is built once rather
    # than n_particles times.
    cloud = [state.particles[:, i] for i in 1:n_p]
    advanced = propagate_ensemble(cfg.model, cloud, u_prev, d_prev, ctx.t, ctx.dt;
                                   ensemble_alg = ctx.ensemble_alg)

    # Process-noise draws stay SERIAL and in index order even when the
    # propagation above is threaded. Drawing inside a parallel loop would
    # make the sequence depend on scheduling, destroying reproducibility
    # and the common-random-numbers property that tuning relies on.
    propagated = Matrix{Float64}(undef, n_states, n_p)
    logw = Vector{Float64}(undef, n_p)
    for i in 1:n_p
        xi = advanced[i] .+ sample_process_noise(cfg.Q, ctx.rng)
        propagated[:, i] = xi
        # On a tick with no fresh sample the weights are carried unchanged:
        # reweighting against a HELD measurement would repeatedly reward the
        # same particles and collapse the cloud. Propagation still happens.
        logw[i] = fresh ?
            log(state.weights[i] + 1e-300) + gaussian_loglik(y_actual .- h(xi)[ridx], R) :
            log(state.weights[i] + 1e-300)
    end

    logw .-= maximum(logw)              # underflow guard
    w = exp.(logw)
    w ./= sum(w)

    # Never resample on a stale tick — ESS has not changed for an
    # informational reason, so resampling would only lose diversity.
    ess = 1.0 / sum(abs2, w)
    if fresh && ess < cfg.ess_fraction * n_p
        idx = systematic_resample(w, ctx.rng)
        propagated = propagated[:, idx]
        w = fill(1.0 / n_p, n_p)
    end

    new_state = ParticleFilterState(propagated, w)
    return belief_mean(new_state), new_state
end
