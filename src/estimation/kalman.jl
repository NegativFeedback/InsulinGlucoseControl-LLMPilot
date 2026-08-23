# src/estimation/kalman.jl
#
# The plain, un-extended Kalman filter.
#
# ── WHY THIS IS NOT THE EKF WITH A FLAG ──────────────────────────────
#
# The EKF re-linearizes about the current estimate every tick; that is
# what the "extended" means. A plain KF does not linearize at all — it is
# handed a linear model and never revisits it. So the two differ in what
# they REQUIRE, not merely in how they are configured:
#
#   EKF  needs a nonlinear model and derivatives it can evaluate anywhere
#   KF   needs a `LinearizedModel`, and refuses anything else
#
# Requiring the artifact is the point. It makes the filter's linearization
# the SAME object the controller's is, so a linear-MPC + KF pair is
# provably predicting about identical operating points. Two components
# each linearizing privately cannot promise that, and any disagreement
# between them would be invisible in the trace.
#
# ── WHAT THIS BUYS, AND WHAT IT COSTS ────────────────────────────────
#
# Buys: no Jacobian evaluation per tick, no sigma points, no ODE solves in
# the predict step — just two matrix products. It is by far the cheapest
# estimator here.
#
# Costs: the filter is only as good as the operating point it was built
# about. Away from it the model is simply wrong, and — unlike the UKF or
# EKF — nothing in the algorithm notices. The covariance will happily
# report high confidence in a biased estimate. That is inherent to the
# method, not a defect of this implementation, and it is the reason to
# compare it against the UKF on the same plant rather than to adopt it.
#
# ── LITERATURE ───────────────────────────────────────────────────────
#   Kalman, R.E. "A New Approach to Linear Filtering and Prediction
#   Problems." J. Basic Eng. 82(1):35-45, 1960. DOI: 10.1115/1.3662552
#   NOT currently in docs/src/refs.bib.

"""
    KalmanConfig(linmodel::LinearizedModel, sensor, Q, R)

Plain Kalman filter against a precomputed linearization.

`linmodel` MUST be a `LinearizedModel` — see the file header for why that
is a requirement rather than a convenience. Pass the SAME artifact the
controller holds if you want the pair to agree.

`Q` and `R` follow the same conventions as `UKFConfig`/`EKFConfig`:
process-noise covariance over the full state, measurement-noise covariance
over `sensed_names(sensor)` in that order.
"""
struct KalmanConfig{L<:LinearizedModel} <: AbstractEstimator
    model::L
    sensor::SensorModel
    Q::Matrix{Float64}
    R::Matrix{Float64}
    jitter::Float64
    schedule::Union{GainSchedule,Nothing}
end

function KalmanConfig(model::LinearizedModel, sensor::SensorModel,
                       Q::Matrix{Float64}, R::Matrix{Float64}; jitter::Real = 1e-9,
                       schedule::Union{GainSchedule,Nothing} = nothing)
    validate_qr_dims(model, sensor, Q, R)
    if length(model.points) > 1 && schedule === nothing
        throw(ArgumentError("""
            This LinearizedModel has $(length(model.points)) operating points, so the filter
            must be told how to schedule between them:

                schedule = GainSchedule([:Q1], 15.0)

            Pass the SAME GainSchedule the controller uses if you want the pair to switch
            together — otherwise they can be predicting about different linearizations of
            the same plant, which is invisible in the trace."""))
    end
    schedule === nothing || schedule_indices(model, schedule)
    return KalmanConfig{typeof(model)}(model, sensor, Q, R, Float64(jitter), schedule)
end

"""
    KalmanConfig(model::LinearizedModel, sensor; jitter, schedule)

Two-argument form: `Q` and `R` come from the TUNED noise scales for
`:kalman` against this model, via `tuned_qr`.

The four-argument form required the caller to build both matrices with
`scaled_covariance` before they could construct a filter at all, which is
why `UKFConfig` and `EKFConfig` grew the same shortcut. This one was
missed when they were added — the plain Kalman filter is the only estimator
in the package that still demanded four arguments.
"""
KalmanConfig(model::LinearizedModel, sensor::SensorModel; kwargs...) =
    KalmanConfig(model, sensor, tuned_qr(:kalman, model, sensor)...; kwargs...)

function KalmanConfig(model::AbstractModel, ::SensorModel, ::Matrix{Float64},
                       ::Matrix{Float64}; kwargs...)
    throw(ArgumentError("""
        KalmanConfig requires a LinearizedModel, got $(typeof(model)).

        The plain Kalman filter does not linearize — that is what distinguishes it from
        the EKF. Build the artifact first and share it with the controller:

            lin  = build_linearization(model; n_points = 1, dt = 5.0)
            ctrl = LinearMPCController(lin, horizon, dt, target)
            est  = KalmanConfig(lin, sensor, Q, R)

        Use EKFConfig or UKFConfig if you want a filter that handles the nonlinear model
        directly."""))
end

"""
    KalmanState(x̂, P)

Belief mean and covariance — the same shape as `EKFState`, so the two are
interchangeable at call sites that only read `belief_mean`.
"""
struct KalmanState
    x̂::Vector{Float64}
    P::Matrix{Float64}
    active_point::Int
end
KalmanState(x̂::Vector{Float64}, P::Matrix{Float64}) = KalmanState(x̂, P, 0)

belief_mean(s::KalmanState) = s.x̂
belief_covariance(s::KalmanState) = s.P

"""
    step_estimator(cfg::KalmanConfig, state, u_reported, y, ctx)

Standard linear predict/update.

PREDICT uses the artifact's own `advance` for the mean (so the affine
`f0` term is included — an operating point is generally not an
equilibrium) and the artifact's discrete `Ad` for the covariance. Using
`advance` for one and `Ad` for the other is deliberate: the mean should
carry the affine offset, the covariance should not.

UPDATE is skipped entirely when nothing is fresh, matching the UKF: a
correction against a held sensor value would condition on the same
observation repeatedly and contract `P` geometrically, producing a
confident wrong filter with a plausible-looking trace.

The measurement matrix `H` is obtained by differencing `observable_value`
about the predicted state. For a linear observable — which every glucose
observable here is, being a state or a state divided by a volume — that
difference is exact, not an approximation.
"""
function step_estimator(cfg::KalmanConfig, state::KalmanState,
                         u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    lm = cfg.model
    u_prev = input_vector(control_input_names(lm), u_reported)
    d_prev = ctx.d_forecast(ctx.t)

    # SAME entry point the controller uses, so a pair sharing an artifact and
    # a schedule cannot end up on different linearizations. This also gives
    # the filter blending for free: under :linear_blend the propagation matrix
    # is the blended one, which is the whole point of blending for an
    # estimator — a discrete jump in Ad puts a discontinuity straight into the
    # covariance.
    Ad, Bd, cd, i = scheduled_dynamics(lm, cfg.schedule, state.x̂,
                                        state.active_point, ctx.dt)
    x_pred = Ad * state.x̂ .+ Bd * u_prev .+ cd
    P_pred = Matrix(Symmetric(Ad * state.P * Ad' .+ cfg.Q))

    has_fresh(y) || return x_pred, KalmanState(x_pred, P_pred, i)

    syms = y.fresh
    ridx = fresh_indices(cfg.sensor, y)
    R = cfg.R[ridx, ridx]

    # H by exact differencing of the observable about x_pred.
    n = length(x_pred)
    H = Matrix{Float64}(undef, length(syms), n)
    base = [observable_value(lm, s, x_pred) for s in syms]
    for j in 1:n
        h = max(1e-6, 1e-6 * abs(x_pred[j]))
        xp = copy(x_pred); xp[j] += h
        H[:, j] = ([observable_value(lm, s, xp) for s in syms] .- base) ./ h
    end

    # `+`, NOT `.+`, with UniformScaling. Broadcasting over a UniformScaling
    # is not a defined operation in Julia and throws
    # `MethodError: no method matching length(::UniformScaling)`. The UKF
    # carries a comment about this exact mistake; this file reproduced it.
    S = Matrix(Symmetric(H * P_pred * H' .+ R + cfg.jitter * LinearAlgebra.I))
    K = (P_pred * H') / S
    innovation = [y[s] for s in syms] .- base
    x_new = x_pred .+ K * innovation
    # Joseph form: numerically better-behaved than (I - KH)P, which loses
    # symmetry and positive-definiteness over a long run.
    IKH = Matrix{Float64}(LinearAlgebra.I, n, n) .- K * H
    P_new = Matrix(Symmetric(IKH * P_pred * IKH' .+ K * R * K'))

    return x_new, KalmanState(x_new, P_new, i)
end


"""
    operating_points(cfg::KalmanConfig) -> Vector{OperatingPoint}

Which points this filter predicts about. Present for the same reason as the
controller's accessor — a run should be able to REPORT its linearization —
and because the filter having no equivalent was a plain asymmetry: the
capability was there, the way to inspect it was not.
"""
operating_points(cfg::KalmanConfig) = cfg.model.points
