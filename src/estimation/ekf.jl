# src/estimation/ekf.jl
#
# Extended Kalman Filter: linearize the nonlinear transition and
# measurement maps about the current estimate, then run the standard
# linear Kalman recursion.
#
# NOTE ON THE THESIS'S NONLINEARITY CLAIM: unlike the UKF (which
# propagates sigma points through the full nonlinear model and forms no
# Jacobian), the EKF *is* a local linearization. If the dual-control
# argument rests on operating against the true nonlinear structure, this
# estimator is the weaker option for that claim and is best treated as a
# baseline to compare against rather than the production filter.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@haseltineCritical]  critical evaluation of EKF against moving-
#                         horizon estimation — the standard reference for
#                         WHEN the EKF fails on constrained nonlinear
#                         systems. Directly relevant to this test bed's
#                         comparative purpose: it is the paper that
#                         motivates having MHE/FIE here at all.

"""
    EKFConfig{M<:AbstractModel} <: AbstractEstimator

    model   :: M                — the model this linearizes around; must satisfy is_design_capable
    sensor  :: SensorModel      — retained for canonical measurement ordering (matches R)
    Q       :: Matrix{Float64}  — process noise covariance, n_states × n_states
    R       :: Matrix{Float64}  — measurement noise covariance, n_sensed × n_sensed
    fd_step :: Float64          — finite-difference step for both Jacobians
"""
struct EKFConfig{M<:AbstractModel} <: AbstractEstimator
    model::M
    sensor::SensorModel
    Q::Matrix{Float64}
    R::Matrix{Float64}
    jitter::Float64
    fd_step::Float64
end

function EKFConfig(model::M, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64};
                    jitter::Real = 1e-9,
                    fd_step::Float64 = 1e-6) where {M<:AbstractModel}
    validate_qr_dims(model, sensor, Q, R)
    EKFConfig{M}(model, sensor, Q, R, Float64(jitter), fd_step)
end

"""
    EKFState

    x̂ :: Vector{Float64} — belief mean
    P :: Matrix{Float64} — belief covariance
"""
struct EKFState
    x̂::Vector{Float64}
    P::Matrix{Float64}
end

belief_mean(s::EKFState) = s.x̂
belief_covariance(s::EKFState) = s.P

"""
    step_estimator(cfg::EKFConfig, state::EKFState, u_reported, y, ctx::TickContext)
        -> (x̂, new_state::EKFState)

Standard EKF predict/update. `ctx.t` is the START of the interval being
predicted across and `u_reported` is what was applied over it, so
`ctx.d_forecast(ctx.t)` gives the matching disturbance — same convention
as the UKF.

The transition Jacobian `F` is the derivative of one `advance` call with
respect to the state, computed by central differences: this costs `2n`
extra ODE solves per tick (20 for Hovorka), comparable to the UKF's
`2n+1`. The EKF is therefore NOT meaningfully cheaper than the UKF here,
which is worth knowing — the usual argument for EKF over UKF is cost, and
with a numerically-differentiated ODE model that argument largely
evaporates.

Uses the Joseph form for the covariance update, which stays symmetric and
positive-definite under round-off far better than the shorter
`(I − KH)P`.
"""
function step_estimator(cfg::EKFConfig, state::EKFState, u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    u_prev = input_vector(control_input_names(cfg.model), u_reported)
    d_prev = ctx.d_forecast(ctx.t)

    # --- predict ---
    f = x -> advance(cfg.model, x, u_prev, d_prev, ctx.t, ctx.dt)
    x_pred = f(state.x̂)
    F = numerical_jacobian(f, state.x̂; step = cfg.fd_step)
    P_pred = F * state.P * F' + cfg.Q

    # --- update ---
    # Predict-only on a tick with no fresh sample; see UKF for why.
    if !has_fresh(y)
        return x_pred, EKFState(x_pred, Matrix(Symmetric(P_pred)))
    end

    ridx = fresh_indices(cfg.sensor, y)
    R = cfg.R[ridx, ridx]

    h = measurement_map(cfg.model, cfg.sensor)
    H = numerical_jacobian(h, x_pred; step = cfg.fd_step)[ridx, :]
    y_pred = h(x_pred)[ridx]
    y_actual = [y[sym] for sym in y.fresh]

    # RIDGE on the innovation covariance, matching the UKF and KF. The EKF
    # was the only filter here without one: `S = H*P*H' + R` was inverted
    # bare. It happens to work while `R` is well-conditioned, but a nearly
    # unobservable direction makes `S` ill-conditioned and the solve then
    # produces a huge gain rather than failing loudly — the quiet version of
    # the PosDefException the other two filters are guarded against.
    S = Matrix(Symmetric(H * P_pred * H' + R + cfg.jitter * LinearAlgebra.I))
    K = P_pred * H' / S
    x_new = x_pred .+ K * (y_actual .- y_pred)

    IKH = LinearAlgebra.I - K * H
    P_new = Matrix(Symmetric(IKH * P_pred * IKH' + K * R * K'))

    return x_new, EKFState(x_new, P_new)
end

"""
    EKFConfig(model, sensor; kwargs...)

Two-argument form: `Q` and `R` come from the TUNED noise scales for
this model when the registry has an entry, and from `scaled_covariance`
fallbacks otherwise. See `tuned_qr` for why the scaled constructor is
not optional. An explicit `Q`/`R` still wins.
"""
function EKFConfig(model::AbstractModel, sensor::SensorModel; kwargs...)
    Q, R = tuned_qr(:ekf, model, sensor)
    return EKFConfig(model, sensor, Q, R; kwargs...)
end
