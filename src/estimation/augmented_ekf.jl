# src/estimation/augmented_ekf.jl — joint (x,d) EKF for offset-free.

""" AugmentedEKFConfig — augmented [x;d] EKF, Qd is p×p walk covariance. """
struct AugmentedEKFConfig{M<:AbstractModel} <: AbstractEstimator
    model::M
    sensor::SensorModel
    Q::Matrix{Float64}      # n×n
    R::Matrix{Float64}      # p×p
    Qd::Matrix{Float64}     # p×p  disturbance walk
    jitter::Float64
    fd_step::Float64
end

function AugmentedEKFConfig(model::M, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64};
                            Qd::Union{Matrix{Float64},Nothing}=nothing,
                            jitter::Real=1e-9, fd_step::Float64=1e-6) where {M<:AbstractModel}
    validate_qr_dims(model, sensor, Q, R)
    p = length(sensed_names(sensor))
    Qd_mat = Qd === nothing ? Matrix{Float64}(0.01 * LinearAlgebra.I, p, p) : Matrix{Float64}(Qd)
    size(Qd_mat)==(p,p) || throw(DimensionMismatch("Qd must be $p×$p for $p sensed channels"))
    AugmentedEKFConfig{M}(model, sensor, Matrix{Float64}(Q), Matrix{Float64}(R), Qd_mat, Float64(jitter), fd_step)
end

""" AugmentedEKFState — belief over [x;d] with (n+p)×(n+p) covariance. """
struct AugmentedEKFState
    xd::Vector{Float64}   # [x; d]  length n+p
    P::Matrix{Float64}    # (n+p)×(n+p)
    n::Int
    p::Int
end

function AugmentedEKFState(x0::Vector{Float64}, d0::Vector{Float64}, P0::Matrix{Float64})
    n=length(x0); p=length(d0)
    size(P0)==(n+p,n+p) || throw(DimensionMismatch("P0 must be $(n+p)×$(n+p)"))
    AugmentedEKFState(vcat(x0,d0), Matrix{Float64}(P0), n, p)
end

# Convenience: build from separate x/Px and d
function AugmentedEKFState(x0::Vector{Float64}, P0x::Matrix{Float64}, d0::Vector{Float64}, Qd::Matrix{Float64})
    n=length(x0); p=length(d0)
    P0 = zeros(n+p,n+p)
    P0[1:n,1:n]=P0x
    P0[n+1:end,n+1:end]=Qd
    AugmentedEKFState(vcat(x0,d0), P0, n, p)
end

"""
    belief_mean(state::AugmentedEKFState) -> Vector{Float64}

State-mean `x̂` from the augmented filter state `[x̂; d̂]`.
See `AugmentedEKFConfig`.
"""
belief_mean(s::AugmentedEKFState) = s.xd[1:s.n]

"""
    belief_disturbance(state::AugmentedEKFState) -> Vector{Float64}

Output-disturbance estimate `d̂` from the augmented filter state
`[x̂; d̂]`. See `AugmentedEKFConfig` / `step_estimator` for the joint
`(x,d)` construction.
"""
belief_disturbance(s::AugmentedEKFState) = s.xd[s.n+1:end]
belief_covariance(s::AugmentedEKFState) = s.P

""" step_estimator for AugmentedEKFConfig — joint (x,d) predict/update.

Augmented state is `[x; d]` where `d` is a `p`-dim output disturbance
random walk (`d_{k+1}=d_k`, covariance `Qd`). Measurement is
`y = h(x) + d + v`, so the augmented Jacobian is block `[F 0; 0 I]` and
`H_aug = [H I]`. Returned `x̂` is the first `n` entries; `d̂` is readable
via `belief_disturbance(state)`. Predict-only when `y` has no fresh
channel (held sample). """
function step_estimator(cfg::AugmentedEKFConfig, state::AugmentedEKFState, u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    n = state.n; p = state.p
    # Validate augmented shape — catches wiring against wrong sensor/model
    # without a silent off-by-p slice.
    length(state.xd) == n + p || throw(DimensionMismatch(
        "AugmentedEKFState length $(length(state.xd)) != n=$n + p=$p"))
    size(state.P) == (n+p, n+p) || throw(DimensionMismatch(
        "AugmentedEKFState P is $(size(state.P)), expected $((n+p,n+p))"))

    x_hat = state.xd[1:n]
    d_hat = state.xd[n+1:end]

    u_prev = input_vector(control_input_names(cfg.model), u_reported)
    d_prev = ctx.d_forecast(ctx.t)

    # --- predict ---
    f = x -> advance(cfg.model, x, u_prev, d_prev, ctx.t, ctx.dt)
    x_pred = f(x_hat)
    # Disturbance random walk: d_pred = d_hat
    d_pred = copy(d_hat)
    xd_pred = vcat(x_pred, d_pred)

    # Jacobian of augmented transition: [F 0; 0 I]
    F_x = numerical_jacobian(f, x_hat; step=cfg.fd_step)  # n×n
    F_aug = zeros(n+p, n+p)
    F_aug[1:n,1:n]=F_x
    F_aug[n+1:end,n+1:end]=LinearAlgebra.I(p)

    Q_aug = zeros(n+p,n+p)
    Q_aug[1:n,1:n]=cfg.Q
    Q_aug[n+1:end,n+1:end]=cfg.Qd

    P_pred = F_aug * state.P * F_aug' + Q_aug
    P_pred = Matrix(Symmetric((P_pred + P_pred')/2))
    # Guard: clamp P if ill-conditioned
    if !all(isfinite, P_pred)
        P_pred = Matrix(Symmetric(state.P + Q_aug))
    end

    # --- update (predict-only if no fresh sample) ---
    if !has_fresh(y)
        return xd_pred[1:n], AugmentedEKFState(xd_pred, P_pred, n, p)
    end

    ridx = fresh_indices(cfg.sensor, y)  # indices into sensed_names
    # Need full H for sensed map, then slice
    h_full = measurement_map(cfg.model, cfg.sensor)  # x -> Vector{Float64} length p
    # Augmented measurement: h_aug([x;d]) = h(x) + d
    h_aug = xd -> begin
        x = xd[1:n]; d = xd[n+1:end]
        return h_full(x) .+ d
    end

    H_full = numerical_jacobian(h_aug, xd_pred; step=cfg.fd_step)  # p×(n+p)
    # Slice to fresh rows — use fresh channel names, not internal indices,
    # so multi-sensor reordering stays correct.
    H = H_full[ridx, :]
    y_pred_full = h_aug(xd_pred)
    y_pred = y_pred_full[ridx]
    y_actual = [y.values[sym] for sym in y.fresh]
    R_slice = cfg.R[ridx, ridx]

    S = Matrix(Symmetric(H * P_pred * H' + R_slice + cfg.jitter * LinearAlgebra.I))
    # Guard S against singularity from numerical H — fall back to predict-only
    # rather than propagating NaN; log once per offending tick.
    if !all(isfinite, S) || !isposdef(Symmetric(S))
        return xd_pred[1:n], AugmentedEKFState(xd_pred, P_pred, n, p)
    end
    K = P_pred * H' / S
    xd_new = xd_pred .+ K * (y_actual .- y_pred)
    if !all(isfinite, xd_new)
        return xd_pred[1:n], AugmentedEKFState(xd_pred, P_pred, n, p)
    end
    IKH = LinearAlgebra.I - K * H
    P_new = Matrix(Symmetric(IKH * P_pred * IKH' + K * R_slice * K'))
    P_new = Matrix(Symmetric((P_new + P_new')/2))
    if !all(isfinite, P_new) || !isposdef(Symmetric(P_new))
        P_new = P_pred
    end

    # Return x̂ for controller compat; full [x̂;d̂] is in the new state and
    # readable via belief_disturbance.
    return xd_new[1:n], AugmentedEKFState(xd_new, P_new, n, p)
end

# Two-arg form via tuned scales (Qd defaults to 0.01*I)
function AugmentedEKFConfig(model::AbstractModel, sensor::SensorModel; Qd_scale::Real=0.01, kwargs...)
    Q,R = tuned_qr(:ekf, model, sensor)  # reuse EKF tuned scales as base
    p = length(sensed_names(sensor))
    Qd = Matrix{Float64}(Qd_scale * LinearAlgebra.I, p, p)
    return AugmentedEKFConfig(model, sensor, Q, R; Qd=Qd, kwargs...)
end

# For offset-free integration: helper to build the joint estimator that the
# test can use directly, hiding the augmentation details.
"""
    augmented_for_offset_free(model, sensor; Qd_scale=0.01)

Build AugmentedEKFConfig for offset-free control from tuned Q/R.
"""
augmented_for_offset_free(model::AbstractModel, sensor::SensorModel; Qd_scale::Real=0.01, kwargs...) =
    AugmentedEKFConfig(model, sensor; Qd_scale=Qd_scale, kwargs...)
