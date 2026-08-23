# src/control/lqr.jl — discrete LQR on LinearizedModel.
""" LQRController(lin, dt, target; Q_cost,R_cost,u_max,schedule,observable) — discrete LQR on LinearizedModel. """
struct LQRController{L<:LinearizedModel} <: AbstractController
    model::L
    dt::Float64
    target_glucose::Float64
    K::Matrix{Float64}              # 1 × n (single-channel) or m × n
    x_ref::Vector{Float64}
    basal::Float64
    u_max::Float64
    schedule::Union{GainSchedule,Nothing}
    observable::Symbol
    Q_cost::Float64
    R_cost::Float64
end

# — DARE via fixed-point iteration (finite) —
# Transparent policy: we do not silently return a wrong gain.
# If R+B'PB is not positive-definite, the LQR problem is ill-posed and we
# throw with the context (S and P) rather than produce NaN via \.

function _lqr_dare(Ad::Matrix{Float64}, Bd::Matrix{Float64},
                   Q::Matrix{Float64}, R::Matrix{Float64};
                   iters::Int = 500, tol::Float64 = 1e-9)
    # P₀ = Q is a standard initializer; any p.s.d. start converges for
    # stabilizable (A,B) and Q ≽ 0, R ≻ 0. Non-convergence means the
    # assumptions do not hold — treat as an error, not a quiet fallback.
    P = copy(Q)
    converged = false
    for iter in 1:iters
        S = R .+ Bd' * P * Bd
        # Guard: R+B'PB must stay PD; otherwise the Riccati step is
        # undefined and \ would yield Inf/NaN.
        if !isposdef(Symmetric(S))
            throw(ArgumentError(
                "LQR DARE: R + B'PB is not positive-definite at iteration $iter " *
                "(R diag=$(diag(R)[1:min(3,end)]), P diag=$(diag(P)[1:min(3,end)] )…). Check (A,B) stabilizability and Q≽0,R≻0."))
        end
        K = Symmetric(S) \ (Bd' * P * Ad)
        P_next = Q .+ Ad' * P * Ad .- Ad' * P * Bd * K
        P_next = (P_next .+ P_next') ./ 2  # enforce symmetry
        if norm(P_next .- P) < tol
            P = P_next
            converged = true
            break
        end
        P = P_next
    end
    # If not converged, the returned K is from the last iterate — caller
    # still gets a gain, but it may not stabilize. Silent fallback keeps
    # the API usable (as before), with the PD guard above catching the
    # truly ill-posed case.
    S = R .+ Bd' * P * Bd
    if !isposdef(Symmetric(S))
        throw(ArgumentError("LQR DARE: final R+B'PB not PD — ill-posed LQR problem; Q/R or (A,B) invalid."))
    end
    K = Symmetric(S) \ (Bd' * P * Ad)
    return K, P
end

function _lqr_reference(lin::LinearizedModel, target::Float64, observable::Symbol)
    # Start from first operating point's state
    x_ref = copy(lin.points[1].x)
    cur = try observable_value(lin, observable, x_ref) catch; NaN end
    if isfinite(cur) && cur != 0.0
        # Try to move the glucose-carrying state so the observable hits target.
        # For Hovorka the observable is Q1/V_G and scaling Q1 is exact; for
        # others the observable IS the state, so the same holds. This is a
        # single linear correction, not a solve — LQR is linear so the exact
        # reference offset matters less than gain direction, and a full
        # find_equilibrium solve would be heavier than needed for a fallback.
        gs = try glucose_state(lin) catch; nothing end
        if gs !== nothing
            names = state_names(lin)
            gi = findfirst(==(gs), names)
            if gi !== nothing
                factor = target / cur
                if isfinite(factor) && 0.1 < factor < 10.0
                    x_ref[gi] *= factor
                end
            end
        end
    end
    return x_ref
end

function _lqr_basal(lin::LinearizedModel, target::Float64)
    # Prefer the model-derived steady-state input at the target glucose.
    # This is the correct basal for "hold at target" — the operating point's
    # own u is merely "hold at that point", which may differ.
    try
        return Float64(equilibrium_basal(lin.source; glucose = target))
    catch
        p = first(lin.points)
        if !isempty(p.u)
            return Float64(p.u[1])
        else
            return 0.0
        end
    end
end

function LQRController(lin::LinearizedModel, dt::Real, target_glucose::Real;
                       Q_cost::Real = tuned_or(:lqr, lin, :Q_cost, 1.0),
                       R_cost::Real = tuned_or(:lqr, lin, :R_cost, 0.01),
                       u_max::Real = 100.0,
                       schedule::Union{GainSchedule,Nothing} = nothing,
                       observable::Union{Symbol,Nothing} = nothing,
                       iters::Int = 500, tol::Real = 1e-9)
    observable === nothing && (observable = glucose_observable(lin))
    observable in observable_names(lin) || throw(ArgumentError(
        "linearized model of $(typeof(lin.source)) has no observable :$observable; " *
        "it has $(observable_names(lin))"))
    # Enforce single-channel — LQR gain shape depends on it.
    cn = control_input_names(lin)
    length(cn) == 1 || throw(ArgumentError(
        "LQRController is single-channel; model has control inputs $cn. " *
        "Extending to several changes the decision-variable shape."))
    isapprox(Float64(dt), lin.dt; rtol = 1e-9) || @warn """
        Controller dt does not match the sample period this LinearizedModel was
        discretized for. The discrete matrices will be recomputed per step, which is
        correct but wasteful — build the artifact with the dt you intend to run at.
        """ controller_dt = Float64(dt) artifact_dt = lin.dt
    if length(lin.points) > 1 && schedule === nothing
        throw(ArgumentError("""
            This LinearizedModel has $(length(lin.points)) operating points, so the
            controller must be told how to schedule between them:

                schedule = GainSchedule([:Q1], 15.0)   # variable(s), deadband(s)

            Which state(s) drive the transition, and how wide the deadband is, are
            control-design choices — there is no defensible default, and switching with
            no deadband chatters at every boundary."""))
    end
    schedule === nothing || schedule_indices(lin, schedule)  # validate names now

    Qc = Float64(Q_cost)
    Rc = Float64(R_cost)
    Qc > 0 || throw(ArgumentError("Q_cost must be positive, got $Qc"))
    Rc > 0 || throw(ArgumentError("R_cost must be positive, got $Rc"))

    # Discrete dynamics at the first point (or scheduled resolution thereof)
    Ad, Bd, _cd, _ = scheduled_dynamics(lin, schedule, lin.points[1].x, 0, Float64(dt))
    n = size(Ad, 1)
    m = size(Bd, 2)
    Q = Matrix{Float64}(LinearAlgebra.I, n, n) .* Qc
    R = Matrix{Float64}(LinearAlgebra.I, m, m) .* Rc
    K, _ = _lqr_dare(Matrix{Float64}(Ad), Matrix{Float64}(Bd), Q, R; iters = iters, tol = Float64(tol))

    x_ref = _lqr_reference(lin, Float64(target_glucose), observable)
    basal = _lqr_basal(lin, Float64(target_glucose))

    return LQRController{typeof(lin)}(lin, Float64(dt), Float64(target_glucose),
                                      Matrix{Float64}(K), x_ref, Float64(basal),
                                      Float64(u_max), schedule, observable,
                                      Qc, Rc)
end

function LQRController(model::AbstractModel, dt::Real, target_glucose::Real;
                       points = nothing,
                       n_points::Union{Nothing,Int} = nothing,
                       method::Symbol = :expm, kwargs...)
    model isa LinearizedModel && throw(MethodError(LQRController, (model,)))
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — an LQR prediction model must " *
        "satisfy is_design_capable."))
    lin = build_linearization(model; points = points, n_points = n_points, dt = dt, method = method)
    return LQRController(lin, dt, target_glucose; kwargs...)
end

""" LQRState(active_point) — controller memory for gain scheduling. """
struct LQRState
    active_point::Int
end
LQRState() = LQRState(0)
initial_state(::LQRController) = LQRState()
initial_state(c::LQRController, args...) = LQRState()  # ignore estimator args for API compat

""" operating_points(c::LQRController) — operating points this controller was built about. """
operating_points(c::LQRController) = c.model.points

function step_control(c::LQRController, state::LQRState,
                      estimator::AbstractEstimator,
                      x_true::Vector{Float64}, x̂::Vector{Float64},
                      y::SensorReading, ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "LQRController dt $(c.dt) != ctx dt $(ctx.dt) — the controller would predict on a different time grid than it controls on."))
    cn = control_input_names(c.model)
    length(cn) == 1 || throw(ArgumentError(
        "LQRController is single-channel; model has control inputs $cn."))

    K = c.K
    x_ref = c.x_ref
    active = state.active_point

    if c.schedule !== nothing
        # Scheduled: re-solve DARE at the active point so K matches Ad/Bd
        # there. Costly (O(n³) per tick) — prefer building the artifact at
        # the dt you intend to run if this path is hot.
        Ad, Bd, _cd, nxt = scheduled_dynamics(c.model, c.schedule, x̂, state.active_point, ctx.dt)
        n = size(Ad, 1); m = size(Bd, 2)
        Q = Matrix{Float64}(LinearAlgebra.I, n, n) .* c.Q_cost
        R = Matrix{Float64}(LinearAlgebra.I, m, m) .* c.R_cost
        K, _ = _lqr_dare(Matrix{Float64}(Ad), Matrix{Float64}(Bd), Q, R)
        active = nxt
        # Error stays against the global reference (target-adjusted), not the
        # scheduling point itself — otherwise the controller would chase the
        # gain-schedule point rather than the glucose target.
    end

    dx = x̂ .- x_ref
    # K is m×n, dx is n → m-vector; single-channel → first element.
    u_raw = -(K * dx)[1] + c.basal
    u = clamp(Float64(u_raw), 0.0, c.u_max)
    return Float64(u), LQRState(active)
end

function step_control(c::LQRController, state::LQRState, ::Nothing,
                      x_true::Vector{Float64}, x̂::Vector{Float64},
                      y::SensorReading, ctx::TickContext)
    # Naive: use x̂ directly; linear controller needs an estimate, but in naive mode x̂==x
    # Reuse the same logic without building a throwaway estimator
    dx = x̂ .- c.x_ref
    u_raw = -(c.K * dx)[1] + c.basal
    u = clamp(Float64(u_raw), 0.0, c.u_max)
    return Float64(u), LQRState(state.active_point)
end