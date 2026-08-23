# src/control/zone_mpc.jl — zone MPC on LinearizedModel.
""" ZoneMPCController(lin, horizon, dt, g_min,g_max; Q_zone,R,u_max, ...) — zone MPC, cost 0 inside [g_min,g_max]. """
struct ZoneMPCController{L<:LinearizedModel} <: AbstractController
    model::L
    horizon::Int
    dt::Float64
    g_min::Float64
    g_max::Float64
    Q_zone::Float64
    R::Float64
    u_max::Float64
    max_iters::Int
    observable::Symbol
    solver::Symbol
    schedule::Union{GainSchedule,Nothing}
end

function ZoneMPCController(lin::LinearizedModel, horizon::Int, dt::Real,
                            g_min::Real, g_max::Real;
                            Q_zone::Real = tuned_or(:zone_mpc, lin, :Q_zone, 1.79),
                            R::Real = tuned_or(:zone_mpc, lin, :R, 0.00246),
                            u_max::Real = 100.0, max_iters::Int = 100,
                            observable::Union{Symbol,Nothing} = nothing,
                            solver::Symbol = :lbfgsb,
                            schedule::Union{GainSchedule,Nothing} = nothing)
    observable === nothing && (observable = glucose_observable(lin))
    observable in observable_names(lin) || throw(ArgumentError(
        "linearized model of $(typeof(lin.source)) has no observable :$observable; " *
        "it has $(observable_names(lin))"))
    Float64(g_min) < Float64(g_max) || throw(ArgumentError(
        "g_min ($g_min) must be below g_max ($g_max)"))
    isapprox(Float64(dt), lin.dt; rtol=1e-9) || @warn """
        Controller dt does not match the sample period this LinearizedModel was
        discretized for. The discrete matrices will be recomputed per step, which is
        correct but wasteful — build the artifact with the dt you intend to run at.
        """ controller_dt=Float64(dt) artifact_dt=lin.dt
    if length(lin.points) > 1 && schedule === nothing
        throw(ArgumentError("""
            This LinearizedModel has $(length(lin.points)) operating points, so the
            controller must be told how to schedule between them:

                schedule = GainSchedule([:Q1], 15.0)

            Which state(s) drive the transition, and how wide the deadband is, are
            control-design choices — there is no defensible default, and switching with
            no deadband chatters at every boundary."""))
    end
    schedule === nothing || schedule_indices(lin, schedule)
    solver in MPC_SOLVERS || throw(ArgumentError(
        "solver must be one of $MPC_SOLVERS; got :$solver"))
    return ZoneMPCController{typeof(lin)}(
        lin, horizon, Float64(dt), Float64(g_min), Float64(g_max),
        Float64(Q_zone), Float64(R), Float64(u_max), max_iters,
        observable, solver, schedule)
end

function ZoneMPCController(model::AbstractModel, horizon::Int, dt::Real,
                            g_min::Real, g_max::Real;
                            points=nothing,
                            n_points::Union{Nothing,Int}=nothing,
                            method::Symbol=:expm, kwargs...)
    model isa LinearizedModel && throw(MethodError(ZoneMPCController, (model,)))
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — a zone MPC's prediction model must " *
        "satisfy is_design_capable."))
    lin = build_linearization(model; points=points, n_points=n_points, dt=dt, method=method)
    return ZoneMPCController(lin, horizon, dt, g_min, g_max; kwargs...)
end

# Compatibility: single-target form — interpret target as centre, zone ±1.5 mmol/L
function ZoneMPCController(lin::LinearizedModel, horizon::Int, dt::Real, target::Real;
                            Q_zone::Real=tuned_or(:zone_mpc, lin, :Q_zone, 1.79),
                            R::Real=tuned_or(:zone_mpc, lin, :R, 0.00246),
                            kwargs...)
    # Only dispatch here when called with 4 positional args that would be ambiguous
    # with the (g_min,g_max) form — caller passed a single glucose value as target.
    # We convert to a zone centred on that target. This method exists so sweeps
    # that iterate over a single target value can construct a zone controller
    # without knowing the band. Width 3.0 (i.e. ±1.5) mirrors half the conventional
    # 3.9-10.0 band width, keeping the zone wide enough to be meaningful.
    g_min = Float64(target) - 1.5
    g_max = Float64(target) + 1.5
    return ZoneMPCController(lin, horizon, dt, g_min, g_max; Q_zone=Q_zone, R=R, kwargs...)
end

""" ZoneMPCState(horizon) — warm-start plus active point. """
struct ZoneMPCState
    prev_u::Vector{Float64}
    active_point::Int
end
ZoneMPCState(horizon::Int) = ZoneMPCState(zeros(horizon), 0)

""" operating_points(c::ZoneMPCController) — points this controller predicts about. """
operating_points(c::ZoneMPCController) = c.model.points

@inline function _zone_penalty(g::Real, g_min::Float64, g_max::Float64, Q_zone::Float64)
    if g < g_min
        d = g_min - g
        return Q_zone * d * d
    elseif g > g_max
        d = g - g_max
        return Q_zone * d * d
    else
        return 0.0
    end
end

""" step_control for ZoneMPCController — zone MPC step.

Prediction is a single linear rollout from `x̂` using the scheduled
`(Ad,Bd,cd)` at entry. Horizon re-linearization is not done — the same
policy as `LinearMPCController` and documented there.
"""
function step_control(c::ZoneMPCController, state::ZoneMPCState,
                       estimator::AbstractEstimator, x_true::Vector{Float64},
                       x̂::Vector{Float64}, y::SensorReading, ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "ZoneMPCController dt=$(c.dt) does not match ctx.dt=$(ctx.dt) — " *
        "prediction would be on a different time grid than control."))
    horizon = c.horizon
    horizon >= 1 || throw(ArgumentError("ZoneMPC horizon must be ≥1, got $horizon"))

    cn = control_input_names(c.model)
    length(cn) == 1 || throw(ArgumentError(
        "ZoneMPCController is single-channel; model has control inputs $cn."))

    Ad, Bd, cd, active = scheduled_dynamics(c.model, c.schedule, x̂,
                                             state.active_point, c.dt)

    ubuf = zeros(1)

    function cost(uv)
        total = 0.0
        xk = x̂
        for k in eachindex(uv)
            ubuf[1] = uv[k]
            xk = Ad * xk .+ Bd * ubuf .+ cd
            g = observable_value(c.model, c.observable, xk)
            total += _zone_penalty(g, c.g_min, c.g_max, c.Q_zone) + c.R * uv[k]^2
        end
        return total
    end

    guess = warm_start(state.prev_u, c.horizon)
    u_seq = solve_box_mpc(cost, guess, c.u_max, c.max_iters; solver=c.solver)
    return u_seq[1], ZoneMPCState(copy(u_seq), active)
end