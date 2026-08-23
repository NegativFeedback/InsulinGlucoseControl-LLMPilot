# src/control/linear_mpc.jl
#
# MPC for LINEAR models. Takes a `LinearizedModel` — it does not produce
# one privately.
#
# ── WHAT CHANGED AND WHY ─────────────────────────────────────────────
#
# The first version of this file re-linearized the plant about the current
# estimate on every tick. That is successive-linearization MPC, and
# choosing it was a control-architecture decision made in the wrong place:
# it makes the closed loop non-LTI, forfeits every standard LTI-MPC
# result, and buries the operating points inside a controller where no
# estimator can share them and no test can inspect them.
#
# This version requires the linearization to exist BEFORE the simulation
# starts. Either hand it a `LinearizedModel`, or hand it a nonlinear model
# and it linearizes ONCE at construction — never per tick. The operating
# points are then a property of the run, visible and reportable.
#
# The practical payoff, beyond honesty: a controller and an estimator can
# be given the SAME artifact and are then guaranteed to be linearizing
# about the same points. Two components each linearizing privately cannot
# promise that, and the disagreement would be invisible.
#
# ── STILL NOT A QP ───────────────────────────────────────────────────
#
# The cost is quadratic and the prediction is linear, so this problem IS a
# QP and should be solved as one. It currently goes through
# `solve_box_mpc` and therefore inherits the `Fminbox` interior-point
# behaviour documented in mpc_common.jl — which the AP literature's own
# solver benchmark puts behind active-set methods on exactly the
# robustness axis that matters here. Handing it to a QP solver is the
# obvious next step and is a real change, not a rename.
#
# What it does buy immediately: prediction is a matrix recursion rather
# than repeated ODE solves, so a cost evaluation is orders of magnitude
# cheaper and a LONG horizon becomes affordable — and horizon is the
# measured problem with the nonlinear controller, not linearity.

"""
    LinearMPCController(linmodel::LinearizedModel, horizon, dt, target; kwargs...)
    LinearMPCController(model::AbstractModel, horizon, dt, target; points, n_points, kwargs...)

MPC over a linear prediction model.

The first form consumes an existing `LinearizedModel` — the intended usage,
since it lets the same artifact be shared with an estimator.

The second is a convenience that linearizes ONCE, at construction, before
any simulation runs. `points` / `n_points` are forwarded to `build_linearization`,
so the operating points remain the caller's choice with the model's
defaults behind them. It is NOT a per-tick linearization.

Keyword arguments otherwise mirror `NMPCController` so the two are
drop-in comparable in a sweep.
"""
# ── DEFAULT GAINS: TUNED, NOT ASSUMED (2026-08-03) ──────────────────
# Q_cost/R_cost below came from the since-deleted `scripts/tune_defaults.jl`: Nelder-Mead,
# 10 seeded runs per evaluation, 6 h with two meals, 15 iterations, against
# the weighting
#     out_of_range 10, time_below 50, iae 1e-4, total_insulin 1e-5
# They replace 1.0 / 0.01, which were placeholders nobody had measured.
#
# WHAT THEY ARE NOT. That objective is a PLACEHOLDER, not a clinical
# judgement — the 5:1 hypo-to-hyper weighting is conventional but nothing
# here derives it. One virtual patient, one meal profile, one horizon, and
# a 15-iteration budget that did not converge. Treat these as a better
# starting point than round numbers, and re-tune for any result that
# matters.
"""
    LinearMPCController(model::LinearizedModel, horizon, dt, target_glucose;
                        schedule, stage_cost, u_max, max_iters, solver)

MPC on a LINEARIZED model, optionally gain-scheduled across several
operating points.

The dynamics are resolved ONCE per tick and held fixed across the horizon.
Re-resolving inside the rollout would let the prediction hop between
linearizations as the predicted state drifts, making the cost surface
discontinuous in `u` — which a gradient-based solver cannot handle.

`scheduled_dynamics` is shared with the Kalman filter, so a
controller/filter pair given the same artifact and schedule provably uses
identical matrices rather than each resolving privately.
"""
struct LinearMPCController{L<:LinearizedModel,S<:AbstractStageCost} <: AbstractController
    model::L
    horizon::Int
    dt::Float64
    target_glucose::Float64
    stage_cost::S
    u_max::Float64
    max_iters::Int
    observable::Symbol
    solver::Symbol
    schedule::Union{GainSchedule,Nothing}
end

function LinearMPCController(linmodel::LinearizedModel, horizon::Int, dt::Real,
                              target_glucose::Real;
                              stage_cost::Union{AbstractStageCost,Nothing} = nothing,
                              # THE TUNED REGISTRY, not literals. `model_key`
                              # matches on `state_names`, which a
                              # LinearizedModel forwards to its source, so
                              # this finds the entry tuned against the model
                              # the artifact was built from — which is the
                              # right one, since the linearization is of that
                              # model and not of another.
                              Q_cost::Real = tuned_or(:linear_mpc, linmodel, :Q_cost, 1.79),
                              R_cost::Real = tuned_or(:linear_mpc, linmodel, :R_cost, 0.00246),
                              u_max::Real = 100.0, max_iters::Int = 100,
                              observable::Union{Symbol,Nothing} = nothing,
                              solver::Symbol = :lbfgsb,
                              schedule::Union{GainSchedule,Nothing} = nothing)
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(linmodel))
    observable in observable_names(linmodel) || throw(ArgumentError(
        "linearized model of $(typeof(linmodel.source)) has no observable :$observable; " *
        "it has $(observable_names(linmodel))"))
    isapprox(Float64(dt), linmodel.dt; rtol = 1e-9) || @warn """
        Controller dt does not match the sample period this LinearizedModel was
        discretized for. The discrete matrices will be recomputed per step, which is
        correct but wasteful — build the artifact with the dt you intend to run at.
        """ controller_dt = Float64(dt) artifact_dt = linmodel.dt
    sc = stage_cost === nothing ?
         QuadraticTracking(Float64(target_glucose), Float64(Q_cost), Float64(R_cost)) :
         stage_cost
    # A multi-point artifact with no schedule would silently fall back to the
    # artifact's own selector, which has no hysteresis — the chatter case.
    # Refuse rather than pick a deadband on the user's behalf.
    if length(linmodel.points) > 1 && schedule === nothing
        throw(ArgumentError("""
            This LinearizedModel has $(length(linmodel.points)) operating points, so the
            controller must be told how to schedule between them:

                schedule = GainSchedule([:Q1], 15.0)   # variable(s), deadband(s)

            Which state(s) drive the transition, and how wide the deadband is, are
            control-design choices — there is no defensible default, and switching with
            no deadband chatters at every boundary."""))
    end
    schedule === nothing || schedule_indices(linmodel, schedule)   # validate names now
    LinearMPCController{typeof(linmodel),typeof(sc)}(
        linmodel, horizon, Float64(dt), Float64(target_glucose),
        sc, Float64(u_max), max_iters, observable, solver, schedule)
end

function LinearMPCController(model::AbstractModel, horizon::Int, dt::Real,
                              target_glucose::Real;
                              points = nothing,
                              n_points::Union{Nothing,Int} = nothing,
                              method::Symbol = :expm, kwargs...)
    model isa LinearizedModel && throw(MethodError(LinearMPCController, (model,)))
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — an MPC's prediction model must " *
        "satisfy is_design_capable."))
    lin = build_linearization(model; points = points, n_points = n_points, dt = dt, method = method)
    return LinearMPCController(lin, horizon, dt, target_glucose; kwargs...)
end

"""
    LinearMPCState(horizon)

Warm-start sequence plus the ACTIVE OPERATING POINT.

`active_point` is what makes the deadband work: hysteresis means the choice
of linearization depends on which one was active last tick, so the schedule
needs memory and this is where it lives — the same place every other
component's memory lives. `0` means "no incumbent yet", i.e. the first tick
selects purely by proximity.
"""
struct LinearMPCState
    prev_u::Vector{Float64}
    active_point::Int
end
LinearMPCState(horizon::Int) = LinearMPCState(zeros(horizon), 0)

"""
    operating_points(c::LinearMPCController) -> Vector{OperatingPoint}

Which points this controller predicts about. Exposed so a run can REPORT
its linearization rather than leaving it implicit — the reason the
artifact is first-class in the first place.
"""
operating_points(c::LinearMPCController) = c.model.points

function step_control(c::LinearMPCController, state::LinearMPCState,
                       estimator::AbstractEstimator, x_true::Vector{Float64},
                       x̂::Vector{Float64}, y::SensorReading, ctx::TickContext)
    cn = control_input_names(c.model)
    length(cn) == 1 || throw(ArgumentError(
        "LinearMPCController is single-channel; model has control inputs $cn. " *
        "Extending to several changes the decision-variable shape."))

    d_now = ctx.d_forecast(ctx.t)
    ubuf = zeros(1)

    # GAIN SCHEDULING: resolve the dynamics ONCE per tick and hold them fixed
    # across the horizon rollout. Re-resolving inside the rollout would let the
    # prediction hop between linearizations (or re-blend) as the predicted
    # state drifts, making the cost surface discontinuous in u — which is
    # exactly what a gradient-based solver cannot handle.
    #
    # `scheduled_dynamics` is shared with the Kalman filter, so a
    # controller/filter pair given the same artifact AND the same schedule
    # provably uses identical matrices. Two components resolving this
    # privately could disagree invisibly.
    Ad, Bd, cd, active = scheduled_dynamics(c.model, c.schedule, x̂,
                                             state.active_point, c.dt)

    function cost(uv)
        total = 0.0
        xk = x̂
        for k in eachindex(uv)
            ubuf[1] = uv[k]
            xk = Ad * xk .+ Bd * ubuf .+ cd
            total += c.stage_cost(observable_value(c.model, c.observable, xk), uv[k])
        end
        return total
    end

    guess = warm_start(state.prev_u, c.horizon)
    u_seq = solve_box_mpc(cost, guess, c.u_max, c.max_iters; solver = c.solver)
    return u_seq[1], LinearMPCState(copy(u_seq), active)
end
