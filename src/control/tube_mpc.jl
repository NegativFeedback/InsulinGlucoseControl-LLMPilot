# src/control/tube_mpc.jl
#
# "Tube" MPC by CONSTRAINT TIGHTENING — the pragmatic approximation, not
# the full construction.
#
# BE CLEAR ABOUT WHAT THIS IS AND ISN'T. Proper tube MPC pairs a nominal
# trajectory with an ancillary feedback law that keeps the true state
# inside an invariant tube around it, and tightens constraints by the
# tube's cross-section. Computing an invariant tube for a NONLINEAR system
# is a genuine research problem, not an implementation detail, and the
# ancillary law is a design choice.
#
# What this implements instead: a nominal rollout with glucose bounds
# tightened by a USER-SUPPLIED margin, enforced as soft penalties. That is
# the standard practical stand-in and it does produce more conservative
# control, but it provides NO robust-invariance guarantee — the margin is
# an assumption you are making, not a bound anything here derives. Do not
# describe results from this as guaranteed constraint satisfaction.
#
# `weissRobust2014` (Robust Dual Control MPC with Guaranteed Constraint
# Satisfaction) and `kirchsteiger` tube-MPC-for-AP in the bibliography are
# the references for doing this properly.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@mayneRobust2005]           robust MPC of constrained linear systems
#                                with bounded disturbances — the canonical
#                                tube MPC construction
#   [@kirchsteigerRobust2013]    robust TUBE-BASED predictive control of
#                                blood glucose specifically. This is the
#                                direct precedent for this module; read it
#                                before designing the tube, since it also
#                                fixes how the disturbance set is chosen
#                                in this application.
#   [@lorenzenRobust2019], [@kohlerRobust2021]  robust adaptive MPC with
#                                recursive model update — the RAMPC line
#                                this project positions against

"""
    TubeMPCController{M<:AbstractModel} <: AbstractController

    model, horizon, dt, target_glucose, Q_cost, R_cost, u_max, max_iters
        — as NMPCController
    g_min, g_max     :: Float64 — glucose bounds to respect (mmol/L)
    margin           :: Float64 — tightening applied to BOTH bounds; assumed, not derived
    constraint_weight:: Float64 — soft-penalty weight on tightened-bound violation

Bounds are enforced softly rather than as hard constraints because a hard
glucose constraint can render the problem infeasible (glucose is not
directly actuatable and a meal can push it out of range regardless of
insulin), and an infeasible solve mid-simulation has no good fallback.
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
    TubeMPCController(model, horizon, dt, target_glucose; g_min, g_max, margin,
                      constraint_weight, stage_cost, u_max, max_iters, solver)

MPC with a soft penalty for leaving a TIGHTENED glucose band.

NOT A TRUE TUBE. A tube MPC proper carries an invariant tube plus an
ancillary feedback law and tightens constraints by the tube's
cross-section; computing an invariant tube for this nonlinear plant is
unresolved, so `margin` is an assumption rather than a derived bound and
there is no robust-invariance guarantee. Do not describe results from this
as robust MPC.

The penalty is SOFT because a hard constraint makes the problem infeasible
exactly when the patient is already outside the band — the state in which
a control action is most needed — and an infeasible MPC returns nothing.
"""
struct TubeMPCController{M<:AbstractModel,S<:AbstractStageCost} <: AbstractController
    model::M
    horizon::Int
    dt::Float64
    target_glucose::Float64
    stage_cost::S
    u_max::Float64
    max_iters::Int
    g_min::Float64
    g_max::Float64
    margin::Float64
    constraint_weight::Float64
    observable::Symbol
    solver::Symbol
end

function TubeMPCController(model::M, horizon::Int, dt::Real, target_glucose::Real;
                            stage_cost::Union{AbstractStageCost,Nothing} = nothing,
                            Q_cost::Real = 0.599, R_cost::Real = 0.0968, u_max::Real = 100.0,
                            max_iters::Int = 100, observable::Union{Symbol,Nothing} = nothing, solver::Symbol = :lbfgsb,
                            # RESOLVED FROM THE MODEL, not millimolar
                            # literals. These were `3.9` and `10.0`, applied
                            # unchanged to the two mg/dL models -- a tube
                            # constrained to [3.9, 10.0] mg/dL around a
                            # target of 110. See `glucose_target_band`.
                            g_min::Union{Real,Nothing} = nothing,
                            g_max::Union{Real,Nothing} = nothing,
                            margin::Union{Real,Nothing} = nothing,
                            constraint_weight::Real = 100.0) where {M<:AbstractModel}
    band = glucose_target_band(model)
    g_min === nothing && (g_min = band[1])
    g_max === nothing && (g_max = band[2])
    # The margin is a FRACTION OF THE BAND rather than an absolute figure,
    # for the same reason: 0.5 is a tenth of the millimolar band and a
    # twentieth of a percent of the mg/dL one.
    margin === nothing && (margin = 0.5 / (GLUCOSE_TARGET_BAND_MMOL[2] -
                                           GLUCOSE_TARGET_BAND_MMOL[1]) * (g_max - g_min))
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — an MPC's internal prediction model " *
        "must satisfy is_design_capable."))
    g_min < g_max || throw(ArgumentError("g_min ($g_min) must be below g_max ($g_max)"))
    margin >= 0 || throw(ArgumentError("margin must be non-negative, got $margin"))
    (g_min + margin) < (g_max - margin) || throw(ArgumentError(
        "margin $margin is too large: the tightened band [$(g_min+margin), $(g_max-margin)] " *
        "is empty or inverted."))
    sc = stage_cost === nothing ?
         QuadraticTracking(Float64(target_glucose), Float64(Q_cost), Float64(R_cost)) :
         stage_cost
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    observable in observable_names(model) || throw(ArgumentError(
        "model $(typeof(model)) has no observable :$observable; it has $(observable_names(model))"))
    TubeMPCController{M,typeof(sc)}(model, horizon, Float64(dt), Float64(target_glucose),
                          sc, Float64(u_max), max_iters,
                          Float64(g_min), Float64(g_max), Float64(margin),
                          Float64(constraint_weight), observable, solver)
end

"""
    TubeMPCState

Previous solution, for warm starting — same role as `NMPCState`.
"""
struct TubeMPCState
    prev_u::Vector{Float64}
end

TubeMPCState(horizon::Int) = TubeMPCState(zeros(horizon))

"""
    step_control(c::TubeMPCController, state::TubeMPCState, estimator, x, x̂, y, ctx)
        -> (u, new_state)

Nominal tracking cost plus a quadratic penalty on excursions beyond the
TIGHTENED band `[g_min + margin, g_max − margin]`. Setting `margin = 0`
recovers plain soft-constrained NMPC, which is a useful A/B: any
difference in behavior is attributable to the tightening alone.
"""
function step_control(c::TubeMPCController, state::TubeMPCState, estimator::AbstractEstimator,
                       x, x̂::Vector{Float64}, y, ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "TubeMPCController.dt = $(c.dt) does not match ctx.dt = $(ctx.dt)."))

    N = c.horizon
    lo = c.g_min + c.margin
    hi = c.g_max - c.margin
    u0_guess = warm_start(state.prev_u, N)

    function tightened_cost(u::Vector{Float64})
        xs = rollout_states(c.model, x̂, u, ctx.d_forecast, ctx.t, c.dt)
        cost = 0.0
        for k in eachindex(u)
            g = observable_value(c.model, c.observable, xs[k])
            cost += c.stage_cost(g, u[k])
            below = max(lo - g, 0.0)
            above = max(g - hi, 0.0)
            cost += c.constraint_weight * (below^2 + above^2)
        end
        return cost
    end

    u_opt = solve_box_mpc(tightened_cost, u0_guess, c.u_max, c.max_iters)
    return u_opt[1], TubeMPCState(u_opt)
end
