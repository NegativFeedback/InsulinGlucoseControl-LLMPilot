# src/control/nmpc.jl
#
# Single-shooting NMPC and its cost:  tex/main.tex [TEX:nmpc]
#
# Nonlinear MPC via Optim.jl single-shooting — see the reasoning recorded
# in chat/FEATURES.md for why this was chosen over JuMP+Ipopt or
# ModelPredictiveControl.jl: it slots directly into AbstractController
# without adapter layers, and is the fastest path to a first working
# end-to-end run, at the cost of being less robust/scalable than the
# JuMP+Ipopt path this may eventually migrate to.
#
# Cost function: simple quadratic tracking (option 1 of the three
# discussed) — (G_t - target)^2 + input penalty. NOT the Kovatchev
# risk-transform-based cost or the objective_functions.jl framework;
# both were explicitly deferred to "eventually," this is the fastest
# path to running.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@hovorkaNonlinear2004]  NMPC of glucose concentration in T1D — the
#                            controller paired with this repo's plant
#                            model, and the natural baseline to reproduce
#   [@magniModel2007]        MPC of type 1 diabetes; the other standard
#                            baseline formulation
#   [@toffaninArtificial2013] MPC design from a control-oriented model

"""
    NMPCController{M<:AbstractModel} <: AbstractController

    model          :: M       — internal prediction model; must satisfy is_design_capable
                                (asserted at construction, mirroring validate_qr_dims)
    horizon        :: Int     — number of prediction steps
    dt             :: Float64 — step size, matching the control/sample tick
    target_glucose :: Float64 — tracking target, same units as G_t (mmol/L)
    Q_cost         :: Float64 — weight on (G_t - target)^2 per step
    R_cost         :: Float64 — weight on U_i^2 per step (input penalty)
    u_max          :: Float64 — box constraint upper bound on U_i (lower bound fixed at 0)
    max_iters      :: Int     — inner optimizer iteration cap

The stage cost is `tracking_stage_cost` in mpc_common.jl — isolated there
so that swapping to a zone or asymmetric formulation is a contained edit.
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
struct NMPCController{M<:AbstractModel,S<:AbstractStageCost} <: AbstractController
    model::M
    horizon::Int
    dt::Float64
    target_glucose::Float64
    stage_cost::S
    u_max::Float64
    max_iters::Int
    observable::Symbol
    solver::Symbol
end

"""
    NMPCController(model, horizon, dt, target_glucose; stage_cost, Q_cost, R_cost, ...)

`stage_cost` is an `AbstractStageCost` and is the controller's OBJECTIVE,
injected rather than hardcoded — the same way `horizon` is injected here
and into `MHEConfig`, and gains into `APIDController`. Swapping to zone or
asymmetric control is now a construction argument, not a source edit.

Defaults to `QuadraticTracking(target_glucose, Q_cost, R_cost)`, which is
behaviourally identical to the previous hardcoded `tracking_stage_cost`,
so existing call sites are unaffected. `Q_cost`/`R_cost` are retained only
to build that default; pass `stage_cost` directly to use anything else and
they are ignored.

Parameterized on `S` for the same reason `M` is: an abstractly-typed field
would make every stage-cost evaluation a dynamic dispatch, and the stage
cost is called `horizon` times per Optim iteration.
"""
function NMPCController(model::M, horizon::Int, dt::Real, target_glucose::Real;
                         stage_cost::Union{AbstractStageCost,Nothing} = nothing,
                         Q_cost::Real = tuned_or(:nmpc, model, :Q_cost, 1.9),
                         R_cost::Real = tuned_or(:nmpc, model, :R_cost, 0.0024), u_max::Real = 100.0,
                         max_iters::Int = 100, observable::Union{Symbol,Nothing} = nothing,
                         solver::Symbol = :lbfgsb) where {M<:AbstractModel}
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — NMPC's internal prediction model " *
        "must satisfy is_design_capable, mirroring the same assertion estimator configs make."))
    sc = stage_cost === nothing ?
         QuadraticTracking(Float64(target_glucose), Float64(Q_cost), Float64(R_cost)) :
         stage_cost
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    observable in observable_names(model) || throw(ArgumentError(
        "model $(typeof(model)) has no observable :$observable; it has $(observable_names(model))"))
    NMPCController{M,typeof(sc)}(model, horizon, Float64(dt), Float64(target_glucose),
                                  sc, Float64(u_max), max_iters, observable, solver)
end

"""
    NMPCState

internal_state half of the contract: the previous tick's optimal control
sequence, kept for warm-starting the next optimization (shifted by one
step — standard receding-horizon practice, not required for correctness,
just faster convergence).
"""
struct NMPCState
    prev_u::Vector{Float64}
end

NMPCState(horizon::Int) = NMPCState(zeros(horizon))

"""
    step_control(c::NMPCController, state::NMPCState, estimator::AbstractEstimator,
                 x, x̂::Vector{Float64}, y, ctx::TickContext)
        -> (u::Float64, new_state::NMPCState)

Canonical `TickContext` signature. Rolls the horizon forward from `x̂` (the
estimator's belief), using `ctx.d_forecast` for the meal rate at each
predicted step and `ctx.dt` as the step size — same ANNOUNCED-meal
assumption as the UKF, and for the same reason.

ONLY THE PAIRED CASE IS IMPLEMENTED. A naive NMPC (no estimator, acting on
raw `y`) isn't meaningfully implementable for a full-state internal-model
controller: `y` here is a single scalar (`:G_t`) and NMPC needs all 10
states to roll its model forward. That would require a state-reconstruction
scheme I'd rather you specify than guess at.

Single-shooting: optimizes a full `horizon`-length control sequence
(each element zero-order-held over one `ctx.dt`), box-constrained to
`[0, u_max]`, and applies only `u[1]` (receding horizon). Warm-starts from
the previous tick's solution shifted by one step.

NOTE — `c.dt` vs `ctx.dt`: the controller's configured `dt` is used for the
prediction rollout and asserted below to match `ctx.dt`. They are the same
number in the MVP, and a mismatch almost certainly means a configuration
error rather than an intentional multi-rate setup, so it fails loudly
instead of silently predicting on a different grid than it controls on.

The solve itself is `solve_box_mpc` in mpc_common.jl; see there for the
finite-difference-gradient rationale and the cost characterization.
"""
function step_control(c::NMPCController, state::NMPCState, estimator::AbstractEstimator,
                       x::Vector{Float64}, x̂::Vector{Float64}, y::SensorReading,
                       ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "NMPCController.dt = $(c.dt) does not match ctx.dt = $(ctx.dt) — the controller would " *
        "predict on a different time grid than it controls on. Construct the controller with " *
        "the same dt passed to simulate()."))

    N = c.horizon
    u0_guess = warm_start(state.prev_u, N)

    function rollout_cost(u::Vector{Float64})
        xs = rollout_states(c.model, x̂, u, ctx.d_forecast, ctx.t, c.dt)
        cost = 0.0
        for k in eachindex(u)
            g = observable_value(c.model, c.observable, xs[k])
            cost += c.stage_cost(g, u[k])
        end
        return cost
    end

    u_opt = solve_box_mpc(rollout_cost, u0_guess, c.u_max, c.max_iters)
    return u_opt[1], NMPCState(u_opt)
end
