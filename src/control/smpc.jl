# src/control/smpc.jl
#
# Stochastic MPC by scenario averaging (sample-average approximation):
# sample several realizations of the uncertain disturbance forecast, roll
# the horizon under each, and minimize the average cost.
#
# THE UNCERTAINTY MODEL IS YOURS TO SUPPLY, NOT MINE TO ASSUME. What makes
# this "stochastic" is the distribution over scenarios, and choosing that
# distribution — meal-size misestimation? carb-ratio error? parameter
# uncertainty? measurement outliers? — is a modeling decision with real
# consequences for what the controller hedges against. Rather than invent
# one, `scenario_sampler` is a config field. Its default is the identity
# perturbation, under which this controller reduces EXACTLY to the nominal
# NMPC, so the difference between them is visible and entirely attributable
# to the sampler you supply.
#
# Sample-average approximation is the simplest of the several standard sMPC
# formulations. Chance-constrained and tube-based stochastic formulations
# are meaningfully different and are not implemented.
# ── LITERATURE ───────────────────────────────────────────────────────
# NOTE: this module previously had NO supporting literature in refs.bib
# at all — it was the only implemented controller family with zero
# coverage. That is now fixed: everything below is imported EXCEPT the
# Kouvaritakis & Cannon textbook, flagged inline.
#
#   [@mesbahStochastic2016]   the survey. Read first — it frames the
#                             design space and will decide which sMPC
#                             formulation this module should implement.
#   [@farinaStochastic2016]   chance-constrained sMPC review, more formal
#   Kouvaritakis & Cannon, *Model Predictive Control: Classical, Robust
#                             and Stochastic* (Springer 2016) — spans this
#                             whole directory. Still absent from refs.bib.
#                             Rawlings/Mayne/Diehl IS now present as
#                             `rawlingsModel2017`.
#   [@cannonModel2009]        multiplicative uncertainty + probabilistic
#                             constraints
#   [@schildbachScenario2014] the scenario approach with closed-loop
#                             constraint-violation bounds
#   [@lorenzenConstraintTightening2017] constraint tightening and stability
#   [@paulsonStochastic2020]  joint chance constraints
#   [@oldewurtelTractable2008] affine disturbance feedback — the tractable
#                             approximation most implementations start from
#
# In-domain:
#   [@boirouxAdaptive2018]    MPC on deterministic vs stochastic models,
#                             with the stochastic part adapted online, and
#                             tested against circadian metabolic variation.
#                             The single most relevant paper for this
#                             module and for plant time-variance.

"""
    SMPCController{M<:AbstractModel,S} <: AbstractController

    model, horizon, dt, target_glucose, Q_cost, R_cost, u_max, max_iters
        — as NMPCController
    n_scenarios      :: Int — number of sampled realizations averaged per solve
    scenario_sampler :: S   — `(rng, t, nominal_d) -> perturbed_d`, called per
                              scenario per horizon step. Default returns
                              `nominal_d` unchanged.

Cost scales as `n_scenarios × horizon` ODE solves per objective
evaluation, so this is `n_scenarios` times more expensive than the nominal
NMPC at equal horizon.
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
    SMPCController(model, horizon, dt, target_glucose; n_scenarios,
                   scenario_sampler, stage_cost, u_max, max_iters, solver)

Scenario-based stochastic MPC: the cost is averaged over `n_scenarios`
rollouts with the disturbance perturbed by `scenario_sampler`.

The default sampler is the identity, which reduces this EXACTLY to nominal
NMPC — so a run that forgets to supply a sampler is not silently
"stochastic", it is plainly deterministic.

Scenario seeds are drawn once per tick, not per cost evaluation: the
optimiser calls the cost many times, and re-drawing inside would make the
objective differ between gradient evaluations.
"""
struct SMPCController{M<:AbstractModel,S,C<:AbstractStageCost} <: AbstractController
    model::M
    horizon::Int
    dt::Float64
    target_glucose::Float64
    stage_cost::C
    u_max::Float64
    max_iters::Int
    n_scenarios::Int
    scenario_sampler::S
    observable::Symbol
    solver::Symbol
end

"""
    identity_scenario(rng, t, nominal_d) -> nominal_d

Default `scenario_sampler` for `SMPCController`: applies no perturbation,
so sMPC reduces exactly to the nominal NMPC.

This is deliberate. What makes stochastic MPC stochastic is the
distribution over scenarios, and that is a modeling decision. Supplying a
no-op default means any difference you observe against NMPC is
attributable to the sampler you provide, not to the sMPC machinery.
"""
identity_scenario(rng, t, nominal_d) = nominal_d

function SMPCController(model::M, horizon::Int, dt::Real, target_glucose::Real;
                         stage_cost::Union{AbstractStageCost,Nothing} = nothing,
                         Q_cost::Real = 1.9, R_cost::Real = 0.0024, u_max::Real = 100.0,
                         max_iters::Int = 100, n_scenarios::Int = 10, observable::Union{Symbol,Nothing} = nothing, solver::Symbol = :lbfgsb,
                         scenario_sampler = identity_scenario) where {M<:AbstractModel}
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — an MPC's internal prediction model " *
        "must satisfy is_design_capable."))
    n_scenarios > 0 || throw(ArgumentError("n_scenarios must be positive, got $(n_scenarios)"))
    sc = stage_cost === nothing ?
         QuadraticTracking(Float64(target_glucose), Float64(Q_cost), Float64(R_cost)) :
         stage_cost
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    observable in observable_names(model) || throw(ArgumentError(
        "model $(typeof(model)) has no observable :$observable; it has $(observable_names(model))"))
    SMPCController{M,typeof(scenario_sampler),typeof(sc)}(
        model, horizon, Float64(dt), Float64(target_glucose), sc,
        Float64(u_max), max_iters, n_scenarios, scenario_sampler, observable, solver)
end

"""
    SMPCState

Previous solution, for warm starting — same role as `NMPCState`.
"""
struct SMPCState
    prev_u::Vector{Float64}
end

SMPCState(horizon::Int) = SMPCState(zeros(horizon))

"""
    step_control(c::SMPCController, state::SMPCState, estimator, x, x̂, y, ctx) -> (u, new_state)

Minimizes the scenario-averaged cost over one control sequence — a single
sequence applied across all scenarios, which is the standard
sample-average approximation and is what makes this tractable. (Allowing
per-scenario recourse would be a multistage stochastic program and is a
different, much harder problem.)

IMPORTANT — the scenario RNG is re-seeded identically on every objective
evaluation within a tick, so the optimizer sees a FIXED sample set rather
than fresh noise each call. Without this the objective would be
stochastic, and a gradient-based optimizer differencing a moving target
produces meaningless gradients. This is the standard "sample once, then
optimize deterministically" discipline for SAA.
"""
function step_control(c::SMPCController, state::SMPCState, estimator::AbstractEstimator,
                       x, x̂::Vector{Float64}, y, ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "SMPCController.dt = $(c.dt) does not match ctx.dt = $(ctx.dt)."))

    N = c.horizon
    u0_guess = warm_start(state.prev_u, N)
    seed = rand(ctx.rng, UInt32)   # drawn once per tick, then reused per evaluation

    function scenario_cost(u::Vector{Float64})
        total = 0.0
        for s in 1:c.n_scenarios
            srng = MersenneTwister(seed + UInt32(s))
            # scenario_sampler receives and returns the disturbance VECTOR now.
            d_s = tt -> c.scenario_sampler(srng, tt, ctx.d_forecast(tt))
            xs = rollout_states(c.model, x̂, u, d_s, ctx.t, c.dt)
            for k in eachindex(u)
                g = observable_value(c.model, c.observable, xs[k])
                total += c.stage_cost(g, u[k])
            end
        end
        return total / c.n_scenarios
    end

    u_opt = solve_box_mpc(scenario_cost, u0_guess, c.u_max, c.max_iters)
    return u_opt[1], SMPCState(u_opt)
end
