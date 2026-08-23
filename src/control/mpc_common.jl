# src/control/mpc_common.jl
#
# L-BFGS-B vs Fminbox, and the evaluation budget:  tex/main.tex [TEX:mpc-solvers]
#
# Shared machinery for the MPC family (nmpc.jl, tube_mpc.jl, smpc.jl).
# Factored out so the three variants differ only in their COST, not in
# how a horizon is rolled or how the box-constrained solve is invoked —
# which is the point of having them as separate controllers at all.
#
# ══ SOLVER CHOICE — OPEN, WITH EVIDENCE ══════════════════════════════
#
# The current solver is `Optim.Fminbox(Optim.LBFGS())`. This note records
# why that is suspect, what the literature says, and what has and has not
# been established, so the decision can be made rather than inherited.
#
# ── THE PROBLEM WITH Fminbox HERE ────────────────────────────────────
#
# Fminbox is a LOG-BARRIER INTERIOR-POINT method. It approaches the box
# boundary asymptotically and can never return a point ON it. For insulin
# control the optimum is frequently exactly on a bound:
#
#     u = 0      "suspend delivery"  — what you want during hypoglycemia
#     u = u_max  saturation          — during a large excursion
#
# So the solver structurally cannot represent the clinically important
# answers. MEASURED on 2026-08-01 (horizon 3, dt 5 min, smoke test): the
# solve hit its hard 150-evaluation budget on every logged tick and
# returned best-of-search rather than a converged iterate.
#
# ── WHAT THE AP LITERATURE USES ──────────────────────────────────────
#
# NOT in docs/src/refs.bib — recorded here in full for traceability, and
# worth adding to the Zotero library:
#
#   Goez-Mora, J.E.; Villa-Tamayo, M.F.; Vallejo, M.; Rivadeneira, P.S.
#   "Performance Analysis of Different Embedded Systems and Open-Source
#   Optimization Packages Towards an Impulsive MPC Artificial Pancreas."
#   Frontiers in Endocrinology, 12:662348, 2021.
#   DOI: 10.3389/fendo.2021.662348    PMID: 33981286
#
# That paper benchmarks three solver families for an AP MPC:
#   * Quadprog  (DUAL ACTIVE SET)   — fastest on every embedded platform
#                                      tested, most reliable, and the only
#                                      one they recommend for complex MPC
#                                      formulations.
#   * CVXOPT    (INTERIOR POINT)    — adequate on simple formulations,
#                                      unreliable on complex ones, needed
#                                      significant tolerance adjustment;
#                                      characterised as poor robustness
#                                      for clinical use.
#   * OSQP      (ADMM)              — failed as complexity increased.
# It cites earlier work testing qpOASES, CVXGEN, ECOS and QPC, plus a
# Newton projection method.
#
# The reported ordering puts interior-point behind active-set on exactly
# the robustness axis this controller is failing on.
#
# ── THE LIMIT OF THAT EVIDENCE, STATED PLAINLY ───────────────────────
#
# The benchmark above is for QP solvers on LINEAR / impulsive MPC. No
# source was found naming a solver for genuinely NONLINEAR MPC in an AP
# context, and the reason looks structural: the AP literature largely
# linearises so the problem becomes a QP, driven by the limited compute
# and battery of portable hardware. So this evidence supports the
# DIRECTION (active-set over interior-point) but is not direct evidence
# about an NLP solver for this formulation. Do not cite it as if it were.
#
# ── CANDIDATES IF THIS IS CHANGED ────────────────────────────────────
#
#   * LBFGSB.jl   — the classic Byrd/Lu/Nocedal/Zhu L-BFGS-B: gradient
#                    projection plus limited-memory BFGS, built for box
#                    constraints with ACTIVE bounds. Reaches u = 0.
#                    Byrd, R.H.; Lu, P.; Nocedal, J.; Zhu, C. "A Limited
#                    Memory Algorithm for Bound Constrained Optimization."
#                    SIAM J. Sci. Comput. 16(5):1190-1208, 1995.
#                    DOI: 10.1137/0916069
#   * NLopt.jl    — `LD_SLSQP` (SQP, active set) or `LD_LBFGS` (bounds by
#                    projection).
#
# ── LIKELY MORE IMPORTANT THAN THE SOLVER ────────────────────────────
#
# The gradient is FINITE DIFFERENCES taken through an ADAPTIVE ODE solve.
# Measured 2026-08-01: driving u across its full range 0 -> 100 moved
# predicted terminal G_t by 1.85e-3 mmol/L at horizon 3. Differencing a
# signal that small through a solver whose step selection itself shifts
# with the input is substantially noise, and that starves ANY
# gradient-based method — active-set included. Addressed by forward-mode
# AD (ForwardDiff is already a dependency), tighter solver tolerances, or
# a fixed-step integrator. `BakedModel`'s `RK4Integrator` is fixed-step,
# which repairs the gradient and the MTK memory leak in one move.
#
# Changing the solver before the gradient is trustworthy risks attributing
# the improvement to the wrong change.
# ═════════════════════════════════════════════════════════════════════

"""
    rollout_states(model, x0, u, d_forecast, t0, dt) -> Vector{Vector{Float64}}

Propagates `x0` through the control sequence `u` (zero-order held, one
element per step) and returns the resulting state trajectory, excluding
the initial state. Used by every MPC cost.
"""
function rollout_states(model::AbstractModel, x0::Vector{Float64}, u::Vector{Float64},
                         d_forecast, t0::Float64, dt::Float64)
    # SINGLE-CHANNEL BY DESIGN, not by accident. The MPC decision variable is
    # one scalar per horizon step, so generalising this means changing the
    # shape of what the optimizer searches over — a change to the control
    # formulation, not to plumbing. Multi-hormone actuation is out of scope,
    # so it is asserted here and routed through the generic vector API rather
    # than left implicit.
    cn = control_input_names(model)
    length(cn) == 1 || throw(ArgumentError(
        "rollout_states is single-channel; this model has control inputs $cn. " *
        "Extending MPC to multiple channels changes the decision-variable shape."))
    ubuf = zeros(1)
    xs = Vector{Vector{Float64}}(undef, length(u))
    xk = x0
    tk = t0
    for k in eachindex(u)
        ubuf[1] = u[k]
        xk = advance(model, xk, ubuf, d_forecast(tk), tk, dt)
        xs[k] = xk
        tk += dt
    end
    return xs
end

"""
    BudgetExhausted <: Exception

Thrown internally when a solve hits `max_evals`, and caught by
`solve_box_mpc` so the best iterate so far is returned rather than the
solve failing. Never escapes to a caller.

It previously carried `solve_box_mpc`'s docstring: the docstring sat
immediately above this struct while the function it documents is ~50 lines
below, so the docsystem bound the text to the wrong object and reported the
function as undocumented. Keep a definition directly under its docstring.
"""
struct BudgetExhausted <: Exception end

"""
    MPC_SOLVERS

Box-constrained solvers `solve_box_mpc` can use.

  `:lbfgsb`  — L-BFGS-B (Byrd/Lu/Nocedal/Zhu 1995, DOI 10.1137/0916069):
               gradient projection plus limited-memory BFGS, built for box
               constraints. Bounds are ACTIVE CONSTRAINTS, so `u = 0` and
               `u = u_max` are reachable answers. DEFAULT.
  `:fminbox` — Optim's `Fminbox(LBFGS())`, a log-barrier interior-point
               method. Retained because every measurement in this project
               was taken with it and switching silently would invalidate
               those comparisons.

## Why the default changed

`Fminbox` approaches a bound asymptotically and can never RETURN one. For
insulin the optimum is frequently exactly on a bound — `u = 0` is "suspend
delivery", which is what you want during hypoglycemia, and `u = u_max` is
saturation during an excursion. So the solver structurally cannot express
the clinically important answers, and measurably did not: it hit its hard
150-evaluation budget on every logged tick and returned best-of-search
rather than a converged iterate.

The AP literature's own solver benchmark points the same way — active-set
(Quadprog) fastest and most reliable, interior-point (CVXOPT) unreliable on
complex formulations. That benchmark is for QP solvers on linear MPC and is
NOT direct evidence about an NLP solver here; it supports the direction, not
the specific choice. See the note at the top of this file.

STILL UNRESOLVED by this change: the gradient is finite differences through
the integrator. On the baked fixed-step path that is far cleaner than it was
under an adaptive solver, but it is not exact. A solver cannot rescue a
gradient.
"""
# Solver choice is DERIVED, not preference: active-set vs log-barrier under
# an active lower bound, why fixed-step RK4 inside the optimiser, and the
# Joseph-form covariance argument are all worked in
#   tex/main.tex  \S Numerical solvers   [TEX:solvers]
"""    MPC_SOLVERS

The box-constrained solvers `solve_box_mpc` accepts. A constant rather than
a hardcoded list at each call site, so an unknown name fails with the
valid options rather than a bare error. See `tex/main.tex` on why the
active-set method is the default.
"""
const MPC_SOLVERS = (:lbfgsb, :fminbox)

"""
    solve_box_mpc(cost, u_guess, u_max, max_iters) -> Vector{Float64}

`max_evals` is the HARD bound on cost evaluations and is what actually
stops the solve; `max_iters` and `outer_iterations` bound Optim's loops.
All are DETERMINISTIC, so the same inputs give the same control action on
any machine — which wall-clock stopping does not.

Raising `max_evals` is the knob for solution quality, and it costs time
linearly: each evaluation integrates the model `horizon` times.

`time_limit` is an emergency backstop only and defaults far out (120 s). If
it ever binds, the result is not reproducible and a second warning says so.

Box-constrained minimization of `cost` over a control sequence, shared by
all MPC variants.

Uses Optim's DEFAULT finite-difference gradient rather than
`autodiff=:forward`: ForwardDiff through `advance`'s `remake`/`solve` is
plausible in principle but is a known area of SciML friction that could
not be verified without a runtime. This is the conservative choice — it
is slower, and switching is a contained change once the pipeline is
confirmed working.
"""
function solve_box_mpc(cost, u_guess::Vector{Float64}, u_max::Float64, max_iters::Int;
                        outer_iterations::Int = 2, max_evals::Int = 150,
                        time_limit::Float64 = 120.0, solver::Symbol = :lbfgsb)
    solver in MPC_SOLVERS || throw(ArgumentError(
        "solver must be one of $MPC_SOLVERS; got :$solver"))
    solver === :lbfgsb && return _solve_lbfgsb(cost, u_guess, u_max, max_iters, max_evals)
    return _solve_fminbox(cost, u_guess, u_max, max_iters, outer_iterations,
                           max_evals, time_limit)
end

# L-BFGS-B. Bounds are active constraints, so u = 0 and u = u_max are
# reachable rather than approached. The evaluation budget is enforced the
# same way as for Fminbox — by a counting wrapper that throws — because it
# is the only bound that is a deterministic function of the problem rather
# than of machine speed, and reproducibility of a reported trace depends on
# that. Gradient is central differences: LBFGSB.jl wants one, and the
# objective here has no analytic derivative.
function _solve_lbfgsb(cost, u_guess::Vector{Float64}, u_max::Float64,
                        max_iters::Int, max_evals::Int)
    N = length(u_guess)
    evals = Ref(0); best_f = Ref(Inf); best_u = copy(u_guess)

    function counted(u)
        f = cost(u)
        if f < best_f[]
            best_f[] = f; copyto!(best_u, u)
        end
        evals[] += 1
        evals[] >= max_evals && throw(BudgetExhausted())
        return f
    end

    # LBFGSB.jl takes the objective and the gradient as SEPARATE callables,
    # `lbfgsb(f, g!, x0; ...)`. Central differences, with the step clipped to
    # the box so a probe never evaluates outside it — the cost calls
    # `advance`, and evaluating at an infeasible input is not merely
    # inaccurate, it can leave the model's valid domain.
    fobj(u) = counted(u)
    function gfd!(g, u)
        h = 1e-6 * max(1.0, u_max)
        @inbounds for i in 1:N
            up = copy(u); um = copy(u)
            up[i] = min(up[i] + h, u_max); um[i] = max(um[i] - h, 0.0)
            d = up[i] - um[i]
            g[i] = d > 0 ? (counted(up) - counted(um)) / d : 0.0
        end
        return g
    end

    lo = zeros(N); hi = fill(u_max, N)
    # Strictly interior start is NOT required here — that was a Fminbox
    # barrier requirement. Clamping is enough.
    u0 = clamp.(u_guess, lo, hi)
    try
        _, u = LBFGSB.lbfgsb(fobj, gfd!, u0; lb = lo, ub = hi, m = 5,
                              maxiter = max_iters, factr = 1e7, pgtol = 1e-6)
        return clamp.(u, lo, hi)
    catch err
        err isa BudgetExhausted || rethrow()
        @warn "MPC hit its evaluation budget; returning best of $(evals[]) evaluations." maxlog = 5 _id = :mpc_budget max_evals = max_evals best = best_f[] solver = :lbfgsb
        return clamp.(best_u, lo, hi)
    end
end

function _solve_fminbox(cost, u_guess::Vector{Float64}, u_max::Float64, max_iters::Int,
                         outer_iterations::Int, max_evals::Int, time_limit::Float64)
    N = length(u_guess)
    lower = zeros(N)
    upper = fill(u_max, N)

    # STRICTLY INTERIOR start. Fminbox is a barrier method, so a guess sitting
    # exactly on a bound makes the log-barrier singular — that is the source of
    # "Initial position cannot be on the boundary of the box. Element indices
    # affected: [1, 2, 3]". `warm_start` returns zeros on the first tick, i.e.
    # exactly the lower bound, so EVERY first tick hit this. Nudging here rather
    # than in warm_start because this is where the box is known.
    # delta is a fraction of the BOX WIDTH, not an epsilon. Fminbox's barrier
    # is -mu * sum(log(x - l) + log(u - x)); at 1e-6 of the range from the
    # bound that log term is about -14, so the reported objective is
    # dominated by barrier rather than by anything physical. The earlier
    # 1e-6 factor is why `minimum` came back at 1e6-1e7 for a cost whose
    # tracking term cannot exceed a few thousand over this horizon.
    # 1e-3 of the range keeps log(.) near -7 and still starts strictly
    # interior.
    delta = 1e-3 * (u_max - 0.0)
    guess = clamp.(u_guess, lower .+ delta, upper .- delta)

    # BOTH iteration limits must be set. `iterations` bounds the INNER solver
    # only; `outer_iterations` bounds Fminbox's barrier loop and defaults to
    # 1000. Passing only `iterations = max_iters` therefore permitted up to
    # 1000 x max_iters inner iterations — and because no gradient is supplied,
    # Optim builds one by CENTRAL FINITE DIFFERENCING, costing 2N cost
    # evaluations per gradient, each of which integrates the model `horizon`
    # times. With max_iters = 100 that is a worst case of order 10^5 inner
    # iterations x 6 evaluations x 3 ODE solves. The observed symptom was the
    # process being killed by the OOM killer (signal KILL), not a Julia error.
    #
    # `time_limit` is the backstop that does not depend on getting the loop
    # accounting right. `f_calls_limit` is included but is documented as a SOFT
    # limit and is known to be imperfectly respected under Fminbox, so it is
    # not relied on alone.
    # THE BUDGET MUST BE DETERMINISTIC.
    #
    # `time_limit` was doing the actual stopping, and wall-clock is not
    # reproducible: with the simulation seeded by MersenneTwister the f_calls
    # per tick still varied run to run (86/112/121/94/70 vs 75/91/99/107/87),
    # and the returned objective varied by up to 6000x. Same seed, same code,
    # different control actions — because the solver stopped wherever the
    # clock happened to be. For a thesis that is disqualifying: a reported
    # trace could not be regenerated on another machine, or on the same
    # machine under different load.
    #
    # So the BINDING limits are iteration counts, which are deterministic
    # functions of the problem. `time_limit` stays only as an emergency
    # backstop, set far enough out that it should never fire; if it does, the
    # warning below says so and the result should be treated as suspect
    # rather than quietly used.
    # ENFORCE THE EVALUATION BUDGET OURSELVES.
    #
    # Optim's `f_calls_limit` is documented as soft and is known not to be
    # respected under Fminbox — observed here overshooting a 400 limit to
    # 700/817/419/515 across ticks, at which point the 120 s wall-clock
    # backstop became the real stopping rule on at least one tick and
    # reproducibility was lost again.
    #
    # A counting wrapper is a HARD bound: it is a deterministic function of
    # the problem, independent of machine speed, and it bounds wall time as a
    # side effect rather than the other way round. Best-so-far is tracked
    # explicitly because the exception unwinds Optim's own bookkeeping.
    evals = Ref(0)
    best_f = Ref(Inf)
    best_u = copy(guess)

    function counted(u)
        f = cost(u)
        if f < best_f[]
            best_f[] = f
            copyto!(best_u, u)
        end
        evals[] += 1
        if evals[] >= max_evals
            throw(BudgetExhausted())
        end
        return f
    end

    budget_hit = false
    res = try
        Optim.optimize(counted, lower, upper, guess, Optim.Fminbox(Optim.LBFGS()),
                        Optim.Options(iterations = max_iters,
                                      outer_iterations = outer_iterations,
                                      time_limit = time_limit))
    catch err
        err isa BudgetExhausted || rethrow()
        budget_hit = true
        nothing
    end

    if budget_hit
        @warn "MPC hit its evaluation budget; returning best of $(evals[]) evaluations." maxlog = 5 _id = :mpc_budget max_evals = max_evals best = best_f[]
        return clamp.(best_u, 0.0, u_max)
    end

    # DO NOT silently return a non-converged iterate. `Optim.minimizer` hands
    # back the best point found even when the solver gave up, so a controller
    # that times out every tick is indistinguishable from one that works —
    # a smoke test asserting "glucose stayed finite" passes either way.
    # Warned once per call site rather than thrown: a single bad tick should
    # not abort a 48-tick run, but it must not be invisible either.
    if !Optim.converged(res)
        # `hit_time_limit` distinguishes "ran out of a deterministic budget"
        # (reproducible, tune the budget) from "ran out of wall clock"
        # (NOT reproducible — the result depends on machine load and must not
        # be reported).
        hit_time_limit = Optim.time_run(res) >= 0.95 * time_limit
        @warn "MPC solve did not converge; using best iterate found." maxlog = 5 _id = :mpc_nonconvergence iterations = Optim.iterations(res) f_calls = Optim.f_calls(res) minimum = Optim.minimum(res) hit_time_limit = hit_time_limit
        if hit_time_limit
            @warn "MPC hit the WALL-CLOCK backstop — this run is NOT reproducible." maxlog = 1 _id = :mpc_wallclock time_limit = time_limit
        end
    end
    # CLAMPED. `Optim.minimizer` under Fminbox can land marginally OUTSIDE
    # the box — measured 10.000058 against u_max = 10.0. A barrier method
    # keeps its iterates interior but the returned minimizer is not
    # guaranteed feasible, and u_max is a hard actuator limit, not a
    # preference. Unclamped, the MPC commands a value the actuator will
    # silently clip, so the cost it optimized was for an action that cannot
    # happen. The :lbfgsb path clamps for the same reason.
    return clamp.(Optim.minimizer(res), 0.0, u_max)
end

"""
    warm_start(prev_u, N) -> Vector{Float64}

Shifts the previous solution one step and repeats its tail — standard
receding-horizon warm start. Falls back to zeros on a length mismatch.
"""
warm_start(prev_u::Vector{Float64}, N::Int) =
    length(prev_u) == N ? vcat(prev_u[2:end], prev_u[end]) : zeros(N)

# SUPERSEDED by QuadraticTracking in src/objectives/stage_costs.jl, which
# is what the MPCs now call. Kept because it is exported and because the
# free-function form is convenient in tests, but note it annotates
# ::Float64 and so will not accept a ForwardDiff.Dual — the AbstractStageCost
# types use ::Real precisely to avoid that. Prefer the type.
"""
    tracking_stage_cost(g, u, target, Q_cost, R_cost) -> Float64

The quadratic setpoint-tracking stage cost used by the MVP NMPC.

NOTE — the AP literature more commonly uses ZONE control (zero cost
inside a target band, penalty only outside; see `grosmanMultiZoneMPC2011`,
`leeDesign2014`, `shiAdaptive2019a` in the bibliography) and asymmetric
costs that penalize hypoglycemia more steeply than hyperglycemia
(`rebelloMixed2017`). Both are deliberately NOT implemented here: the
quadratic tracking cost was an explicit decision, and changing the cost
formulation is a design choice. This function is isolated so that
swapping it is a contained edit rather than a rewrite.
"""
tracking_stage_cost(g::Float64, u::Float64, target::Float64, Q_cost::Float64, R_cost::Float64) =
    Q_cost * (g - target)^2 + R_cost * u^2
