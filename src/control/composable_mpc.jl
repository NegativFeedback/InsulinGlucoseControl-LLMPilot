# src/control/composable_mpc.jl
#
# One MPC controller, composed from swappable parts, instead of one type
# per combination of parts.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTS
#
# Comparing the four existing MPC variants line by line
# (`nmpc.jl`, `tube_mpc.jl`, `smpc.jl`, `linear_mpc.jl`) shows they share
# NINE identical fields — model, horizon, dt, target_glucose, stage_cost,
# u_max, max_iters, observable, solver — and every `step_control` has the
# same five-step shape:
#
#     1. check that controller dt matches the tick dt
#     2. warm-start from the previous solution
#     3. define cost(u):  roll out, evaluate the observable, accumulate
#     4. solve the box-constrained problem
#     5. return u[1] and the new warm start
#
# Only two things vary:
#
#   PREDICTION  how the trajectories are produced. One nominal rollout
#               (NMPC, tube), or an ensemble over sampled disturbances
#               averaged at the end (scenario MPC).
#   PATH COST   an extra per-step term beyond the stage cost. Nothing
#               (NMPC, scenario), or a soft penalty for leaving a
#               tightened band (tube).
#
# `stage_cost` and `solver` were ALREADY pluggable. So of the four axes an
# MPC varies on, two were composable and two were being expressed by
# writing a new type. That is what produces a combinatorial explosion: a
# scenario controller with a tightened band — stochastic tube MPC, a
# perfectly ordinary thing to want — could not be written at all without a
# fifth type duplicating the same five steps a fourth time.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THE EXISTING FOUR ARE NOT DELETED
#
# They are tested, their gains are tuned and committed, they are cited by
# name throughout the documentation, and `combination_matrix.jl` sweeps
# them. Replacing them wholesale would invalidate all of that at once for
# an architectural benefit that is real but not urgent.
#
# Instead, `test_composable_mpc.jl` asserts that a composed controller
# reproduces `NMPCController` and `TubeMPCController` EXACTLY — same input,
# bit-for-bit. That equivalence is what makes a later migration safe: it
# turns "the new one should behave the same" from a hope into a test. The
# same parity-across-a-transformation idiom closed the `BakedModel`
# metadata defects as a class.

# Derivation, the measurement table, and the two defects the bit-exact
# equivalence tests caught:  tex/main.tex [TEX:composable-mpc]
#
# ═════════════════════════════════════════════════════════════════════════
# MEASURED COST OF THE ABSTRACTION (2026-08-07)
#
# 12 h closed-loop run, horizon 6, 5-minute ticks, identical seed:
#
#   controller                time (s)   alloc (MiB)
#   NMPCController               0.091          94.5
#   MPCController nominal        0.091          94.7
#   TubeMPCController            0.111         107.5
#   MPCController tube           0.109         107.7
#
# Median ratio composed/hand-written = 0.9997 over 7 paired runs, against a
# run-to-run spread of 0.9-1.6%. The difference is INDISTINGUISHABLE FROM
# NOISE, in both directions.
#
# WHY IT IS FREE. `MPCController` is parameterised on the prediction and
# path-cost types, so Julia specialises `step_control` per combination:
# `path_cost(::NoPathCost, g, k) = 0.0` inlines to a constant and the
# dispatch disappears at compile time. Both strategy functions are type
# stable — `predict_trajectories` returns a concrete
# `Vector{Vector{Vector{Float64}}}` and `path_cost` a concrete `Float64` —
# so nothing boxes and no dynamic dispatch survives into the hot loop.
# This is the payoff for composing with TYPES rather than with a runtime
# flag or a function field typed `Function`; either of those would have
# cost a dynamic dispatch per horizon step.
#
# THE ONE REAL COST, quantified: `predict_trajectories` allocates a
# one-element vector to hold the single nominal trajectory — 176 bytes on
# top of the rollout's 9472, i.e. 1.86% per cost evaluation. It does not
# appear in the totals above (94.5 vs 94.7 MiB, 0.2%) because the rollout
# dominates. Returning a tuple instead would remove it; that has not been
# done because it makes the return type differ between strategies for a
# 0.2% gain, and a uniform contract is worth more than that here.
#
# REPRODUCE: the paired timing and the allocation split are both in the
# transcript for this date; re-run with `@timed` around `simulate` for each
# controller and `@allocated` around `predict_trajectories` vs
# `rollout_states`.

# ─────────────────────────────────────────────────────────────────────────
# Prediction strategies

"""
    AbstractPrediction

How an MPC produces the predicted trajectories its cost is evaluated on.

The contract is `predict_trajectories(pred, controller, x̂, u, ctx)`
returning a vector of state trajectories. A nominal prediction returns one;
a scenario prediction returns several and the cost is averaged over them.
Averaging is done by the caller so a strategy cannot silently change the
cost's meaning — a strategy chooses WHAT to predict, never HOW to score it.
"""
abstract type AbstractPrediction end

"""
    NominalPrediction()

A single rollout on the controller's model with the forecast disturbance.
The certainty-equivalent prediction: uncertainty is ignored, the estimate
is treated as truth. What NMPC and tube MPC both use.
"""
struct NominalPrediction <: AbstractPrediction end

"""
    ScenarioPrediction(n_scenarios, sampler)

`n_scenarios` rollouts, each with the disturbance perturbed by
`sampler(rng, t, d_nominal)`. The cost is the mean over scenarios, which
is a sample-average approximation of the expected cost
\\cite{schildbachScenario2014}.

SCENARIO SEEDS ARE DRAWN ONCE PER TICK, not once per cost evaluation. The
optimiser calls the cost function many times per tick; re-drawing inside
would make the cost surface stochastic between evaluations, so the
gradient would be comparing different functions and the solver would fail
to converge for reasons having nothing to do with the control problem.
"""
struct ScenarioPrediction{S} <: AbstractPrediction
    n_scenarios::Int
    sampler::S
    function ScenarioPrediction(n::Int, sampler::S) where {S}
        n >= 1 || throw(ArgumentError("n_scenarios must be >= 1, got $n"))
        new{S}(n, sampler)
    end
end

"""
    ScheduledPrediction(schedule)

DECLARED STUB. Gain-scheduled prediction on a `LinearizedModel`: resolve
`scheduled_dynamics` once per tick and roll the horizon forward with the
resulting `(A_d, B_d, c_d)` rather than the nonlinear model.

Not composed here because the linear path does not use `rollout_states` at
all — it propagates matrices, so it is a different prediction MECHANISM
rather than a different choice within the same one. `LinearMPCController`
implements it and is the supported route. Folding it in requires
generalising the rollout interface first, which is a larger change than
this file makes.
"""
struct ScheduledPrediction{S} <: AbstractPrediction
    schedule::S
end

"""
    prepare_prediction!(pred, c, ctx) -> Nothing

Called once per tick before the solve. A strategy needing randomness draws
it HERE, so that a strategy which needs none consumes none — see the note
in `step_control`.
"""
prepare_prediction!(::AbstractPrediction, c, ctx) = nothing
prepare_prediction!(::ScenarioPrediction, c, ctx) =
    (c.scenario_seed[] = rand(ctx.rng, UInt32); nothing)

"""
    predict_trajectories(pred, c, x̂, u, ctx) -> Vector{Vector{Vector{Float64}}}

Trajectories to evaluate the cost on. Each element is one rollout: a vector
of state vectors, one per horizon step.
"""
predict_trajectories(::NominalPrediction, c, x̂, u, ctx) =
    [rollout_states(c.model, x̂, u, ctx.d_forecast, ctx.t, c.dt)]

function predict_trajectories(p::ScenarioPrediction, c, x̂, u, ctx)
    out = Vector{Vector{Vector{Float64}}}(undef, p.n_scenarios)
    for s in 1:p.n_scenarios
        srng = MersenneTwister(c.scenario_seed[] + UInt32(s))
        d_s = tt -> p.sampler(srng, tt, ctx.d_forecast(tt))
        out[s] = rollout_states(c.model, x̂, u, d_s, ctx.t, c.dt)
    end
    return out
end

predict_trajectories(::ScheduledPrediction, c, x̂, u, ctx) = throw(ArgumentError(
    "ScheduledPrediction is a declared stub — the gain-scheduled path " *
    "propagates linear matrices rather than calling rollout_states, so it " *
    "is a different prediction mechanism, not a different option within " *
    "this one. Use LinearMPCController."))

# ─────────────────────────────────────────────────────────────────────────
# Path costs

"""
    AbstractPathCost

An extra per-step cost beyond the stage cost, evaluated on the predicted
observable. The contract is `path_cost(pc, g, k) -> Float64`.

Separate from `stage_cost` because the two answer different questions:
a stage cost expresses what is DESIRABLE (track the target, spend little
insulin), a path cost expresses what must be AVOIDED. Merging them would
make it impossible to sweep one while holding the other fixed, which is
exactly what the tuning workflow does.
"""
abstract type AbstractPathCost end

"""
    NoPathCost()

No additional term. The stage cost is the whole objective.
"""
struct NoPathCost <: AbstractPathCost end

"""
    TightenedBand(g_min, g_max; margin, weight)

Quadratic penalty for leaving `[g_min + margin, g_max - margin]`.

This is CONSTRAINT TIGHTENING \\cite{lorenzenConstraintTightening2017}, the
approximation tube MPC uses here in place of a true invariant tube with an
ancillary feedback law \\cite{mayneRobust2005} — computing an invariant tube
for this nonlinear plant is unresolved. The `margin` shrinks the admissible
band so the predicted nominal trajectory keeps a buffer, standing in for
the tube's cross-section.

SOFT, NOT HARD. A hard constraint makes the problem infeasible exactly when
the patient is already outside the band — the state in which a control
action is most needed — and an infeasible MPC returns nothing at all. A
penalty keeps the problem solvable everywhere and degrades gracefully.
"""
struct TightenedBand <: AbstractPathCost
    g_min::Float64
    g_max::Float64
    margin::Float64
    weight::Float64
    function TightenedBand(g_min::Real, g_max::Real; margin::Real = 0.0,
                            weight::Real = 1.0)
        g_min < g_max || throw(ArgumentError("g_min ($g_min) must be < g_max ($g_max)"))
        margin >= 0 || throw(ArgumentError("margin must be >= 0, got $margin"))
        weight >= 0 || throw(ArgumentError("weight must be >= 0, got $weight"))
        2 * margin < g_max - g_min || throw(ArgumentError(
            "margin $margin closes the band [$g_min, $g_max] entirely"))
        new(Float64(g_min), Float64(g_max), Float64(margin), Float64(weight))
    end
end

"""
    path_cost(pc::AbstractPathCost, g, k) -> Float64

Extra per-step cost beyond the stage cost, evaluated on the predicted
observable `g` at horizon step `k`.

Separate from `stage_cost` because they answer different questions: a stage
cost states what is DESIRABLE, a path cost what must be AVOIDED. Merging
them would make it impossible to sweep one while holding the other fixed,
which is what tuning does.
"""
path_cost(::NoPathCost, ::Float64, ::Int) = 0.0

function path_cost(p::TightenedBand, g::Float64, ::Int)
    lo = p.g_min + p.margin
    hi = p.g_max - p.margin
    below = max(lo - g, 0.0)
    above = max(g - hi, 0.0)
    return p.weight * (below^2 + above^2)
end

# ─────────────────────────────────────────────────────────────────────────
# The controller

"""
    MPCState(prev_u)

Warm start: the previous horizon's solution, shifted. Identical in role to
`NMPCState`; a separate type so the composed controller dispatches without
colliding with the existing ones.
"""
struct MPCState
    prev_u::Vector{Float64}
end
MPCState(n::Int) = MPCState(zeros(n))

# ─────────────────────────────────────────────────────────────────────────
# Terminal cost — the ingredient every stability theorem here assumes and
# this package did not have.

"""
    AbstractTerminalCost

A cost `V_f` charged once on the PREDICTED TERMINAL STATE, in addition to
the per-step stage cost.

# WHY THIS AXIS EXISTS

Every MPC stability result in \\cite{rawlingsModel2017} presupposes a
terminal cost `V_f` and terminal set `X_f` satisfying Assumption 2.14 — a
local control law `κ_f` under which `X_f` is positive invariant and

    V_f(f(x, κ_f(x))) + ℓ(x, κ_f(x)) ≤ V_f(x)    for all x ∈ X_f

This matters here specifically because of `solve_box_mpc`. The prediction
problem is nonconvex, we run a local solver for `max_iters` and take
whatever it returns — that is *suboptimal MPC*, Algorithm 2.43 of
\\cite{rawlingsModel2017}, following \\cite{scokaertSuboptimal1999} and
\\cite{pannocchiaConditions2011}. Its central result is that global
optimality is NOT needed: a feasible warm start whose cost does not
increase suffices. `warm_start` already supplies exactly the shifted
sequence that theorem calls for.

But the theorem's ingredients are `X_f` and `V_f`, and this package had
neither, so the warm start was doing the right thing for a theorem that
did not apply. This axis supplies `V_f`.

# WHAT IT DOES NOT GIVE YOU

Adding a terminal cost does not by itself establish stability. Assumption
2.14 is a descent condition that depends on the model, the stage cost and
the weight chosen; nothing here verifies it. \\cite[§2.6]{rawlingsModel2017}
shows the terminal CONSTRAINT can be dropped when the terminal cost is
scaled by a sufficiently large `β` — sufficiently large is not quantified
for an arbitrary nonlinear model, and is not quantified here either.

Treat this as the ingredient that makes the argument available, not as the
argument. See `tex/main.tex` (TEX:mpc-terminal).
"""
abstract type AbstractTerminalCost end

"""
    NoTerminal()

No terminal cost. What every controller in this package did before this
axis existed, and still the default — adding one silently would change
what every existing tuned gain was tuned against.

Dispatches to a no-op that does not even add `0.0`, so the composed
controller stays BIT-IDENTICAL to the hand-written variants. `x + 0.0` is
the identity for every float except `-0.0`, and the equivalence tests
assert `==` rather than `≈`.
"""
struct NoTerminal <: AbstractTerminalCost end

"""
    QuadraticTerminal(target, weight)
    QuadraticTerminal(target; weight = 10.0)

`weight * (g_N - target)^2` on the terminal value of the controller's
observable.

DEVIATION FROM THE BOOK, STATED PLAINLY: \\cite{rawlingsModel2017} defines
`V_f` on the STATE, typically `β|x|²_P` with `P` from the LQR Riccati
solution of the linearised model. This charges the OBSERVABLE instead,
matching how every stage cost in this package is written. The two coincide
only when the observable captures the dynamics that matter at the horizon
end; for Hovorka's ten states and a single glucose observable they do not
coincide in general.

The consequence is concrete: a large terminal weight penalises predicted
terminal glucose without constraining, for example, terminal plasma
insulin, so it can favour a trajectory that looks good at step N and has
insulin still on board. A state-space `V_f` built from the linearised
model is the faithful construction and is not implemented — see
`build_linearization` in `src/models/linearization.jl` for the machinery it
would use.
"""
struct QuadraticTerminal <: AbstractTerminalCost
    target::Float64
    weight::Float64
    function QuadraticTerminal(target::Real, weight::Real)
        weight >= 0 || throw(ArgumentError(
            "terminal weight must be >= 0, got $weight"))
        new(Float64(target), Float64(weight))
    end
end
QuadraticTerminal(target::Real; weight::Real = 10.0) =
    QuadraticTerminal(target, weight)

"""
    add_terminal(vf, total, g_N) -> total

Add the terminal cost to an accumulated objective. Written as an ADD rather
than a `terminal_cost(...)` value so `NoTerminal` can be a true no-op — see
`NoTerminal` for why `+ 0.0` is not good enough here.
"""
add_terminal(::NoTerminal, total, _) = total
add_terminal(t::QuadraticTerminal, total, g_N) =
    total + t.weight * (g_N - t.target)^2

"""
    MPCController(model, horizon, dt, target_glucose; prediction, path_cost, ...)

A model-predictive controller composed from a prediction strategy and a
path cost, rather than fixed by its type.

Reproductions of the existing controllers:

    MPCController(m, 6, 5.0, 6.0)                              # == NMPCController
    MPCController(m, 6, 5.0, 6.0;
                  path_cost = TightenedBand(3.9, 10.0; margin = 0.5,
                                            weight = 10.0))     # == TubeMPCController
    MPCController(m, 6, 5.0, 6.0;
                  prediction = ScenarioPrediction(10, sampler)) # == SMPCController

Combinations that previously required writing a new type:

    MPCController(m, 6, 5.0, 6.0;                               # stochastic tube MPC
                  prediction = ScenarioPrediction(10, sampler),
                  path_cost  = TightenedBand(3.9, 10.0; margin = 0.5))

`scenario_seed` is a `Ref` mutated once per tick and read inside the cost
closure, so every cost evaluation within a tick sees the same scenarios
(see `ScenarioPrediction`). It is controller state that must not live in
`MPCState`, because `MPCState` is returned to and re-supplied by the
backbone while this must be set before the solve begins.
"""
struct MPCController{M<:AbstractModel, P<:AbstractPrediction,
                     K<:AbstractPathCost, S, T<:AbstractTerminalCost} <: AbstractController
    model::M
    horizon::Int
    dt::Float64
    target_glucose::Float64
    stage_cost::S
    u_max::Float64
    max_iters::Int
    observable::Symbol
    solver::Symbol
    prediction::P
    path_cost::K
    terminal_cost::T
    scenario_seed::Base.RefValue{UInt32}
end

function MPCController(model::AbstractModel, horizon::Int, dt::Real,
                        target_glucose::Real;
                        stage_cost::AbstractStageCost = QuadraticTracking(Float64(target_glucose)),
                        u_max::Real = 100.0, max_iters::Int = 100,
                        # RESOLVED FROM THE MODEL. The composable MPC was
                        # missed when the other seven constructors dropped
                        # their Hovorka-only `:G_t` literal.
                        observable::Union{Symbol,Nothing} = nothing,
                        solver::Symbol = :lbfgsb,
                        prediction::AbstractPrediction = NominalPrediction(),
                        path_cost::AbstractPathCost = NoPathCost(),
                        terminal_cost::AbstractTerminalCost = NoTerminal())
    observable === nothing && (observable = glucose_observable(model))
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    solver in MPC_SOLVERS || throw(ArgumentError(
        "solver must be one of $MPC_SOLVERS, got :$solver"))
    is_design_capable(model) || throw(ArgumentError(
        "model $(nameof(typeof(model))) is not design-capable, so it cannot be " *
        "a controller's internal prediction model."))
    return MPCController(model, horizon, Float64(dt), Float64(target_glucose),
                          stage_cost, Float64(u_max), max_iters, observable,
                          solver, prediction, path_cost, terminal_cost,
                          Ref(UInt32(0)))
end

controller_observable(c::MPCController) = c.observable

function step_control(c::MPCController, state::MPCState, ::AbstractEstimator,
                       x, x̂::Vector{Float64}, y, ctx::TickContext)
    c.dt ≈ ctx.dt || throw(ArgumentError(
        "MPCController.dt = $(c.dt) does not match ctx.dt = $(ctx.dt) — the " *
        "controller would predict on a different time grid than it controls " *
        "on. Construct it with the same dt passed to simulate()."))

    # Fix the scenario draw for this tick BEFORE the solve, so every cost
    # evaluation inside the optimiser sees the same disturbance realisations.
    #
    # DELEGATED TO THE STRATEGY, and this is not stylistic. An earlier
    # version drew `rand(ctx.rng, UInt32)` here unconditionally. A nominal
    # prediction never uses the value, but drawing it still ADVANCES THE
    # SHARED RNG, so every sensor-noise sample downstream shifted and a
    # composed NMPC diverged from `NMPCController` after the first tick.
    # The equivalence test caught it: sample one matched exactly and
    # sample two did not, which is the signature of RNG state drift rather
    # than of a different control law. A strategy that consumes randomness
    # must be the thing that asks for it.
    prepare_prediction!(c.prediction, c, ctx)

    u0_guess = warm_start(state.prev_u, c.horizon)

    function cost(u::Vector{Float64})
        trajs = predict_trajectories(c.prediction, c, x̂, u, ctx)
        total = 0.0
        for xs in trajs, k in eachindex(u)
            g = observable_value(c.model, c.observable, xs[k])
            # ACCUMULATED SEPARATELY, and the order is load-bearing.
            # `total += stage + path` computes (total + (stage + path));
            # the hand-written variants compute ((total + stage) + path).
            # Floating-point addition is not associative, so the two agree
            # mathematically and differ in the last bits — enough that a
            # 36-tick closed-loop run diverges visibly, since the optimiser
            # amplifies the difference. The equivalence test asserts `==`,
            # not `≈`, precisely to catch this: the arithmetic order is part
            # of what a caller migrating from TubeMPCController is relying
            # on, whether they know it or not.
            total += c.stage_cost(g, u[k])
            total += path_cost(c.path_cost, g, k)
        end
        # TERMINAL COST, once per rollout at the predicted terminal state —
        # not inside the step loop, which is what makes it V_f(x_N) rather
        # than another stage term. `NoTerminal` adds literally nothing, so
        # the default path is unchanged bit-for-bit.
        for xs in trajs
            total = add_terminal(c.terminal_cost,
                                 total,
                                 observable_value(c.model, c.observable, xs[end]))
        end
        # Mean over trajectories: a sample-average approximation of the
        # expected cost. Dividing here rather than inside a strategy is what
        # keeps a prediction strategy from being able to rescale the
        # objective behind the caller's back.
        # Divide only when averaging is meaningful. `total / 1` is exact in
        # IEEE arithmetic, so this is not about accuracy — it keeps the
        # single-trajectory path free of an operation the hand-written
        # variants do not perform, which matters for the `==` equivalence.
        return length(trajs) == 1 ? total : total / length(trajs)
    end

    u_opt = solve_box_mpc(cost, u0_guess, c.u_max, c.max_iters; solver = c.solver)
    return u_opt[1], MPCState(u_opt)
end
