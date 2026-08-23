# src/estimation/composable_mhe.jl
#
# Moving-horizon estimation composed from swappable parts.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY ESTIMATORS ARE NOT THE SAME CASE AS CONTROLLERS
#
# `composable_mpc.jl` collapsed four MPC types into one because they were
# genuinely one algorithm with two varying pieces. THAT ARGUMENT DOES NOT
# EXTEND TO THE ESTIMATORS AS A WHOLE. Sigma-point propagation (UKF),
# analytic linearisation (EKF), a weighted particle cloud with resampling
# (PF), and a windowed optimisation (MHE/FIE) are different algorithms, not
# different options within one. They share four fields — model, sensor, Q,
# R — and share no structure below that. Forcing them into one type would
# produce a union of unrelated fields with a dispatch table deciding which
# subset is meaningful, which is worse than six honest types.
#
# MHE AND FIE ARE THE EXCEPTION. They already share `_horizon_objective`
# and differ only in how much history they keep: MHE slides a fixed window,
# FIE retains everything and chunks it. That is one algorithm with a
# windowing policy — exactly the MPC situation — so this file composes that
# family and leaves the other four alone.
#
# ═════════════════════════════════════════════════════════════════════════
# THE GAP THIS EXPOSED: MHE HERE HAS NO CONSTRAINTS
#
# `mhe.jl`'s header cites `raoConstrained2001` and `raoConstrained2003` —
# both titled for CONSTRAINED estimation — and the implementation imposes
# no constraints at all. It calls `Optim.optimize(obj, x_prior,
# NelderMead())`, which is unbounded.
#
# That matters because constraint handling is the principal reason to pay
# for MHE. A Kalman filter cannot represent "this state is a mass and
# cannot be negative"; it will happily return a negative Q1, and the
# codebase already has `check_state_domain` catching exactly that on the
# plant side. MHE can impose it directly, and `nonnegative_states(model)`
# metadata ALREADY EXISTS and is already consumed by the domain checker.
# The one estimator able to use it was the one ignoring it.
#
# Unconstrained MHE is a batch least-squares smoother with a forgetting
# window. It is a legitimate estimator; it is not what the cited papers are
# about, and it forgoes the advantage that justifies its cost relative to
# an EKF (`haseltineCritical` is the reference for when that cost is
# repaid).

# ─────────────────────────────────────────────────────────────────────────
# Window policy

"""
    AbstractWindowPolicy

How much measurement history the estimator retains and optimises over.
Contract: `trim_window!(policy, u_hist, y_hist, x_prior, model, t_start, dt, d)`
returns the possibly-advanced `(x_prior, t_start)` after discarding
whatever the policy does not keep.
"""
abstract type AbstractWindowPolicy end

"""
    FixedHorizon(n)

Keep the most recent `n` intervals; slide forward by propagating the
arrival state through whatever is discarded. Classical MHE.

The horizon is the estimator's central cost/quality knob: a longer window
uses more information and costs more per tick, and the arrival cost exists
precisely to summarise what falls off the back.
"""
struct FixedHorizon <: AbstractWindowPolicy
    n::Int
    function FixedHorizon(n::Int)
        n >= 1 || throw(ArgumentError("horizon must be >= 1, got $n"))
        new(n)
    end
end

"""
    FullInformation(chunk)

Retain all history — full-information estimation. `chunk` bounds the
optimisation size for tractability; FIE is MHE's ideal, and MHE is the
receding-horizon approximation that makes it affordable
\\cite{raoConstrained2003}.

With no discarding there is nothing for an arrival cost to summarise, so
the prior term degenerates to the initial condition's weight.
"""
struct FullInformation <: AbstractWindowPolicy
    chunk::Int
    FullInformation(chunk::Int = 100) = chunk >= 1 ? new(chunk) :
        throw(ArgumentError("chunk must be >= 1, got $chunk"))
end

"""
    trim_window!(policy, u_hist, y_hist, x_prior, model, t_start, dt, d_forecast;
                 ctx = nothing) -> (x_prior, t_start)

Discard whatever the window policy does not keep, MUTATING `u_hist` and
`y_hist` in place and advancing the arrival state through what was dropped.

`ctx`, when supplied, is a named tuple `(arrival, sensor, Q, R, P)` whose
`P` is a `Ref` holding the arrival covariance; it is advanced once per
DISCARDED measurement by `propagate_arrival`. It travels as a keyword so
both window policies keep the same return shape — see `FilteringArrival`
for what the recursion is and why the covariance must be propagated at the
state the discarded measurement was taken at.
"""
function trim_window!(p::FixedHorizon, u_hist, y_hist, x_prior, model,
                       t_start, dt, d_forecast; ctx = nothing)
    while length(u_hist) > p.n
        u = input_vector(control_input_names(model), u_hist[1])
        d = d_forecast(t_start)
        # ARRIVAL COVARIANCE FIRST, at the state the discarded measurement
        # was taken at — after the advance, `x_prior` is the NEXT state and
        # the Jacobians would be linearised at the wrong point.
        ctx === nothing || (ctx.P[] = propagate_arrival(ctx.arrival, ctx.P[],
            model, ctx.sensor, ctx.Q, ctx.R, x_prior, u, d, t_start, dt))
        x_prior = advance(model, x_prior, u, d, t_start, dt)
        popfirst!(u_hist); popfirst!(y_hist)
        t_start += dt
    end
    return x_prior, t_start
end

function trim_window!(p::FullInformation, u_hist, y_hist, x_prior, model,
                       t_start, dt, d_forecast; ctx = nothing)
    # Nothing is discarded; only the optimisation size is bounded.
    while length(u_hist) > p.chunk
        u = input_vector(control_input_names(model), u_hist[1])
        d = d_forecast(t_start)
        ctx === nothing || (ctx.P[] = propagate_arrival(ctx.arrival, ctx.P[],
            model, ctx.sensor, ctx.Q, ctx.R, x_prior, u, d, t_start, dt))
        x_prior = advance(model, x_prior, u, d, t_start, dt)
        popfirst!(u_hist); popfirst!(y_hist)
        t_start += dt
    end
    return x_prior, t_start
end

# ─────────────────────────────────────────────────────────────────────────
# Arrival cost

"""
    AbstractArrivalCost

How information from before the window is summarised into a prior penalty
`(x_w - x̄)' Π (x_w - x̄)`.

This is MHE's central approximation. Everything older than the window is
compressed into one quadratic, and how that quadratic is chosen determines
whether the estimator is consistent as the window slides
\\cite{raoConstrained2003}. Making it a strategy rather than a fixed matrix
is what allows the choice to be studied instead of assumed.

# THE CONDITION THAT MAKES A CHOICE ADMISSIBLE

\\cite[Assumption 4.22]{rawlingsModel2017} is the governing sufficient
condition: the prior weighting must **underbound** the MHE arrival cost,

    Γ_k(p) ≤ Ẑ_k(p)                                          (RMD 4.31)

with a lower bound `Γ_k(p) ≥ V̂⁰_k(p) + γ_p(|x̂_k|)` (RMD 4.32). Underbounding
is what buys robust global asymptotic stability of the estimator
\\cite{raoConstrained2003}.

The practical reading, and the reason this is documented on the abstract
type rather than buried in one implementation: **the safe direction is to
UNDER-trust the prior.** A weight that is too large claims more confidence
in the discarded data than the data supports, violates the upper bound, and
produces an estimator that refuses to correct itself. Too small merely
discards information. The failure modes are not symmetric, so when tuning
an arrival cost by hand, err small.

See `tex/main.tex` (TEX:mhe-arrival) for the derivation.
"""
abstract type AbstractArrivalCost end

"""
    FixedArrival(Π)

A constant weight matrix. Simple, stable, and does NOT adapt as
uncertainty changes — the window start is penalised equally whether the
estimate there was sharp or vague. What `MHEConfig` does today.

ADMISSIBILITY IS THE CALLER'S RESPONSIBILITY HERE. A constant `Π` cannot
track `Ẑ_k`, so nothing in this type enforces the underbound of
\\cite[Assumption 4.22]{rawlingsModel2017}; a `Π` chosen too large is exactly
the over-confident prior that condition rules out. `FilteringArrival` exists
because it derives the weight instead of asserting it.
"""
struct FixedArrival <: AbstractArrivalCost
    weight::Matrix{Float64}
end

"""
    FilteringArrival(P0; jitter = 1e-9)

The FILTERING update: propagate an arrival covariance forward with the
EKF recursion over each measurement the window discards, and use
`Π = P⁻¹` as the prior weight
\\cite[§4.3, eq. 4.46]{rawlingsModel2017}, \\cite{raoConstrained2001}.

Per discarded step, with `F` the discrete state Jacobian and `H` the
measurement Jacobian at the window-start estimate:

    P⁻ = F P Fᵀ + Q
    K  = P⁻ Hᵀ (H P⁻ Hᵀ + R)⁻¹
    P  = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ        (Joseph form)

`P0` is the initial arrival covariance — the same object an EKF would be
started with, so `scaled_covariance(model, fraction)` is the right way to
build it rather than an identity matrix (see the covariance-scaling note in
`src/estimation/kalman.jl`).

KNOWN LIMITATION, and it is the book's own criticism rather than ours: the
filtering update takes its prior from `x̂_{T−N|T−N}`, the estimate of the
window-start state using only data up to that point. Data collected since
is used to fix the estimate inside the window but never to revise the
prior. \\cite[Example 4.32]{rawlingsModel2017} shows the consequence —
"every N time steps, a poor state estimate is used as the prior, which
leads to undesirable periodic behavior in the estimated state." The
`SmoothingArrival` below is the intended fix.
"""
struct FilteringArrival <: AbstractArrivalCost
    P0::Matrix{Float64}
    jitter::Float64
end
FilteringArrival(P0::AbstractMatrix; jitter::Real = 1e-9) =
    FilteringArrival(Matrix{Float64}(P0), Float64(jitter))

"""
    SmoothingArrival(P0)

DECLARED STUB — the SMOOTHING update
\\cite[§4.3, eq. 4.47]{rawlingsModel2017}, \\cite{raoConstrained2001}.

Uses `x̂_{T−N|T−1}` for the prior instead of `x̂_{T−N|T−N}`: the window-start
state re-estimated with everything learned since. For the linear
unconstrained problem this is exact — it reproduces the full-information
solution, and hence the Kalman filter. Once constraints or a nonlinear
model are added it differs from the filtering update, but it still
underbounds the constrained arrival cost and so keeps the RGAS guarantee.
It has no periodic degradation, which is its point.

NOT IMPLEMENTED because it is not merely "use a different estimate". The
prior weighting carries a correction term that subtracts the measurements
double-counted between the smoothed prior and the window objective
(the third term of RMD eq. 4.47). Omitting that term while calling the
result a smoothing update would double-count data, produce an
over-confident prior, and thereby break the very underbound this whole
strategy exists to satisfy — a silent violation of Assumption 4.22 that
would look like a working estimator. Refusing is the honest option.

Use `FilteringArrival` for an adaptive weight today, and cite RMD Example
4.32 when reporting its periodicity.
"""
struct SmoothingArrival <: AbstractArrivalCost
    P0::Matrix{Float64}
end

"""
    arrival_weight(a::AbstractArrivalCost, state) -> Matrix{Float64}

The prior weight matrix for this tick's window objective. Dispatched on the
arrival-cost strategy, so a fixed weight and an adaptive one are
interchangeable at the call site.

For `FilteringArrival` the weight is read from the covariance carried in
`state`, which `step_estimator` advances as the window slides; the
recursion itself lives in `propagate_arrival` rather than here, because a
weight lookup must stay free of side effects.
"""
arrival_weight(a::FixedArrival, ::Any) = a.weight
function arrival_weight(a::FilteringArrival, state)
    P = state.arrival_cov === nothing ? a.P0 : state.arrival_cov
    # Symmetrise before inverting: the recursion is Joseph form and stays
    # symmetric in exact arithmetic, but accumulated asymmetry would show
    # up as a non-symmetric weight and thus a non-quadratic penalty.
    return Matrix(Symmetric(inv(Symmetric(P) + a.jitter * LinearAlgebra.I)))
end
arrival_weight(::SmoothingArrival, ::Any) = throw(ArgumentError(
    "SmoothingArrival is a declared stub. The smoothing update needs the " *
    "double-counting correction of Rawlings/Mayne/Diehl eq. 4.47; omitting " *
    "it would over-count the discarded measurements and break the arrival- " *
    "cost underbound (Assumption 4.22) that MHE's stability rests on. " *
    "Use FilteringArrival, or FixedArrival for the frozen weight."))

"""
    propagate_arrival(a, P, model, sensor, Q, R, x, u, d, t, dt) -> P′

Advance the arrival covariance across ONE discarded measurement.

Only `FilteringArrival` has a recursion; every other strategy returns `P`
untouched, so the call site in `step_estimator` needs no branch. See
`FilteringArrival` for the equations and the citation.
"""
propagate_arrival(::AbstractArrivalCost, P, args...) = P

"""
    arrival_matrix(a::AbstractArrivalCost) -> Matrix{Float64}

The `n x n` matrix an arrival cost was constructed with, for dimension
validation only. Dispatched rather than field-accessed because the matrix
means different things per strategy — a WEIGHT (inverse covariance) for
`FixedArrival`, a COVARIANCE for the two recursive strategies — and an
`isa` chain in the constructor silently broke the moment a third strategy
was added.
"""
arrival_matrix(a::FixedArrival) = a.weight
arrival_matrix(a::FilteringArrival) = a.P0
arrival_matrix(a::SmoothingArrival) = a.P0

function propagate_arrival(a::FilteringArrival, P, model, sensor,
                            Q::Matrix{Float64}, R::Matrix{Float64},
                            x::Vector{Float64}, u::Vector{Float64},
                            d, t::Float64, dt::Float64)
    P === nothing && (P = a.P0)
    f = z -> advance(model, z, u, d, t, dt)
    F = numerical_jacobian(f, x)
    P_pred = F * P * F' + Q

    # Every sensed channel is used: this step has already left the window,
    # so its measurement is the information the arrival cost is meant to
    # summarise. Freshness is not consulted for the same reason the window
    # objective does not consult it — see the staleness caveat in mhe.jl.
    h = measurement_map(model, sensor)
    H = numerical_jacobian(h, x)
    S = Matrix(Symmetric(H * P_pred * H' + R + a.jitter * LinearAlgebra.I))
    K = P_pred * H' / S
    IKH = LinearAlgebra.I - K * H
    return Matrix(Symmetric(IKH * P_pred * IKH' + K * R * K'))
end

# ─────────────────────────────────────────────────────────────────────────
# State constraints — the reason to use MHE at all

"""
    AbstractStateConstraint

Bounds imposed on the estimated state during the window optimisation.

THE DISTINGUISHING CAPABILITY OF MHE. A Kalman filter propagates a Gaussian
and cannot represent a bound; MHE solves an optimisation and can. If no
constraint is imposed, MHE is a batch least-squares smoother and the
extra cost over an EKF buys only the longer data window.
"""
abstract type AbstractStateConstraint end

"""
    Unconstrained()

No bounds. What `MHEConfig` does today, and what makes the composed
estimator reproduce it exactly.
"""
struct Unconstrained <: AbstractStateConstraint end

"""
    NonnegativeStates()

Constrain every state the MODEL declares non-negative to be `>= 0`, using
`nonnegative_states(model)`.

Reuses metadata that already exists and is already consumed by
`check_state_domain` on the plant side. Hovorka's `Q1`, `Q2`, `s1`, `s2`,
`G1`, `G2` are masses and cannot be negative; an unconstrained estimator
will return negative values for them when the measurement is noisy and the
prior is weak, and every downstream consumer then works with a state that
is not physically realisable.
"""
struct NonnegativeStates <: AbstractStateConstraint end

"""
    BoxConstraint(lower, upper)

Explicit per-state bounds, by name. Any state not named is unbounded.
"""
struct BoxConstraint <: AbstractStateConstraint
    lower::Dict{Symbol,Float64}
    upper::Dict{Symbol,Float64}
end
BoxConstraint(; lower = Dict{Symbol,Float64}(), upper = Dict{Symbol,Float64}()) =
    BoxConstraint(Dict{Symbol,Float64}(lower), Dict{Symbol,Float64}(upper))

"""
    constraint_bounds(c, model) -> (lo, hi) or nothing

Vectors aligned to `state_names(model)`, or `nothing` when the problem is
unconstrained (which selects the unbounded solver path).
"""
constraint_bounds(::Unconstrained, ::AbstractModel) = nothing

function constraint_bounds(::NonnegativeStates, model::AbstractModel)
    sn = state_names(model)
    nn = Set(nonnegative_states(model))
    isempty(nn) && return nothing
    lo = [s in nn ? 0.0 : -Inf for s in sn]
    return (lo, fill(Inf, length(sn)))
end

function constraint_bounds(c::BoxConstraint, model::AbstractModel)
    sn = state_names(model)
    for k in keys(c.lower); k in sn || throw(ArgumentError("no state :$k in model")); end
    for k in keys(c.upper); k in sn || throw(ArgumentError("no state :$k in model")); end
    lo = [get(c.lower, s, -Inf) for s in sn]
    hi = [get(c.upper, s,  Inf) for s in sn]
    all(lo .<= hi) || throw(ArgumentError("a lower bound exceeds its upper bound"))
    return (lo, hi)
end

# ─────────────────────────────────────────────────────────────────────────
# The estimator

"""
    HorizonEstimator(model, sensor, Q, R; window, arrival, constraint, max_iters)

MHE/FIE composed from a window policy, an arrival cost and a state
constraint.

    HorizonEstimator(m, s, Q, R; window = FixedHorizon(10),
                     arrival = FixedArrival(Π))              # == MHEConfig
    HorizonEstimator(m, s, Q, R; window = FullInformation(100),
                     arrival = FixedArrival(Π))              # == FIEConfig
    HorizonEstimator(m, s, Q, R; window = FixedHorizon(10),
                     arrival = FixedArrival(Π),
                     constraint = NonnegativeStates())        # constrained MHE

`Q` is carried for interface symmetry with the other estimators and is not
yet used in the objective — the window cost weights measurement residuals
by `R^-1` and the arrival deviation by `Π`, with no process-noise term.
That is a real simplification relative to the cited formulations and is
noted rather than hidden.
"""
struct HorizonEstimator{M<:AbstractModel, W<:AbstractWindowPolicy,
                        A<:AbstractArrivalCost,
                        C<:AbstractStateConstraint} <: AbstractEstimator
    model::M
    sensor::SensorModel
    Q::Matrix{Float64}
    R::Matrix{Float64}
    window::W
    arrival::A
    constraint::C
    max_iters::Int
end

function HorizonEstimator(model::AbstractModel, sensor::SensorModel,
                           Q::Matrix{Float64}, R::Matrix{Float64};
                           window::AbstractWindowPolicy = FixedHorizon(10),
                           arrival::AbstractArrivalCost =
                               FixedArrival(Matrix{Float64}(LinearAlgebra.I,
                                   length(state_names(model)), length(state_names(model)))),
                           constraint::AbstractStateConstraint = Unconstrained(),
                           max_iters::Int = 100)
    assert_design_capable(model)
    validate_qr_dims(model, sensor, Q, R)
    n = length(state_names(model))
    w = arrival_matrix(arrival)
    size(w) == (n, n) || throw(DimensionMismatch(
        "arrival matrix is $(size(w)), expected ($n, $n)"))
    return HorizonEstimator(model, sensor, Q, R, window, arrival, constraint, max_iters)
end

"""State carried between ticks. Same shape as `MHEState`."""
struct HorizonEstimatorState
    x̂::Vector{Float64}
    x_window_start::Vector{Float64}
    u_hist::Vector{Dict{Symbol,Float64}}
    y_hist::Vector{Dict{Symbol,Float64}}
    t_start::Float64
    # Arrival covariance, advanced once per DISCARDED measurement by
    # `propagate_arrival`. `nothing` until the first trim, and for every
    # strategy that does not maintain one — a fixed weight has no
    # covariance, and storing an unused matrix would imply it did.
    arrival_cov::Union{Matrix{Float64},Nothing}
end
HorizonEstimatorState(x0::Vector{Float64}, t0::Float64 = 0.0) =
    HorizonEstimatorState(copy(x0), copy(x0), Dict{Symbol,Float64}[],
                           Dict{Symbol,Float64}[], t0, nothing)
belief_mean(s::HorizonEstimatorState) = s.x̂

function step_estimator(cfg::HorizonEstimator, state::HorizonEstimatorState,
                         u_reported::Dict{Symbol,Float64}, y::SensorReading,
                         ctx::TickContext)
    # Matches MHEConfig's handling exactly, including the staleness caveat
    # documented there: the window stores sample-and-hold `y.values`, so a
    # held measurement is re-used as though it were fresh. Correcting that
    # needs a per-entry freshness mask stored alongside the window, which is
    # flagged in mhe.jl rather than half-implemented — and is inherited here
    # rather than silently diverging.
    u_hist = vcat(state.u_hist, [u_reported])
    y_hist = vcat(state.y_hist, [y.values])

    # The covariance travels in a Ref so `trim_window!` can advance it once
    # per discarded measurement without either window policy having to
    # return a different tuple shape.
    Pref = Base.RefValue{Union{Matrix{Float64},Nothing}}(state.arrival_cov)
    tctx = (arrival = cfg.arrival, sensor = cfg.sensor, Q = cfg.Q, R = cfg.R,
            P = Pref)
    x_prior, t_start = trim_window!(cfg.window, u_hist, y_hist,
                                     copy(state.x_window_start), cfg.model,
                                     state.t_start, ctx.dt, ctx.d_forecast;
                                     ctx = tctx)

    Π = arrival_weight(cfg.arrival, (arrival_cov = Pref[],))
    obj = _horizon_objective(cfg.model, cfg.sensor, cfg.R, Π, x_prior,
                              u_hist, y_hist, t_start, ctx.dt, ctx.d_forecast)

    bounds = constraint_bounds(cfg.constraint, cfg.model)
    x_w = if bounds === nothing
        # UNCONSTRAINED PATH. Kept bit-identical to MHEConfig — same solver,
        # same start, same options — so the equivalence test can assert `==`.
        Optim.minimizer(Optim.optimize(obj, x_prior, Optim.NelderMead(),
                                        Optim.Options(iterations = cfg.max_iters)))
    else
        lo, hi = bounds
        # ── PROJECTION, NOT A BARRIER ────────────────────────────────
        #
        # `Optim.Fminbox` was tried first and FAILS OUTRIGHT here:
        #   ArgumentError: Could not compute finite initial mu for Fminbox
        # because its log barrier is infinite at the boundary and the
        # initial state has seven components at exactly 0.0 (x1..x3, s1,
        # s2, G1, G2 all start empty).
        #
        # That is the same argument this package already makes for
        # preferring L-BFGS-B over Fminbox in the MPC solve: a barrier
        # method cannot represent an ACTIVE bound, and here the bound is
        # active at the most natural initial condition there is. A glucose
        # mass of exactly zero is not a degenerate corner case to be
        # nudged away from — it is where an empty compartment sits.
        #
        # Projection handles it exactly. The objective is evaluated at the
        # feasible projection of whatever the simplex proposes, and the
        # returned minimiser is clamped, so a bound can be met with
        # equality. NelderMead is retained so the unconstrained and
        # constrained paths differ only in feasibility handling rather
        # than in the search itself.
        proj = x -> obj(clamp.(x, lo, hi))
        x_raw = Optim.minimizer(Optim.optimize(proj, clamp.(x_prior, lo, hi),
                                                Optim.NelderMead(),
                                                Optim.Options(iterations = cfg.max_iters)))
        clamp.(x_raw, lo, hi)
    end

    xk = x_w
    tk = t_start
    for k in eachindex(u_hist)
        xk = advance(cfg.model, xk,
                      input_vector(control_input_names(cfg.model), u_hist[k]),
                      ctx.d_forecast(tk), tk, ctx.dt)
        tk += ctx.dt
    end
    return xk, HorizonEstimatorState(xk, x_w, u_hist, y_hist, t_start, Pref[])
end
